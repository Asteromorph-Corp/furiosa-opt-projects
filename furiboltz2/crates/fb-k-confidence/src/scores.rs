//! Boltz-2's confidence scores from the confidence heads' maps: complex pLDDT and ipLDDT, complex PDE and iPDE, and the
//! TM scores (pTM, ipTM, per chain pair). Every score is an FP32 reduction over token rows or pairs, landing in
//! [`Score`]; a TM score is the largest of its per-row values, one row per frame token.
use crate::layout::TokenLayout;
pub use crate::samples::Coordinates;
use crate::samples::{AtomChannels, Atoms, Copies, Score};
use fb_prim::shape::{tokens128, tokens256, tokens512};
use furiosa_opt_std::prelude::*;

axes![FrameAtoms = 4];

use fb_prim::nn::Chip;

type Everywhere = m![1 # 2];

type EverySlice = m![1 # 256];

pub type PairMap<Tokens, Partners> = HbmTensor<f32, Chip, m![Tokens, Partners]>;

pub type Rows<Tokens> = HbmTensor<f32, Chip, m![Tokens]>;

pub type FrameIndices<Tokens> = HbmTensor<i32, Chip, m![Tokens, FrameAtoms]>;

type Halves<P> = m![P / 2];

type Paired<T, Element> = DmTensor<f32, Chip, <T as TokenLayout>::Cluster, <T as TokenLayout>::PairedSlice, Element>;

type Whole<Element> = DmTensor<f32, Chip, Everywhere, EverySlice, Element>;

fn weighted_values<T: TokenLayout>(device: &mut Device, values: &Rows<T>, weights: &Rows<T>) -> Rows<T> {
    let values: Whole<m![T]> = values.to_dm(&mut device.tdma);
    let weights: Whole<m![T]> = weights.to_dm(&mut device.tdma);
    let weights: VrfTensor<f32, Chip, Everywhere, EverySlice, m![T]> = device
        .sub
        .begin(weights.view())
        .fetch::<m![T / 8], m![T % 8]>()
        .collect::<m![T / 8], m![T % 8]>()
        .to_vrf();
    let weighted: Whole<m![T]> = device
        .main
        .begin(values.view())
        .fetch::<m![T / 8], m![T % 8]>()
        .collect::<m![T / 8], m![T % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![T / 4], m![T % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &weights)
        .vector_widen_concat::<m![T / 8], m![T % 8]>()
        .vector_final()
        .commit_trim::<m![T % 8]>()
        .commit();
    weighted.to_hbm(&mut device.tdma)
}

fn sum_rows<T: TokenLayout>(device: &mut Device, rows: &Rows<T>) -> Whole<m![Copies]> {
    let rows: Whole<m![T]> = rows.to_dm(&mut device.tdma);
    device
        .main
        .begin(rows.view())
        .fetch::<m![Copies, T / 8], m![T % 8]>()
        .collect::<m![Copies, T / 8], m![T % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Copies, T / 4], m![T % 4]>()
        .vector_intra_slice_reduce::<T, m![Copies], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![1], m![Copies # 8]>()
        .commit_trim::<m![Copies]>()
        .commit()
}

fn ratio<T: TokenLayout>(device: &mut Device, numerator: &Rows<T>, denominator: &Rows<T>, epsilon: &Score) -> Score {
    let numerator = sum_rows(device, numerator);
    let denominator = sum_rows(device, denominator);
    let epsilon: Whole<m![Copies]> = epsilon.to_dm(&mut device.tdma);
    let epsilon: VrfTensor<f32, Chip, Everywhere, EverySlice, m![Copies # 8]> = device
        .sub
        .begin(epsilon.view())
        .fetch::<m![1], m![Copies # 8]>()
        .collect::<m![1], m![Copies # 8]>()
        .to_vrf();
    let denominator: VrfTensor<f32, Chip, Everywhere, EverySlice, m![Copies # 8]> = device
        .sub
        .begin(denominator.view())
        .fetch::<m![1], m![Copies # 8]>()
        .collect::<m![1], m![Copies # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![Copies # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &epsilon)
        .vector_widen_pad::<m![Copies # 8]>()
        .vector_final()
        .to_vrf();
    let ratio: Whole<m![Copies]> = device
        .main
        .begin(numerator.view())
        .fetch::<m![1], m![Copies # 8]>()
        .collect::<m![1], m![Copies # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![Copies # 4]>()
        .vector_fp_div(&denominator)
        .vector_widen_pad::<m![Copies # 8]>()
        .vector_final()
        .commit_trim::<m![Copies]>()
        .commit();
    ratio.to_hbm(&mut device.tdma)
}

fn row_sums<T: TokenLayout<Partners = P>, P: AxisName>(
    device: &mut Device,
    map: &Paired<T, m![T % 2, P]>,
    mask: &VrfTensor<f32, Chip, T::Cluster, T::PairedSlice, m![T % 2, P]>,
) -> Paired<T, m![T % 2]> {
    device
        .main
        .begin(map.view())
        .fetch::<m![T % 2, P / 8], m![P % 8]>()
        .collect::<m![T % 2, P / 8], m![P % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![T % 2, P / 4], m![P % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), mask)
        .vector_intra_slice_reduce::<P, m![T % 2], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![1], m![T % 2 # 8]>()
        .commit_trim::<m![T % 2]>()
        .commit()
}

fn reduce_rows<T: TokenLayout<Partners = P>, P: AxisName>(
    device: &mut Device,
    map: &Paired<T, m![T % 2, P]>,
    reduction: IntraSliceReduceOpF32,
) -> Paired<T, m![T % 2]> {
    device
        .main
        .begin(map.view())
        .fetch::<m![T % 2, P / 8], m![P % 8]>()
        .collect::<m![T % 2, P / 8], m![P % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![T % 2, P / 4], m![P % 4]>()
        .vector_intra_slice_reduce::<P, m![T % 2], m![1 # 4]>(reduction)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![1], m![T % 2 # 8]>()
        .commit_trim::<m![T % 2]>()
        .commit()
}

fn pair_registers<T: TokenLayout<Partners = P>, P: AxisName>(
    device: &mut Device,
    map: &Paired<T, m![T % 2, P]>,
) -> VrfTensor<f32, Chip, T::Cluster, T::PairedSlice, m![T % 2, P]> {
    device
        .sub
        .begin(map.view())
        .fetch::<m![T % 2, P / 8], m![P % 8]>()
        .collect::<m![T % 2, P / 8], m![P % 8]>()
        .to_vrf()
}

/// `(Σ_j pde · w, Σ_j w)` of each token row with `w = contact · mask`: the numerator and denominator of the
/// contact-weighted PDE.
fn pde_row_sums<T: TokenLayout<Partners = P>, P: AxisName>(
    device: &mut Device,
    pde: &PairMap<T, P>,
    contact: &PairMap<T, P>,
    mask: &PairMap<T, P>,
) -> (Rows<T>, Rows<T>) {
    let contact: Paired<T, m![T % 2, P]> = contact.to_dm(&mut device.tdma);
    let mask: Paired<T, m![T % 2, P]> = mask.to_dm(&mut device.tdma);
    let mask = pair_registers(device, &mask);
    let weights: Paired<T, m![T % 2, P]> = device
        .main
        .begin(contact.view())
        .fetch::<m![T % 2, P / 8], m![P % 8]>()
        .collect::<m![T % 2, P / 8], m![P % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![T % 2, P / 4], m![P % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &mask)
        .vector_widen_concat::<m![T % 2, P / 8], m![P % 8]>()
        .vector_final()
        .commit_trim::<m![P % 8]>()
        .commit();
    let denominator = reduce_rows(device, &weights, IntraSliceReduceOpF32::Add);
    let weights = pair_registers(device, &weights);
    let pde: Paired<T, m![T % 2, P]> = pde.to_dm(&mut device.tdma);
    let numerator = row_sums(device, &pde, &weights);
    (numerator.to_hbm(&mut device.tdma), denominator.to_hbm(&mut device.tdma))
}

fn row_registers<T: TokenLayout>(
    device: &mut Device,
    rows: &Paired<T, m![T % 2]>,
) -> VrfTensor<f32, Chip, T::Cluster, T::PairedSlice, m![T % 2 # 8]> {
    device
        .sub
        .begin(rows.view())
        .fetch::<m![1], m![T % 2 # 8]>()
        .collect::<m![1], m![T % 2 # 8]>()
        .to_vrf()
}

/// The ipLDDT weight of each token: `(9 · max_j 1[d_ij < 8] · search_ij + base) · pad`.
fn interface_plddt_weights<T: TokenLayout<Partners = P>, P: AxisName>(
    device: &mut Device,
    distance: &PairMap<T, P>,
    search: &PairMap<T, P>,
    base: &Rows<T>,
    pad: &Rows<T>,
) -> Rows<T> {
    use BitReq::{Ignore, One};
    let distance: Paired<T, m![T % 2, P]> = distance.to_dm(&mut device.tdma);
    let search: Paired<T, m![T % 2, P]> = search.to_dm(&mut device.tdma);
    let search = pair_registers(device, &search);
    let contact: Paired<T, m![T % 2, P]> = device
        .main
        .begin(distance.view())
        .fetch::<m![T % 2, P / 8], m![P % 8]>()
        .collect::<m![T % 2, P / 8], m![P % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Less(8f32), Cmp::False, Cmp::False, Cmp::False]))
        .vector_logic(LogicBinaryOpF32::BitAnd, 0f32)
        .vector_narrow_split::<m![T % 2, P / 4], m![P % 4]>()
        .vector_fp_binary(
            FpBinaryOp::AddF,
            Branched::imm(TagGuard::matches([One, Ignore, Ignore, Ignore]), 1f32).imm(TagGuard::all(), 0f32),
        )
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &search)
        .vector_widen_concat::<m![T % 2, P / 8], m![P % 8]>()
        .vector_final()
        .commit_trim::<m![P % 8]>()
        .commit();
    let any = reduce_rows(device, &contact, IntraSliceReduceOpF32::Max);
    let base: Paired<T, m![T % 2]> = base.to_dm(&mut device.tdma);
    let base = row_registers(device, &base);
    let pad: Paired<T, m![T % 2]> = pad.to_dm(&mut device.tdma);
    let pad = row_registers(device, &pad);
    let weights: Paired<T, m![T % 2]> = device
        .main
        .begin(any.view())
        .fetch::<m![1], m![T % 2 # 8]>()
        .collect::<m![1], m![T % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![T % 2 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 9f32)
        .vector_fp_binary(FpBinaryOp::AddF, &base)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &pad)
        .vector_widen_pad::<m![T % 2 # 8]>()
        .vector_final()
        .commit_trim::<m![T % 2]>()
        .commit();
    weights.to_hbm(&mut device.tdma)
}

fn subtract<T: TokenLayout>(
    device: &mut Device,
    a: &Paired<T, m![T % 2, AtomChannels]>,
    b: &Paired<T, m![T % 2, AtomChannels]>,
) -> Paired<T, m![T % 2, AtomChannels]> {
    let b: VrfTensor<f32, Chip, T::Cluster, T::PairedSlice, m![T % 2, AtomChannels]> = device
        .sub
        .begin(b.view())
        .fetch::<m![T % 2], m![AtomChannels]>()
        .collect::<m![T % 2], m![AtomChannels]>()
        .to_vrf();
    device
        .main
        .begin(a.view())
        .fetch::<m![T % 2], m![AtomChannels]>()
        .collect::<m![T % 2], m![AtomChannels]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![T % 2, AtomChannels / 4], m![AtomChannels % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, &b)
        .vector_widen_concat::<m![T % 2], m![AtomChannels]>()
        .vector_final()
        .commit_trim::<m![AtomChannels]>()
        .commit()
}

fn length<T: TokenLayout>(device: &mut Device, v: &Paired<T, m![T % 2, AtomChannels]>) -> Paired<T, m![T % 2]> {
    let squared: Paired<T, m![T % 2]> = device
        .main
        .begin(v.view())
        .fetch::<m![T % 2], m![AtomChannels]>()
        .collect::<m![T % 2], m![AtomChannels]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![T % 2, AtomChannels / 4], m![AtomChannels % 4]>()
        .vector_fp_binary_with_mode(FpBinaryOp::MulF(FpMulAlu::Mul0), BinaryArgMode::Mode00, 0f32)
        .vector_intra_slice_reduce::<AtomChannels, m![T % 2], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![1], m![T % 2 # 8]>()
        .commit_trim::<m![T % 2]>()
        .commit();
    device
        .main
        .begin(squared.view())
        .fetch::<m![1], m![T % 2 # 8]>()
        .collect::<m![1], m![T % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![T % 2 # 4]>()
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_widen_pad::<m![T % 2 # 8]>()
        .vector_final()
        .commit_trim::<m![T % 2]>()
        .commit()
}

fn normalize<T: TokenLayout>(
    device: &mut Device,
    v: &Paired<T, m![T % 2, AtomChannels]>,
    length: &Paired<T, m![T % 2]>,
) -> Paired<T, m![T % 2, AtomChannels]> {
    let length: VrfTensor<f32, Chip, T::Cluster, T::PairedSlice, m![T % 2, 1 # 8]> = device
        .sub
        .begin(length.view())
        .fetch::<m![T % 2], m![1 # 8]>()
        .collect::<m![T % 2], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, 1e-6f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    device
        .main
        .begin(v.view())
        .fetch::<m![T % 2], m![AtomChannels]>()
        .collect::<m![T % 2], m![AtomChannels]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![T % 2, AtomChannels / 4], m![AtomChannels % 4]>()
        .vector_fp_div(&length)
        .vector_widen_concat::<m![T % 2], m![AtomChannels]>()
        .vector_final()
        .commit_trim::<m![AtomChannels]>()
        .commit()
}

fn long_enough<T: TokenLayout>(device: &mut Device, length: &Paired<T, m![T % 2]>) -> Paired<T, m![T % 2]> {
    use BitReq::{Ignore, One};
    device
        .main
        .begin(length.view())
        .fetch::<m![1], m![T % 2 # 8]>()
        .collect::<m![1], m![T % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Greater(1e-2f32), Cmp::False, Cmp::False, Cmp::False]))
        .vector_logic(LogicBinaryOpF32::BitAnd, 0f32)
        .vector_narrow_trim::<m![T % 2 # 4]>()
        .vector_fp_binary(
            FpBinaryOp::AddF,
            Branched::imm(TagGuard::matches([One, Ignore, Ignore, Ignore]), 1f32).imm(TagGuard::all(), 0f32),
        )
        .vector_widen_pad::<m![T % 2 # 8]>()
        .vector_final()
        .commit_trim::<m![T % 2]>()
        .commit()
}

/// Whether each token's frame is valid, times `pad`: frame atoms `(a, b, c)` with `u = (b − a)/‖b − a‖` and
/// `v = (b − c)/‖b − c‖`, valid when both edges are longer than `1e-2` and `|u · v| < 0.9063` (an angle above 25°).
fn frame_validity<T: TokenLayout>(
    device: &mut Device,
    coordinates: &Coordinates,
    frames: &FrameIndices<T>,
    pad: &Rows<T>,
) -> Rows<T> {
    use BitReq::{Ignore, One};
    type Rows2<T> = Paired<T, m![T % 2, AtomChannels]>;
    let atoms: Paired<T, m![T % 2, FrameAtoms, AtomChannels]> = coordinates
        .gather::<m![Atoms], m![AtomChannels]>()
        .by_byte_offsets::<m![T, FrameAtoms]>(frames)
        .to_dm(&mut device.tdma);
    let a = atoms.view().tile::<m![FrameAtoms], 1, m![T % 2, 1 # 4, AtomChannels]>(0);
    let b = atoms.view().tile::<m![FrameAtoms], 1, m![T % 2, 1 # 4, AtomChannels]>(1);
    let c = atoms.view().tile::<m![FrameAtoms], 1, m![T % 2, 1 # 4, AtomChannels]>(2);
    let mut first: Rows2<T> = DmTensor::new();
    a.to_dm_view(&mut device.tdma, first.view_mut());
    let mut middle: Rows2<T> = DmTensor::new();
    b.to_dm_view(&mut device.tdma, middle.view_mut());
    let mut last: Rows2<T> = DmTensor::new();
    c.to_dm_view(&mut device.tdma, last.view_mut());
    let u = subtract::<T>(device, &middle, &first);
    let v = subtract::<T>(device, &middle, &last);
    let u_length = length::<T>(device, &u);
    let v_length = length::<T>(device, &v);
    let u = normalize::<T>(device, &u, &u_length);
    let v = normalize::<T>(device, &v, &v_length);
    let v: VrfTensor<f32, Chip, T::Cluster, T::PairedSlice, m![T % 2, AtomChannels]> = device
        .sub
        .begin(v.view())
        .fetch::<m![T % 2], m![AtomChannels]>()
        .collect::<m![T % 2], m![AtomChannels]>()
        .to_vrf();
    let cosine: Paired<T, m![T % 2]> = device
        .main
        .begin(u.view())
        .fetch::<m![T % 2], m![AtomChannels]>()
        .collect::<m![T % 2], m![AtomChannels]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![T % 2, AtomChannels / 4], m![AtomChannels % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &v)
        .vector_intra_slice_reduce::<AtomChannels, m![T % 2], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![1], m![T % 2 # 8]>()
        .commit_trim::<m![T % 2]>()
        .commit();
    let cosine: Paired<T, m![T % 2]> = device
        .main
        .begin(cosine.view())
        .fetch::<m![1], m![T % 2 # 8]>()
        .collect::<m![1], m![T % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_reinterpret::<i32>()
        .vector_logic(LogicBinaryOpI32::BitAnd, 0x7fff_ffff)
        .vector_reinterpret::<f32>()
        .vector_final()
        .commit_trim::<m![T % 2]>()
        .commit();
    let wide: Paired<T, m![T % 2]> = device
        .main
        .begin(cosine.view())
        .fetch::<m![1], m![T % 2 # 8]>()
        .collect::<m![1], m![T % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Less(0.9063f32), Cmp::False, Cmp::False, Cmp::False]))
        .vector_logic(LogicBinaryOpF32::BitAnd, 0f32)
        .vector_narrow_trim::<m![T % 2 # 4]>()
        .vector_fp_binary(
            FpBinaryOp::AddF,
            Branched::imm(TagGuard::matches([One, Ignore, Ignore, Ignore]), 1f32).imm(TagGuard::all(), 0f32),
        )
        .vector_widen_pad::<m![T % 2 # 8]>()
        .vector_final()
        .commit_trim::<m![T % 2]>()
        .commit();
    let u_valid = long_enough::<T>(device, &u_length);
    let v_valid = long_enough::<T>(device, &v_length);
    let pad: Paired<T, m![T % 2]> = pad.to_dm(&mut device.tdma);
    let u_valid = row_registers(device, &u_valid);
    let v_valid = row_registers(device, &v_valid);
    let valid: Paired<T, m![T % 2]> = device
        .main
        .begin(wide.view())
        .fetch::<m![1], m![T % 2 # 8]>()
        .collect::<m![1], m![T % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![T % 2 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &u_valid)
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &v_valid)
        .vector_widen_pad::<m![T % 2 # 8]>()
        .vector_final()
        .commit_trim::<m![T % 2]>()
        .commit();
    let valid = row_registers(device, &valid);
    let padded: Paired<T, m![T % 2]> = device
        .main
        .begin(pad.view())
        .fetch::<m![1], m![T % 2 # 8]>()
        .collect::<m![1], m![T % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![T % 2 # 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &valid)
        .vector_widen_pad::<m![T % 2 # 8]>()
        .vector_final()
        .commit_trim::<m![T % 2]>()
        .commit();
    padded.to_hbm(&mut device.tdma)
}

/// The TM score of each frame token `i`: `Σ_j e_ij · m_ij / (Σ_j m_ij + 1e-5)` with `m = mask · frame_i`, `e` the
/// expected TM term of each pair.
fn tm_rows<T: TokenLayout<Partners = P>, P: AxisName>(
    device: &mut Device,
    expected: &PairMap<T, P>,
    mask: &PairMap<T, P>,
    frames: &Rows<T>,
) -> Rows<T> {
    let mask: Paired<T, m![T % 2, P]> = mask.to_dm(&mut device.tdma);
    let frames: Paired<T, m![T % 2]> = frames.to_dm(&mut device.tdma);
    let frames: VrfTensor<f32, Chip, T::Cluster, T::PairedSlice, m![T % 2, 1 # 8]> = device
        .sub
        .begin(frames.view())
        .fetch::<m![T % 2], m![1 # 8]>()
        .collect::<m![T % 2], m![1 # 8]>()
        .to_vrf();
    let mask: Paired<T, m![T % 2, P]> = device
        .main
        .begin(mask.view())
        .fetch::<m![T % 2, P / 8], m![P % 8]>()
        .collect::<m![T % 2, P / 8], m![P % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![T % 2, P / 4], m![P % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &frames)
        .vector_widen_concat::<m![T % 2, P / 8], m![P % 8]>()
        .vector_final()
        .commit_trim::<m![P % 8]>()
        .commit();
    let count = reduce_rows(device, &mask, IntraSliceReduceOpF32::Add);
    let count: VrfTensor<f32, Chip, T::Cluster, T::PairedSlice, m![T % 2, 1 # 8]> = device
        .sub
        .begin(count.view())
        .fetch::<m![T % 2], m![1 # 8]>()
        .collect::<m![T % 2], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, 1e-5f32)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .to_vrf();
    let mask = pair_registers(device, &mask);
    let expected: Paired<T, m![T % 2, P]> = expected.to_dm(&mut device.tdma);
    let sum = row_sums(device, &expected, &mask);
    let mean: Paired<T, m![T % 2]> = device
        .main
        .begin(sum.view())
        .fetch::<m![T % 2], m![1 # 8]>()
        .collect::<m![T % 2], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_div(&count)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![1], m![T % 2 # 8]>()
        .commit_trim::<m![T % 2]>()
        .commit();
    mean.to_hbm(&mut device.tdma)
}

fn max_rows<T: TokenLayout>(device: &mut Device, rows: &Rows<T>) -> Score {
    let rows: Whole<m![T]> = rows.to_dm(&mut device.tdma);
    let largest: Whole<m![Copies]> = device
        .main
        .begin(rows.view())
        .fetch::<m![Copies, T / 8], m![T % 8]>()
        .collect::<m![Copies, T / 8], m![T % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Copies, T / 4], m![T % 4]>()
        .vector_intra_slice_reduce::<T, m![Copies], m![1 # 4]>(IntraSliceReduceOpF32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .transpose::<m![1], m![Copies # 8]>()
        .commit_trim::<m![Copies]>()
        .commit();
    largest.to_hbm(&mut device.tdma)
}

/// The mask of a chain pair `row_i · column_j` from the two chains' token membership vectors.
fn chain_pair_mask<T: TokenLayout<Partners = P>, P: AxisName>(
    device: &mut Device,
    row: &Rows<T>,
    column: &Rows<T>,
) -> PairMap<T, P> {
    let row: Paired<T, m![T % 2]> = row.to_dm(&mut device.tdma);
    // SAFETY: the same dense values, indexed by the partner token.
    let column: Paired<T, m![P]> = unsafe { column.view().reshape::<Chip, m![P]>() }.to_dm(&mut device.tdma);
    let mut mask: Paired<T, m![T % 2, P]> = DmTensor::new();
    for tile in 0..P::SIZE / 2 {
        let partners: VrfTensor<f32, Chip, T::Cluster, T::PairedSlice, m![P % 2, 1 # 8]> = device
            .sub
            .begin(column.view().tile::<m![P / 2], 1, m![1 # ({ Halves<P> }), P % 2]>(tile))
            .fetch::<m![P % 2], m![1 # 8]>()
            .collect::<m![P % 2], m![1 # 8]>()
            .to_vrf();
        device
            .main
            .begin(row.view())
            .fetch::<m![P % 2], m![T % 2 # 8]>()
            .collect::<m![P % 2], m![T % 2 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![T % 2 # 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &partners)
            .vector_widen_pad::<m![T % 2 # 8]>()
            .vector_final()
            .transpose::<m![T % 2], m![P % 2 # 8]>()
            .commit_trim::<m![P % 2]>()
            .commit_view(mask.view_mut().tile::<m![P / 2], 1, m![T % 2, 1 #{!} ({ Halves<P> }), P % 2]>(tile));
    }
    mask.to_hbm(&mut device.tdma)
}

macro_rules! entries {
    () => {
        #[device(chip = 1)]
        pub fn weighted_values(device: &mut Device, values: &Rows<Tokens>, weights: &Rows<Tokens>) -> Rows<Tokens> {
            super::weighted_values::<Tokens>(device, values, weights)
        }

        #[device(chip = 1)]
        pub fn ratio(device: &mut Device, numerator: &Rows<Tokens>, denominator: &Rows<Tokens>, epsilon: &Score) -> Score {
            super::ratio::<Tokens>(device, numerator, denominator, epsilon)
        }

        #[device(chip = 1)]
        pub fn pde_row_sums(
            device: &mut Device,
            pde: &PairMap<Tokens, Partners>,
            contact: &PairMap<Tokens, Partners>,
            mask: &PairMap<Tokens, Partners>,
        ) -> (Rows<Tokens>, Rows<Tokens>) {
            super::pde_row_sums::<Tokens, Partners>(device, pde, contact, mask)
        }

        #[device(chip = 1)]
        pub fn interface_plddt_weights(
            device: &mut Device,
            distance: &PairMap<Tokens, Partners>,
            search: &PairMap<Tokens, Partners>,
            base: &Rows<Tokens>,
            pad: &Rows<Tokens>,
        ) -> Rows<Tokens> {
            super::interface_plddt_weights::<Tokens, Partners>(device, distance, search, base, pad)
        }

        #[device(chip = 1)]
        pub fn frame_validity(
            device: &mut Device,
            coordinates: &Coordinates,
            frames: &FrameIndices<Tokens>,
            pad: &Rows<Tokens>,
        ) -> Rows<Tokens> {
            super::frame_validity::<Tokens>(device, coordinates, frames, pad)
        }

        #[device(chip = 1)]
        pub fn tm_rows(
            device: &mut Device,
            expected: &PairMap<Tokens, Partners>,
            mask: &PairMap<Tokens, Partners>,
            frames: &Rows<Tokens>,
        ) -> Rows<Tokens> {
            super::tm_rows::<Tokens, Partners>(device, expected, mask, frames)
        }

        #[device(chip = 1)]
        pub fn max_rows(device: &mut Device, rows: &Rows<Tokens>) -> Score {
            super::max_rows::<Tokens>(device, rows)
        }

        #[device(chip = 1)]
        pub fn chain_pair_mask(device: &mut Device, row: &Rows<Tokens>, column: &Rows<Tokens>) -> PairMap<Tokens, Partners> {
            super::chain_pair_mask::<Tokens, Partners>(device, row, column)
        }
    };
}

pub mod n128 {
    use super::*;
    pub use tokens128::{Partners, Tokens};
    entries!();
}

pub mod n256 {
    use super::*;
    pub use tokens256::{Partners, Tokens};
    entries!();
}

pub mod n512 {
    use super::*;
    pub use tokens512::{Partners, Tokens};
    entries!();
}
