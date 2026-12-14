//! Boltz-2's template module (`TemplateV2Module` in `boltz/model/modules/trunkv2.py`) over the pairs of one token
//! bucket: each template's pair features `a_t`, the residual around its Pairformer stack, and the masked mean of
//! the templates' normalized pair states. The 64 template pair channels are 128 on the device, each twice, until
//! [`first_channels`] drops the copies.
use fb_prim::nn::layout::Place;
use fb_prim::nn::rows::{InTiles, RowLayout};
use fb_prim::nn::{Chip, Module};
use fb_prim::shape::PairChannels;
use furiosa_opt_std::prelude::*;
use BitReq::{Ignore, One, Zero};

axes![Feature = 128, Copies = 2, Operands = 2];

axes![Channels = 64, FeatureInputs = 256];

pub type PairTile = InTiles<m![16384]>;

type Cluster<Pairs> = m![Pairs % 16384 / 8192];

type Slice<Pairs> = m![Pairs / 32 % 256];

/// Where a tile of pairs computes; each bucket's pair axis implements its table with this place.
pub type PairPlace<Pairs> = Place<Cluster<Pairs>, Slice<Pairs>, m![Pairs % 32]>;

type Values<Pairs> = DmTensor<f32, Chip, Cluster<Pairs>, Slice<Pairs>, m![Pairs % 32, Copies]>;

type Features<Pairs> = DmTensor<f32, Chip, Cluster<Pairs>, Slice<Pairs>, m![Pairs % 32, Feature, Copies]>;

pub type PairFeatures<Pairs, D = f32> = HbmTensor<D, Chip, m![Pairs, Feature, Copies]>;

type ReadTile<Pairs> = m![1 # (Pairs / 16384), Pairs % 16384, Feature, Copies];

type WriteTile<Pairs> = m![1 #{!} (Pairs / 16384), Pairs % 16384, Feature, Copies];

fn load<Pairs: AxisName>(device: &mut Device, features: &PairFeatures<Pairs>, tile: usize) -> Features<Pairs> {
    features
        .view()
        .tile::<m![Pairs / 16384], 1, ReadTile<Pairs>>(tile)
        .to_dm(&mut device.tdma)
}

fn store<Pairs: AxisName, D: MaterializableScalar>(
    device: &mut Device,
    features: &DmTensor<D, Chip, Cluster<Pairs>, Slice<Pairs>, m![Pairs % 32, Feature, Copies]>,
    output: &mut PairFeatures<Pairs, D>,
    tile: usize,
) {
    features.view().to_hbm_view(
        &mut device.tdma,
        output
            .view_mut()
            .tile::<m![Pairs / 16384], 1, WriteTile<Pairs>>(tile),
    );
}

fn column<Pairs: AxisName>(device: &mut Device, features: &Features<Pairs>, feature: usize) -> Values<Pairs> {
    device
        .main
        .begin(
            features
                .view()
                .tile::<m![Feature], 1, m![Pairs % 32, 1 # 128, Copies]>(feature),
        )
        .fetch::<m![Pairs % 32], m![Copies # 8]>()
        .collect::<m![Pairs % 32], m![Copies # 8]>()
        .commit_trim::<m![Copies]>()
        .commit()
}

fn set_column<Pairs: AxisName>(
    device: &mut Device,
    values: &Values<Pairs>,
    features: &mut Features<Pairs>,
    feature: usize,
) {
    device
        .main
        .begin(values.view())
        .fetch::<m![Pairs % 32], m![Copies # 8]>()
        .collect::<m![Pairs % 32], m![Copies # 8]>()
        .commit_trim::<m![Copies]>()
        .commit_view(
            features
                .view_mut()
                .tile::<m![Feature], 1, m![Pairs % 32, 1 #{!} 128, Copies]>(feature),
        );
}

/// `a op b` of each pair in FP32.
fn binary<Pairs: AxisName>(
    device: &mut Device,
    a: &Values<Pairs>,
    b: &Values<Pairs>,
    op: FpBinaryOp,
) -> Values<Pairs> {
    device
        .main
        .begin_interleaved::<Operands, _, _, _, _, _>(a.view(), b.view())
        .fetch::<m![Pairs % 32 / 4, Operands], m![Pairs % 4, Copies]>()
        .collect::<m![Pairs % 32 / 4, Operands], m![Pairs % 4, Copies]>()
        .vector_init()
        .vector_intra_slice_unzip::<Operands, m![Pairs % 32 / 4]>()
        .vector_narrow_split::<m![Pairs % 32 / 2], m![Pairs % 2, Copies]>()
        .vector_fp_zip(op)
        .vector_widen_concat::<m![Pairs % 32 / 4], m![Pairs % 4, Copies]>()
        .vector_final()
        .commit_trim::<m![Pairs % 4, Copies]>()
        .commit()
}

fn square<Pairs: AxisName>(device: &mut Device, x: &Values<Pairs>) -> Values<Pairs> {
    device
        .main
        .begin(x.view())
        .fetch::<m![Pairs % 32 / 4], m![Pairs % 4, Copies]>()
        .collect::<m![Pairs % 32 / 4], m![Pairs % 4, Copies]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Pairs % 32 / 2], m![Pairs % 2, Copies]>()
        .vector_fp_binary_with_mode(FpBinaryOp::MulF(FpMulAlu::Mul0), BinaryArgMode::Mode00, 0f32)
        .vector_widen_concat::<m![Pairs % 32 / 4], m![Pairs % 4, Copies]>()
        .vector_final()
        .commit_trim::<m![Pairs % 4, Copies]>()
        .commit()
}

fn root<Pairs: AxisName>(device: &mut Device, x: &Values<Pairs>) -> Values<Pairs> {
    device
        .main
        .begin(x.view())
        .fetch::<m![Pairs % 32 / 4], m![Pairs % 4, Copies]>()
        .collect::<m![Pairs % 32 / 4], m![Pairs % 4, Copies]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Pairs % 32 / 2], m![Pairs % 2, Copies]>()
        .vector_fp_unary(FpUnaryOp::Sqrt)
        .vector_widen_concat::<m![Pairs % 32 / 4], m![Pairs % 4, Copies]>()
        .vector_final()
        .commit_trim::<m![Pairs % 4, Copies]>()
        .commit()
}

/// `f32(bf16(x))` of each pair: the rounding CPU autocast gives the frame product's operands and result.
fn rounded<Pairs: AxisName>(device: &mut Device, x: &Values<Pairs>) -> Values<Pairs> {
    let x: DmTensor<bf16, Chip, Cluster<Pairs>, Slice<Pairs>, m![Pairs % 32, Copies]> = device
        .main
        .begin(x.view())
        .fetch::<m![Pairs % 32 / 4], m![Pairs % 4, Copies]>()
        .collect::<m![Pairs % 32 / 4], m![Pairs % 4, Copies]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .cast::<bf16, m![Pairs % 4 # 8, Copies]>()
        .commit_trim::<m![Pairs % 4, Copies]>()
        .commit();
    device
        .main
        .begin(x.view())
        .fetch::<m![Pairs % 32 / 8], m![Pairs % 8, Copies]>()
        .fetch_cast::<f32>()
        .collect::<m![Pairs % 32 / 4], m![Pairs % 4, Copies]>()
        .commit_trim::<m![Pairs % 4, Copies]>()
        .commit()
}

fn is_zero<Pairs: AxisName>(device: &mut Device, x: &Values<Pairs>) -> Values<Pairs> {
    device
        .main
        .begin(x.view())
        .fetch::<m![Pairs % 32 / 4], m![Pairs % 4, Copies]>()
        .collect::<m![Pairs % 32 / 4], m![Pairs % 4, Copies]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(0f32), Cmp::False, Cmp::False, Cmp::False]))
        .vector_logic(LogicBinaryOpF32::BitAnd, 0f32)
        .vector_narrow_split::<m![Pairs % 32 / 2], m![Pairs % 2, Copies]>()
        .vector_fp_binary(
            FpBinaryOp::AddF,
            Branched::imm(TagGuard::matches([One, Ignore, Ignore, Ignore]), 1f32),
        )
        .vector_widen_concat::<m![Pairs % 32 / 4], m![Pairs % 4, Copies]>()
        .vector_final()
        .commit_trim::<m![Pairs % 4, Copies]>()
        .commit()
}

fn sign<Pairs: AxisName>(device: &mut Device, x: &Values<Pairs>) -> Values<Pairs> {
    device
        .main
        .begin(x.view())
        .fetch::<m![Pairs % 32 / 4], m![Pairs % 4, Copies]>()
        .collect::<m![Pairs % 32 / 4], m![Pairs % 4, Copies]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Greater(0f32),
            Cmp::Less(0f32),
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpF32::BitAnd, 0f32)
        .vector_narrow_split::<m![Pairs % 32 / 2], m![Pairs % 2, Copies]>()
        .vector_fp_binary(
            FpBinaryOp::AddF,
            Branched::imm(TagGuard::matches([One, Ignore, Ignore, Ignore]), 1f32)
                .imm(TagGuard::matches([Ignore, One, Ignore, Ignore]), -1f32),
        )
        .vector_widen_concat::<m![Pairs % 32 / 4], m![Pairs % 4, Copies]>()
        .vector_final()
        .commit_trim::<m![Pairs % 4, Copies]>()
        .commit()
}

/// `visible` where `low < distance ≤ high`, else `0`: one bin of the distogram.
fn in_bin<Pairs: AxisName>(
    device: &mut Device,
    distance: &Values<Pairs>,
    visible: &Values<Pairs>,
    low: f32,
    high: f32,
) -> Values<Pairs> {
    let visible: VrfTensor<f32, Chip, Cluster<Pairs>, Slice<Pairs>, m![Pairs % 32, Copies]> = device
        .sub
        .begin(visible.view())
        .fetch::<m![Pairs % 32 / 4], m![Pairs % 4, Copies]>()
        .collect::<m![Pairs % 32 / 4], m![Pairs % 4, Copies]>()
        .to_vrf();
    device
        .main
        .begin(distance.view())
        .fetch::<m![Pairs % 32 / 4], m![Pairs % 4, Copies]>()
        .collect::<m![Pairs % 32 / 4], m![Pairs % 4, Copies]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Greater(low), Cmp::Greater(high), Cmp::False, Cmp::False]))
        .vector_logic(LogicBinaryOpF32::BitAnd, 0f32)
        .vector_narrow_split::<m![Pairs % 32 / 2], m![Pairs % 2, Copies]>()
        .vector_fp_binary(
            FpBinaryOp::AddF,
            Branched::imm(TagGuard::matches([One, Zero, Ignore, Ignore]), 1f32),
        )
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &visible)
        .vector_widen_concat::<m![Pairs % 32 / 4], m![Pairs % 4, Copies]>()
        .vector_final()
        .commit_trim::<m![Pairs % 4, Copies]>()
        .commit()
}

fn set_bin<Pairs: AxisName>(
    device: &mut Device,
    distance: &Values<Pairs>,
    visible: &Values<Pairs>,
    features: &mut Features<Pairs>,
    bin: usize,
    (low, high): (f32, f32),
) {
    let value = in_bin(device, distance, visible, low, high);
    set_column(device, &value, features, bin);
}

/// `1` where tokens `i` and `j` are in the same chain (`chain_i − chain_j == 0`): upstream's asym visibility mask.
fn same_chain<Pairs: AxisName>(device: &mut Device, raw: &Features<Pairs>) -> Values<Pairs> {
    let chain_i = column(device, raw, 25);
    let chain_j = column(device, raw, 26);
    let difference = binary(device, &chain_i, &chain_j, FpBinaryOp::SubF);
    is_zero(device, &difference)
}

/// The distogram of the CB distance `|cb_i − cb_j|` in features 0..38, each bin masked by [`same_chain`]: 38 bins
/// between 3.25 and 50.75 Å, the first open below, the last open above. `raw` holds, per pair, `cb_i`, `cb_j`,
/// `ca_i`, `t_j`, `R_j` (row-major), the CB and frame masks of `i` and `j`, the chain ids of `i` and `j`, then the 33
/// residue classes of `i` and of `j`.
pub fn distance_bins<Pairs: AxisName>(device: &mut Device, raw: &PairFeatures<Pairs>) -> PairFeatures<Pairs> {
    let mut output: PairFeatures<Pairs> = HbmTensor::new();
    for tile in 0..Pairs::SIZE / 16384 {
        let raw = load(device, raw, tile);
        let mut features: Features<Pairs> = device
            .main
            .begin(raw.view())
            .fetch::<m![Pairs % 32, Feature / 4], m![Feature % 4, Copies]>()
            .collect::<m![Pairs % 32, Feature / 4], m![Feature % 4, Copies]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Pairs % 32, Feature / 2], m![Feature % 2, Copies]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 0f32)
            .vector_widen_concat::<m![Pairs % 32, Feature / 4], m![Feature % 4, Copies]>()
            .vector_final()
            .commit_trim::<m![Feature % 4, Copies]>()
            .commit();
        let cb_i = column(device, &raw, 0);
        let cb_j = column(device, &raw, 3);
        let dx = binary(device, &cb_i, &cb_j, FpBinaryOp::SubF);
        let dx = square(device, &dx);
        let cb_i = column(device, &raw, 1);
        let cb_j = column(device, &raw, 4);
        let dy = binary(device, &cb_i, &cb_j, FpBinaryOp::SubF);
        let dy = square(device, &dy);
        let cb_i = column(device, &raw, 2);
        let cb_j = column(device, &raw, 5);
        let dz = binary(device, &cb_i, &cb_j, FpBinaryOp::SubF);
        let dz = square(device, &dz);
        let sum = binary(device, &dx, &dy, FpBinaryOp::AddF);
        let sum = binary(device, &sum, &dz, FpBinaryOp::AddF);
        let distance = root(device, &sum);
        let visible = same_chain(device, &raw);
        let (d, v, f) = (&distance, &visible, &mut features);
        // The edges of `torch.linspace(3.25, 50.75, 38)` in FP32, the outer bins open.
        set_bin(device, d, v, f, 0, (-1e+30f32, 3.25f32));
        set_bin(device, d, v, f, 1, (3.25f32, 4.569_444_7_f32));
        set_bin(device, d, v, f, 2, (4.569_444_7_f32, 5.888_889_f32));
        set_bin(device, d, v, f, 3, (5.888_889_f32, 7.208_333_f32));
        set_bin(device, d, v, f, 4, (7.208_333_f32, 8.527_778_f32));
        set_bin(device, d, v, f, 5, (8.527_778_f32, 9.847_222_f32));
        set_bin(device, d, v, f, 6, (9.847_222_f32, 11.166_666_f32));
        set_bin(device, d, v, f, 7, (11.166_666_f32, 12.486_111_f32));
        set_bin(device, d, v, f, 8, (12.486_111_f32, 13.805_555_f32));
        set_bin(device, d, v, f, 9, (13.805_555_f32, 15.125f32));
        set_bin(device, d, v, f, 10, (15.125f32, 16.444_445_f32));
        set_bin(device, d, v, f, 11, (16.444_445_f32, 17.763_89_f32));
        set_bin(device, d, v, f, 12, (17.763_89_f32, 19.083_332_f32));
        set_bin(device, d, v, f, 13, (19.083_332_f32, 20.402_777_f32));
        set_bin(device, d, v, f, 14, (20.402_777_f32, 21.722_221_f32));
        set_bin(device, d, v, f, 15, (21.722_221_f32, 23.041_666_f32));
        set_bin(device, d, v, f, 16, (23.041_666_f32, 24.361_11_f32));
        set_bin(device, d, v, f, 17, (24.361_11_f32, 25.680_555_f32));
        set_bin(device, d, v, f, 18, (25.680_555_f32, 27.0f32));
        set_bin(device, d, v, f, 19, (27.0f32, 28.319_445_f32));
        set_bin(device, d, v, f, 20, (28.319_445_f32, 29.638_89_f32));
        set_bin(device, d, v, f, 21, (29.638_89_f32, 30.958_334_f32));
        set_bin(device, d, v, f, 22, (30.958_334_f32, 32.277_78_f32));
        set_bin(device, d, v, f, 23, (32.277_78_f32, 33.597_22_f32));
        set_bin(device, d, v, f, 24, (33.597_22_f32, 34.916_668_f32));
        set_bin(device, d, v, f, 25, (34.916_668_f32, 36.236_11_f32));
        set_bin(device, d, v, f, 26, (36.236_11_f32, 37.555_557_f32));
        set_bin(device, d, v, f, 27, (37.555_557_f32, 38.875f32));
        set_bin(device, d, v, f, 28, (38.875f32, 40.194_443_f32));
        set_bin(device, d, v, f, 29, (40.194_443_f32, 41.513_89_f32));
        set_bin(device, d, v, f, 30, (41.513_89_f32, 42.833_332_f32));
        set_bin(device, d, v, f, 31, (42.833_332_f32, 44.152_78_f32));
        set_bin(device, d, v, f, 32, (44.152_78_f32, 45.472_22_f32));
        set_bin(device, d, v, f, 33, (45.472_22_f32, 46.791_668_f32));
        set_bin(device, d, v, f, 34, (46.791_668_f32, 48.111_11_f32));
        set_bin(device, d, v, f, 35, (48.111_11_f32, 49.430_557_f32));
        set_bin(device, d, v, f, 36, (49.430_557_f32, 50.75f32));
        set_bin(device, d, v, f, 37, (50.75f32, 1e+30f32));
        store(device, &features, &mut output, tile);
    }
    output
}

/// `mask_i · mask_j · visible` of the masks in raw features `i` and `i + 1`, as feature `feature`.
fn set_pair_mask<Pairs: AxisName>(
    device: &mut Device,
    raw: &Features<Pairs>,
    visible: &Values<Pairs>,
    features: &mut Features<Pairs>,
    (i, feature): (usize, usize),
) {
    let mask_i = column(device, raw, i);
    let mask_j = column(device, raw, i + 1);
    let mask = binary(device, &mask_i, &mask_j, FpBinaryOp::MulF(FpMulAlu::Mul0));
    let mask = binary(device, &mask, visible, FpBinaryOp::MulF(FpMulAlu::Mul0));
    set_column(device, &mask, features, feature);
}

/// [`distance_bins`]' `features` with the CB pair mask (38), the frame direction (39..42) and the frame pair mask
/// (42), each masked by [`same_chain`]. The direction is `sign(R_jᵀ (ca_i − t_j))`; its products round as CPU autocast
/// rounds a BF16 matmul: the operands, then the sum.
pub fn frame_features<Pairs: AxisName>(
    device: &mut Device,
    raw: &PairFeatures<Pairs>,
    features: &PairFeatures<Pairs>,
) -> PairFeatures<Pairs> {
    let mut output: PairFeatures<Pairs> = HbmTensor::new();
    for tile in 0..Pairs::SIZE / 16384 {
        let raw = load(device, raw, tile);
        let mut features = load(device, features, tile);
        let visible = same_chain(device, &raw);
        set_pair_mask(device, &raw, &visible, &mut features, (21, 38));
        for component in 0..3 {
            let ca = column(device, &raw, 6);
            let translation = column(device, &raw, 9);
            let difference = binary(device, &ca, &translation, FpBinaryOp::SubF);
            let difference = rounded(device, &difference);
            let rotation = column(device, &raw, 12 + component);
            let rotation = rounded(device, &rotation);
            let x = binary(device, &difference, &rotation, FpBinaryOp::MulF(FpMulAlu::Mul0));
            let ca = column(device, &raw, 7);
            let translation = column(device, &raw, 10);
            let difference = binary(device, &ca, &translation, FpBinaryOp::SubF);
            let difference = rounded(device, &difference);
            let rotation = column(device, &raw, 15 + component);
            let rotation = rounded(device, &rotation);
            let y = binary(device, &difference, &rotation, FpBinaryOp::MulF(FpMulAlu::Mul0));
            let ca = column(device, &raw, 8);
            let translation = column(device, &raw, 11);
            let difference = binary(device, &ca, &translation, FpBinaryOp::SubF);
            let difference = rounded(device, &difference);
            let rotation = column(device, &raw, 18 + component);
            let rotation = rounded(device, &rotation);
            let z = binary(device, &difference, &rotation, FpBinaryOp::MulF(FpMulAlu::Mul0));
            let sum = binary(device, &x, &y, FpBinaryOp::AddF);
            let sum = binary(device, &sum, &z, FpBinaryOp::AddF);
            let sum = rounded(device, &sum);
            let direction = sign(device, &sum);
            let direction = binary(device, &direction, &visible, FpBinaryOp::MulF(FpMulAlu::Mul0));
            set_column(device, &direction, &mut features, 39 + component);
        }
        set_pair_mask(device, &raw, &visible, &mut features, (23, 42));
        store(device, &features, &mut output, tile);
    }
    output
}

/// [`frame_features`]' `features` with the residue classes of `i` (43..76) and `j` (76..109), rounded to BF16 for
/// `a_proj`.
pub fn residue_features<Pairs: AxisName>(
    device: &mut Device,
    raw: &PairFeatures<Pairs>,
    features: &PairFeatures<Pairs>,
) -> PairFeatures<Pairs, bf16> {
    let mut output: PairFeatures<Pairs, bf16> = HbmTensor::new();
    for tile in 0..Pairs::SIZE / 16384 {
        let raw = load(device, raw, tile);
        let mut features = load(device, features, tile);
        for class in 0..33 {
            let value = column(device, &raw, 27 + class);
            set_column(device, &value, &mut features, 43 + class);
            let value = column(device, &raw, 60 + class);
            set_column(device, &value, &mut features, 76 + class);
        }
        let rounded: DmTensor<bf16, Chip, Cluster<Pairs>, Slice<Pairs>, m![Pairs % 32, Feature, Copies]> = device
            .main
            .begin(features.view())
            .fetch::<m![Pairs % 32, Feature / 4], m![Feature % 4, Copies]>()
            .collect::<m![Pairs % 32, Feature / 4], m![Feature % 4, Copies]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .cast::<bf16, m![Feature % 4 # 8, Copies]>()
            .commit_trim::<m![Feature % 4, Copies]>()
            .commit();
        store(device, &rounded, &mut output, tile);
    }
    output
}

/// A copy of the pair state `[Pairs, PairChannels]`, tile by tile through DM.
pub fn copy_pairs<Pairs: AxisName, Input: M>(
    device: &mut Device,
    pairs: &HbmTensor<f32, Chip, Input>,
) -> HbmTensor<f32, Chip, m![Pairs, PairChannels]> {
    let mut output: HbmTensor<f32, Chip, m![Pairs, PairChannels]> = HbmTensor::new();
    for tile in 0..Pairs::SIZE / 16384 {
        // SAFETY: the pair state is `[Pairs, PairChannels]` in row-major order under its own name.
        let pairs: DmTensor<f32, Chip, Cluster<Pairs>, Slice<Pairs>, m![Pairs % 32, PairChannels]> =
            unsafe { pairs.view().reshape::<Chip, m![Pairs, PairChannels]>() }
                .tile::<m![Pairs / 16384], 1, m![1 # (Pairs / 16384), Pairs % 16384, PairChannels]>(tile)
                .to_dm(&mut device.tdma);
        pairs.view().to_hbm_view(
            &mut device.tdma,
            output
                .view_mut()
                .tile::<m![Pairs / 16384], 1, m![1 #{!} (Pairs / 16384), Pairs % 16384, PairChannels]>(tile),
        );
    }
    output
}

/// The first 64 of the 128 pair channels, which hold each template channel once: `z_t[:64]`.
pub fn first_channels<Pairs: AxisName, Input: M>(
    device: &mut Device,
    pairs: &HbmTensor<f32, Chip, Input>,
) -> HbmTensor<f32, Chip, m![Pairs, Channels]> {
    let mut output: HbmTensor<f32, Chip, m![Pairs, Channels]> = HbmTensor::new();
    for tile in 0..Pairs::SIZE / 16384 {
        // SAFETY: the pair state is `[Pairs, 2, Channels]` in row-major order under its own name.
        let first = unsafe { pairs.view().reshape::<Chip, m![Pairs, PairChannels / 64, Channels]>() }
            .tile::<m![PairChannels / 64], 1, m![Pairs, 1 # 2, Channels]>(0)
            .tile::<m![Pairs / 16384], 1, m![1 # (Pairs / 16384), Pairs % 16384, 1 # 2, Channels]>(tile);
        let first: DmTensor<f32, Chip, Cluster<Pairs>, Slice<Pairs>, m![Pairs % 32, Channels]> =
            first.to_dm(&mut device.tdma);
        first.view().to_hbm_view(
            &mut device.tdma,
            output
                .view_mut()
                .tile::<m![Pairs / 16384], 1, m![1 #{!} (Pairs / 16384), Pairs % 16384, Channels]>(tile),
        );
    }
    output
}

/// A zero update `[Pairs, PairChannels]` in BF16: the module's output when no template is valid.
pub fn zeros<Pairs>(device: &mut Device) -> HbmTensor<bf16, Chip, m![Pairs, PairChannels]>
where
    Pairs: RowLayout<PairChannels, fb_prim::nn::rows::Whole>,
{
    type At<Pairs> = <Pairs as RowLayout<PairChannels, fb_prim::nn::rows::Whole>>::Place;
    let mut zeros: fb_prim::nn::layout::RowsIn<At<Pairs>, bf16, m![PairChannels]> = DmTensor::new();
    zeros
        .view_mut()
        .memset(const { bf16::from_f32(0.) }, &mut device.sub);
    zeros.to_hbm(&mut device.tdma)
}

/// `sum + valid · value` of FP32 rows, `valid` one FP32 value `[1 # 8]` in HBM, `1` or `0`: the sum over valid
/// templates. Each product and the sum round once in FP32.
pub struct AccumulateValid<'v> {
    pub valid: &'v HbmTensor<f32, Chip, m![1 # 8]>,
}

impl<'x, Cluster: M, Slice: M, Rows: M, Features: AxisName>
    Module<(
        &'x DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Features]>,
        &'x DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Features]>,
    )> for AccumulateValid<'_>
{
    type Output = DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Features]>;

    fn forward(
        &self,
        device: &mut Device,
        (sum, value): (
            &'x DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Features]>,
            &'x DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Features]>,
        ),
    ) -> Self::Output {
        let valid: DmTensor<f32, Chip, Cluster, Slice, m![1 # 8]> = self.valid.to_dm(&mut device.tdma);
        let valid: VrfTensor<f32, Chip, Cluster, Slice, m![1 # 8]> = device
            .sub
            .begin(valid.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let value: DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Features]> = device
            .main
            .begin(value.view())
            .fetch::<m![{ Rows }, Features / 8], m![Features % 8]>()
            .collect::<m![{ Rows }, Features / 8], m![Features % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Rows }, Features / 4], m![Features % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &valid)
            .vector_widen_concat::<m![{ Rows }, Features / 8], m![Features % 8]>()
            .vector_final()
            .commit_trim::<m![Features % 8]>()
            .commit();
        let add = fb_prim::nn::ops::AddHalves;
        add.forward(device, (sum, &value))
    }
}

/// `bf16(relu(sum / count))` of FP32 rows, `count` one FP32 value `[1 # 8]` in HBM: the mean over valid templates,
/// `count = max(valid templates, 1)`. The quotient is FP32, the ReLU exact, one rounding to BF16.
pub struct MeanRelu<'c> {
    pub count: &'c HbmTensor<f32, Chip, m![1 # 8]>,
}

impl<'x, Cluster: M, Slice: M, Rows: M, Features: AxisName>
    Module<&'x DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Features]>> for MeanRelu<'_>
{
    type Output = DmTensor<bf16, Chip, Cluster, Slice, m![{ Rows }, Features]>;

    fn forward(
        &self,
        device: &mut Device,
        sum: &'x DmTensor<f32, Chip, Cluster, Slice, m![{ Rows }, Features]>,
    ) -> Self::Output {
        let count: DmTensor<f32, Chip, Cluster, Slice, m![1 # 8]> = self.count.to_dm(&mut device.tdma);
        let count: VrfTensor<f32, Chip, Cluster, Slice, m![1 # 8]> = device
            .sub
            .begin(count.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        device
            .main
            .begin(sum.view())
            .fetch::<m![{ Rows }, Features / 8], m![Features % 8]>()
            .collect::<m![{ Rows }, Features / 8], m![Features % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Rows }, Features / 4], m![Features % 4]>()
            .vector_fp_div(&count)
            .vector_widen_concat::<m![{ Rows }, Features / 8], m![Features % 8]>()
            .vector_clip(ClipBinaryOpF32::Max, 0f32)
            .vector_final()
            .cast::<bf16, m![Features % 8 # 16]>()
            .commit_trim::<m![Features % 8]>()
            .commit()
    }
}
