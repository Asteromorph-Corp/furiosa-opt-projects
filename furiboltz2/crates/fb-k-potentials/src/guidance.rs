//! The sampler's guidance (upstream `contact_guidance_update`, FP32): the contact potential of forced contacts and
//! pockets, and the template-reference potential of a forced template, as gradient descent on `denoised`; the contact
//! terms run on the moving set, the template terms on every atom row. Each gather reads a table an earlier launch
//! wrote. Host: `model::guidance`.
use super::passes::{AtomColumns, AtomLanes, AtomRows, MovingRow, Registers, Values, binary, registers, zip};
use super::{
    Chip, Cluster, ContactContributionRows, ContactContributions, Groups, Lanes, Moving, MovingOffsets, MovingRows, PairSlots,
    ParameterRows, StepParameters, descent,
};
use fb_k_atom::kernel::ops_atom::{AlignLanes, CovarianceFlat, QuatCol, QuatOuterFlat, QuatRow};
use fb_k_atom::rigid_align::{self, AlignPlacement, AlignTables};
use furiosa_opt_std::prelude::*;

pub type Coordinates<A> = rigid_align::Coordinates<A>;

pub type PerAtom<A> = HbmTensor<i32, Chip, m![A]>;

pub type PairOffsets = HbmTensor<i32, Chip, m![Moving, ContactContributions]>;

pub type PairSigns = HbmTensor<f32, Chip, m![Moving, ContactContributions]>;

/// One contact-guidance evaluation's second launch: `g = Σ ±c` in upstream's scatter order, `gu' = g·(−w) + gu`, `x =
/// gu' + ds`.
#[device(chip = 1)]
pub fn contact_descend(
    device: &mut Device,
    contributions: &ContactContributionRows,
    offsets: &PairOffsets,
    signs: &PairSigns,
    parameters: &StepParameters,
    update: &MovingRows,
    start: &MovingRows,
    out_update: &mut MovingRows,
    out_positions: &mut MovingRows,
) {
    let negative_weight = Values::<MovingRow>(
        parameters.view().tile::<m![ParameterRows], 1, m![1 # 4, Lanes]>(1).to_dm(&mut device.tdma),
    );
    let negative_weight = registers(device, &negative_weight);
    let signs: DmTensor<f32, Chip, Cluster, m![Moving], m![ContactContributions]> = signs.to_dm(&mut device.tdma);
    let signs: VrfTensor<f32, Chip, Cluster, m![Moving], m![ContactContributions]> = device
        .sub
        .begin(signs.view())
        .fetch::<m![ContactContributions / 8], m![ContactContributions % 8]>()
        .collect::<m![ContactContributions / 8], m![ContactContributions % 8]>()
        .to_vrf();
    let rows: DmTensor<f32, Chip, Cluster, m![Moving], m![ContactContributions, Lanes]> = contributions
        .gather::<m![Groups, PairSlots], m![Lanes]>()
        .by_byte_offsets::<m![Moving, ContactContributions]>(offsets)
        .to_dm(&mut device.tdma);
    // A pass adds no FP operation after a reduce, so g·(−w) + gu takes its own pass.
    let g = Values::<MovingRow>(
        device
            .main
            .begin(rows.view())
            .fetch::<m![ContactContributions], m![Lanes]>()
            .collect::<m![ContactContributions], m![Lanes]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![ContactContributions, Lanes / 4], m![Lanes % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &signs)
            .vector_intra_slice_reduce::<ContactContributions, m![Lanes / 4], m![Lanes % 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![1], m![Lanes]>()
            .vector_final()
            .commit_trim::<m![Lanes]>()
            .commit(),
    );
    let gu = Values::<MovingRow>(update.to_dm(&mut device.tdma));
    let gu = registers(device, &gu);
    let gu = multiply_add(device, &g, &negative_weight, &gu);
    let ds = Values::<MovingRow>(start.to_dm(&mut device.tdma));
    let ds = registers(device, &ds);
    let x = binary(device, &gu, &ds, FpBinaryOp::AddF);
    gu.0.view().to_hbm_view(&mut device.tdma, out_update.view_mut());
    x.0.view().to_hbm_view(&mut device.tdma, out_positions.view_mut());
}

fn multiply_add(device: &mut Device, a: &Values<MovingRow>, w: &Registers<MovingRow>, b: &Registers<MovingRow>) -> Values<MovingRow> {
    Values(
        device
            .main
            .begin(a.0.view())
            .fetch::<m![1], m![Lanes]>()
            .collect::<m![1], m![Lanes]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Lanes / 4], m![Lanes % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w.0)
            .vector_fp_binary(FpBinaryOp::AddF, &b.0)
            .vector_widen_concat::<m![1], m![Lanes]>()
            .vector_final()
            .commit_trim::<m![Lanes]>()
            .commit(),
    )
}

/// The guided coordinates `denoised + mask·gu[slot]`: each atom of the moving set takes its moving row's update.
fn apply<A: AlignPlacement>(
    device: &mut Device,
    denoised: &Coordinates<A>,
    slots: &PerAtom<A>,
    mask: &Coordinates<A>,
    update: &MovingRows,
    out: &mut Coordinates<A>,
) {
    let moved =
        Values::<AtomRows<A>>(update.gather::<m![Moving], m![Lanes]>().by_byte_offsets::<m![A]>(slots).to_dm(&mut device.tdma));
    let mask = Values::<AtomRows<A>>(mask.to_dm(&mut device.tdma));
    let mask = registers(device, &mask);
    let denoised = Values::<AtomRows<A>>(denoised.to_dm(&mut device.tdma));
    let moved = binary(device, &moved, &mask, FpBinaryOp::MulF(FpMulAlu::Mul0));
    let guided = zip(device, &denoised, &moved, FpBinaryOp::AddF);
    guided.0.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

fn lanes<A: AlignPlacement>(device: &mut Device, parameters: &StepParameters, i: usize) -> Registers<AtomLanes<A>> {
    let row = Values::<AtomLanes<A>>(parameters.view().tile::<m![ParameterRows], 1, m![1 # 4, Lanes]>(i).to_dm(&mut device.tdma));
    registers(device, &row)
}

/// Parameter row `i` of the template guidance as a per-atom scalar, through a commit and a plain sub-context load.
fn scalar<A: AlignPlacement>(device: &mut Device, parameters: &StepParameters, i: usize) -> VrfTensor<f32, Chip, Cluster, A::Slice, m![1 # 8]> {
    let row: DmTensor<f32, Chip, Cluster, A::Slice, m![Lanes]> =
        parameters.view().tile::<m![ParameterRows], 1, m![1 # 4, Lanes]>(i).to_dm(&mut device.tdma);
    // SAFETY: lane 0 of the 8 lanes is the scalar; both mappings are one 32-byte flit.
    let row: DmTensor<f32, Chip, Cluster, A::Slice, m![1 # 8]> = unsafe { row.reshape() };
    let value: DmTensor<f32, Chip, Cluster, A::Slice, m![1 # 8]> = device
        .main
        .begin(row.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    device.sub.begin(value.view()).fetch::<m![1], m![1 # 8]>().collect::<m![1], m![1 # 8]>().to_vrf()
}

/// Upstream's `TemplateReferencePotential` contributions at the atom rows `x`, one per token row `j`: `r = rep −
/// aligned` with `aligned = weighted_rigid_align(template, rep, mask, mask)`, `c_j = [d_j > thr]·mask_j·r_j / d_j`, `d
/// = sqrt(Σ r² + pad)`.
fn template_contributions<A: AlignPlacement>(
    device: &mut Device,
    x: &Coordinates<A>,
    representative: &PerAtom<A>,
    template: &Coordinates<A>,
    weights: &Coordinates<A>,
    template_mask: &Coordinates<A>,
    pad: &Coordinates<A>,
    parameters: &StepParameters,
    n_map: &HbmTensor<f32, Chip, m![CovarianceFlat, QuatRow, QuatCol]>,
    r_map: &HbmTensor<f32, Chip, m![QuatOuterFlat, AlignLanes, Lanes]>,
    half_ident: &HbmTensor<f32, Chip, m![QuatRow, QuatCol]>,
    ident: &HbmTensor<f32, Chip, m![QuatOuterFlat]>,
    out: &mut Coordinates<A>,
) {
    let alignment = AlignTables { n_map, r_map, half_ident, ident };
    let rep = Values::<AtomRows<A>>(x.gather::<m![A], m![Lanes]>().by_byte_offsets::<m![A]>(representative).to_dm(&mut device.tdma));
    let rep_hbm: Coordinates<A> = rep.0.to_hbm(&mut device.tdma);
    let aligned = rigid_align::align::<A>(device, template, &rep_hbm, weights, &alignment);
    let aligned = Values::<AtomRows<A>>(aligned.to_dm(&mut device.tdma));
    let r = zip(device, &rep, &aligned, FpBinaryOp::SubF);
    // d² = Σ r² + pad per row; pad is 0 on masked rows, whose d is upstream's |r|.
    let squared = {
        let pad = Values::<AtomRows<A>>(pad.to_dm(&mut device.tdma));
        let pad = registers(device, &pad);
        Values::<AtomColumns<A>>(
            device
                .main
                .begin(r.0.view())
                .fetch::<A::Rows, m![Lanes]>()
                .collect::<A::Rows, m![Lanes]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![{ A::Rows }, Lanes / 4], m![Lanes % 4]>()
                .vector_fp_binary_with_mode(FpBinaryOp::MulF(FpMulAlu::Mul0), BinaryArgMode::Mode00, 0.0f32)
                .vector_fp_binary(FpBinaryOp::AddF, &pad.0)
                .vector_intra_slice_reduce::<Lanes, A::Rows, m![1 # 4]>(IntraSliceReduceOpF32::Add)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit(),
        )
    };
    let d = Values::<AtomColumns<A>>(
        device
            .main
            .begin(squared.0.view())
            .fetch::<A::Rows, m![1 # 8]>()
            .collect::<A::Rows, m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_unary(FpUnaryOp::Sqrt)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit(),
    );
    // [d > thr], from d − thr > 0.
    let over = {
        let threshold = scalar::<A>(device, parameters, 2);
        Values::<AtomColumns<A>>(
            device
                .main
                .begin(d.0.view())
                .fetch::<A::Rows, m![1 # 8]>()
                .collect::<A::Rows, m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_trim::<m![1 # 4]>()
                .vector_fp_binary(FpBinaryOp::SubF, &threshold)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit(),
        )
    };
    let outside = Values::<AtomColumns<A>>(
        device
            .main
            .begin(over.0.view())
            .fetch::<A::Rows, m![1 # 8]>()
            .collect::<A::Rows, m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Greater(0.0f32), Cmp::False, Cmp::False, Cmp::False]))
            .vector_logic(LogicBinaryOpF32::BitAnd, 0f32)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_fp_binary(
                FpBinaryOp::AddF,
                Branched::imm(TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]), 1f32)
                    .imm(TagGuard::all(), 0f32),
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit(),
    );
    // c = (r·q·mask)/d: q and mask are 0 or 1, so this is upstream's dE·(mask·r/d) value for value.
    let c = {
        let (outside, d) = (registers(device, &outside), registers(device, &d));
        let template_mask = Values::<AtomRows<A>>(template_mask.to_dm(&mut device.tdma));
        let template_mask = registers(device, &template_mask);
        Values::<AtomRows<A>>(
            device
                .main
                .begin(r.0.view())
                .fetch::<A::Rows, m![Lanes]>()
                .collect::<A::Rows, m![Lanes]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![{ A::Rows }, Lanes / 4], m![Lanes % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &outside.0)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &template_mask.0)
                .vector_fp_div(&d.0)
                .vector_widen_concat::<A::Rows, m![Lanes]>()
                .vector_final()
                .commit_trim::<m![Lanes]>()
                .commit(),
        )
    };
    c.0.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// The template-only descent step on the atom rows: `e = (c[token]·amask)·w_t`, `gu' = gu − e`, `x' = denoised + gu'`.
fn template_descend<A: AlignPlacement>(
    device: &mut Device,
    contributions: &Coordinates<A>,
    token_rows: &PerAtom<A>,
    atom_mask: &Coordinates<A>,
    parameters: &StepParameters,
    update: &Coordinates<A>,
    denoised: &Coordinates<A>,
    out_update: &mut Coordinates<A>,
    out_positions: &mut Coordinates<A>,
) {
    let g = Values::<AtomRows<A>>(contributions.gather::<m![A], m![Lanes]>().by_byte_offsets::<m![A]>(token_rows).to_dm(&mut device.tdma));
    let e = {
        let mask = Values::<AtomRows<A>>(atom_mask.to_dm(&mut device.tdma));
        let (mask, weight) = (registers(device, &mask), lanes::<A>(device, parameters, 1));
        Values::<AtomRows<A>>(
            device
                .main
                .begin(g.0.view())
                .fetch::<A::Rows, m![Lanes]>()
                .collect::<A::Rows, m![Lanes]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![{ A::Rows }, Lanes / 4], m![Lanes % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &mask.0)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &weight.0)
                .vector_widen_concat::<A::Rows, m![Lanes]>()
                .vector_final()
                .commit_trim::<m![Lanes]>()
                .commit(),
        )
    };
    let (gu, x) = {
        let gu = {
            let start = Values::<AtomRows<A>>(update.to_dm(&mut device.tdma));
            let e = registers(device, &e);
            binary(device, &start, &e, FpBinaryOp::SubF)
        };
        let denoised = Values::<AtomRows<A>>(denoised.to_dm(&mut device.tdma));
        let x = zip(device, &denoised, &gu, FpBinaryOp::AddF);
        (gu, x)
    };
    gu.0.view().to_hbm_view(&mut device.tdma, out_update.view_mut());
    x.0.view().to_hbm_view(&mut device.tdma, out_positions.view_mut());
}

/// Declares the guidance entries of one atom bucket.
macro_rules! entries {
    ($bucket:ident) => {
        use super::*;
        use fb_k_atom::kernel::ops_atom::$bucket::Atom;

        #[device(chip = 1)]
        pub fn apply(
            device: &mut Device,
            denoised: &Coordinates<Atom>,
            slots: &PerAtom<Atom>,
            mask: &Coordinates<Atom>,
            update: &MovingRows,
            out: &mut Coordinates<Atom>,
        ) {
            super::apply::<Atom>(device, denoised, slots, mask, update, out)
        }

        #[device(chip = 1)]
        pub fn template_contributions(
            device: &mut Device,
            x: &Coordinates<Atom>,
            representative: &PerAtom<Atom>,
            template: &Coordinates<Atom>,
            weights: &Coordinates<Atom>,
            template_mask: &Coordinates<Atom>,
            pad: &Coordinates<Atom>,
            parameters: &StepParameters,
            n_map: &HbmTensor<f32, Chip, m![CovarianceFlat, QuatRow, QuatCol]>,
            r_map: &HbmTensor<f32, Chip, m![QuatOuterFlat, AlignLanes, Lanes]>,
            half_ident: &HbmTensor<f32, Chip, m![QuatRow, QuatCol]>,
            ident: &HbmTensor<f32, Chip, m![QuatOuterFlat]>,
            out: &mut Coordinates<Atom>,
        ) {
            super::template_contributions::<Atom>(
                device,
                x,
                representative,
                template,
                weights,
                template_mask,
                pad,
                parameters,
                n_map,
                r_map,
                half_ident,
                ident,
                out,
            )
        }

        #[device(chip = 1)]
        pub fn template_descend(
            device: &mut Device,
            contributions: &Coordinates<Atom>,
            token_rows: &PerAtom<Atom>,
            atom_mask: &Coordinates<Atom>,
            parameters: &StepParameters,
            update: &Coordinates<Atom>,
            denoised: &Coordinates<Atom>,
            out_update: &mut Coordinates<Atom>,
            out_positions: &mut Coordinates<Atom>,
        ) {
            super::template_descend::<Atom>(
                device,
                contributions,
                token_rows,
                atom_mask,
                parameters,
                update,
                denoised,
                out_update,
                out_positions,
            )
        }
    };
}

/// 256 atoms, one on each slice. The moving rows' start is [`start`]; at 4096 atoms it is [`crate::pot_init_full`].
pub mod w8 {
    entries!(w8);

    #[device(chip = 1)]
    pub fn start(
        device: &mut Device,
        denoised: &Coordinates<Atom>,
        rows: &super::MovingOffsets,
        out_start: &mut MovingRows,
        out_update: &mut MovingRows,
    ) {
        descent::start::<Atom>(device, denoised, rows, out_start, out_update)
    }
}

/// 4096 atoms, 16 on each slice.
pub mod w128 {
    entries!(w128);
}

