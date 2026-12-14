//! Boltz-2's potentials (`boltz/model/potentials/potentials.py`) on the device in FP32: the sampler's guidance
//! (`contact_guidance_update`, [`guidance`]) and, for `--use_potentials`, the gradient-descent steps of
//! `physical_guidance_update` and the energies of FK steering (the `pot_*` kernels). Every term is a flat-bottom energy
//! on the distance or dihedral of two or four atoms; the sparse terms move only the atoms of the moving set, as
//! position rows `[Moving, Lanes]`. A descent step takes two launches: the first writes each term's contribution to its
//! endpoints, the second sums them per atom in upstream's scatter order and updates the positions. A table written in a
//! launch is never byte-offset-gathered in the same launch: such a gather does not repeat on the NPU.
//!
//! The axis names are part of the kernel images: the gathers of `pot_grad_dist` lower to another image under some other
//! names.
#![feature(proc_macro_hygiene, stmt_expr_attributes)]
#![feature(register_tool)]
#![register_tool(furiosa_opt)]
use furiosa_opt_std::prelude::*;

pub use fb_k_atom::kernel::ops_atom::{Lanes, w8::Atom as Atoms256, w128::Atom as Atoms};

mod contact;
mod descent;
mod flat_bottom;
mod geometry;
pub mod guidance;
mod overlap;
mod passes;

pub use geometry::TermTables;
use descent::{
    KindRows, accumulate, atom_parameter, incidence_sum, kind_sums, moving_parameter, overlap_sum, step,
    weighted_contact,
};
use geometry::{
    TermPlane, difference, dihedral, dihedral_contributions, dihedral_value, distance, distance_contributions,
    endpoints, norm, term_plane_registers, to_rows,
};
use passes::{AtomRows, MovingRow, Values, affine, binary, divided, registers, scaled, with};

axes![
    Groups = 256,
    Slots = 32,
    Moving = 256,
    Contributions = 64,
    TermPlanes = 8,
    Endpoints = 2,
    Roles = 4,
    OverlapItems = 64,
    OverlapContributions = 16,
    Slices = 256,
    DistanceKinds = 2,
    DihedralKinds = 3,
    DihedralContributions = 16,
    Chains = 8,
    ContactKinds = 1,
    ContactContributions = 32,
    PairSlots = 256,
    ParameterRows = 4,
    ChainAtoms = 2048
];

pub type Chip = m![1];

pub type Cluster = m![1 # 2];

pub type MovingRows = HbmTensor<f32, Chip, m![Moving, Lanes]>;

pub type AtomPositions = HbmTensor<f32, Chip, m![Atoms, Lanes]>;

pub type TermEndpoints = HbmTensor<i32, Chip, m![Groups, Slots]>;

pub type TermPlaneTable = HbmTensor<f32, Chip, m![TermPlanes, Groups, Slots]>;

pub type DistanceContributionRows = HbmTensor<f32, Chip, m![Groups, Slots, Lanes]>;

pub type DihedralContributionRows = HbmTensor<f32, Chip, m![Roles, Groups, Slots, Lanes]>;

pub type TermEnergies = HbmTensor<f32, Chip, m![Groups, Slots / 8, Slots % 8]>;

pub type DistanceOffsets = HbmTensor<i32, Chip, m![Moving, DistanceKinds, Contributions]>;
pub type DistanceSigns = HbmTensor<f32, Chip, m![Moving, DistanceKinds, Contributions]>;
pub type DihedralOffsets = HbmTensor<i32, Chip, m![Moving, DihedralKinds, DihedralContributions]>;
pub type DihedralSigns = HbmTensor<f32, Chip, m![Moving, DihedralKinds, DihedralContributions]>;
pub type ContactOffsets = HbmTensor<i32, Chip, m![Moving, ContactKinds, ContactContributions]>;
pub type ContactSigns = HbmTensor<f32, Chip, m![Moving, ContactKinds, ContactContributions]>;
pub type ContributionOffsets = HbmTensor<i32, Chip, m![Moving, Contributions]>;
pub type ContributionSigns = HbmTensor<f32, Chip, m![Moving, Contributions]>;

pub type PairEndpoints = HbmTensor<i32, Chip, m![Groups, PairSlots]>;
pub type PairPlaneTable = HbmTensor<f32, Chip, m![ParameterRows, Groups, PairSlots]>;
pub type ContactContributionRows = HbmTensor<f32, Chip, m![Groups, PairSlots, Lanes]>;
pub type PairEnergies = HbmTensor<f32, Chip, m![Groups, PairSlots / 8, PairSlots % 8]>;
pub type StepParameters = HbmTensor<f32, Chip, m![ParameterRows, Lanes]>;
pub type DescentWeights = HbmTensor<f32, Chip, m![ParameterRows, Lanes]>;

pub type MovingSlots = HbmTensor<i32, Chip, m![Atoms]>;
pub type MovingMask = HbmTensor<f32, Chip, m![Atoms, Lanes]>;
pub type MovingOffsets = HbmTensor<i32, Chip, m![Moving]>;

pub type OverlapFirstSums = HbmTensor<f32, Chip, m![OverlapItems, Groups, Lanes]>;
pub type OverlapSecondSums = HbmTensor<f32, Chip, m![OverlapItems, Slots, Lanes]>;
pub type OverlapOffsets = HbmTensor<i32, Chip, m![Atoms, OverlapContributions]>;
pub type OverlapSigns = HbmTensor<f32, Chip, m![Atoms, OverlapContributions]>;
pub type OverlapEnergies = HbmTensor<f32, Chip, m![OverlapItems, Groups, Slots / 8, Slots % 8]>;

pub type ChainAtomOffsets = HbmTensor<i32, Chip, m![Chains, ChainAtoms]>;
pub type ChainCounts = HbmTensor<f32, Chip, m![Chains, Lanes]>;
pub type ChainCenters = HbmTensor<f32, Chip, m![Chains, Lanes]>;

fn distance_terms<'a>(first: &'a TermEndpoints, second: &'a TermEndpoints, planes: &'a TermPlaneTable) -> TermTables<'a> {
    TermTables { endpoints: [first, second, first, second], planes }
}

/// Every chain's center `Σ x / (n + 1)`, its atoms summed in atom order on one slice, as upstream's `scatter_add` does.
#[device(chip = 1)]
pub fn pot_com_seq(device: &mut Device, positions: &AtomPositions, offsets: &ChainAtomOffsets, counts: &ChainCounts, out: &mut ChainCenters) {
    let rows: DmTensor<f32, Chip, Cluster, m![Chains # 256], m![ChainAtoms, Lanes]> =
        positions.gather::<m![Atoms], m![Lanes]>().by_byte_offsets::<m![Chains, ChainAtoms]>(offsets).to_dm(&mut device.tdma);
    let sum: DmTensor<f32, Chip, Cluster, m![Chains # 256], m![Lanes]> = device
        .main
        .begin(rows.view())
        .fetch::<m![ChainAtoms], m![Lanes]>()
        .collect::<m![ChainAtoms], m![Lanes]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![ChainAtoms, Lanes / 4], m![Lanes % 4]>()
        .vector_intra_slice_reduce::<ChainAtoms, m![Lanes / 4], m![Lanes % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![1], m![Lanes]>()
        .vector_final()
        .commit_trim::<m![Lanes]>()
        .commit();
    let counts: DmTensor<f32, Chip, Cluster, m![Chains # 256], m![Lanes]> = counts.to_dm(&mut device.tdma);
    let counts: VrfTensor<f32, Chip, Cluster, m![Chains # 256], m![Lanes]> =
        device.sub.begin(counts.view()).fetch::<m![1], m![Lanes]>().collect::<m![1], m![Lanes]>().to_vrf();
    let center: DmTensor<f32, Chip, Cluster, m![Chains # 256], m![Lanes]> = device
        .main
        .begin(sum.view())
        .fetch::<m![1], m![Lanes]>()
        .collect::<m![1], m![Lanes]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Lanes / 4], m![Lanes % 4]>()
        .vector_fp_div(&counts)
        .vector_widen_concat::<m![1], m![Lanes]>()
        .vector_final()
        .commit_trim::<m![Lanes]>()
        .commit();
    center.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

#[device(chip = 1)]
pub fn pot_com_c(
    device: &mut Device,
    centers: &ChainCenters,
    first: &TermEndpoints,
    second: &TermEndpoints,
    planes: &TermPlaneTable,
    out: &mut DistanceContributionRows,
) {
    let xi = endpoints(device, centers, first);
    let xj = endpoints(device, centers, second);
    let sep = difference(device, &xi, &xj);
    let pad = term_plane_registers(device, planes, 3);
    let dist = norm(device, &sep, &pad);
    let de = flat_bottom::gradient(device, &dist, planes);
    let unit = {
        let dv = registers(device, &dist);
        divided(device, &sep, &dv)
    };
    let contrib = {
        let dev = registers(device, &de);
        scaled(device, &unit, &dev, 1.0)
    };
    let contrib_rows = to_rows(device, &contrib);
    contrib_rows.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

#[device(chip = 1)]
pub fn pot_grad_dist(
    device: &mut Device,
    contributions: &DistanceContributionRows,
    offsets: &ContributionOffsets,
    signs: &ContributionSigns,
    out: &mut MovingRows,
) {
    let rows: DmTensor<f32, Chip, Cluster, m![Moving], m![Contributions, Lanes]> = contributions
        .gather::<m![Groups, Slots], m![Lanes]>()
        .by_byte_offsets::<m![Moving, Contributions]>(offsets)
        .to_dm(&mut device.tdma);
    let grad = incidence_sum(device, &rows, signs);
    grad.0.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// One work item `k` of the van der Waals overlaps: per-slice sums into tile `k` of `out_first`, per-slot sums into
/// `out_second`.
#[device(chip = 1)]
pub fn pot_vdw_item(
    device: &mut Device,
    positions: &AtomPositions,
    first: &TermEndpoints,
    second: &TermEndpoints,
    planes: &TermPlaneTable,
    item_idx: &HbmScalar<usize>,
    out_first: &mut OverlapFirstSums,
    out_second: &mut OverlapSecondSums,
) {
    let item_idx = item_idx.to_spm(&mut device.tdma);
    let (rows, _d, _de) = overlap::contributions(device, positions, first, second, planes);
    let sums = overlap::first_sums(device, &rows);
    sums.view().to_hbm_view(
        &mut device.tdma,
        out_first.view_mut().tile::<m![OverlapItems], 1, m![1 #{!} { OverlapItems::SIZE }, Groups, Lanes]>(item_idx),
    );
    let sums = overlap::second_sums(device, &rows);
    // SAFETY: the inter-slice sum lands on every slice; the relabel names the slices without moving data.
    let sums = unsafe { sums.view().reshape::<Chip, Cluster, m![1 # 256], m![Slots, Lanes]>() };
    sums.to_hbm_view(
        &mut device.tdma,
        out_second.view_mut().tile::<m![OverlapItems], 1, m![1 #{!} { OverlapItems::SIZE }, Slots, Lanes]>(item_idx),
    );
}

/// The van der Waals gradient of every atom: its work items' sums, the `i` side first, then the `j` side (upstream's
/// order).
#[device(chip = 1)]
pub fn pot_vdw_grad(
    device: &mut Device,
    first: &OverlapFirstSums,
    second: &OverlapSecondSums,
    first_offsets: &OverlapOffsets,
    second_offsets: &OverlapOffsets,
    first_signs: &OverlapSigns,
    second_signs: &OverlapSigns,
    out: &mut AtomPositions,
) {
    type Rows = DmTensor<f32, Chip, Cluster, m![Atoms / 16], m![Atoms % 16, OverlapContributions, Lanes]>;
    type Signs = DmTensor<f32, Chip, Cluster, m![Atoms / 16], m![Atoms % 16, OverlapContributions]>;
    let first_rows: Rows = first
        .gather::<m![OverlapItems, Groups], m![Lanes]>()
        .by_byte_offsets::<m![Atoms, OverlapContributions]>(first_offsets)
        .to_dm(&mut device.tdma);
    let second_rows: Rows = second
        .gather::<m![OverlapItems, Slots], m![Lanes]>()
        .by_byte_offsets::<m![Atoms, OverlapContributions]>(second_offsets)
        .to_dm(&mut device.tdma);
    let first_signs: Signs = first_signs.to_dm(&mut device.tdma);
    let second_signs: Signs = second_signs.to_dm(&mut device.tdma);
    let gi = overlap_sum(device, &first_rows, &first_signs);
    let gj = overlap_sum(device, &second_rows, &second_signs);
    let grad = with(device, &gi, &gj, FpBinaryOp::AddF);
    grad.0.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// A descent step's first launch: the contributions of every distance and dihedral term at the moving positions `x`.
/// The dihedral terms run here beside a distance table that may be all padding: alone they hit a 0.9.0 lowering error.
#[device(chip = 1)]
pub fn pot_loop_c(
    device: &mut Device,
    positions: &MovingRows,
    distance_i: &TermEndpoints,
    distance_j: &TermEndpoints,
    distance_planes: &TermPlaneTable,
    dihedral_i: &TermEndpoints,
    dihedral_j: &TermEndpoints,
    dihedral_k: &TermEndpoints,
    dihedral_l: &TermEndpoints,
    dihedral_planes: &TermPlaneTable,
    out_distance: &mut DistanceContributionRows,
    out_dihedral: &mut DihedralContributionRows,
) {
    let dist_contrib = distance_contributions(device, positions, &distance_terms(distance_i, distance_j, distance_planes));
    dist_contrib.view().to_hbm_view(&mut device.tdma, out_distance.view_mut());
    let dihedrals = TermTables { endpoints: [dihedral_i, dihedral_j, dihedral_k, dihedral_l], planes: dihedral_planes };
    dihedral_contributions(device, positions, &dihedrals, out_dihedral);
}

fn sparse_sums(
    device: &mut Device,
    distance: &DistanceContributionRows,
    dihedral: &DihedralContributionRows,
    distance_offsets: &DistanceOffsets,
    distance_signs: &DistanceSigns,
    dihedral_offsets: &DihedralOffsets,
    dihedral_signs: &DihedralSigns,
) -> (descent::KindSums<DistanceKinds>, descent::KindSums<DihedralKinds>) {
    let rows: KindRows<DistanceKinds, Contributions> = distance
        .gather::<m![Groups, Slots], m![Lanes]>()
        .by_byte_offsets::<m![Moving, DistanceKinds, Contributions]>(distance_offsets)
        .to_dm(&mut device.tdma);
    let distance = kind_sums(device, &rows, distance_signs);
    let rows: KindRows<DihedralKinds, DihedralContributions> = dihedral
        .gather::<m![Roles, Groups, Slots], m![Lanes]>()
        .by_byte_offsets::<m![Moving, DihedralKinds, DihedralContributions]>(dihedral_offsets)
        .to_dm(&mut device.tdma);
    let dihedral = kind_sums(device, &rows, dihedral_signs);
    (distance, dihedral)
}

/// `e = 0.15·g_Connections + 0.01·g_PoseBusters + 0.1·g_ChiralAtom + 0.05·g_StereoBond + 0.05·g_PlanarBond`, upstream's
/// weights and order.
fn sparse_gradient(
    device: &mut Device,
    accum: &Values<MovingRow>,
    distance: &descent::KindSums<DistanceKinds>,
    dihedral: &descent::KindSums<DihedralKinds>,
) -> Values<MovingRow> {
    let accum = accumulate(device, accum, distance, 0, 0.15f32);
    let accum = accumulate(device, &accum, distance, 1, 0.01f32);
    let accum = accumulate(device, &accum, dihedral, 0, 0.1f32);
    let accum = accumulate(device, &accum, dihedral, 1, 0.05f32);
    accumulate(device, &accum, dihedral, 2, 0.05f32)
}

#[device(chip = 1)]
pub fn pot_loop_g(
    device: &mut Device,
    distance: &DistanceContributionRows,
    dihedral: &DihedralContributionRows,
    distance_offsets: &DistanceOffsets,
    distance_signs: &DistanceSigns,
    dihedral_offsets: &DihedralOffsets,
    dihedral_signs: &DihedralSigns,
    update: &MovingRows,
    start: &MovingRows,
    out_update: &mut MovingRows,
    out_positions: &mut MovingRows,
) {
    let (distance, dihedral) =
        sparse_sums(device, distance, dihedral, distance_offsets, distance_signs, dihedral_offsets, dihedral_signs);
    let mut zero = Values::<MovingRow>(DmTensor::new());
    zero.0.view_mut().memset(0.0, &mut device.sub);
    let grad = sparse_gradient(device, &zero, &distance, &dihedral);
    step(device, &grad, update, start, out_update, out_positions);
}

/// The contribution rows of every contact pair at the moving positions `x`, in a launch of their own (after other HBM
/// writes of the same launch they did not repeat on the NPU).
#[device(chip = 1)]
pub fn pot_contact_rows(
    device: &mut Device,
    positions: &MovingRows,
    first: &PairEndpoints,
    second: &PairEndpoints,
    planes: &PairPlaneTable,
    parameters: &StepParameters,
    out: &mut ContactContributionRows,
) {
    let rows = contact::contributions(device, positions, first, second, planes, parameters);
    rows.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

fn contact_sums(
    device: &mut Device,
    contact: &ContactContributionRows,
    offsets: &ContactOffsets,
    signs: &ContactSigns,
) -> descent::KindSums<ContactKinds> {
    let rows: KindRows<ContactKinds, ContactContributions> = contact
        .gather::<m![Groups, PairSlots], m![Lanes]>()
        .by_byte_offsets::<m![Moving, ContactKinds, ContactContributions]>(offsets)
        .to_dm(&mut device.tdma);
    kind_sums(device, &rows, signs)
}

/// A descent step's second launch with the sparse potentials and contacts: [`pot_loop_g`] with `w·g_contact` added
/// last (upstream's order), `w` parameter row 0.
#[device(chip = 1)]
pub fn pot_loop_ctg(
    device: &mut Device,
    distance: &DistanceContributionRows,
    dihedral: &DihedralContributionRows,
    contact: &ContactContributionRows,
    distance_offsets: &DistanceOffsets,
    distance_signs: &DistanceSigns,
    dihedral_offsets: &DihedralOffsets,
    dihedral_signs: &DihedralSigns,
    contact_offsets: &ContactOffsets,
    contact_signs: &ContactSigns,
    parameters: &StepParameters,
    update: &MovingRows,
    start: &MovingRows,
    out_update: &mut MovingRows,
    out_positions: &mut MovingRows,
) {
    let (distance, dihedral) =
        sparse_sums(device, distance, dihedral, distance_offsets, distance_signs, dihedral_offsets, dihedral_signs);
    let contact = contact_sums(device, contact, contact_offsets, contact_signs);
    // w·g_contact first, then e + 1·(w·g_contact), which is e + w·g_contact bit for bit.
    let weighted = {
        let weight = Values::<MovingRow>(
            parameters.view().tile::<m![ParameterRows], 1, m![1 # 4, Lanes]>(0).to_dm(&mut device.tdma),
        );
        let weight = registers(device, &weight);
        weighted_contact(device, &contact, &weight)
    };
    let mut zero = Values::<MovingRow>(DmTensor::new());
    zero.0.view_mut().memset(0.0, &mut device.sub);
    let grad = sparse_gradient(device, &zero, &distance, &dihedral);
    let grad = accumulate(device, &grad, &weighted, 0, 1.0f32);
    step(device, &grad, update, start, out_update, out_positions);
}

#[device(chip = 1)]
pub fn pot_init_full(
    device: &mut Device,
    positions: &AtomPositions,
    rows: &MovingOffsets,
    out_start: &mut MovingRows,
    out_update: &mut MovingRows,
) {
    descent::start::<Atoms>(device, positions, rows, out_start, out_update)
}

/// The positions of every atom: `mask·x_S[slot] + (1 − mask)·(den + gu_F)`; one of the two products is an exact 0.
#[device(chip = 1)]
pub fn pot_merge(
    device: &mut Device,
    denoised: &AtomPositions,
    full_update: &AtomPositions,
    moving: &MovingRows,
    slots: &MovingSlots,
    mask: &MovingMask,
    out: &mut AtomPositions,
) {
    let moved = Values::<AtomRows<Atoms>>(moving.gather::<m![Moving], m![Lanes]>().by_byte_offsets::<m![Atoms]>(slots).to_dm(&mut device.tdma));
    let denoised = Values::<AtomRows<Atoms>>(denoised.to_dm(&mut device.tdma));
    let full_update = Values::<AtomRows<Atoms>>(full_update.to_dm(&mut device.tdma));
    let mask = Values::<AtomRows<Atoms>>(mask.to_dm(&mut device.tdma));
    let rest = with(device, &denoised, &full_update, FpBinaryOp::AddF);
    let moved_part = with(device, &moved, &mask, FpBinaryOp::MulF(FpMulAlu::Mul0));
    let others = affine(device, &mask, -1.0, 1.0);
    let rest_part = with(device, &rest, &others, FpBinaryOp::MulF(FpMulAlu::Mul0));
    let merged = with(device, &moved_part, &rest_part, FpBinaryOp::AddF);
    merged.0.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// A descent step's second launch with the van der Waals or chain-center potentials: `e` and `e_F` weighted in
/// upstream's order, then `gu' = gu − e` and `x = ds + gu'`; the weight rows are w_com, w_vdw, w_contact (0 when a
/// potential is off).
#[device(chip = 1)]
pub fn pot_loop_full_g(
    device: &mut Device,
    distance: &DistanceContributionRows,
    dihedral: &DihedralContributionRows,
    contact: &ContactContributionRows,
    distance_offsets: &DistanceOffsets,
    distance_signs: &DistanceSigns,
    dihedral_offsets: &DihedralOffsets,
    dihedral_signs: &DihedralSigns,
    contact_offsets: &ContactOffsets,
    contact_signs: &ContactSigns,
    chain_gradient: &MovingRows,
    moving_chains: &MovingOffsets,
    atom_chains: &MovingSlots,
    overlap_gradient: &AtomPositions,
    moving_rows: &MovingOffsets,
    weights: &DescentWeights,
    update: &MovingRows,
    start: &MovingRows,
    full_update: &AtomPositions,
    out_update: &mut MovingRows,
    out_positions: &mut MovingRows,
    out_full_update: &mut AtomPositions,
) {
    let (distance, dihedral) =
        sparse_sums(device, distance, dihedral, distance_offsets, distance_signs, dihedral_offsets, dihedral_signs);
    let contact = contact_sums(device, contact, contact_offsets, contact_signs);
    let chain = Values::<MovingRow>(
        chain_gradient.gather::<m![Moving], m![Lanes]>().by_byte_offsets::<m![Moving]>(moving_chains).to_dm(&mut device.tdma),
    );
    let overlap = Values::<MovingRow>(
        overlap_gradient.gather::<m![Atoms], m![Lanes]>().by_byte_offsets::<m![Moving]>(moving_rows).to_dm(&mut device.tdma),
    );
    // 0 + w_com·g_com is exactly w_com·g_com.
    let grad = {
        let weight = moving_parameter(device, weights, 0);
        binary(device, &chain, &weight, FpBinaryOp::MulF(FpMulAlu::Mul0))
    };
    let grad = {
        let term = {
            let weight = moving_parameter(device, weights, 1);
            binary(device, &overlap, &weight, FpBinaryOp::MulF(FpMulAlu::Mul0))
        };
        with(device, &grad, &term, FpBinaryOp::AddF)
    };
    let grad = sparse_gradient(device, &grad, &distance, &dihedral);
    let grad = {
        let weighted = {
            let weight = moving_parameter(device, weights, 2);
            weighted_contact(device, &contact, &weight)
        };
        accumulate(device, &grad, &weighted, 0, 1.0f32)
    };
    let gu = Values::<MovingRow>(update.to_dm(&mut device.tdma));
    let gu = {
        let ev = registers(device, &grad);
        binary(device, &gu, &ev, FpBinaryOp::SubF)
    };
    let ds = Values::<MovingRow>(start.to_dm(&mut device.tdma));
    let positions = with(device, &ds, &gu, FpBinaryOp::AddF);
    gu.0.view().to_hbm_view(&mut device.tdma, out_update.view_mut());
    positions.0.view().to_hbm_view(&mut device.tdma, out_positions.view_mut());
    let chain = Values::<AtomRows<Atoms>>(
        chain_gradient.gather::<m![Moving], m![Lanes]>().by_byte_offsets::<m![Atoms]>(atom_chains).to_dm(&mut device.tdma),
    );
    let overlap = Values::<AtomRows<Atoms>>(overlap_gradient.to_dm(&mut device.tdma));
    let full_grad = {
        let weight = atom_parameter(device, weights, 0);
        binary(device, &chain, &weight, FpBinaryOp::MulF(FpMulAlu::Mul0))
    };
    let full_grad = {
        let term = {
            let weight = atom_parameter(device, weights, 1);
            binary(device, &overlap, &weight, FpBinaryOp::MulF(FpMulAlu::Mul0))
        };
        with(device, &full_grad, &term, FpBinaryOp::AddF)
    };
    let full = Values::<AtomRows<Atoms>>(full_update.to_dm(&mut device.tdma));
    let full = with(device, &full, &full_grad, FpBinaryOp::SubF);
    full.0.view().to_hbm_view(&mut device.tdma, out_full_update.view_mut());
}

#[device(chip = 1)]
pub fn pot_apply_full(
    device: &mut Device,
    full_update: &AtomPositions,
    moving_update: &MovingRows,
    slots: &MovingSlots,
    mask: &MovingMask,
    out: &mut AtomPositions,
) {
    let moved =
        Values::<AtomRows<Atoms>>(moving_update.gather::<m![Moving], m![Lanes]>().by_byte_offsets::<m![Atoms]>(slots).to_dm(&mut device.tdma));
    let full = Values::<AtomRows<Atoms>>(full_update.to_dm(&mut device.tdma));
    let mask = Values::<AtomRows<Atoms>>(mask.to_dm(&mut device.tdma));
    let moved_part = with(device, &moved, &mask, FpBinaryOp::MulF(FpMulAlu::Mul0));
    let others = affine(device, &mask, -1.0, 1.0);
    let rest_part = with(device, &full, &others, FpBinaryOp::MulF(FpMulAlu::Mul0));
    let update = with(device, &moved_part, &rest_part, FpBinaryOp::AddF);
    update.0.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

/// The energy of every distance term (`Potential.compute`). The FK sum runs on the host in FP64.
#[device(chip = 1)]
pub fn pot_energy_dist(
    device: &mut Device,
    positions: &MovingRows,
    first: &TermEndpoints,
    second: &TermEndpoints,
    planes: &TermPlaneTable,
    out: &mut TermEnergies,
) {
    let (_sep, dist) = distance(device, positions, &distance_terms(first, second, planes));
    let energy = flat_bottom::energy(device, &dist, planes);
    energy.0.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

#[device(chip = 1)]
pub fn pot_energy_dihe(
    device: &mut Device,
    positions: &MovingRows,
    first: &TermEndpoints,
    second: &TermEndpoints,
    third: &TermEndpoints,
    fourth: &TermEndpoints,
    planes: &TermPlaneTable,
    out: &mut TermEnergies,
) {
    let dihe = dihedral(device, positions, &TermTables { endpoints: [first, second, third, fourth], planes });
    let (value, _sign) = dihedral_value(device, &dihe.phi, planes);
    let energy = flat_bottom::energy(device, &value, planes);
    energy.0.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

#[device(chip = 1)]
pub fn pot_energy_contact(
    device: &mut Device,
    positions: &MovingRows,
    first: &PairEndpoints,
    second: &PairEndpoints,
    planes: &PairPlaneTable,
    parameters: &StepParameters,
    out: &mut PairEnergies,
) {
    let energy = contact::energies(device, positions, first, second, planes, parameters);
    energy.0.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

#[device(chip = 1)]
pub fn pot_energy_com(
    device: &mut Device,
    centers: &ChainCenters,
    first: &TermEndpoints,
    second: &TermEndpoints,
    planes: &TermPlaneTable,
    out: &mut TermEnergies,
) {
    let xi = endpoints(device, centers, first);
    let xj = endpoints(device, centers, second);
    let sep = difference(device, &xi, &xj);
    let pad = term_plane_registers(device, planes, 3);
    let dist = norm(device, &sep, &pad);
    let energy = flat_bottom::energy(device, &dist, planes);
    energy.0.view().to_hbm_view(&mut device.tdma, out.view_mut());
}

#[device(chip = 1)]
pub fn pot_energy_vdw(
    device: &mut Device,
    positions: &AtomPositions,
    first: &TermEndpoints,
    second: &TermEndpoints,
    planes: &TermPlaneTable,
    item_idx: &HbmScalar<usize>,
    out: &mut OverlapEnergies,
) {
    let item_idx = item_idx.to_spm(&mut device.tdma);
    let xi = endpoints(device, positions, first);
    let xj = endpoints(device, positions, second);
    let sep = difference(device, &xj, &xi);
    let pad = term_plane_registers(device, planes, 3);
    let dist = norm(device, &sep, &pad);
    let energy: Values<TermPlane> = flat_bottom::energy(device, &dist, planes);
    energy.0.view().to_hbm_view(
        &mut device.tdma,
        out.view_mut().tile::<m![OverlapItems], 1, m![1 #{!} { OverlapItems::SIZE }, Groups, Slots / 8, Slots % 8]>(item_idx),
    );
}
