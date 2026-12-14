//! Upstream's `VDWOverlapPotential`: a flat bottom on the distance of every atom pair of two different chains, with
//! lower bound `(r_i + r_j)·(1 − 0.225)` and no upper bound. Pairs come in work items: slice `g` holds atom `i` and
//! slot `p` its partner `j`; each item's contributions are summed per slice for the `i` atoms and per slot across
//! slices for the `j` atoms.
use super::geometry::{SlotRows, TermPlane, difference, endpoints, norm, term_plane_registers, to_rows};
use super::passes::{Values, divided, registers, scaled};
use super::{AtomPositions, Chip, Cluster, Groups, Lanes, Slices, Slots, TermEndpoints, TermPlaneTable, flat_bottom};
use furiosa_opt_std::prelude::*;

/// One work item's contributions to its `j` atoms, with the distance and the energy gradient of each pair: with
/// `u = x_j − x_i`, `v = dE·(u / d)` is atom `j`'s contribution and `−v` atom `i`'s, upstream's `±dE·r̂` bit for bit.
pub(super) fn contributions(
    device: &mut Device,
    x: &AtomPositions,
    first: &TermEndpoints,
    second: &TermEndpoints,
    planes: &TermPlaneTable,
) -> (SlotRows<Slots>, Values<TermPlane>, Values<TermPlane>) {
    let xi = endpoints(device, x, first);
    let xj = endpoints(device, x, second);
    let u = difference(device, &xj, &xi);
    let pad = term_plane_registers(device, planes, 3);
    let d = norm(device, &u, &pad);
    let de = flat_bottom::gradient(device, &d, planes);
    let unit = {
        let dv = registers(device, &d);
        divided(device, &u, &dv)
    };
    let v = {
        let dev = registers(device, &de);
        scaled(device, &unit, &dev, 1.0)
    };
    (to_rows(device, &v), d, de)
}

pub(super) fn first_sums(device: &mut Device, rows: &SlotRows<Slots>) -> DmTensor<f32, Chip, Cluster, m![Groups], m![Lanes]> {
    device
        .main
        .begin(rows.view())
        .fetch::<m![Slots], m![Lanes]>()
        .collect::<m![Slots], m![Lanes]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Slots, Lanes / 4], m![Lanes % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), -1.0f32)
        .vector_intra_slice_reduce::<Slots, m![Lanes / 4], m![Lanes % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![1], m![Lanes]>()
        .vector_final()
        .commit_trim::<m![Lanes]>()
        .commit()
}

pub(super) fn second_sums(device: &mut Device, rows: &SlotRows<Slots>) -> DmTensor<f32, Chip, Cluster, m![Slices], m![Slots, Lanes]> {
    device
        .main
        .begin(rows.view())
        .fetch::<m![Slots], m![Lanes]>()
        .collect::<m![Slots], m![Lanes]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Slots, Lanes / 4], m![Lanes % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 1.0f32)
        .vector_widen_concat::<m![Slots], m![Lanes]>()
        .vector_inter_slice_reduce::<m![Slices], m![Slots]>(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![Lanes]>()
        .commit()
}
