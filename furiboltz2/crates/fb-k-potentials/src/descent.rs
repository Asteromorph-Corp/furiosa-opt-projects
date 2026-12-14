//! One step of upstream's guidance gradient descent: per-atom sums of the term contributions in upstream's scatter
//! order, the weighted energy gradient `e = Σ_p w_p·g_p`, and the update `gu ← gu − e`, `x = ds + gu` of the moving
//! rows.
use super::passes::{AtomRows, MovingRow, Registers, Values, binary, registers};
use super::{
    Atoms, Chip, Cluster, ContactKinds, Contributions, DescentWeights, DihedralKinds, DistanceKinds, Lanes, Moving,
    MovingOffsets, MovingRows, OverlapContributions, ParameterRows,
};
use furiosa_opt_std::prelude::*;

pub(super) trait Kinds: AxisName {
    type One: M;
}

impl Kinds for DistanceKinds {
    type One = m![DistanceKinds = 1 # 2, Lanes];
}

impl Kinds for DihedralKinds {
    type One = m![DihedralKinds = 1 # 3, Lanes];
}

impl Kinds for ContactKinds {
    type One = m![ContactKinds = 1 # 1, Lanes];
}

pub(super) type KindRows<K, D> = DmTensor<f32, Chip, Cluster, m![Moving], m![K, D, Lanes]>;

pub(super) type KindSums<K> = DmTensor<f32, Chip, Cluster, m![Moving], m![K, Lanes]>;

pub(super) fn incidence_sum(
    device: &mut Device,
    rows: &DmTensor<f32, Chip, Cluster, m![Moving], m![Contributions, Lanes]>,
    signs: &HbmTensor<f32, Chip, m![Moving, Contributions]>,
) -> Values<MovingRow> {
    let signs: DmTensor<f32, Chip, Cluster, m![Moving], m![Contributions]> = signs.to_dm(&mut device.tdma);
    let signs: VrfTensor<f32, Chip, Cluster, m![Moving], m![Contributions]> = device
        .sub
        .begin(signs.view())
        .fetch::<m![Contributions / 8], m![Contributions % 8]>()
        .collect::<m![Contributions / 8], m![Contributions % 8]>()
        .to_vrf();
    Values(
        device
            .main
            .begin(rows.view())
            .fetch::<m![Contributions], m![Lanes]>()
            .collect::<m![Contributions], m![Lanes]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Contributions, Lanes / 4], m![Lanes % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &signs)
            .vector_intra_slice_reduce::<Contributions, m![Lanes / 4], m![Lanes % 4]>(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![1], m![Lanes]>()
            .vector_final()
            .commit_trim::<m![Lanes]>()
            .commit(),
    )
}

/// `g_p = Σ_d sign_d·row_d` for each potential `p` of kind `K`, in upstream's scatter order within each potential.
pub(super) fn kind_sums<K: Kinds, D: AxisName>(
    device: &mut Device,
    rows: &KindRows<K, D>,
    signs: &HbmTensor<f32, Chip, m![Moving, K, D]>,
) -> KindSums<K> {
    let signs: DmTensor<f32, Chip, Cluster, m![Moving], m![K, D]> = signs.to_dm(&mut device.tdma);
    let signs: VrfTensor<f32, Chip, Cluster, m![Moving], m![K, D]> = device
        .sub
        .begin(signs.view())
        .fetch::<m![K, D / 8], m![D % 8]>()
        .collect::<m![K, D / 8], m![D % 8]>()
        .to_vrf();
    device
        .main
        .begin(rows.view())
        .fetch::<m![K, D], m![Lanes]>()
        .collect::<m![K, D], m![Lanes]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![K, D, Lanes / 4], m![Lanes % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &signs)
        .vector_intra_slice_reduce::<D, m![K, Lanes / 4], m![Lanes % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![K], m![Lanes]>()
        .vector_final()
        .commit_trim::<m![Lanes]>()
        .commit()
}

pub(super) fn accumulate<K: Kinds>(
    device: &mut Device,
    e: &Values<MovingRow>,
    sums: &KindSums<K>,
    p: usize,
    weight: f32,
) -> Values<MovingRow> {
    let ev = registers(device, e);
    Values(
        device
            .main
            .begin(sums.view().tile::<m![K], 1, K::One>(p))
            .fetch::<m![1], m![Lanes]>()
            .collect::<m![1], m![Lanes]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Lanes / 4], m![Lanes % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), weight)
            .vector_fp_binary(FpBinaryOp::AddF, &ev.0)
            .vector_widen_concat::<m![1], m![Lanes]>()
            .vector_final()
            .commit_trim::<m![Lanes]>()
            .commit(),
    )
}

pub(super) fn weighted_contact(
    device: &mut Device,
    sums: &KindSums<ContactKinds>,
    weight: &Registers<MovingRow>,
) -> KindSums<ContactKinds> {
    device
        .main
        .begin(sums.view())
        .fetch::<m![ContactKinds], m![Lanes]>()
        .collect::<m![ContactKinds], m![Lanes]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![ContactKinds, Lanes / 4], m![Lanes % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &weight.0)
        .vector_widen_concat::<m![ContactKinds], m![Lanes]>()
        .vector_final()
        .commit_trim::<m![Lanes]>()
        .commit()
}

pub(super) fn moving_parameter(device: &mut Device, rows: &DescentWeights, i: usize) -> Registers<MovingRow> {
    let row = Values::<MovingRow>(rows.view().tile::<m![ParameterRows], 1, m![1 # 4, Lanes]>(i).to_dm(&mut device.tdma));
    registers(device, &row)
}

pub(super) fn atom_parameter(device: &mut Device, rows: &DescentWeights, i: usize) -> Registers<AtomRows<Atoms>> {
    let row = Values::<AtomRows<Atoms>>(rows.view().tile::<m![ParameterRows], 1, m![1 # 4, Lanes]>(i).to_dm(&mut device.tdma));
    registers(device, &row)
}

/// The step from the energy gradient `e`: `gu' = gu − e` and `x = ds + gu'`.
pub(super) fn step(
    device: &mut Device,
    e: &Values<MovingRow>,
    update: &MovingRows,
    start: &MovingRows,
    out_update: &mut MovingRows,
    out_positions: &mut MovingRows,
) {
    let ev = registers(device, e);
    let gu = Values::<MovingRow>(update.to_dm(&mut device.tdma));
    let gu = binary(device, &gu, &ev, FpBinaryOp::SubF);
    let ds = Values::<MovingRow>(start.to_dm(&mut device.tdma));
    let guv = registers(device, &gu);
    let x = binary(device, &ds, &guv, FpBinaryOp::AddF);
    gu.0.view().to_hbm_view(&mut device.tdma, out_update.view_mut());
    x.0.view().to_hbm_view(&mut device.tdma, out_positions.view_mut());
}

pub(super) fn start<A: AxisName>(
    device: &mut Device,
    x: &HbmTensor<f32, Chip, m![A, Lanes]>,
    rows: &MovingOffsets,
    out_start: &mut MovingRows,
    out_update: &mut MovingRows,
) {
    let start: DmTensor<f32, Chip, Cluster, m![Moving], m![Lanes]> =
        x.gather::<m![A], m![Lanes]>().by_byte_offsets::<m![Moving]>(rows).to_dm(&mut device.tdma);
    start.view().to_hbm_view(&mut device.tdma, out_start.view_mut());
    let mut update: DmTensor<f32, Chip, Cluster, m![Moving], m![Lanes]> = DmTensor::new();
    update.view_mut().memset(0.0, &mut device.sub);
    update.view().to_hbm_view(&mut device.tdma, out_update.view_mut());
}

pub(super) fn overlap_sum(
    device: &mut Device,
    rows: &DmTensor<f32, Chip, Cluster, m![Atoms / 16], m![Atoms % 16, OverlapContributions, Lanes]>,
    signs: &DmTensor<f32, Chip, Cluster, m![Atoms / 16], m![Atoms % 16, OverlapContributions]>,
) -> Values<AtomRows<Atoms>> {
    let signs: VrfTensor<f32, Chip, Cluster, m![Atoms / 16], m![Atoms % 16, OverlapContributions]> = device
        .sub
        .begin(signs.view())
        .fetch::<m![Atoms % 16, OverlapContributions / 8], m![OverlapContributions % 8]>()
        .collect::<m![Atoms % 16, OverlapContributions / 8], m![OverlapContributions % 8]>()
        .to_vrf();
    Values(
        device
            .main
            .begin(rows.view())
            .fetch::<m![Atoms % 16, OverlapContributions], m![Lanes]>()
            .collect::<m![Atoms % 16, OverlapContributions], m![Lanes]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Atoms % 16, OverlapContributions, Lanes / 4], m![Lanes % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &signs)
            .vector_intra_slice_reduce::<OverlapContributions, m![Atoms % 16, Lanes / 4], m![Lanes % 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_widen_concat::<m![Atoms % 16], m![Lanes]>()
            .vector_final()
            .commit_trim::<m![Lanes]>()
            .commit(),
    )
}
