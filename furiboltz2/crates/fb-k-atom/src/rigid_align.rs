//! Boltz-2's `weighted_rigid_align` (`boltz/model/loss/diffusionv2.py`), the reverse alignment of the sampler's noisy
//! coordinates onto the denoised ones, in FP32: `aligned = R · (x − x̄) + ȳ`, with R from Horn's quaternion form by
//! repeated squaring of `M = (N + σI) / 2σ` (`σ = 2‖S‖_F`), on slice 0 of cluster 0, which holds every atom.
use crate::kernel::ops_atom::{AlignLanes, BroadcastSlices, CovarianceFlat, Lanes, QuatOuterFlat, QuatRow, QuatCol, QuatInner};
use furiosa_opt_std::prelude::*;

type Chip = m![1];

/// Where one atom count's coordinates live for the alignment. Implemented by the atom axis.
pub trait AlignPlacement: AxisName {
    type Slice: M;
    type Rows: M;
}

pub type Cluster = m![1 # 2];
pub type One = m![1 # 256];
pub type Coordinates<A> = HbmTensor<f32, Chip, m![A, Lanes]>;
pub type Rows<A, X> = DmTensor<f32, Chip, Cluster, <A as AlignPlacement>::Slice, m![{ <A as AlignPlacement>::Rows }, X]>;
pub type RowRegisters<A, X> = VrfTensor<f32, Chip, Cluster, <A as AlignPlacement>::Slice, m![{ <A as AlignPlacement>::Rows }, X]>;
type Everywhere<X> = DmTensor<f32, Chip, Cluster, m![BroadcastSlices], X>;
type OneSlice<X> = DmTensor<f32, Chip, Cluster, One, X>;

fn weighted_mean<A: AlignPlacement>(device: &mut Device, x: &Rows<A, Lanes>, wv: &RowRegisters<A, Lanes>) -> Everywhere<m![Lanes]> {
    device.main.begin(x.view()).fetch::<m![{ A::Rows }], m![Lanes]>().collect::<m![{ A::Rows }], m![Lanes]>()
        .vector_init().vector_intra_slice_tag(TagMode::Zero).vector_narrow_split::<m![{ A::Rows }, Lanes / 4], m![Lanes % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), wv)
        .vector_intra_slice_reduce::<A, m![Lanes / 4], m![Lanes % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![1], m![Lanes]>().vector_inter_slice_reduce::<m![BroadcastSlices], m![1]>(InterSliceReduceOpF32::Add)
        .vector_final().commit_trim::<m![Lanes]>().commit()
}
fn broadcast<A: AlignPlacement>(device: &mut Device, v: &Everywhere<m![Lanes]>) -> VrfTensor<f32, Chip, Cluster, A::Slice, m![Lanes]> {
    let v = unsafe { v.view().reshape::<Chip, Cluster, A::Slice, m![Lanes]>() };
    device.sub.begin(v).fetch::<m![1], m![Lanes]>().collect::<m![1], m![Lanes]>().to_vrf()
}
fn centre<A: AlignPlacement>(device: &mut Device, x: &Rows<A, Lanes>, c: &VrfTensor<f32, Chip, Cluster, A::Slice, m![Lanes]>) -> Rows<A, Lanes> {
    device.main.begin(x.view()).fetch::<m![{ A::Rows }], m![Lanes]>().collect::<m![{ A::Rows }], m![Lanes]>()
        .vector_init().vector_intra_slice_tag(TagMode::Zero).vector_narrow_split::<m![{ A::Rows }, Lanes / 4], m![Lanes % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, c).vector_widen_concat::<m![{ A::Rows }], m![Lanes]>()
        .vector_final().commit_trim::<m![Lanes]>().commit()
}
fn row_registers<A: AlignPlacement>(device: &mut Device, x: &Rows<A, Lanes>) -> RowRegisters<A, AlignLanes> {
    let x = unsafe { x.view().reshape::<Chip, Cluster, A::Slice, m![{ A::Rows }, AlignLanes]>() };
    device.sub.begin(x).fetch::<m![{ A::Rows }], m![AlignLanes]>().collect::<m![{ A::Rows }], m![AlignLanes]>().to_vrf()
}
/// P ← P² (P symmetric: the stream reads P as `[QuatInner, QuatCol]`, the operand as `[QuatRow, QuatInner]`).
fn square(device: &mut Device, p: &OneSlice<m![QuatRow, QuatCol]>) -> OneSlice<m![QuatRow, QuatCol]> {
    let pv: VrfTensor<f32, Chip, Cluster, One, m![QuatRow, QuatInner]> = device.sub
        .begin(unsafe { p.view().reshape::<Chip, Cluster, One, m![QuatRow, QuatInner]>() }).fetch::<m![QuatRow], m![QuatInner]>()
        .collect::<m![QuatRow], m![QuatInner]>().to_vrf();
    device.main.begin(unsafe { p.view().reshape::<Chip, Cluster, One, m![QuatInner, QuatCol]>() }).fetch::<m![QuatRow, QuatInner], m![QuatCol]>()
        .collect::<m![QuatRow, QuatInner], m![QuatCol]>().vector_init().vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![QuatRow, QuatInner, QuatCol / 4], m![QuatCol % 4]>().vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &pv)
        .vector_intra_slice_reduce::<QuatInner, m![QuatRow, QuatCol / 4], m![QuatCol % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![QuatRow], m![QuatCol]>().vector_final().commit_trim::<m![QuatCol]>().commit()
}
fn normalize_trace(device: &mut Device, p: &OneSlice<m![QuatRow, QuatCol]>, ident: &VrfTensor<f32, Chip, Cluster, One, m![QuatOuterFlat]>) -> OneSlice<m![QuatRow, QuatCol]> {
    let tr: VrfTensor<f32, Chip, Cluster, One, m![1 # 8]> = device.main
        .begin(unsafe { p.view().reshape::<Chip, Cluster, One, m![QuatOuterFlat]>() }).fetch::<m![QuatOuterFlat / 8], m![QuatOuterFlat % 8]>()
        .collect::<m![QuatOuterFlat / 8], m![QuatOuterFlat % 8]>().vector_init().vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![QuatOuterFlat / 4], m![QuatOuterFlat % 4]>().vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), ident)
        .vector_intra_slice_reduce::<QuatOuterFlat, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>().vector_final().to_vrf(&mut device.sub);
    device.main.begin(p.view()).fetch::<m![QuatRow], m![QuatCol]>().collect::<m![QuatRow], m![QuatCol]>().vector_init()
        .vector_intra_slice_tag(TagMode::Zero).vector_narrow_split::<m![QuatRow, QuatCol / 4], m![QuatCol % 4]>()
        .vector_fp_div(&tr).vector_widen_concat::<m![QuatRow], m![QuatCol]>().vector_final().commit_trim::<m![QuatCol]>().commit()
}
/// Constant tables the host builds (`model::atom::kabsch_tables`): Horn's S → N map, the qqᵀ → R map, I/2 and the
/// trace mask on the live 4×4 block.
pub struct AlignTables<'a> {
    pub n_map: &'a HbmTensor<f32, Chip, m![CovarianceFlat, QuatRow, QuatCol]>, pub r_map: &'a HbmTensor<f32, Chip, m![QuatOuterFlat, AlignLanes, Lanes]>,
    pub half_ident: &'a HbmTensor<f32, Chip, m![QuatRow, QuatCol]>, pub ident: &'a HbmTensor<f32, Chip, m![QuatOuterFlat]>,
}
pub fn align_with_tables<A: AlignPlacement>(
    device: &mut Device,
    noisy: &Coordinates<A>,
    den: &Coordinates<A>,
    wn: &Coordinates<A>,
    n_map: &HbmTensor<f32, Chip, m![CovarianceFlat, QuatRow, QuatCol]>,
    r_map: &HbmTensor<f32, Chip, m![QuatOuterFlat, AlignLanes, Lanes]>,
    half_ident: &HbmTensor<f32, Chip, m![QuatRow, QuatCol]>,
    ident: &HbmTensor<f32, Chip, m![QuatOuterFlat]>,
) -> Coordinates<A> {
    align::<A>(device, noisy, den, wn, &AlignTables { n_map, r_map, half_ident, ident })
}
/// aligned = R·(noisy − x̄) + ȳ over the bucket's atom rows (FP32); `wn` = atom_pad_mask/Σmask in every lane.
pub fn align<A: AlignPlacement>(device: &mut Device, noisy: &Coordinates<A>, den: &Coordinates<A>, wn: &Coordinates<A>, t: &AlignTables<'_>) -> Coordinates<A> {
    let x: Rows<A, Lanes> = noisy.to_dm(&mut device.tdma);
    let y: Rows<A, Lanes> = den.to_dm(&mut device.tdma);
    let w: Rows<A, Lanes> = wn.to_dm(&mut device.tdma);
    let wv: RowRegisters<A, Lanes> = device.sub.begin(w.view()).fetch::<m![{ A::Rows }], m![Lanes]>().collect::<m![{ A::Rows }], m![Lanes]>().to_vrf();
    let xbar = weighted_mean::<A>(device, &x, &wv);
    let ybar = weighted_mean::<A>(device, &y, &wv);
    let xbv = broadcast::<A>(device, &xbar);
    let xc = centre::<A>(device, &x, &xbv);
    let ybv = broadcast::<A>(device, &ybar);
    let yc = centre::<A>(device, &y, &ybv);
    // S[a, b] = Σ wn x̃_a ỹ_b on slice 0: stream ỹ rows broadcast over a, operand wn·x̃ indexed by (atom, a).
    let xw: Rows<A, Lanes> = device.main.begin(xc.view()).fetch::<m![{ A::Rows }], m![Lanes]>().collect::<m![{ A::Rows }], m![Lanes]>()
        .vector_init().vector_intra_slice_tag(TagMode::Zero).vector_narrow_split::<m![{ A::Rows }, Lanes / 4], m![Lanes % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &wv).vector_widen_concat::<m![{ A::Rows }], m![Lanes]>()
        .vector_final().commit_trim::<m![Lanes]>().commit();
    let xwv = row_registers::<A>(device, &xw);
    let sm: OneSlice<m![AlignLanes, Lanes]> = device.main.begin(yc.view()).fetch::<m![AlignLanes, { A::Rows }], m![Lanes]>()
        .collect::<m![AlignLanes, { A::Rows }], m![Lanes]>().vector_init().vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![AlignLanes, { A::Rows }, Lanes / 4], m![Lanes % 4]>().vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &xwv)
        .vector_intra_slice_reduce::<A, m![AlignLanes, Lanes / 4], m![Lanes % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![AlignLanes], m![Lanes]>().vector_inter_slice_reduce::<One, m![AlignLanes]>(InterSliceReduceOpF32::Add)
        .vector_final().commit_trim::<m![Lanes]>().commit();
    // 2σ = 4‖S‖_F (a tiny floor keeps a degenerate input finite); M0 = N/2σ + I/2 (8×8, live 4×4).
    let sflat = unsafe { sm.view().reshape::<Chip, Cluster, One, m![CovarianceFlat]>() };
    let ss: OneSlice<m![1 # 8]> = device.main.begin(sflat).fetch::<m![CovarianceFlat / 8], m![CovarianceFlat % 8]>()
        .collect::<m![CovarianceFlat / 8], m![CovarianceFlat % 8]>().vector_init().vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![CovarianceFlat / 4], m![CovarianceFlat % 4]>()
        .vector_fp_binary_with_mode(FpBinaryOp::MulF(FpMulAlu::Mul0), BinaryArgMode::Mode00, 0.0f32)
        .vector_intra_slice_reduce::<CovarianceFlat, m![1], m![1 # 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_pad::<m![1 # 8]>().vector_final().commit_trim::<m![1 # 8]>().commit();
    let sig: VrfTensor<f32, Chip, Cluster, One, m![1 # 8]> = device.main.begin(ss.view()).fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>().vector_init().vector_intra_slice_tag(TagMode::Zero).vector_narrow_trim::<m![1 # 4]>()
        .vector_fp_unary(FpUnaryOp::Sqrt).vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), 4.0f32)
        .vector_widen_pad::<m![1 # 8]>().vector_clip(ClipBinaryOpF32::Max, 1e-30f32).vector_final().to_vrf(&mut device.sub);
    let sv: VrfTensor<f32, Chip, Cluster, One, m![CovarianceFlat]> = device.sub
        .begin(unsafe { sm.view().reshape::<Chip, Cluster, One, m![CovarianceFlat]>() }).fetch::<m![CovarianceFlat / 8], m![CovarianceFlat % 8]>()
        .collect::<m![CovarianceFlat / 8], m![CovarianceFlat % 8]>().to_vrf();
    let nm: OneSlice<m![CovarianceFlat, QuatRow, QuatCol]> = t.n_map.to_dm(&mut device.tdma);
    let hi: OneSlice<m![QuatRow, QuatCol]> = t.half_ident.to_dm(&mut device.tdma);
    let hv: VrfTensor<f32, Chip, Cluster, One, m![QuatRow, QuatCol]> = device.sub.begin(hi.view()).fetch::<m![QuatRow], m![QuatCol]>()
        .collect::<m![QuatRow], m![QuatCol]>().to_vrf();
    let n: OneSlice<m![QuatRow, QuatCol]> = device.main.begin(nm.view()).fetch::<m![QuatRow, CovarianceFlat], m![QuatCol]>().collect::<m![QuatRow, CovarianceFlat], m![QuatCol]>()
        .vector_init().vector_intra_slice_tag(TagMode::Zero).vector_narrow_split::<m![QuatRow, CovarianceFlat, QuatCol / 4], m![QuatCol % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sv)
        .vector_intra_slice_reduce::<CovarianceFlat, m![QuatRow, QuatCol / 4], m![QuatCol % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![QuatRow], m![QuatCol]>().vector_final().commit_trim::<m![QuatCol]>().commit();
    let mut pm: OneSlice<m![QuatRow, QuatCol]> = device.main.begin(n.view()).fetch::<m![QuatRow], m![QuatCol]>().collect::<m![QuatRow], m![QuatCol]>()
        .vector_init().vector_intra_slice_tag(TagMode::Zero).vector_narrow_split::<m![QuatRow, QuatCol / 4], m![QuatCol % 4]>()
        .vector_fp_div(&sig).vector_widen_concat::<m![QuatRow], m![QuatCol]>().vector_clip(ClipBinaryOpF32::Add, &hv)
        .vector_final().commit_trim::<m![QuatCol]>().commit();
    let idm: OneSlice<m![QuatOuterFlat]> = t.ident.to_dm(&mut device.tdma);
    let idv: VrfTensor<f32, Chip, Cluster, One, m![QuatOuterFlat]> = device.sub.begin(idm.view()).fetch::<m![QuatOuterFlat / 8], m![QuatOuterFlat % 8]>()
        .collect::<m![QuatOuterFlat / 8], m![QuatOuterFlat % 8]>().to_vrf();
    // `KABSCH_GROUPS` × (`KABSCH_GROUP` squarings, then the trace normalization), written out: furiosa-opt 0.10.0
    // refuses a device `for` loop that reassigns `pm` (the 0.9.0 `#[unroll]` loops ran this same sequence).
    pm = square(device, &pm); pm = square(device, &pm); pm = square(device, &pm); pm = square(device, &pm); pm = square(device, &pm);
    pm = normalize_trace(device, &pm, &idv);
    pm = square(device, &pm); pm = square(device, &pm); pm = square(device, &pm); pm = square(device, &pm); pm = square(device, &pm);
    pm = normalize_trace(device, &pm, &idv);
    pm = square(device, &pm); pm = square(device, &pm); pm = square(device, &pm); pm = square(device, &pm); pm = square(device, &pm);
    pm = normalize_trace(device, &pm, &idv);
    pm = square(device, &pm); pm = square(device, &pm); pm = square(device, &pm); pm = square(device, &pm); pm = square(device, &pm);
    pm = normalize_trace(device, &pm, &idv);
    // R[a, b] (rotation row b, column a) = Σ_m r_map[m, a, b]·P_m, then to every slice through HBM.
    let pv: VrfTensor<f32, Chip, Cluster, One, m![QuatOuterFlat]> = device.sub
        .begin(unsafe { pm.view().reshape::<Chip, Cluster, One, m![QuatOuterFlat]>() }).fetch::<m![QuatOuterFlat / 8], m![QuatOuterFlat % 8]>()
        .collect::<m![QuatOuterFlat / 8], m![QuatOuterFlat % 8]>().to_vrf();
    let rm: OneSlice<m![QuatOuterFlat, AlignLanes, Lanes]> = t.r_map.to_dm(&mut device.tdma);
    let r: OneSlice<m![AlignLanes, Lanes]> = device.main.begin(rm.view()).fetch::<m![AlignLanes, QuatOuterFlat], m![Lanes]>().collect::<m![AlignLanes, QuatOuterFlat], m![Lanes]>()
        .vector_init().vector_intra_slice_tag(TagMode::Zero).vector_narrow_split::<m![AlignLanes, QuatOuterFlat, Lanes / 4], m![Lanes % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &pv)
        .vector_intra_slice_reduce::<QuatOuterFlat, m![AlignLanes, Lanes / 4], m![Lanes % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![AlignLanes], m![Lanes]>().vector_final().commit_trim::<m![Lanes]>().commit();
    let rh: HbmTensor<f32, Chip, m![AlignLanes, Lanes]> = r.to_hbm(&mut device.tdma);
    let rb: DmTensor<f32, Chip, Cluster, A::Slice, m![AlignLanes, Lanes]> = rh.to_dm(&mut device.tdma);
    // aligned[atom, b] = Σ_a R[a, b]·x̃[atom, a] + ȳ_b.
    let xv = row_registers::<A>(device, &xc);
    let out: Rows<A, Lanes> = device.main.begin(rb.view()).fetch::<m![{ A::Rows }, AlignLanes], m![Lanes]>()
        .collect::<m![{ A::Rows }, AlignLanes], m![Lanes]>().vector_init().vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ A::Rows }, AlignLanes, Lanes / 4], m![Lanes % 4]>().vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &xv)
        .vector_intra_slice_reduce::<AlignLanes, m![{ A::Rows }, Lanes / 4], m![Lanes % 4]>(IntraSliceReduceOpF32::Add)
        .vector_widen_concat::<m![{ A::Rows }], m![Lanes]>().vector_clip(ClipBinaryOpF32::Add, &ybv)
        .vector_final().commit_trim::<m![Lanes]>().commit();
    out.to_hbm(&mut device.tdma)
}
