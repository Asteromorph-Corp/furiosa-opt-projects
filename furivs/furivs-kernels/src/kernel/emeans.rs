//! E-means device operations. A launch traverses all query tiles; aggregation and persistent
//! FP32 EMA state live on RNGD. The host supplies integer routes and the revival decisions.
//! Composition and gated FP32 updates follow furiosa-opt-models' leaf-operation pattern.
//!
//! Axis legend: `B = 16384` = max batch queries, `R = 16416` = raw batch buffer rows,
//! `C = 4352` = state capacity (centroids + padding), `U = 256` = slices per cluster,
//! `W = 32` = route window width, `T = 544` = max route tiles, `Z = 8` = SIMD lane width,
//! `P = 4` = encoding pattern rows, `V = 16` = vector reduction helper.
//! Per-shape axes (`TrainingShape`): `Q` = queries/tile, `K` = padded BF16 dim, `N` = centroids,
//! `S` = FP32 state stride (dim + 8 count lanes).

#[path = "emeans_encode.rs"]
mod encode;
#[path = "emeans_host.rs"]
mod host;
#[path = "emeans_tiled.rs"]
mod tiled;

pub use tiled::Assign;

use furiosa_opt_std::prelude::*;

axes![
    B = 16384,
    R = 16416,
    C = 4352,
    U = 256,
    W = 32,
    T = 544,
    Z = 8,
    P = 4,
    V = 16
];
pub type Chip = m![1];
type Cluster = m![1 # 2];
type Slice = m![U];
type StateMap<S> = m![C, S];
type CentersMap<N, S> = m![N, S];
type CountsMap<N> = m![N, Z];
type KeysMap<Q> = m![B / Q, Q];
type EncodingMap<K> = m![P, K];
type IdsMap<N> = m![N];
type PatternMap<S> = m![S];
type ReviveIdxMap<N> = m![N / 256, U];
type ReviveSignMap<N> = m![N / 256, U, Z];
type State<S> = HbmTensor<f32, Chip, m![C, S]>;
type Raw<S> = HbmTensor<f32, Chip, m![R, S]>;
pub type Routes = HbmTensor<i32, Chip, m![T, U, W]>;
pub type Offsets = HbmTensor<i32, Chip, m![T, U]>;
pub type Rates = HbmTensor<f32, Chip, m![T, U, Z]>;
type Centers<N, S> = HbmTensor<f32, Chip, m![N, S]>;
type Counts<N> = HbmTensor<f32, Chip, m![N, Z]>;
type Queries<Q, K> = HbmTensor<bf16, Chip, m![B / Q, Q, K]>;
type Ids<N> = HbmTensor<i32, Chip, m![N]>;
type Pattern<S> = HbmTensor<f32, Chip, m![S]>;
type ReviveIdx<N> = HbmTensor<i32, Chip, m![N / 256, U]>;
type ReviveSigns<N> = HbmTensor<f32, Chip, m![N / 256, U, Z]>;

pub(super) trait TrainingShape: 'static {
    type Q: AxisName;
    type K: AxisName;
    type N: AxisName;
    type S: AxisName;

    async fn launch_assign(
        dev: &mut Device,
        queries: &Queries<Self::Q, Self::K>,
        centers: &encode::PackedCenters<Self::N, Self::K>,
        ids: &Ids<Self::N>,
        valid: &HbmScalar<i32>,
    ) -> eyre::Result<encode::Keys<Self::Q>>;

    #[allow(clippy::too_many_arguments)]
    async fn launch_assign_cached(
        dev: &mut Device,
        queries: &Queries<Self::Q, Self::K>,
        centers: &Centers<Self::N, Self::S>,
        packed: &mut encode::PackedCenters<Self::N, Self::K>,
        encoding: &encode::Encoding<Self::K>,
        ids: &Ids<Self::N>,
        valid: &HbmScalar<i32>,
        refresh: &HbmScalar<bool>,
        spherical: &HbmScalar<bool>,
        out: &mut encode::Keys<Self::Q>,
    ) -> eyre::Result<()>;

    #[allow(clippy::too_many_arguments)]
    async fn launch_update(
        dev: &mut Device,
        raw: &Raw<Self::S>,
        state: &mut State<Self::S>,
        last: &mut State<Self::S>,
        routes: &Routes,
        offsets: &Offsets,
        gamma: &Rates,
        alpha: &Rates,
        ones: &HbmTensor<f32, Chip, m![U, Z]>,
        tiles: &HbmScalar<i32>,
        last_epoch: &HbmScalar<bool>,
        centers_out: &mut Centers<Self::N, Self::S>,
        counts_out: &mut Counts<Self::N>,
    ) -> eyre::Result<()>;

    #[allow(clippy::too_many_arguments)]
    async fn launch_revive(
        dev: &mut Device,
        state: &mut State<Self::S>,
        sources: &ReviveIdx<Self::N>,
        targets: &ReviveIdx<Self::N>,
        signs: &ReviveSigns<Self::N>,
        pattern: &Pattern<Self::S>,
        tiles: &HbmScalar<i32>,
        centers_out: &mut Centers<Self::N, Self::S>,
        counts_out: &mut Counts<Self::N>,
    ) -> eyre::Result<()>;

    async fn launch_finish(
        dev: &mut Device,
        last: &State<Self::S>,
    ) -> eyre::Result<(Centers<Self::N, Self::S>, Counts<Self::N>)>;
}

/// Read all real centers and counts from persistent state. Counts occupy the last eight
/// columns, duplicated for aligned scalar broadcasts; these columns are not vector features.
fn read_centers<N: AxisName, S: AxisName>(
    device: &mut Device,
    state: &State<S>,
) -> (Centers<N, S>, Counts<N>) {
    const {
        assert!(N::SIZE == 4096 && S::SIZE >= 8 && S::SIZE % 8 == 0);
    }
    let mut centers = Centers::new();
    let mut counts = Counts::new();
    for t in 0..N::SIZE / U::SIZE {
        // One contiguous 256-row tile; preserve physical row order while naming
        // its local rows U, instead of the parent state's C coordinates.
        let source = unsafe { state.view().reshape::<Chip, m![C / 256, U, S]>() }
            .tile::<m![C / 256], 1, m![1 # (C / 256), U, S]>(t);
        let x: DmTensor<f32, Chip, Cluster, Slice, m![S]> = source.to_dm(&mut device.tdma);
        let n: DmTensor<f32, Chip, Cluster, Slice, m![S % 8]> = device
            .main
            .begin(
                x.view()
                    .tile::<m![S / 8], 1, m![1 # (S / 8), S % 8]>(S::SIZE / 8 - 1),
            )
            .fetch::<m![1], m![S % 8]>()
            .collect::<m![1], m![S % 8]>()
            .commit_trim::<m![S % 8]>()
            .commit();
        unsafe { n.view().reshape::<Chip, Cluster, m![N % 256], m![Z]>() }.to_hbm_view(
            &mut device.tdma,
            counts
                .view_mut()
                .tile::<m![N / 256], 1, m![1 #{!} (N / 256), N % 256, Z]>(t),
        );
        let denom: VrfTensor<f32, Chip, Cluster, Slice, m![1 # 8]> = device
            .sub
            .begin(unsafe { n.view().reshape::<Chip, Cluster, Slice, m![1 # 8]>() })
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Max, f32::MIN_POSITIVE)
            .vector_final()
            .to_vrf();
        let c: DmTensor<f32, Chip, Cluster, Slice, m![S]> = device
            .main
            .begin(x.view())
            .fetch::<m![S / 8], m![S % 8]>()
            .collect::<m![S / 8], m![S % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![S / 4], m![S % 4]>()
            .vector_fp_div(&denom)
            .vector_widen_concat::<m![S / 8], m![S % 8]>()
            .vector_final()
            .commit_trim::<m![S % 8]>()
            .commit();
        unsafe { c.view().reshape::<Chip, Cluster, m![N % 256], m![S]>() }.to_hbm_view(
            &mut device.tdma,
            centers
                .view_mut()
                .tile::<m![N / 256], 1, m![1 #{!} (N / 256), N % 256, S]>(t),
        );
    }
    (centers, counts)
}

fn blend_tile<S: AxisName>(
    device: &mut Device,
    sum: &DmTensor<f32, Chip, Cluster, Slice, m![S]>,
    state: &mut State<S>,
    offsets: &HbmTensor<i32, Chip, m![U]>,
    gamma: &DmTensor<f32, Chip, Cluster, Slice, m![Z]>,
    alpha: &DmTensor<f32, Chip, Cluster, Slice, m![Z]>,
) {
    let old: DmTensor<f32, Chip, Cluster, Slice, m![S]> = state
        .gather::<m![C], m![S]>()
        .by_byte_offsets::<m![U]>(offsets)
        .to_dm(&mut device.tdma);
    let g: VrfTensor<f32, Chip, Cluster, Slice, m![1 # 8]> = device
        .sub
        .begin(unsafe { gamma.view().reshape::<Chip, Cluster, Slice, m![1 # 8]>() })
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let held: VrfTensor<f32, Chip, Cluster, Slice, m![S]> = device
        .main
        .begin(old.view())
        .fetch::<m![S / 8], m![S % 8]>()
        .collect::<m![S / 8], m![S % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![S / 4], m![S % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &g)
        .vector_widen_concat::<m![S / 8], m![S % 8]>()
        .vector_final()
        .to_vrf(&mut device.sub);
    let a: VrfTensor<f32, Chip, Cluster, Slice, m![1 # 8]> = device
        .sub
        .begin(unsafe { alpha.view().reshape::<Chip, Cluster, Slice, m![1 # 8]>() })
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    let next: DmTensor<f32, Chip, Cluster, Slice, m![S]> = device
        .main
        .begin(sum.view())
        .fetch::<m![S / 8], m![S % 8]>()
        .collect::<m![S / 8], m![S % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![S / 4], m![S % 4]>()
        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &a)
        .vector_widen_concat::<m![S / 8], m![S % 8]>()
        .vector_clip(ClipBinaryOpF32::Add, &held)
        .vector_final()
        .commit_trim::<m![S % 8]>()
        .commit();
    state
        .view_mut()
        .scatter::<m![C], m![S]>()
        .by_byte_offsets(offsets.view())
        .from_dm_view(&mut device.tdma, next.view());
}

/// Integer routes contain at most one unit per center in each tile. Cross-tile updates
/// are ordered; padded units write disjoint dummy state rows, never a live centroid.
fn update_state<N: AxisName, S: AxisName>(
    device: &mut Device,
    raw: &Raw<S>,
    state: &mut State<S>,
    last: &mut State<S>,
    routes: &Routes,
    offsets: &Offsets,
    gamma: &Rates,
    alpha: &Rates,
    ones: &HbmTensor<f32, Chip, m![U, Z]>,
    tiles: &HbmScalar<i32>,
    last_epoch: &HbmScalar<bool>,
    centers_out: &mut Centers<N, S>,
    counts_out: &mut Counts<N>,
) {
    let nt = tiles.to_spm(&mut device.tdma);
    let record = last_epoch.to_spm(&mut device.tdma);
    let one: DmTensor<f32, Chip, Cluster, Slice, m![Z]> = ones.to_dm(&mut device.tdma);
    for t in 0..T::SIZE {
        if t < nt as usize {
            let mut ri = HbmTensor::<i32, Chip, m![U, W]>::new();
            routes
                .view()
                .tile::<m![T], 1, m![1 # T, U, W]>(t)
                .to_hbm_view(&mut device.tdma, ri.view_mut());
            let mut ci = HbmTensor::<i32, Chip, m![U]>::new();
            offsets
                .view()
                .tile::<m![T], 1, m![1 # T, U]>(t)
                .to_hbm_view(&mut device.tdma, ci.view_mut());
            let x: DmTensor<f32, Chip, Cluster, Slice, m![W, S]> = raw
                .gather::<m![R], m![S]>()
                .by_byte_offsets::<m![U, W]>(&ri)
                .to_dm(&mut device.tdma);
            let sum: DmTensor<f32, Chip, Cluster, Slice, m![S]> = device
                .main
                .begin(x.view())
                .fetch::<m![S / 8, W], m![S % 8]>()
                .collect::<m![S / 8, W], m![S % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![S / 8, W, S / 4 % 2], m![S % 4]>()
                .vector_intra_slice_reduce::<W, m![S / 4], m![S % 4]>(IntraSliceReduceOpF32::Add)
                .vector_widen_concat::<m![S / 8], m![S % 8]>()
                .vector_final()
                .commit_trim::<m![S % 8]>()
                .commit();
            let g: DmTensor<f32, Chip, Cluster, Slice, m![Z]> = gamma
                .view()
                .tile::<m![T], 1, m![1 # T, U, Z]>(t)
                .to_dm(&mut device.tdma);
            let a: DmTensor<f32, Chip, Cluster, Slice, m![Z]> = alpha
                .view()
                .tile::<m![T], 1, m![1 # T, U, Z]>(t)
                .to_dm(&mut device.tdma);
            blend_tile(device, &sum, state, &ci, &g, &a);
            if record {
                blend_tile(device, &sum, last, &ci, &one, &one);
            }
        }
    }
    // The 0.9 launch ABI lists mutated arguments as outputs as well. Use only
    // caller-owned outputs so the runtime can bind every writable slot in-place.
    let (centers, counts) = read_centers::<N, S>(device, state);
    centers
        .view()
        .to_hbm_view(&mut device.tdma, centers_out.view_mut());
    counts
        .view()
        .to_hbm_view(&mut device.tdma, counts_out.view_mut());
}

/// Split selected donors on-device. Donors are sampled without replacement from a
/// snapshot of live clusters, and paired children share one tile, so all source rows
/// are gathered before either child overwrites its donor.
fn revive_centers<N: AxisName, S: AxisName>(
    device: &mut Device,
    state: &mut State<S>,
    sources: &HbmTensor<i32, Chip, m![N / 256, U]>,
    targets: &HbmTensor<i32, Chip, m![N / 256, U]>,
    signs: &HbmTensor<f32, Chip, m![N / 256, U, Z]>,
    pattern: &HbmTensor<f32, Chip, m![S]>,
    tiles: &HbmScalar<i32>,
    centers_out: &mut Centers<N, S>,
    counts_out: &mut Counts<N>,
) {
    let nt = tiles.to_spm(&mut device.tdma);
    let perturb: DmTensor<f32, Chip, Cluster, Slice, m![S]> = pattern.to_dm(&mut device.tdma);
    for t in 0..N::SIZE / U::SIZE {
        if t < nt as usize {
            let mut src = HbmTensor::<i32, Chip, m![U]>::new();
            let mut dst = HbmTensor::<i32, Chip, m![U]>::new();
            sources
                .view()
                .tile::<m![N / 256], 1, m![1 # (N / 256), U]>(t)
                .to_hbm_view(&mut device.tdma, src.view_mut());
            targets
                .view()
                .tile::<m![N / 256], 1, m![1 # (N / 256), U]>(t)
                .to_hbm_view(&mut device.tdma, dst.view_mut());
            let old: DmTensor<f32, Chip, Cluster, Slice, m![S]> = state
                .gather::<m![C], m![S]>()
                .by_byte_offsets::<m![U]>(&src)
                .to_dm(&mut device.tdma);
            let sign: DmTensor<f32, Chip, Cluster, Slice, m![Z]> = signs
                .view()
                .tile::<m![N / 256], 1, m![1 # (N / 256), U, Z]>(t)
                .to_dm(&mut device.tdma);
            let sign: VrfTensor<f32, Chip, Cluster, Slice, m![1 # 8]> = device
                .sub
                .begin(unsafe { sign.view().reshape::<Chip, Cluster, Slice, m![1 # 8]>() })
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            let factor: VrfTensor<f32, Chip, Cluster, Slice, m![S]> = device
                .main
                .begin(perturb.view())
                .fetch::<m![S / 8], m![S % 8]>()
                .collect::<m![S / 8], m![S % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![S / 4], m![S % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &sign)
                .vector_fp_binary(FpBinaryOp::AddF, 1.0f32)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), 0.5f32)
                .vector_widen_concat::<m![S / 8], m![S % 8]>()
                .vector_final()
                .to_vrf(&mut device.sub);
            let split: DmTensor<f32, Chip, Cluster, Slice, m![S]> = device
                .main
                .begin(old.view())
                .fetch::<m![S / 8], m![S % 8]>()
                .collect::<m![S / 8], m![S % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![S / 4], m![S % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &factor)
                .vector_widen_concat::<m![S / 8], m![S % 8]>()
                .vector_final()
                .commit_trim::<m![S % 8]>()
                .commit();
            state
                .view_mut()
                .scatter::<m![C], m![S]>()
                .by_byte_offsets(dst.view())
                .from_dm_view(&mut device.tdma, split.view());
        }
    }
    let (centers, counts) = read_centers::<N, S>(device, state);
    centers
        .view()
        .to_hbm_view(&mut device.tdma, centers_out.view_mut());
    counts
        .view()
        .to_hbm_view(&mut device.tdma, counts_out.view_mut());
}

/// Training keys require nonnegative distances. Use norms of the BF16 coordinates (paper
/// Appendix J), plus a query-constant relative margin against cancellation at zero distance.
pub fn augment_training(
    o: &mut [u16],
    row: Option<&[f32]>,
    dim: usize,
    base: bool,
    metric: furivs_core::metric::Metric,
) {
    use furivs_core::metric::Metric;
    let bits = |v: f32| half::bf16::from_f32(v).to_bits();
    let Some(r) = row else {
        o.fill(0);
        if base {
            o[dim] = bits(crate::host::PAD_NORM);
        }
        return;
    };
    let r = &r[..dim];
    o[dim + 4..].fill(0);
    if metric == Metric::InnerProduct {
        let norm = r
            .iter()
            .map(|x| x * x)
            .sum::<f32>()
            .sqrt()
            .max(f32::MIN_POSITIVE);
        let inv_norm = if base { 1.0 / norm } else { -1.0 / norm };
        for (dst, &x) in o[..dim].iter_mut().zip(r) {
            *dst = bits(x * inv_norm);
        }
        if base {
            o[dim] = 0;
            o[dim + 1] = 0;
            o[dim + 2] = bits(1.0);
            o[dim + 3] = bits(1.0);
        } else {
            o[dim] = bits(1.0);
            o[dim + 1] = bits(1.0);
            o[dim + 2] = bits(2.0);
            o[dim + 3] = 0;
        }
    } else {
        let mut n = 0.0f32;
        if base {
            for (dst, &x) in o[..dim].iter_mut().zip(r) {
                let bx = half::bf16::from_f32(x);
                *dst = bx.to_bits();
                let fx = bx.to_f32();
                n += fx * fx;
            }
            let hi = half::bf16::from_f32(n);
            o[dim] = hi.to_bits();
            o[dim + 1] = bits(n - hi.to_f32());
            o[dim + 2] = bits(1.0);
            o[dim + 3] = bits(1.0);
        } else {
            for (dst, &x) in o[..dim].iter_mut().zip(r) {
                *dst = bits(-2.0 * x);
                let fx = half::bf16::from_f32(x).to_f32();
                n += fx * fx;
            }
            let n = n + (0.001 * n).max(f32::MIN_POSITIVE);
            let hi = half::bf16::from_f32(n);
            o[dim] = bits(1.0);
            o[dim + 1] = bits(1.0);
            o[dim + 2] = hi.to_bits();
            o[dim + 3] = bits(n - hi.to_f32());
        }
    }
}

pub struct Routing {
    pub rows: Vec<i32>,
    pub offsets: Vec<i32>,
    pub gamma: Vec<f32>,
    pub alpha: Vec<f32>,
    pub tiles: usize,
}

/// Separate each run of a cluster into a different tile round, writing directly into
/// caller-owned staging slices for tiles `0..tiles`. This makes every scatter destination
/// unique within a tile, even when all points select the same centroid.
fn route_into<N: AxisName, S: AxisName>(
    labels: &[u32],
    decay: f32,
    step: f32,
    rows: &mut [i32],
    offsets: &mut [i32],
    gamma: &mut [f32],
    alpha: &mut [f32],
) -> usize {
    assert!(labels.len() <= B::SIZE);
    assert!(rows.len() >= T::SIZE * U::SIZE * W::SIZE);
    assert!(offsets.len() >= T::SIZE * U::SIZE);
    assert!(gamma.len() >= T::SIZE * U::SIZE * Z::SIZE);
    assert!(alpha.len() >= T::SIZE * U::SIZE * Z::SIZE);
    let mut members = vec![Vec::new(); N::SIZE];
    for (i, &j) in labels.iter().enumerate() {
        assert!((j as usize) < N::SIZE);
        members[j as usize].push(i);
    }
    let rounds = members
        .iter()
        .map(|m| m.len().div_ceil(W::SIZE))
        .max()
        .unwrap_or(1)
        .max(1);
    let pad_row = (B::SIZE * S::SIZE * 4) as i32;
    let mut tiles = 0;
    for round in 0..rounds {
        let active: Vec<usize> = (0..N::SIZE)
            .filter(|&j| round == 0 || members[j].len() > round * W::SIZE)
            .collect();
        for chunk in active.chunks(U::SIZE) {
            assert!(tiles < T::SIZE);
            for u in 0..U::SIZE {
                let unit = tiles * U::SIZE + u;
                let j = chunk.get(u).copied().unwrap_or(N::SIZE + u);
                offsets[unit] = (j * S::SIZE * 4) as i32;
                let row_slot = &mut rows[unit * W::SIZE..(unit + 1) * W::SIZE];
                if u < chunk.len() {
                    let g = if round == 0 { decay } else { 1.0 };
                    gamma[unit * Z::SIZE..(unit + 1) * Z::SIZE].fill(g);
                    alpha[unit * Z::SIZE..(unit + 1) * Z::SIZE].fill(step);
                    let mut filled = 0;
                    for (w, &i) in members[j]
                        .iter()
                        .skip(round * W::SIZE)
                        .take(W::SIZE)
                        .enumerate()
                    {
                        row_slot[w] = (i * S::SIZE * 4) as i32;
                        filled = w + 1;
                    }
                    row_slot[filled..].fill(pad_row);
                } else {
                    row_slot.fill(pad_row);
                    gamma[unit * Z::SIZE..(unit + 1) * Z::SIZE].fill(0.);
                    alpha[unit * Z::SIZE..(unit + 1) * Z::SIZE].fill(0.);
                }
            }
            tiles += 1;
        }
    }
    tiles
}

fn route<N: AxisName, S: AxisName>(labels: &[u32], decay: f32, step: f32) -> Routing {
    let mut rows = vec![(B::SIZE * S::SIZE * 4) as i32; T::SIZE * U::SIZE * W::SIZE];
    let mut offsets = vec![0; T::SIZE * U::SIZE];
    let mut gamma = vec![0.; T::SIZE * U::SIZE * Z::SIZE];
    let mut alpha = vec![step; T::SIZE * U::SIZE * Z::SIZE];
    let tiles = route_into::<N, S>(
        labels,
        decay,
        step,
        &mut rows,
        &mut offsets,
        &mut gamma,
        &mut alpha,
    );
    Routing {
        rows,
        offsets,
        gamma,
        alpha,
        tiles,
    }
}

fn assignment_queries<Q: AxisName, K: AxisName>(
    device: &mut Device,
    queries: &HbmTensor<bf16, Chip, m![B / Q, Q, K]>,
    t: usize,
) -> HbmTensor<bf16, Chip, m![Q, K]> {
    let mut query = HbmTensor::new();
    let source = queries.view().tile::<m![B / Q], 1, m![1 # (B / Q), Q, K]>(t);
    source.to_hbm_view(&mut device.tdma, query.view_mut());
    query
}

fn merge_assignment<
    Q: AxisName,
    N: AxisName,
    Map: M,
    const CLUSTER_ROWS: usize,
    const ROWS: usize,
>(
    device: &mut Device,
    ranks: &HbmTensor<i32, Chip, Map>,
    out: &mut encode::Keys<Q>,
    t: usize,
) {
    // Repartition in HBM: all centroid partitions of each query now belong to one slice.
    let parts: DmTensor<
        i32,
        Chip,
        Cluster,
        m![Q / 16 # 256],
        m![Q / 8 % 2, N / { CLUSTER_ROWS } % 2, N / { ROWS } % 4, Q % 8],
    > = ranks.to_dm(&mut device.tdma);
    let best: DmTensor<i32, Chip, Cluster, m![Q / 16 # 256], m![Q % 16]> = device
        .main
        .begin(parts.view())
        .fetch::<m![Q / 8 % 2, N / { CLUSTER_ROWS } % 2, N / { ROWS } % 4], m![Q % 8]>()
        .collect::<m![Q / 8 % 2, N / { CLUSTER_ROWS } % 2, N / { ROWS } % 4], m![Q % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![
            Q / 8 % 2,
            N / { CLUSTER_ROWS } % 2,
            N / { ROWS } % 4,
            Q / 4 % 2
        ], m![Q % 4]>()
        .vector_intra_slice_reduce::<N, m![Q / 8 % 2, Q / 4 % 2], m![Q % 4]>(
            IntraSliceReduceOpI32::Min,
        )
        .vector_widen_concat::<m![Q / 8 % 2], m![Q % 8]>()
        .vector_final()
        .commit_trim::<m![Q % 8]>()
        .commit();
    let dst = out.view_mut().tile::<m![B / Q], 1, m![1 #{!} (B / Q), Q]>(t);
    best.view().to_hbm_view(&mut device.tdma, dst);
}

macro_rules! training {
    ($name:ident, $coarse:ident, $s:literal, $pr:literal, $r:literal) => {
        pub mod $name {
            use super::{read_centers, revive_centers, update_state};
            pub use super::{Routing, augment_training};
            use furiosa_opt_std::prelude::*;
            use crate::kernel::distance::$coarse as coarse;
            pub use coarse::{I as Q, K, N};
            pub use super::{B, C, Chip, Offsets, P, R, Rates, Routes, T, U, V, W, Z};
            axes![S = $s];
            pub type State = super::State<S>;
            pub type Raw = super::Raw<S>;
            pub type Centers = super::Centers<N, S>;
            pub type Counts = super::Counts<N>;

            /// One update's assignment, including its internal 1024-row tiles and global top-1 merge.
            /// Returns the same encoded negative keys as coarse probing, one per input row.
            #[device(chip = 1)]
            pub fn assign(device: &mut Device, queries: &HbmTensor<bf16, Chip, m![B / Q, Q, K]>, centers: &PackedCenters, ids: &HbmTensor<i32, Chip, m![N]>, valid: &HbmScalar<i32>) -> Keys {
                assign_impl(device, queries, centers, ids, valid)
            }

            fn assign_impl(device: &mut Device, queries: &HbmTensor<bf16, Chip, m![B / Q, Q, K]>, centers: &PackedCenters, ids: &HbmTensor<i32, Chip, m![N]>, valid: &HbmScalar<i32>) -> Keys {
                let n = valid.to_spm(&mut device.tdma);
                let mut out = HbmTensor::<i32, Chip, m![B / Q, Q]>::new();
                for t in 0..B::SIZE / Q::SIZE {
                  if t < (n as usize + Q::SIZE - 1) / Q::SIZE {
                    let q = super::assignment_queries(device, queries, t);
                    let ranks = coarse::forward(device, &q, centers, ids);
                    super::merge_assignment::<Q, N, _, $pr, $r>(device, &ranks, &mut out, t);
                  }
                }
                out
            }

            #[device(chip = 1)]
            pub fn update(
                device: &mut Device, raw: &Raw, state: &mut State, last: &mut State,
                routes: &Routes, offsets: &Offsets, gamma: &Rates, alpha: &Rates,
                ones: &HbmTensor<f32, Chip, m![U, Z]>, tiles: &HbmScalar<i32>, last_epoch: &HbmScalar<bool>,
                centers_out: &mut Centers, counts_out: &mut Counts,
            ) {
                update_state(device, raw, state, last, routes, offsets, gamma, alpha, ones, tiles, last_epoch, centers_out, counts_out);
            }

            #[device(chip = 1)]
            pub fn revive(
                device: &mut Device, state: &mut State,
                sources: &HbmTensor<i32, Chip, m![N / 256, U]>, targets: &HbmTensor<i32, Chip, m![N / 256, U]>,
                signs: &HbmTensor<f32, Chip, m![N / 256, U, Z]>, pattern: &HbmTensor<f32, Chip, m![S]>,
                tiles: &HbmScalar<i32>, centers_out: &mut Centers, counts_out: &mut Counts,
            ) {
                revive_centers(device, state, sources, targets, signs, pattern, tiles, centers_out, counts_out);
            }

            pub type PackedCenters = super::encode::PackedCenters<N, K>;
            pub type Keys = super::encode::Keys<Q>;
            pub type Encoding = super::encode::Encoding<K>;

            pub fn encoding_templates(dim: usize, metric: furivs_core::metric::Metric) -> Vec<f32> {
                super::encode::encoding_templates::<K>(dim, metric)
            }

            #[device(chip = 1)]
            pub fn assign_cached(device: &mut Device,
                queries: &HbmTensor<bf16, Chip, m![B / Q, Q, K]>, centers: &Centers,
                packed: &mut PackedCenters, encoding: &Encoding, ids: &HbmTensor<i32, Chip, m![N]>,
                valid: &HbmScalar<i32>, refresh: &HbmScalar<bool>, spherical: &HbmScalar<bool>, out: &mut Keys) {
                let refresh = refresh.to_spm(&mut device.tdma);
                let spherical = spherical.to_spm(&mut device.tdma);
                if refresh { super::encode::encode(device, centers, packed, encoding, spherical); }
                let keys = assign_impl(device, queries, packed, ids, valid);
                keys.view().to_hbm_view(&mut device.tdma, out.view_mut());
            }
            pub fn routing(labels: &[u32], decay: f32, step: f32) -> Routing {
                super::route::<N, S>(labels, decay, step)
            }
            pub fn routing_into(
                labels: &[u32],
                decay: f32,
                step: f32,
                rows: &mut [i32],
                offsets: &mut [i32],
                gamma: &mut [f32],
                alpha: &mut [f32],
            ) -> usize {
                super::route_into::<N, S>(labels, decay, step, rows, offsets, gamma, alpha)
            }

            #[device(chip = 1)]
            pub fn finish(device: &mut Device, last: &State) -> (Centers, Counts) {
                read_centers(device, last)
            }

            pub struct Shape;

            impl super::TrainingShape for Shape {
                type Q = Q;
                type K = K;
                type N = N;
                type S = S;

                async fn launch_assign(
                    dev: &mut Device,
                    queries: &super::Queries<Self::Q, Self::K>,
                    centers: &PackedCenters,
                    ids: &super::Ids<Self::N>,
                    valid: &HbmScalar<i32>,
                ) -> eyre::Result<Keys> {
                    Ok(launch(assign, (dev, queries, centers, ids, valid)).await?)
                }

                async fn launch_assign_cached(
                    dev: &mut Device,
                    queries: &super::Queries<Self::Q, Self::K>,
                    centers: &Centers,
                    packed: &mut PackedCenters,
                    encoding: &Encoding,
                    ids: &super::Ids<Self::N>,
                    valid: &HbmScalar<i32>,
                    refresh: &HbmScalar<bool>,
                    spherical: &HbmScalar<bool>,
                    out: &mut Keys,
                ) -> eyre::Result<()> {
                    launch(
                        assign_cached,
                        (dev, queries, centers, packed, encoding, ids, valid, refresh, spherical, out),
                    )
                    .await?;
                    Ok(())
                }

                async fn launch_update(
                    dev: &mut Device,
                    raw: &Raw,
                    state: &mut State,
                    last: &mut State,
                    routes: &Routes,
                    offsets: &Offsets,
                    gamma: &Rates,
                    alpha: &Rates,
                    ones: &HbmTensor<f32, Chip, m![U, Z]>,
                    tiles: &HbmScalar<i32>,
                    last_epoch: &HbmScalar<bool>,
                    centers_out: &mut Centers,
                    counts_out: &mut Counts,
                ) -> eyre::Result<()> {
                    launch(
                        update,
                        (
                            dev, raw, state, last, routes, offsets, gamma, alpha, ones, tiles,
                            last_epoch, centers_out, counts_out,
                        ),
                    )
                    .await?;
                    Ok(())
                }

                async fn launch_revive(
                    dev: &mut Device,
                    state: &mut State,
                    sources: &super::ReviveIdx<Self::N>,
                    targets: &super::ReviveIdx<Self::N>,
                    signs: &super::ReviveSigns<Self::N>,
                    pattern: &super::Pattern<Self::S>,
                    tiles: &HbmScalar<i32>,
                    centers_out: &mut Centers,
                    counts_out: &mut Counts,
                ) -> eyre::Result<()> {
                    launch(
                        revive,
                        (dev, state, sources, targets, signs, pattern, tiles, centers_out, counts_out),
                    )
                    .await?;
                    Ok(())
                }

                async fn launch_finish(
                    dev: &mut Device,
                    last: &State,
                ) -> eyre::Result<(Centers, Counts)> {
                    Ok(launch(finish, (dev, last)).await?)
                }
            }

            pub async fn train(
                dev: &mut Device,
                metric: furivs_core::metric::Metric,
                data: &[f32],
                dim: usize,
                c: Vec<f32>,
                params: &crate::ivf::Params,
                rng: &mut rand::rngs::SmallRng,
            ) -> eyre::Result<Vec<f32>> {
                super::host::train::<Shape>(dev, metric, data, dim, c, params, rng).await
            }

            #[allow(clippy::too_many_arguments)]
            pub async fn train_tiled(
                dev: &mut Device,
                metric: furivs_core::metric::Metric,
                data: &[f32],
                dim: usize,
                c: Vec<f32>,
                params: &crate::ivf::Params,
                rng: &mut rand::rngs::SmallRng,
                assign_all: super::Assign,
            ) -> eyre::Result<Vec<f32>> {
                super::tiled::train_tiled::<Shape>(dev, metric, data, dim, c, params, rng, assign_all)
                    .await
            }
        }
    };
}
training!(k160, assign_bf16_k160_q1024, 160, 512, 128);
training!(k128, assign_bf16_k128_q1024, 160, 512, 128);
training!(k992, assign_bf16_k992_q1024, 992, 256, 64);
training!(k1568, assign_bf16_k1568_q1024, 1568, 128, 32);
training!(k416, assign_bf16_k416_q1024, 416, 256, 64);

#[cfg(test)]
mod tests {
    //! Device oracle for composable top-1 assignment and persistent FP32 e-means statistics.
    use furiosa_opt_std::prelude::*;
    use crate::kernel::emeans::k160::*;

    use furivs_core::metric::Metric;
    use rand::rngs::SmallRng;
    use rand::{Rng, SeedableRng};
    axes![Flat = 8192];

    #[tokio::test(flavor = "current_thread")]
    #[ignore = "requires RNGD"]
    async fn statistics_match_reference() -> eyre::Result<()> {
        let mut dev = Device::new(assign.topology())?;
        encoding_oracles(&mut dev).await?;
        let mut rng = SmallRng::seed_from_u64(7);
        let dim = 128;
        let c: Vec<f32> = (0..N::SIZE * dim)
            .map(|_| rng.random_range(-1f32..1.))
            .collect();
        for scale in [1.0f32, 0.001] {
            let scaled: Vec<f32> = c.iter().map(|x| *x * scale).collect();
            let n = 2051;
            let mut qb = vec![0u16; B::SIZE * K::SIZE];
            for (i, o) in qb.chunks_mut(K::SIZE).enumerate() {
                augment_training(
                    o,
                    scaled.get(i * dim..(i + 1) * dim).filter(|_| i < n),
                    dim,
                    false,
                    Metric::L2,
                );
            }
            let mut cb = vec![0u16; N::SIZE * K::SIZE];
            for (i, o) in cb.chunks_mut(K::SIZE).enumerate() {
                augment_training(
                    o,
                    Some(&scaled[i * dim..(i + 1) * dim]),
                    dim,
                    true,
                    Metric::L2,
                );
            }
            let q = HostTensor::<bf16, m![B / Q, Q, K]>::from_buf(bytemuck::cast_slice(&qb).to_vec())
                .to_hbm(&mut dev.pdma)
                .await?;
            let centers = HostTensor::<bf16, m![N, K]>::from_buf(bytemuck::cast_slice(&cb).to_vec())
                .to_hbm(&mut dev.pdma)
                .await?;
            let ids = HostTensor::<i32, m![N]>::from_vec(0..N::SIZE as i32)
                .to_hbm(&mut dev.pdma)
                .await?;
            let valid = HbmScalar::from_host(n as i32, &mut dev.pdma).await?;
            let got = launch(assign, (&mut dev, &q, &centers, &ids, &valid))
                .await?
                .to_host::<m![B / Q, Q]>(&mut dev.pdma)
                .await?
                .into_vec();
            let qref = HostTensor::<bf16, m![Q, K]>::from_buf(
                bytemuck::cast_slice(&qb[..Q::SIZE * K::SIZE]).to_vec(),
            )
            .to_hbm(&mut dev.pdma)
            .await?;
            let part = launch(
                crate::kernel::distance::assign_bf16_k160_q1024::score,
                (&mut dev, &qref, &centers, &ids),
            )
            .await?;
            let part: HbmTensor<i32, m![1], m![Flat]> = unsafe { part.reshape() };
            let part = part.to_host::<m![Flat]>(&mut dev.pdma).await?.into_vec();
            for i in 0..Q::SIZE {
                assert_eq!(
                    got[i],
                    (0..8)
                        .map(|p| part[crate::kernel::distance::assign_bf16_k160_q1024::at(i, p, 0)])
                        .min()
                        .unwrap()
                );
            }
            for (i, &key) in got[..n].iter().enumerate() {
                assert_eq!((-key & (N::SIZE as i32 - 1)) as usize, i, "query {i}");
            }
            println!("PASS top-1: {n} queries, tail tile, one host launch, scale {scale}");
        }

        let n = 1025;
        let mut raw = vec![0f32; R::SIZE * S::SIZE];
        for i in 0..n {
            raw[i * S::SIZE] = i as f32;
            raw[i * S::SIZE + 1] = -2.;
            raw[i * S::SIZE + S::SIZE - 8..(i + 1) * S::SIZE].fill(1.);
        }
        let raw = HostTensor::<f32, m![R, S]>::from_vec(raw)
            .to_hbm(&mut dev.pdma)
            .await?;
        let mut initial = vec![0f32; C::SIZE * S::SIZE];
        for j in 0..N::SIZE {
            initial[j * S::SIZE] = 3.;
            initial[j * S::SIZE + 1] = 7.;
            initial[j * S::SIZE + S::SIZE - 8..(j + 1) * S::SIZE].fill(1.);
        }
        let mut state = HostTensor::<f32, m![C, S]>::from_vec(initial)
            .to_hbm(&mut dev.pdma)
            .await?;
        let mut last = HostTensor::<f32, m![C, S]>::from_vec(vec![0.; C::SIZE * S::SIZE])
            .to_hbm(&mut dev.pdma)
            .await?;
        let routes = routing(&vec![0; n], 0.75, 0.25);
        let ri = HostTensor::<i32, m![T, U, W]>::from_vec(routes.rows)
            .to_hbm(&mut dev.pdma)
            .await?;
        let ci = HostTensor::<i32, m![T, U]>::from_vec(routes.offsets)
            .to_hbm(&mut dev.pdma)
            .await?;
        let g = HostTensor::<f32, m![T, U, Z]>::from_vec(routes.gamma)
            .to_hbm(&mut dev.pdma)
            .await?;
        let a = HostTensor::<f32, m![T, U, Z]>::from_vec(routes.alpha)
            .to_hbm(&mut dev.pdma)
            .await?;
        let one = HostTensor::<f32, m![U, Z]>::from_vec(vec![1.; U::SIZE * Z::SIZE])
            .to_hbm(&mut dev.pdma)
            .await?;
        let tiles = HbmScalar::from_host(routes.tiles as i32, &mut dev.pdma).await?;
        let record = HbmScalar::from_host(true, &mut dev.pdma).await?;
        let mut next = HostTensor::<f32, m![N, S]>::from_vec(vec![0.; N::SIZE * S::SIZE])
            .to_hbm(&mut dev.pdma)
            .await?;
        let mut cnt = HostTensor::<f32, m![N, Z]>::from_vec(vec![0.; N::SIZE * Z::SIZE])
            .to_hbm(&mut dev.pdma)
            .await?;
        launch(
            update,
            (
                &mut dev, &raw, &mut state, &mut last, &ri, &ci, &g, &a, &one, &tiles, &record,
                &mut next, &mut cnt,
            ),
        )
        .await?;
        let c = next.to_host::<m![N, S]>(&mut dev.pdma).await?.into_vec();
        let counts = cnt.to_host::<m![N, Z]>(&mut dev.pdma).await?.into_vec();
        let mass = 0.75 + 0.25 * n as f32;
        let expected = (0.75 * 3. + 0.25 * ((n - 1) * n / 2) as f32) / mass;
        assert!(
            (counts[0] - mass).abs() < 1e-5,
            "count {} != {mass}",
            counts[0]
        );
        assert!(
            (c[0] - expected).abs() < 1e-3,
            "center {} != {expected}",
            c[0]
        );
        assert!((c[S::SIZE] - 3.).abs() < 1e-5, "empty cluster changed");
        let (mean, _) = launch(finish, (&mut dev, &last)).await?;
        let mean = mean.to_host::<m![N, S]>(&mut dev.pdma).await?.into_vec();
        assert!((mean[0] - (n - 1) as f32 / 2.).abs() < 1e-4);
        assert!((mean[1] + 2.).abs() < 1e-5);
        println!(
            "PASS device sums/counts/EMA/final mean: {n} rows, {} routing tiles, overflow and empty clusters",
            routes.tiles
        );
        let mut src: Vec<i32> = (0..N::SIZE)
            .map(|i| ((N::SIZE + i % U::SIZE) * S::SIZE * 4) as i32)
            .collect();
        let mut dst = src.clone();
        src[..2].fill(0);
        dst[0] = (S::SIZE * 4) as i32;
        dst[1] = 0;
        let mut signs = vec![0f32; N::SIZE * Z::SIZE];
        signs[..Z::SIZE].fill(1.);
        signs[Z::SIZE..2 * Z::SIZE].fill(-1.);
        let mut pattern = vec![0f32; S::SIZE];
        for d in 0..128 {
            pattern[d] = if d % 2 == 0 { 1. / 128. } else { -1. / 128. };
        }
        let src = HostTensor::<i32, m![N / 256, U]>::from_vec(src)
            .to_hbm(&mut dev.pdma)
            .await?;
        let dst = HostTensor::<i32, m![N / 256, U]>::from_vec(dst)
            .to_hbm(&mut dev.pdma)
            .await?;
        let signs = HostTensor::<f32, m![N / 256, U, Z]>::from_vec(signs)
            .to_hbm(&mut dev.pdma)
            .await?;
        let pattern = HostTensor::<f32, m![S]>::from_vec(pattern)
            .to_hbm(&mut dev.pdma)
            .await?;
        let rev_tiles = HbmScalar::<i32>::from_host(1, &mut dev.pdma).await?;
        launch(
            revive,
            (
                &mut dev, &mut state, &src, &dst, &signs, &pattern, &rev_tiles, &mut next, &mut cnt,
            ),
        )
        .await?;
        let split = next.to_host::<m![N, S]>(&mut dev.pdma).await?.into_vec();
        let split_counts = cnt.to_host::<m![N, Z]>(&mut dev.pdma).await?.into_vec();
        assert!((split_counts[0] - mass * 0.5).abs() < 1e-5);
        assert!((split_counts[Z::SIZE] - mass * 0.5).abs() < 1e-5);
        assert!((split[0] - expected * (1. - 1. / 128.)).abs() < 1e-3);
        assert!((split[S::SIZE] - expected * (1. + 1. / 128.)).abs() < 1e-3);
        println!(
            "PASS device donor split: paired reads before writes, counts halved, alternating perturbation"
        );

        let dim = 128;
        let data: Vec<f32> = (0..8193 * dim)
            .map(|_| rng.random_range(-1f32..1.))
            .collect();
        let params = crate::ivf::Params {
            emeans_epochs: 2,
            emeans_batch: 1024,
            ..Default::default()
        };
        let centers = train(
            &mut dev,
            Metric::L2,
            &data,
            dim,
            data[..N::SIZE * dim].to_vec(),
            &params,
            &mut rng,
        )
        .await?;
        assert_eq!(centers.len(), N::SIZE * dim);
        assert!(centers.iter().all(|x| x.is_finite()));
        assert!(centers.iter().map(|x| x * x).sum::<f32>() > 1.);
        println!("PASS complete device trainer: tail batches, revival, finalization");
        Ok(())
    }


    type CachedAssignArgs<'a, Q, K, N, S> = (
        &'a mut Device,
        &'a HbmTensor<bf16, Chip, m![B / Q, Q, K]>,
        &'a super::Centers<N, S>,
        &'a mut super::encode::PackedCenters<N, K>,
        &'a super::encode::Encoding<K>,
        &'a HbmTensor<i32, Chip, m![N]>,
        &'a HbmScalar<i32>,
        &'a HbmScalar<bool>,
        &'a HbmScalar<bool>,
        &'a mut super::encode::Keys<Q>,
    );

    async fn check_encoding<F, EQ: AxisName, EK: AxisName, EN: AxisName, ES: AxisName>(
        dev: &mut Device,
        kernel: F,
        family: &str,
        dim: usize,
        metric: Metric,
        scale: f32,
    ) -> eyre::Result<()>
    where
        F: Copy + for<'a> furiosa_opt_std::runtime::DeviceFn<CachedAssignArgs<'a, EQ, EK, EN, ES>, Output = ()>,
    {
        use super::augment_training;
        use super::encode::{encoding_templates, Keys, PackedCenters};
        let mut rng = SmallRng::seed_from_u64(2718);
        let values: Vec<f32> = (0..EN::SIZE * dim).map(|_| rng.random_range(-1f32..1.) * scale).collect();
        let mut source = vec![0f32; EN::SIZE * ES::SIZE];
        for j in 1..EN::SIZE {
            source[j * ES::SIZE..j * ES::SIZE + dim].copy_from_slice(&values[j * dim..(j + 1) * dim]);
            // Deliberately nonzero counts/padding: these must not enter the feature norm.
            source[j * ES::SIZE + ES::SIZE - 8..(j + 1) * ES::SIZE].fill(123.);
        }
        let mut centers = HostTensor::<f32, m![EN, ES]>::from_vec(source.clone()).to_hbm(&mut dev.pdma).await?;
        let mut packed = PackedCenters::<EN, EK>::alloc(dev)?;
        let encoding = HostTensor::<f32, m![P, EK]>::from_vec(encoding_templates::<EK>(dim, metric)).to_hbm(&mut dev.pdma).await?;
        let mut qb = vec![0u16; B::SIZE * EK::SIZE];
        for i in 0..16 {
            augment_training(&mut qb[i * EK::SIZE..(i + 1) * EK::SIZE],
                Some(&source[i * ES::SIZE..i * ES::SIZE + dim]), dim, false, metric);
        }
        let q = HostTensor::<bf16, m![B / EQ, EQ, EK]>::from_buf(bytemuck::cast_slice(&qb).to_vec()).to_hbm(&mut dev.pdma).await?;
        let ids = HostTensor::<i32, m![EN]>::from_vec(0..EN::SIZE as i32).to_hbm(&mut dev.pdma).await?;
        let valid = HbmScalar::from_host(16i32, &mut dev.pdma).await?;
        let mut refresh = HbmScalar::from_host(true, &mut dev.pdma).await?;
        let spherical = HbmScalar::from_host(metric == Metric::InnerProduct, &mut dev.pdma).await?;
        let mut keys = Keys::<EQ>::alloc(dev)?;
        launch(kernel, (&mut *dev, &q, &centers, &mut packed, &encoding, &ids, &valid, &refresh, &spherical, &mut keys)).await?;
        let got = packed.to_host::<m![EN, EK]>(&mut dev.pdma).await?.into_inner().into_buf();
        let bits: &[u16] = bytemuck::cast_slice(&got);
        for j in 0..EN::SIZE {
            let mut expected = vec![0u16; EK::SIZE];
            augment_training(&mut expected, Some(&source[j * ES::SIZE..j * ES::SIZE + dim]), dim, true, metric);
            let row = &bits[j * EK::SIZE..(j + 1) * EK::SIZE];
            let f = |x: u16| half::bf16::from_bits(x).to_f32();
            for d in 0..dim {
                if metric == Metric::L2 { assert_eq!(row[d], expected[d], "{} row {j} feature {d}", family); }
                else {
                    let (a, b) = (f(row[d]), f(expected[d]));
                    assert!((a-b).abs() <= b.abs() * 0.008 + 1e-7, "{} row {j} feature {d}: {a} != {b}", family);
                }
            }
            // Compare to the actual rounded-coordinate norm, not another two-BF16
            // encoding: different FP32 reduction orders can tip the residual over
            // its BF16 rounding boundary. Two nearest BF16 parts have <=2^-16
            // relative error before the small FP32 reduction error.
            let target: f64 = if metric == Metric::L2 {
                expected[..dim].iter().map(|&x| { let x = f(x) as f64; x*x }).sum()
            } else { 0.0 };
            let a = (f(row[dim]) + f(row[dim+1])) as f64;
            assert!((a-target).abs() <= target.abs() * 2e-5 + 1e-10, "{} row {j} augmented norm: {a} != {target}", family);
            assert_eq!(&row[dim+2..], &expected[dim+2..], "{} row {j} constants/padding", family);
        }
        let before = keys.to_host::<m![B / EQ, EQ]>(&mut dev.pdma).await?.into_vec();
        for i in 1..16 { assert_eq!((-before[i] & (EN::SIZE as i32 - 1)) as usize, i); }
        // Another piece of the same logical batch must keep the cached centers fixed,
        // even though update has already overwritten its FP32 means.
        HostTensor::<f32, m![EN, ES]>::from_vec(vec![0.5; EN::SIZE * ES::SIZE]).to_hbm(&mut dev.pdma).output(&mut centers).await?;
        HbmScalar::from_host(false, &mut dev.pdma).output(&mut refresh).await?;
        launch(kernel, (&mut *dev, &q, &centers, &mut packed, &encoding, &ids, &valid, &refresh, &spherical, &mut keys)).await?;
        let after = keys.to_host::<m![B / EQ, EQ]>(&mut dev.pdma).await?.into_vec();
        assert_eq!(&before[..16], &after[..16], "frozen logical-batch assignment");
        assert_eq!(got, packed.to_host::<m![EN, EK]>(&mut dev.pdma).await?.into_inner().into_buf());
        println!("PASS resident encoder {} dim {dim} {metric:?} scale {scale}: features, rounded-coordinate norm, padding, zero row, self-neighbors, frozen cache", family);
        Ok(())
    }

    async fn encoding_oracles(dev: &mut Device) -> eyre::Result<()> {
        check_encoding(dev, super::k160::assign_cached, "k160", 32, Metric::L2, 1.0f32).await?;
        check_encoding(dev, super::k160::assign_cached, "k160", 128, Metric::L2, 0.001f32).await?;
        check_encoding(dev, super::k160::assign_cached, "k160", 128, Metric::InnerProduct, 1.0f32).await?;
        check_encoding(dev, super::k128::assign_cached, "k128", 96, Metric::L2, 1.0f32).await?;
        check_encoding(dev, super::k128::assign_cached, "k128", 96, Metric::InnerProduct, 1.0f32).await?;
        check_encoding(dev, super::k992::assign_cached, "k992", 960, Metric::L2, 1.0f32).await?;
        check_encoding(dev, super::k1568::assign_cached, "k1568", 1536, Metric::InnerProduct, 1.0f32).await?;
        check_encoding(dev, super::k416::assign_cached, "k416", 384, Metric::InnerProduct, 1.0f32).await?;
        Ok(())
    }
}
