//! Brute-force scoring tile `S = Q' X'^T` (bf16 inputs, f32 scores).
//! L2 is folded into the GEMM by augmenting `x' = [x, hi(|x|^2), lo(|x|^2), 0..]` and
//! `q' = [-2q, 1, 1, 0..]`, so `q'.x' = |x|^2 - 2 q.x` (`|q|^2` doesn't change the ranking).
//! `K` is the augmented dim padded to a multiple of 32.
//!
//! Queries are stationary in TRF with one query per lane, so after contraction a packet holds
//! 8 queries' scores for one base row; reducing over rows keeps full 32-byte packets.

use furiosa_opt_std::prelude::*;

type ScanChip = m![1];
type ScanCluster<N> = m![N / 8192 % 2];
type ScanSlice<I, N> = m![I / 128, N / 256 % 32];
type ScanOutput<I, N> = HbmTensor<f32, ScanChip, m![N / 16384, N / 8192 % 2, I / 128, N / 256 % 32, I % 128]>;

fn scan_tile<I: AxisName, K: AxisName, N: AxisName>(
    device: &mut Device,
    q_trf: &TrfTensor<bf16, ScanChip, ScanCluster<N>, ScanSlice<I, N>, m![I % 8], m![I / 8 % 16, K]>,
    x: &HbmTensor<bf16, ScanChip, m![N, K]>,
    out: &mut ScanOutput<I, N>,
    t: usize,
) {
    let xt = x.view().tile::<m![N / 16384], 1, m![1 # (N / 16384), N % 16384, K]>(t);
    let xt: DmTensor<bf16, ScanChip, ScanCluster<N>, ScanSlice<I, N>, m![N % 256, K]> = xt.to_dm(&mut device.tdma);
    let m: DmTensor<f32, ScanChip, ScanCluster<N>, ScanSlice<I, N>, m![I % 128]> = device
        .main
        .begin(xt.view())
        .fetch::<m![I / 8 % 16, N % 256], m![K]>()
        .collect::<m![I / 8 % 16, N % 256, K / 16], m![K % 16]>()
        .contract_outer::<m![I / 8 % 16, N % 256, K / 32], m![K % 32], _, _, _>(q_trf)
        .contract_packet::<m![1]>()
        .contract_time::<m![I / 8 % 16, N % 256]>()
        .contract_lane::<m![I / 8 % 16, N % 256], m![I % 8]>(LaneMode::Interleaved)
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![I / 8 % 16, N % 256, I / 4 % 2], m![I % 4]>()
        .vector_intra_slice_reduce::<N, m![I / 8 % 16, I / 4 % 2], m![I % 4]>(IntraSliceReduceOpF32::Min)
        .vector_widen_concat::<m![I / 8 % 16], m![I % 8]>()
        .vector_final()
        .commit_trim::<m![I % 8]>()
        .commit();
    let o = out
        .view_mut()
        .tile::<m![N / 16384], 1, m![1 #{!} (N / 16384), N / 8192 % 2, I / 128, N / 256 % 32, I % 128]>(t);
    m.view().to_hbm_view(&mut device.tdma, o);
}

/// Brute-force scan of `N` base rows (augmented to `K`, `N = 16384 * tiles`, `tiles` even) against `I`
/// queries, emitting per query the min score of each group of 256 consecutive rows. Each slice scans one
/// group per tile and reduces it in-slice rather than with a partial inter-slice reduce.
/// 128 queries per slice keep the TRF half full and replicate each base tile 8x; two tiles per
/// iteration let one tile's load overlap the other's compute.
/// Output: `[N / 8192, I / 128, N / 256 % 32, I % 128]`.
fn scan_groups<I: AxisName, K: AxisName, N: AxisName>(
    device: &mut Device,
    q: &HbmTensor<bf16, ScanChip, m![I, K]>,
    x: &HbmTensor<bf16, ScanChip, m![N, K]>,
) -> ScanOutput<I, N> {
    const { assert!(I::SIZE == 1024 && K::SIZE % 32 == 0 && N::SIZE % 32768 == 0); }
    let q: DmTensor<bf16, ScanChip, ScanCluster<N>, ScanSlice<I, N>, m![I % 128, K]> = q.to_dm(&mut device.tdma);
    let q_trf: TrfTensor<bf16, ScanChip, ScanCluster<N>, ScanSlice<I, N>, m![I % 8], m![I / 8 % 16, K]> = device
        .sub
        .begin(q.view())
        .fetch::<m![I % 8, I / 8 % 16], m![K]>()
        .collect::<m![I % 8, I / 8 % 16, K / 16], m![K % 16]>()
        .to_trf();

    let mut out = ScanOutput::<I, N>::new();
    for p in 0..N::SIZE / 32768 {
        scan_tile(device, &q_trf, x, &mut out, 2 * p);
        scan_tile(device, &q_trf, x, &mut out, 2 * p + 1);
    }
    out
}

pub mod scan32k {
    use super::*;

    axes![I = 1024, K = 160, N = 32768];
    pub type Chip = ScanChip;
    pub type Out = ScanOutput<I, N>;
    pub const GROUP: usize = 256;

    #[device(chip = 1)]
    pub fn scan(device: &mut Device, q: &HbmTensor<bf16, Chip, m![I, K]>, x: &HbmTensor<bf16, Chip, m![N, K]>) -> Out {
        scan_groups(device, q, x)
    }
}

pub mod group_min_bf16_k160_n1015808 {
    use super::*;

    axes![I = 1024, K = 160, N = 1015808];
    pub type Chip = ScanChip;
    pub type Out = ScanOutput<I, N>;
    pub const GROUP: usize = 256;

    #[device(chip = 1)]
    pub fn scan(device: &mut Device, q: &HbmTensor<bf16, Chip, m![I, K]>, x: &HbmTensor<bf16, Chip, m![N, K]>) -> Out {
        scan_groups(device, q, x)
    }
}

type ScoreCluster<N, const CLUSTER_ROWS: usize> = m![N / { CLUSTER_ROWS } % 2];
type ScoreSlice<I, N, const QUERIES: usize, const ROWS: usize, const PARTITIONS: usize> =
    m![I / { QUERIES }, N / { ROWS } % { PARTITIONS }];
type ScoreQueries<D, I, K, Cluster, Slice, const PACKETS: usize> =
    TrfTensor<D, m![1], Cluster, Slice, m![I % 8], m![I / 8 % { PACKETS }, K]>;
type ScoreOutput<
    I,
    N,
    const QUERIES: usize,
    const PACKETS: usize,
    const PARTITIONS: usize,
    const ROWS: usize,
    const CLUSTER_ROWS: usize,
    const TILE_ROWS: usize,
> = HbmTensor<f32, m![1], m![N / { TILE_ROWS }, N / { CLUSTER_ROWS } % 2, I / { QUERIES }, N / { ROWS } % { PARTITIONS }, I / 8 % { PACKETS }, N % { ROWS }, I % 8]>;

fn score_tile<
    I: AxisName,
    K: AxisName,
    N: AxisName,
    const QUERIES: usize,
    const PACKETS: usize,
    const PARTITIONS: usize,
    const ROWS: usize,
    const CLUSTER_ROWS: usize,
    const TILE_ROWS: usize,
>(
    device: &mut Device,
    queries: &ScoreQueries<bf16, I, K, ScoreCluster<N, CLUSTER_ROWS>, ScoreSlice<I, N, QUERIES, ROWS, PARTITIONS>, PACKETS>,
    base: &HbmTensor<bf16, m![1], m![N, K]>,
    out: &mut ScoreOutput<I, N, QUERIES, PACKETS, PARTITIONS, ROWS, CLUSTER_ROWS, TILE_ROWS>,
    t: usize,
) {
    let xt: DmTensor<bf16, m![1], ScoreCluster<N, CLUSTER_ROWS>, ScoreSlice<I, N, QUERIES, ROWS, PARTITIONS>, m![N % { ROWS }, K]> =
        base.view().tile::<m![N / { TILE_ROWS }], 1, m![1 # (N / { TILE_ROWS }), N % { TILE_ROWS }, K]>(t).to_dm(&mut device.tdma);
    let s: DmTensor<f32, m![1], ScoreCluster<N, CLUSTER_ROWS>, ScoreSlice<I, N, QUERIES, ROWS, PARTITIONS>, m![I / 8 % { PACKETS }, N % { ROWS }, I % 8]> = device
        .main
        .begin(xt.view())
        .fetch::<m![I / 8 % { PACKETS }, N % { ROWS }], m![K]>()
        .collect::<m![I / 8 % { PACKETS }, N % { ROWS }, K / 16], m![K % 16]>()
        .contract_outer::<m![I / 8 % { PACKETS }, N % { ROWS }, K / 32], m![K % 32], _, _, _>(queries)
        .contract_packet::<m![1]>()
        .contract_time::<m![I / 8 % { PACKETS }, N % { ROWS }]>()
        .contract_lane::<m![I / 8 % { PACKETS }, N % { ROWS }], m![I % 8]>(LaneMode::Interleaved)
        .commit_trim::<m![I % 8]>()
        .commit();
    let o = out
        .view_mut()
        .tile::<m![N / { TILE_ROWS }], 1, m![1 #{!} (N / { TILE_ROWS }), N / { CLUSTER_ROWS } % 2, I / { QUERIES }, N / { ROWS } % { PARTITIONS }, I / 8 % { PACKETS }, N % { ROWS }, I % 8]>(t);
    s.view().to_hbm_view(&mut device.tdma, o);
}

/// Full score matrix of `I` queries against `N` rows (k-means assignment and coarse IVF probing).
/// Each slice holds a group of queries in TRF and streams a partition of each centroid tile.
/// Query packets have eight lanes. A centroid tile spans two clusters, with each cluster
/// holding one partition per slice for each query group. The kernel processes tiles in pairs.
/// The output is indexed by tile, cluster, query group, centroid partition, query packet,
/// centroid within the slice, then query lane. `at` translates a query and centroid to that layout.
fn score_matrix<
    I: AxisName,
    K: AxisName,
    N: AxisName,
    const QUERIES: usize,
    const PACKETS: usize,
    const PARTITIONS: usize,
    const ROWS: usize,
    const CLUSTER_ROWS: usize,
    const TILE_ROWS: usize,
>(
    device: &mut Device,
    q: &HbmTensor<bf16, m![1], m![I, K]>,
    x: &HbmTensor<bf16, m![1], m![N, K]>,
) -> ScoreOutput<I, N, QUERIES, PACKETS, PARTITIONS, ROWS, CLUSTER_ROWS, TILE_ROWS> {
    const {
        assert!(N::SIZE % (2 * TILE_ROWS) == 0);
        assert!(TILE_ROWS == 2 * CLUSTER_ROWS && CLUSTER_ROWS == PARTITIONS * ROWS);
        assert!(QUERIES == 8 * PACKETS);
        assert!(K::SIZE % 32 == 0);
    }
    let q: DmTensor<bf16, m![1], ScoreCluster<N, CLUSTER_ROWS>, ScoreSlice<I, N, QUERIES, ROWS, PARTITIONS>, m![I % { QUERIES }, K]> = q.to_dm(&mut device.tdma);
    let q_trf: ScoreQueries<bf16, I, K, ScoreCluster<N, CLUSTER_ROWS>, ScoreSlice<I, N, QUERIES, ROWS, PARTITIONS>, PACKETS> = device
        .sub
        .begin(q.view())
        .fetch::<m![I % 8, I / 8 % { PACKETS }], m![K]>()
        .collect::<m![I % 8, I / 8 % { PACKETS }, K / 16], m![K % 16]>()
        .to_trf();
    let mut out = ScoreOutput::new();
    for p in 0..N::SIZE / TILE_ROWS / 2 {
        score_tile(device, &q_trf, x, &mut out, 2 * p);
        score_tile(device, &q_trf, x, &mut out, 2 * p + 1);
    }
    out
}

macro_rules! coarse_kernel {
    (
        $name:ident,
        queries = $queries:literal,
        width = $width:literal,
        centroids = $centroids:literal,
        slice_queries = $slice_queries:literal,
        partitions = $partitions:literal,
        slice_rows = $slice_rows:literal
    ) => {
        pub mod $name {
            use furiosa_opt_std::prelude::*;

            axes![I = $queries, K = $width, N = $centroids];

            const SLICE_PACKETS: usize = $slice_queries / 8;
            const CLUSTER_ROWS: usize = $partitions * $slice_rows;
            const TILE_ROWS: usize = 2 * CLUSTER_ROWS;

            pub type Chip = m![1];
            pub type Out = super::ScoreOutput<
                I,
                N,
                $slice_queries,
                SLICE_PACKETS,
                $partitions,
                $slice_rows,
                CLUSTER_ROWS,
                TILE_ROWS,
            >;

            /// Index of `(query, row)` in [`Out`].
            pub fn at(i: usize, n: usize) -> usize {
                (((((n / TILE_ROWS * 2 + n / CLUSTER_ROWS % 2) * ($queries / $slice_queries)
                    + i / $slice_queries)
                    * $partitions
                    + n / $slice_rows % $partitions)
                    * SLICE_PACKETS
                    + i / 8 % SLICE_PACKETS)
                    * $slice_rows
                    + n % $slice_rows)
                    * 8
                    + i % 8
            }

            #[device(chip = 1)]
            pub fn score(
                device: &mut Device,
                q: &HbmTensor<bf16, Chip, m![I, K]>,
                x: &HbmTensor<bf16, Chip, m![N, K]>,
            ) -> Out {
                super::score_matrix::<
                    I,
                    K,
                    N,
                    $slice_queries,
                    SLICE_PACKETS,
                    $partitions,
                    $slice_rows,
                    CLUSTER_ROWS,
                    TILE_ROWS,
                >(device, q, x)
            }
        }
    };
}

coarse_kernel!(
    scores_bf16_k128_q1024,
    queries = 1024,
    width = 128,
    centroids = 4096,
    slice_queries = 128,
    partitions = 32,
    slice_rows = 32
);
coarse_kernel!(
    scores_bf16_k160_q1024,
    queries = 1024,
    width = 160,
    centroids = 4096,
    slice_queries = 128,
    partitions = 32,
    slice_rows = 32
);
coarse_kernel!(
    scores_bf16_k416_q1024,
    queries = 1024,
    width = 416,
    centroids = 4096,
    slice_queries = 16,
    partitions = 4,
    slice_rows = 64
);
coarse_kernel!(
    scores_bf16_k992_q1024,
    queries = 1024,
    width = 992,
    centroids = 4096,
    slice_queries = 16,
    partitions = 4,
    slice_rows = 64
);
coarse_kernel!(
    scores_bf16_k1568_q1024,
    queries = 1024,
    width = 1568,
    centroids = 4096,
    slice_queries = 16,
    partitions = 4,
    slice_rows = 32
);

type CoarseKeys<I, N, Cluster, Slice, const PACKETS: usize, const ROWS: usize, const TILE_ROWS: usize> =
    DmTensor<i32, m![1], Cluster, Slice, m![I / 8 % { PACKETS }, N / { TILE_ROWS }, N % { ROWS }, I % 8]>;
type CoarseRanks<I, KT, Cluster, Slice, const PACKETS: usize> =
    DmTensor<i32, m![1], Cluster, Slice, m![KT, I / 8 % { PACKETS }, I % 8]>;

/// Ranks each centroid partition's encoded keys independently.
fn rank_coarse<
    I: AxisName, N: AxisName, KT: AxisName, Cluster: M, Slice: M,
    const PACKETS: usize, const ROWS: usize, const TILE_ROWS: usize,
>(
    device: &mut Device,
    keys: &CoarseKeys<I, N, Cluster, Slice, PACKETS, ROWS, TILE_ROWS>,
) -> CoarseRanks<I, KT, Cluster, Slice, PACKETS> {
    let mut ranks = CoarseRanks::<I, KT, Cluster, Slice, PACKETS>::new();
    device
        .main
        .begin(keys.view())
        .fetch::<m![I / 8 % { PACKETS }, N / { TILE_ROWS }, N % { ROWS }], m![I % 8]>()
        .collect::<m![I / 8 % { PACKETS }, N / { TILE_ROWS }, N % { ROWS }], m![I % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp_with_mode(FxpBinaryOp::SubFxpSat, BinaryArgMode::Mode10, 0)
        .vector_narrow_split::<m![I / 8 % { PACKETS }, N / { TILE_ROWS }, N % { ROWS }, I / 4 % 2], m![I % 4]>()
        .vector_intra_slice_reduce::<N, m![I / 8 % { PACKETS }, I / 4 % 2], m![I % 4]>(IntraSliceReduceOpI32::Min)
        .vector_widen_concat::<m![I / 8 % { PACKETS }], m![I % 8]>()
        .vector_final()
        .commit_trim::<m![I % 8]>()
        .commit_view(ranks.view_mut().tile::<m![KT], 1, m![1 #{!} KT, I / 8 % { PACKETS }, I % 8]>(0));
    for k in 0..KT::SIZE - 1 {
        let prev: VrfTensor<i32, m![1], Cluster, Slice, m![I / 8 % { PACKETS }, I % 8]> = device
            .sub
            .begin(ranks.view().tile::<m![KT], 1, m![1 # KT, I / 8 % { PACKETS }, I % 8]>(k))
            .fetch::<m![I / 8 % { PACKETS }], m![I % 8]>()
            .collect::<m![I / 8 % { PACKETS }], m![I % 8]>()
            .to_vrf();
        device
            .main
            .begin(keys.view())
            .fetch::<m![I / 8 % { PACKETS }, N / { TILE_ROWS }, N % { ROWS }], m![I % 8]>()
            .collect::<m![I / 8 % { PACKETS }, N / { TILE_ROWS }, N % { ROWS }], m![I % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_stash()
            .vector_fxp(FxpBinaryOp::AddFxp, &prev)
            .vector_fxp(FxpBinaryOp::ArithRightShift, 31)
            .vector_fxp(FxpBinaryOp::MulInt, Stash)
            .vector_narrow_split::<m![I / 8 % { PACKETS }, N / { TILE_ROWS }, N % { ROWS }, I / 4 % 2], m![I % 4]>()
            .vector_intra_slice_reduce::<N, m![I / 8 % { PACKETS }, I / 4 % 2], m![I % 4]>(IntraSliceReduceOpI32::Min)
            .vector_widen_concat::<m![I / 8 % { PACKETS }], m![I % 8]>()
            .vector_final()
            .commit_trim::<m![I % 8]>()
            .commit_view(ranks.view_mut().tile::<m![KT], 1, m![1 #{!} KT, I / 8 % { PACKETS }, I % 8]>(k + 1));
    }
    ranks
}

type ProbeOutput<
    I,
    N,
    KT,
    const QUERIES: usize,
    const PACKETS: usize,
    const PARTITIONS: usize,
    const ROWS: usize,
    const CLUSTER_ROWS: usize,
> = HbmTensor<
    i32,
    m![1],
    m![
        N / { CLUSTER_ROWS } % 2,
        I / { QUERIES },
        N / { ROWS } % { PARTITIONS },
        KT,
        I / 8 % { PACKETS },
        I % 8
    ],
>;

trait CoarseCodec {
    type Scalar: MaterializableScalar;
    const K_ALIGN: usize;

    fn load_queries<
        I: AxisName,
        K: AxisName,
        Cluster: M,
        Slice: M,
        const QUERIES: usize,
        const PACKETS: usize,
    >(
        device: &mut Device,
        q: &DmTensor<Self::Scalar, m![1], Cluster, Slice, m![I % { QUERIES }, K]>,
    ) -> ScoreQueries<Self::Scalar, I, K, Cluster, Slice, PACKETS>;

    fn score_tile<
        I: AxisName,
        K: AxisName,
        N: AxisName,
        Cluster: M,
        Slice: M,
        const PACKETS: usize,
        const ROWS: usize,
        const TILE_ROWS: usize,
    >(
        device: &mut Device,
        xt: &DmTensor<Self::Scalar, m![1], Cluster, Slice, m![N % { ROWS }, K]>,
        q_trf: &ScoreQueries<Self::Scalar, I, K, Cluster, Slice, PACKETS>,
        aux_vrf: &VrfTensor<i32, m![1], Cluster, Slice, m![N % { ROWS }]>,
        keys: &mut CoarseKeys<I, N, Cluster, Slice, PACKETS, ROWS, TILE_ROWS>,
        t: usize,
    );
}

struct CoarseBf16;

impl CoarseCodec for CoarseBf16 {
    type Scalar = bf16;
    const K_ALIGN: usize = 32;

    fn load_queries<
        I: AxisName,
        K: AxisName,
        Cluster: M,
        Slice: M,
        const QUERIES: usize,
        const PACKETS: usize,
    >(
        device: &mut Device,
        q: &DmTensor<bf16, m![1], Cluster, Slice, m![I % { QUERIES }, K]>,
    ) -> ScoreQueries<bf16, I, K, Cluster, Slice, PACKETS> {
        device
            .sub
            .begin(q.view())
            .fetch::<m![I % 8, I / 8 % { PACKETS }], m![K]>()
            .collect::<m![I % 8, I / 8 % { PACKETS }, K / 16], m![K % 16]>()
            .to_trf()
    }

    fn score_tile<
        I: AxisName,
        K: AxisName,
        N: AxisName,
        Cluster: M,
        Slice: M,
        const PACKETS: usize,
        const ROWS: usize,
        const TILE_ROWS: usize,
    >(
        device: &mut Device,
        xt: &DmTensor<bf16, m![1], Cluster, Slice, m![N % { ROWS }, K]>,
        q_trf: &ScoreQueries<bf16, I, K, Cluster, Slice, PACKETS>,
        id_vrf: &VrfTensor<i32, m![1], Cluster, Slice, m![N % { ROWS }]>,
        keys: &mut CoarseKeys<I, N, Cluster, Slice, PACKETS, ROWS, TILE_ROWS>,
        t: usize,
    ) {
        device
            .main
            .begin(xt.view())
            .fetch::<m![I / 8 % { PACKETS }, N % { ROWS }], m![K]>()
            .collect::<m![I / 8 % { PACKETS }, N % { ROWS }, K / 16], m![K % 16]>()
            .contract_outer::<m![I / 8 % { PACKETS }, N % { ROWS }, K / 32], m![K % 32], _, _, _>(q_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![I / 8 % { PACKETS }, N % { ROWS }]>()
            .contract_lane::<m![I / 8 % { PACKETS }, N % { ROWS }], m![I % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_reinterpret::<i32>()
            .vector_stash()
            .vector_logic(LogicBinaryOpI32::ArithRightShift, 31)
            .vector_logic(LogicBinaryOpI32::BitAnd, i32::MAX)
            .vector_logic(LogicBinaryOpI32::BitXor, Stash)
            .vector_fxp(FxpBinaryOp::ArithRightShift, 13)
            .vector_fxp_with_mode(FxpBinaryOp::SubFxp, BinaryArgMode::Mode10, 1 << 18)
            .vector_fxp(FxpBinaryOp::LeftShift, 12)
            .vector_clip(ClipBinaryOpI32::AddFxp, id_vrf)
            .vector_final()
            .commit_trim::<m![I % 8]>()
            .commit_view(keys.view_mut().tile::<m![N / { TILE_ROWS }], 1, m![I / 8 % { PACKETS }, 1 #{!} (N / { TILE_ROWS }), N % { ROWS }, I % 8]>(t));
    }
}

struct CoarseI8<const SHIFT: i32>;

impl<const SHIFT: i32> CoarseCodec for CoarseI8<SHIFT> {
    type Scalar = i8;
    const K_ALIGN: usize = 64;

    fn load_queries<
        I: AxisName,
        K: AxisName,
        Cluster: M,
        Slice: M,
        const QUERIES: usize,
        const PACKETS: usize,
    >(
        device: &mut Device,
        q: &DmTensor<i8, m![1], Cluster, Slice, m![I % { QUERIES }, K]>,
    ) -> ScoreQueries<i8, I, K, Cluster, Slice, PACKETS> {
        device
            .sub
            .begin(q.view())
            .fetch::<m![I % 8, I / 8 % { PACKETS }], m![K]>()
            .fetch_cast::<i8>()
            .collect::<m![I % 8, I / 8 % { PACKETS }, K / 32], m![K % 32]>()
            .to_trf()
    }

    fn score_tile<
        I: AxisName,
        K: AxisName,
        N: AxisName,
        Cluster: M,
        Slice: M,
        const PACKETS: usize,
        const ROWS: usize,
        const TILE_ROWS: usize,
    >(
        device: &mut Device,
        xt: &DmTensor<i8, m![1], Cluster, Slice, m![N % { ROWS }, K]>,
        q_trf: &ScoreQueries<i8, I, K, Cluster, Slice, PACKETS>,
        cn_vrf: &VrfTensor<i32, m![1], Cluster, Slice, m![N % { ROWS }]>,
        keys: &mut CoarseKeys<I, N, Cluster, Slice, PACKETS, ROWS, TILE_ROWS>,
        t: usize,
    ) {
        device
            .main
            .begin(xt.view())
            .fetch::<m![I / 8 % { PACKETS }, N % { ROWS }], m![K]>()
            .fetch_cast::<i8>()
            .collect::<m![I / 8 % { PACKETS }, N % { ROWS }, K / 32], m![K % 32]>()
            .contract_outer::<m![I / 8 % { PACKETS }, N % { ROWS }, K / 64], m![K % 64], _, _, _>(q_trf)
            .contract_packet::<m![1]>()
            .contract_time::<m![I / 8 % { PACKETS }, N % { ROWS }]>()
            .contract_lane::<m![I / 8 % { PACKETS }, N % { ROWS }], m![I % 8]>(LaneMode::Interleaved)
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::ArithRightShift, SHIFT)
            .vector_fxp(FxpBinaryOp::LeftShiftSat, 12)
            .vector_fxp(FxpBinaryOp::SubFxpSat, cn_vrf)
            .vector_final()
            .commit_trim::<m![I % 8]>()
            .commit_view(keys.view_mut().tile::<m![N / { TILE_ROWS }], 1, m![I / 8 % { PACKETS }, 1 #{!} (N / { TILE_ROWS }), N % { ROWS }, I % 8]>(t));
    }
}

fn probe_tile<
    C: CoarseCodec,
    I: AxisName,
    K: AxisName,
    N: AxisName,
    Cluster: M,
    Slice: M,
    const PACKETS: usize,
    const ROWS: usize,
    const TILE_ROWS: usize,
>(
    device: &mut Device,
    q_trf: &ScoreQueries<C::Scalar, I, K, Cluster, Slice, PACKETS>,
    x: &HbmTensor<C::Scalar, m![1], m![N, K]>,
    aux: &DmTensor<i32, m![1], Cluster, Slice, m![N / { TILE_ROWS }, N % { ROWS }]>,
    keys: &mut CoarseKeys<I, N, Cluster, Slice, PACKETS, ROWS, TILE_ROWS>,
    t: usize,
) {
    let xt: DmTensor<C::Scalar, m![1], Cluster, Slice, m![N % { ROWS }, K]> = x
        .view()
        .tile::<m![N / { TILE_ROWS }], 1, m![1 # (N / { TILE_ROWS }), N % { TILE_ROWS }, K]>(t)
        .to_dm(&mut device.tdma);
    let aux_vrf: VrfTensor<i32, m![1], Cluster, Slice, m![N % { ROWS }]> = device
        .sub
        .begin(
            aux.view()
                .tile::<m![N / { TILE_ROWS }], 1, m![1 # (N / { TILE_ROWS }), N % { ROWS }]>(t),
        )
        .fetch::<m![N % { ROWS } / 8], m![N % 8]>()
        .collect::<m![N % { ROWS } / 8], m![N % 8]>()
        .to_vrf();
    C::score_tile::<I, K, N, Cluster, Slice, PACKETS, ROWS, TILE_ROWS>(
        device,
        &xt,
        q_trf,
        &aux_vrf,
        keys,
        t,
    );
}

fn probe<
    C: CoarseCodec,
    I: AxisName,
    K: AxisName,
    N: AxisName,
    KT: AxisName,
    const QUERIES: usize,
    const PACKETS: usize,
    const PARTITIONS: usize,
    const ROWS: usize,
    const CLUSTER_ROWS: usize,
    const TILE_ROWS: usize,
>(
    device: &mut Device,
    q: &HbmTensor<C::Scalar, m![1], m![I, K]>,
    x: &HbmTensor<C::Scalar, m![1], m![N, K]>,
    aux: &HbmTensor<i32, m![1], m![N]>,
) -> ProbeOutput<I, N, KT, QUERIES, PACKETS, PARTITIONS, ROWS, CLUSTER_ROWS> {
    const {
        assert!(N::SIZE % (2 * TILE_ROWS) == 0);
        assert!(TILE_ROWS == 2 * CLUSTER_ROWS && CLUSTER_ROWS == PARTITIONS * ROWS);
        assert!(QUERIES == 8 * PACKETS);
        assert!(K::SIZE % C::K_ALIGN == 0);
        assert!(N::SIZE <= 4096);
    }
    let q: DmTensor<
        C::Scalar,
        m![1],
        ScoreCluster<N, CLUSTER_ROWS>,
        ScoreSlice<I, N, QUERIES, ROWS, PARTITIONS>,
        m![I % { QUERIES }, K],
    > = q.to_dm(&mut device.tdma);
    let q_trf = C::load_queries::<
        I,
        K,
        ScoreCluster<N, CLUSTER_ROWS>,
        ScoreSlice<I, N, QUERIES, ROWS, PARTITIONS>,
        QUERIES,
        PACKETS,
    >(device, &q);
    let aux: DmTensor<
        i32,
        m![1],
        ScoreCluster<N, CLUSTER_ROWS>,
        ScoreSlice<I, N, QUERIES, ROWS, PARTITIONS>,
        m![N / { TILE_ROWS }, N % { ROWS }],
    > = aux.to_dm(&mut device.tdma);
    let mut keys = CoarseKeys::<
        I,
        N,
        ScoreCluster<N, CLUSTER_ROWS>,
        ScoreSlice<I, N, QUERIES, ROWS, PARTITIONS>,
        PACKETS,
        ROWS,
        TILE_ROWS,
    >::new();
    for p in 0..N::SIZE / TILE_ROWS / 2 {
        probe_tile::<C, I, K, N, _, _, PACKETS, ROWS, TILE_ROWS>(
            device,
            &q_trf,
            x,
            &aux,
            &mut keys,
            2 * p,
        );
        probe_tile::<C, I, K, N, _, _, PACKETS, ROWS, TILE_ROWS>(
            device,
            &q_trf,
            x,
            &aux,
            &mut keys,
            2 * p + 1,
        );
    }
    rank_coarse::<
        I,
        N,
        KT,
        ScoreCluster<N, CLUSTER_ROWS>,
        ScoreSlice<I, N, QUERIES, ROWS, PARTITIONS>,
        PACKETS,
        ROWS,
        TILE_ROWS,
    >(device, &keys)
    .to_hbm(&mut device.tdma)
}

#[inline]
const fn probe_at(
    queries: usize,
    slice_queries: usize,
    partitions: usize,
    partition_topk: usize,
    i: usize,
    part: usize,
    k: usize,
) -> usize {
    let slice_packets = slice_queries / 8;
    ((((part / partitions * (queries / slice_queries) + i / slice_queries) * partitions
        + part % partitions)
        * partition_topk
        + k)
        * slice_packets
        + i / 8 % slice_packets)
        * 8
        + i % 8
}

/// Coarse probe with on-device selection: `coarse_kernel!`'s scores (non-negative distances with the
/// augmentation of `host::augment_row`) become keys `((2^18 - (bits >> 13)) << 12) + list`, where a
/// non-negative f32's bit pattern sorts like its value. For each query, every centroid partition
/// returns its best `KT` lists as negated keys. The host merges the partitions across both clusters.
macro_rules! coarse_topk_kernel {
    (
        $name:ident,
        queries = $queries:literal,
        width = $width:literal,
        centroids = $centroids:literal,
        slice_queries = $slice_queries:literal,
        partitions = $partitions:literal,
        slice_rows = $slice_rows:literal,
        partition_topk = $partition_topk:literal
    ) => {
        coarse_topk_kernel!(
            @body $name,
            $queries, $width, $centroids,
            $slice_queries, $partitions, $slice_rows, $partition_topk,
            [all()]
        );
    };
    (
        $name:ident,
        queries = $queries:literal,
        width = $width:literal,
        centroids = $centroids:literal,
        slice_queries = $slice_queries:literal,
        partitions = $partitions:literal,
        slice_rows = $slice_rows:literal,
        partition_topk = $partition_topk:literal,
        test_only_entry
    ) => {
        coarse_topk_kernel!(
            @body $name,
            $queries, $width, $centroids,
            $slice_queries, $partitions, $slice_rows, $partition_topk,
            [test]
        );
    };
    (
        $name:ident,
        queries = $queries:literal,
        width = $width:literal,
        centroids = $centroids:literal,
        slice_queries = $slice_queries:literal,
        partitions = $partitions:literal,
        slice_rows = $slice_rows:literal,
        partition_topk = $partition_topk:literal,
        composable_only
    ) => {
        coarse_topk_kernel!(
            @body $name,
            $queries, $width, $centroids,
            $slice_queries, $partitions, $slice_rows, $partition_topk,
            [any()]
        );
    };
    (
        @body $name:ident,
        $queries:literal, $width:literal, $centroids:literal,
        $slice_queries:literal, $partitions:literal, $slice_rows:literal, $partition_topk:literal,
        [$($entry_cfg:tt)*]
    ) => {
        pub mod $name {
            use furiosa_opt_std::prelude::*;

            axes![I = $queries, K = $width, N = $centroids, KT = $partition_topk];

            const SLICE_PACKETS: usize = $slice_queries / 8;
            const CLUSTER_ROWS: usize = $partitions * $slice_rows;
            const TILE_ROWS: usize = 2 * CLUSTER_ROWS;

            pub type Chip = m![1];
            pub type Out = super::ProbeOutput<
                I,
                N,
                KT,
                $slice_queries,
                SLICE_PACKETS,
                $partitions,
                $slice_rows,
                CLUSTER_ROWS,
            >;
            /// Centroid partitions per query across both clusters and keys per partition.
            pub const PARTS: usize = 2 * $partitions;
            pub const KEYS: usize = $partition_topk;

            /// Index of key `k` of partition `part` in cluster-major order of query `i` in [`Out`].
            pub fn at(i: usize, part: usize, k: usize) -> usize {
                super::probe_at($queries, $slice_queries, $partitions, $partition_topk, i, part, k)
            }

            #[cfg($($entry_cfg)*)]
            #[device(chip = 1)]
            pub fn score(
                device: &mut Device,
                q: &HbmTensor<bf16, Chip, m![I, K]>,
                x: &HbmTensor<bf16, Chip, m![N, K]>,
                ids: &HbmTensor<i32, Chip, m![N]>,
            ) -> Out {
                forward(device, q, x, ids)
            }

            /// Composable device operation: training loops call this within one launch.
            pub fn forward(
                device: &mut Device,
                q: &HbmTensor<bf16, Chip, m![I, K]>,
                x: &HbmTensor<bf16, Chip, m![N, K]>,
                ids: &HbmTensor<i32, Chip, m![N]>,
            ) -> Out {
                super::probe::<
                    super::CoarseBf16,
                    I,
                    K,
                    N,
                    KT,
                    $slice_queries,
                    SLICE_PACKETS,
                    $partitions,
                    $slice_rows,
                    CLUSTER_ROWS,
                    TILE_ROWS,
                >(device, q, x, ids)
            }
        }
    };
}

// 256 groups of 16 queries use all slices in each cluster. Each slice ranks its cluster's 2048 lists.
coarse_topk_kernel!(
    probe_bf16_k160_q4096,
    queries = 4096,
    width = 160,
    centroids = 4096,
    slice_queries = 16,
    partitions = 1,
    slice_rows = 128,
    partition_topk = 32
);
coarse_topk_kernel!(
    probe_bf16_k128_q1024,
    queries = 1024,
    width = 128,
    centroids = 4096,
    slice_queries = 16,
    partitions = 4,
    slice_rows = 128,
    partition_topk = 32
);
coarse_topk_kernel!(
    probe_bf16_k992_q1024,
    queries = 1024,
    width = 992,
    centroids = 4096,
    slice_queries = 16,
    partitions = 4,
    slice_rows = 64,
    partition_topk = 32
);
coarse_topk_kernel!(
    probe_bf16_k1568_q1024,
    queries = 1024,
    width = 1568,
    centroids = 4096,
    slice_queries = 16,
    partitions = 4,
    slice_rows = 32,
    partition_topk = 32
);
// Groups of 32 queries halve centroid replication compared with groups of 16.
coarse_topk_kernel!(
    probe_bf16_k992_q4096,
    queries = 4096,
    width = 992,
    centroids = 4096,
    slice_queries = 32,
    partitions = 2,
    slice_rows = 64,
    partition_topk = 32
);
coarse_topk_kernel!(
    probe_bf16_k416_q1024,
    queries = 1024,
    width = 416,
    centroids = 4096,
    slice_queries = 16,
    partitions = 4,
    slice_rows = 64,
    partition_topk = 32
);
// Small batches: 4 query groups x 64 partitions of 32 lists per cluster, all ranked.
coarse_topk_kernel!(
    probe_bf16_k160_q64,
    queries = 64,
    width = 160,
    centroids = 4096,
    slice_queries = 16,
    partitions = 64,
    slice_rows = 16,
    partition_topk = 32
);
coarse_topk_kernel!(
    probe_bf16_k128_q64,
    queries = 64,
    width = 128,
    centroids = 4096,
    slice_queries = 16,
    partitions = 64,
    slice_rows = 16,
    partition_topk = 32
);
coarse_topk_kernel!(
    probe_bf16_k992_q64,
    queries = 64,
    width = 992,
    centroids = 4096,
    slice_queries = 16,
    partitions = 64,
    slice_rows = 16,
    partition_topk = 32
);
coarse_topk_kernel!(
    probe_bf16_k1568_q64,
    queries = 64,
    width = 1568,
    centroids = 4096,
    slice_queries = 16,
    partitions = 64,
    slice_rows = 16,
    partition_topk = 32
);

/// [`coarse_topk_kernel!`] on 8-bit codes: the queries are the scan's i8 table, centroids are i8 codes of
/// the same quantization. The host packs each centroid's norm term and list ID into `cn`.
/// The kernel forms keys from the dot product, shifted by `shift`, and `cn`.
/// The output uses the same layout as the BF16 top-k probe.
macro_rules! coarse_q8_kernel {
    (
        $name:ident,
        queries = $queries:literal,
        width = $width:literal,
        centroids = $centroids:literal,
        slice_queries = $slice_queries:literal,
        partitions = $partitions:literal,
        slice_rows = $slice_rows:literal,
        partition_topk = $partition_topk:literal,
        shift = $shift:literal
    ) => {
        pub mod $name {
            use furiosa_opt_std::prelude::*;

            axes![I = $queries, K = $width, N = $centroids, KT = $partition_topk];

            const SLICE_PACKETS: usize = $slice_queries / 8;
            const CLUSTER_ROWS: usize = $partitions * $slice_rows;
            const TILE_ROWS: usize = 2 * CLUSTER_ROWS;

            pub type Chip = m![1];
            pub type Out = super::ProbeOutput<
                I,
                N,
                KT,
                $slice_queries,
                SLICE_PACKETS,
                $partitions,
                $slice_rows,
                CLUSTER_ROWS,
            >;
            pub const PARTS: usize = 2 * $partitions;
            pub const KEYS: usize = $partition_topk;
            pub const RS: u32 = $shift;

            pub fn at(i: usize, part: usize, k: usize) -> usize {
                super::probe_at($queries, $slice_queries, $partitions, $partition_topk, i, part, k)
            }

            #[device(chip = 1)]
            pub fn score(
                device: &mut Device,
                q: &HbmTensor<i8, Chip, m![I, K]>,
                x: &HbmTensor<i8, Chip, m![N, K]>,
                cn: &HbmTensor<i32, Chip, m![N]>,
            ) -> Out {
                super::probe::<
                    super::CoarseI8<$shift>,
                    I,
                    K,
                    N,
                    KT,
                    $slice_queries,
                    SLICE_PACKETS,
                    $partitions,
                    $slice_rows,
                    CLUSTER_ROWS,
                    TILE_ROWS,
                >(device, q, x, cn)
            }
        }
    };
}

// The 960-wide i8 scan table uses 60 KiB of TRF per slice for 64 queries.
// At 4096 queries, 64 query groups leave four centroid partitions per cluster.
coarse_q8_kernel!(
    probe_i8_k960_q4096,
    queries = 4096,
    width = 960,
    centroids = 4096,
    slice_queries = 64,
    partitions = 4,
    slice_rows = 64,
    partition_topk = 32,
    shift = 7
);
// At 8192 queries, 128 query groups leave two centroid partitions per cluster.
coarse_q8_kernel!(
    probe_i8_k960_q8192,
    queries = 8192,
    width = 960,
    centroids = 4096,
    slice_queries = 64,
    partitions = 2,
    slice_rows = 64,
    partition_topk = 32,
    shift = 7
);
// At width 128, `shift = 4` keeps `|dot| <= 128 * 127^2` under 2^18 after the shift.
coarse_q8_kernel!(
    coarse_q8_d128,
    queries = 4096,
    width = 128,
    centroids = 4096,
    slice_queries = 64,
    partitions = 4,
    slice_rows = 64,
    partition_topk = 32,
    shift = 4
);
// At 8192 queries and width 128, 128 queries per slice use 16 KiB of TRF; 64 query groups
// and four centroid partitions per cluster (256 slices, 32 keys/partition) keep max_nprobe = 256.
coarse_q8_kernel!(
    coarse_q8_d128_q8192,
    queries = 8192,
    width = 128,
    centroids = 4096,
    slice_queries = 128,
    partitions = 4,
    slice_rows = 64,
    partition_topk = 32,
    shift = 4
);
// At width 1536, 32 queries use 48 KiB of TRF per slice. The 128 query groups
// leave two centroid partitions per cluster.
coarse_q8_kernel!(
    probe_i8_k1536_q4096,
    queries = 4096,
    width = 1536,
    centroids = 4096,
    slice_queries = 32,
    partitions = 2,
    slice_rows = 64,
    partition_topk = 32,
    shift = 7
);

// Training consumes only the nearest centroid. Do not run the search probe's 32 rank passes.
coarse_topk_kernel!(
    assign_bf16_k160_q1024,
    queries = 1024,
    width = 160,
    centroids = 4096,
    slice_queries = 16,
    partitions = 4,
    slice_rows = 128,
    partition_topk = 1,
    test_only_entry
);
coarse_topk_kernel!(
    assign_bf16_k128_q1024,
    queries = 1024,
    width = 128,
    centroids = 4096,
    slice_queries = 16,
    partitions = 4,
    slice_rows = 128,
    partition_topk = 1,
    composable_only
);
coarse_topk_kernel!(
    assign_bf16_k992_q1024,
    queries = 1024,
    width = 992,
    centroids = 4096,
    slice_queries = 16,
    partitions = 4,
    slice_rows = 64,
    partition_topk = 1,
    composable_only
);
coarse_topk_kernel!(
    assign_bf16_k1568_q1024,
    queries = 1024,
    width = 1568,
    centroids = 4096,
    slice_queries = 16,
    partitions = 4,
    slice_rows = 32,
    partition_topk = 1,
    composable_only
);
coarse_topk_kernel!(
    assign_bf16_k416_q1024,
    queries = 1024,
    width = 416,
    centroids = 4096,
    slice_queries = 16,
    partitions = 4,
    slice_rows = 64,
    partition_topk = 1,
    composable_only
);

#[cfg(test)]
mod tests {
    use super::scan32k::{I, K, N, scan as group_min_scan};
    use furiosa_opt_std::prelude::*;
    use rand::rngs::SmallRng;
    use rand::{Rng, SeedableRng};

    const D: usize = 128;

    /// `[x, hi(|x|^2), lo(|x|^2), 0..]` padded to `K`.
    fn augment_base(x: &[f32]) -> Vec<bf16> {
        x.chunks(D)
            .flat_map(|r| {
                let n: f32 = r.iter().map(|v| v * v).sum();
                let hi = bf16::from_f32(n);
                let lo = bf16::from_f32(n - f32::from(hi));
                r.iter()
                    .map(|&v| bf16::from_f32(v))
                    .chain([hi, lo])
                    .chain(std::iter::repeat(bf16::from_f32(0.0)))
                    .take(K::SIZE)
            })
            .collect()
    }

    /// `[-2q, 1, 1, 0..]` padded to `K`.
    fn augment_query(q: &[f32]) -> Vec<bf16> {
        q.chunks(D)
            .flat_map(|r| {
                r.iter()
                    .map(|&v| bf16::from_f32(-2.0 * v))
                    .chain([bf16::from_f32(1.0), bf16::from_f32(1.0)])
                    .chain(std::iter::repeat(bf16::from_f32(0.0)))
                    .take(K::SIZE)
            })
            .collect()
    }

    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "requires RNGD"]
    async fn group_min_matches_reference() -> eyre::Result<()> {
        let mut rng = SmallRng::seed_from_u64(7);
        let mut gen_rows = |n: usize| {
            (0..n * D)
                .map(|_| rng.random_range(0..256) as f32)
                .collect::<Vec<_>>()
        };
        let q = augment_query(&gen_rows(I::SIZE));
        let x = augment_base(&gen_rows(N::SIZE));
        let mut scan_device = Device::new(group_min_scan.topology())?;
        let q_hbm = HostTensor::<bf16, m![I, K]>::from_vec(q.clone())
            .to_hbm(&mut scan_device.pdma)
            .await?;
        let x_hbm2 = HostTensor::<bf16, m![N, K]>::from_vec(x.clone())
            .to_hbm(&mut scan_device.pdma)
            .await?;
        let reps = 20;
        let t = std::time::Instant::now();
        let mut out = launch(group_min_scan, (&mut scan_device, &q_hbm, &x_hbm2)).await?;
        for _ in 1..reps {
            out = launch(group_min_scan, (&mut scan_device, &q_hbm, &x_hbm2)).await?;
        }
        let per_launch = t.elapsed() / reps;
        let actual: Vec<f32> = out
            .to_host::<m![N / 8192, I / 128, N / 256 % 32, I % 128]>(&mut scan_device.pdma)
            .await?
            .into_vec();
        let groups = N::SIZE / 256;
        let mut max_rel = 0f32;
        for i in (0..I::SIZE).step_by(37) {
            let qi = &q[i * K::SIZE..][..K::SIZE];
            for g in 0..groups {
                let e = (g * 256..g * 256 + 256)
                    .map(|j| {
                        qi.iter()
                            .zip(&x[j * K::SIZE..][..K::SIZE])
                            .map(|(&a, &b)| f32::from(a) * f32::from(b))
                            .sum::<f32>()
                    })
                    .fold(f32::INFINITY, f32::min);
                let a =
                    actual[((g / 32 * (I::SIZE / 128) + i / 128) * 32 + g % 32) * 128 + i % 128];
                max_rel = max_rel.max((a - e).abs() / e.abs().max(1.0));
            }
        }
        let rows_per_s = (I::SIZE * N::SIZE) as f64 / per_launch.as_secs_f64();
        println!(
            "group_min_scan {}q x {}x x K{}: {per_launch:?}/launch ({:.1}G q*x/s), max rel err {max_rel:.2e}",
            I::SIZE,
            N::SIZE,
            K::SIZE,
            rows_per_s / 1e9
        );
        eyre::ensure!(max_rel < 1e-4, "scan group mins diverge from reference");
        Ok(())
    }
}
