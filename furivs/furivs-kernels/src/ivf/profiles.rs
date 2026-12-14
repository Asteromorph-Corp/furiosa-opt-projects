//! Compile-time bindings between the host index and the tuned RNGD shapes.

use super::engine::{self, Layout, NLIST, put_hbm, staged};
use super::shape::{
    self, Coarse8Kernel, CoarseCentroidsMap, CoarseIdsMap, CoarseKernel, CoarseQueryMap, NoCoarse8,
    NoRerank, RerankKernel, ScanQueryMap, ShapeSpec,
};
use super::tiled;
use super::{Filter, Params, Source};
use crate::host::HugeBuf;
use crate::kernel::ivf_topk as list_scan;
use crate::kernel::rerank::{
    QueryLanes as RerankLane, QuerySteps as RerankStep, TileUnits as RerankUnit,
};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceFn;
use furivs_core::metric::Metric;
use furivs_core::topk::Neighbor;
use rand::rngs::SmallRng;

pub(super) trait Profile: Sized + Send + Sync + 'static {
    type Big: SearchShape<Self>;
    type Small: SearchShape<Self>;
    type Code: MaterializableScalar;
    type BaseMap: M;
    type NormMap: M;
    const ROWS: usize;
    const BLOCKS: usize;
    const RS: u32;
    const E2M1: bool;
    const SCAN_DIM: usize;
    const COARSE_DIM: usize;
    const EMEANS_DIM: usize;
    const COARSE8: bool;
    const PCA: usize;
    const AHEAD: usize;
    const SMALL_SPLIT: usize;
    const HAS_SMALL: bool;
    const CODE_BYTES: usize = if Self::E2M1 { Self::SCAN_DIM / 2 } else { Self::SCAN_DIM };
    const MAX_BATCH: usize = Self::Big::MAX_BATCH;
    const MAX_DIM: usize = if Self::PCA > 0 {
        usize::MAX
    } else if Self::SCAN_DIM > Self::COARSE_DIM && !Self::COARSE8 {
        Self::SCAN_DIM
    } else if Self::SCAN_DIM < Self::COARSE_DIM {
        Self::SCAN_DIM
    } else {
        Self::COARSE_DIM
    };

    fn topology() -> Topology;
    async fn train_emeans(
        dev: &mut Device, metric: Metric, samples: &[f32], dim: usize,
        centers: Vec<f32>, params: &Params, rng: &mut SmallRng,
    ) -> eyre::Result<Vec<f32>>;
}

pub(super) trait SearchShape<P: Profile>: Sized {
    const MAX_BATCH: usize;

    fn new() -> Self;
    fn max_nprobe() -> usize;
    fn has_rerank(&self) -> bool;
    fn clear_rerank(&mut self);
    fn take_scan_time(&mut self) -> [f64; 3];
    fn take_rerank_time(&self) -> [u64; 2];
    async fn assign(&mut self, dev: &mut Device, metric: Metric, rows: &[f32], dim: usize, c: &[f32]) -> eyre::Result<Vec<u32>>;
    async fn set_centroids(&mut self, dev: &mut Device, quant: &engine::Quant<P>, c: &[f32], dim: usize) -> eyre::Result<()>;
    async fn set_rerank(&mut self, dev: &mut Device, lay: &Layout) -> eyre::Result<()>;
    async fn search_once(&mut self, cx: &mut engine::Ctx<'_, P>, queries: &[f32], k: usize, nprobe: usize, allow: Option<&Filter>) -> eyre::Result<Vec<Vec<Neighbor>>>;
    async fn stream<S: Source>(&mut self, cx: &mut engine::Ctx<'_, P>, src: &mut S) -> eyre::Result<()>;
}

/// Cached `LAUNCHES` environment flag (avoids per-launch `getenv` syscalls).
pub(super) fn log_launches() -> bool {
    static LOG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LOG.get_or_init(|| std::env::var_os("LAUNCHES").is_some())
}

type Coarse8<K, N> = (HbmTensor<i8, m![1], m![N, K]>, HbmTensor<i32, m![1], m![N]>);

/// Centroid codes and the fixed-point norm with the list ID in its low bits.
async fn coarse8_centroids<P: Profile, K: AxisName, N: AxisName>(
    dev: &mut Device,
    quant: &engine::Quant<P>,
    centers: &[f32],
    dim: usize,
    shift: u32,
) -> eyre::Result<Coarse8<K, N>> {
    const {
        assert!(N::SIZE <= 4096);
    }
    let mut codes = vec![0u8; N::SIZE * K::SIZE];
    let mut norms = vec![0i32; N::SIZE];
    for (list, (code, norm)) in codes.chunks_mut(K::SIZE).zip(&mut norms).enumerate() {
        let n = quant.base(code, &centers[list * dim..(list + 1) * dim])?;
        *norm = ((n >> shift) << 12) - (1 << 30) - list as i32;
    }
    let codes = HostTensor::<i8, m![N, K]>::from_buf(codes)
        .to_hbm(&mut dev.pdma)
        .await?;
    let norms = HostTensor::<i32, m![N]>::from_vec(norms)
        .to_hbm(&mut dev.pdma)
        .await?;
    Ok((codes, norms))
}

type Coarse8Args<'a, I, K, N> = (
    &'a mut Device,
    &'a HbmTensor<i8, m![1], m![I, K]>,
    &'a HbmTensor<i8, m![1], m![N, K]>,
    &'a HbmTensor<i32, m![1], m![N]>,
);

async fn coarse8_probe<F, I: AxisName, K: AxisName, N: AxisName, Query: M, Out: M>(
    dev: &mut Device,
    kernel: F,
    table: HbmTensor<i8, m![1], Query>,
    centers: &Coarse8<K, N>,
    mut buf: HugeBuf,
) -> eyre::Result<(HbmTensor<i8, m![1], Query>, HugeBuf)>
where
    F: for<'a> DeviceFn<Coarse8Args<'a, I, K, N>, Output = HbmTensor<i32, m![1], Out>>,
{
    const {
        assert!(Query::SIZE == I::SIZE * K::SIZE);
    }
    let buffer = table.into_buffer();
    let query = HbmTensor::<i8, m![1], m![I, K]>::try_from(buffer.alias(..)?)?;
    let out = launch(kernel, (&mut *dev, &query, &centers.0, &centers.1))
        .await?
        .into_buffer();
    drop(query);
    let table = HbmTensor::<i8, m![1], Query>::try_from(buffer)?;
    let bytes = out.size();
    if buf.capacity() < bytes {
        buf = HugeBuf::new(bytes);
    }
    buf.set_len(bytes);
    out.to_host(&mut dev.pdma).output(&mut buf[..]).await?;
    Ok((table, buf))
}

/// The bf16 rows on the device and the per-launch staging.
pub(super) struct RerankState<
    I: AxisName,
    K: AxisName,
    N: AxisName,
    C: AxisName,
    T: AxisName,
    TJ: AxisName,
> {
    base: HbmTensor<bf16, m![1], m![N, K]>,
    q: HbmTensor<bf16, m![1], m![I, K]>,
    qoff: (
        Vec<u8>,
        HbmTensor<i32, m![1], m![T, RerankUnit, RerankLane]>,
    ),
    coff: (Vec<u8>, HbmTensor<i32, m![1], m![TJ, RerankUnit, C]>),
    mask: HbmTensor<f32, m![1], m![RerankStep, RerankLane]>,
    zeros: HbmTensor<f32, m![1], m![C, RerankLane]>,
    units: HbmScalar<i32>,
}

type RerankArgs<'a, I, K, N, C, T, TJ> = (
    &'a mut Device,
    &'a HbmTensor<bf16, m![1], m![I, K]>,
    &'a HbmTensor<bf16, m![1], m![N, K]>,
    &'a HbmTensor<i32, m![1], m![T, RerankUnit, RerankLane]>,
    &'a HbmTensor<i32, m![1], m![TJ, RerankUnit, C]>,
    &'a HbmTensor<f32, m![1], m![RerankStep, RerankLane]>,
    &'a HbmTensor<f32, m![1], m![C, RerankLane]>,
    &'a HbmScalar<i32>,
);

impl<I: AxisName, K: AxisName, N: AxisName, C: AxisName, T: AxisName, TJ: AxisName>
    RerankState<I, K, N, C, T, TJ>
{
    /// Uploads the layout's rows as bf16 (`None` when they don't fit the kernel's table).
    async fn initialize(dev: &mut Device, lay: &Layout) -> eyre::Result<Option<Self>> {
        use rayon::prelude::*;
        const {
            assert!(I::SIZE * K::SIZE * 2 <= i32::MAX as usize);
        }
        let (n, k) = (lay.rows.len(), K::SIZE);
        if n > N::SIZE
            || lay.data.len() != n * k
            || n.saturating_mul(k).saturating_mul(2) > i32::MAX as usize
        {
            return Ok(None);
        }
        let mut b = vec![0u8; N::SIZE * k * 2];
        b[..n * k * 2]
            .par_chunks_mut(2)
            .zip(&lay.data)
            .for_each(|(o, &v)| {
                o.copy_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes())
            });
        let base = HostTensor::<bf16, m![N, K]>::from_buf(b)
            .to_hbm(&mut dev.pdma)
            .await?;
        let mut mask_vec = vec![0.0f32; RerankStep::SIZE * RerankLane::SIZE];
        for j in 0..RerankStep::SIZE {
            mask_vec[j * RerankLane::SIZE + j] = 1.0;
        }
        let mask = HostTensor::<f32, m![RerankStep, RerankLane]>::from_vec(mask_vec)
            .to_hbm(&mut dev.pdma)
            .await?;
        let zeros =
            HostTensor::<f32, m![C, RerankLane]>::from_vec(vec![0.0f32; C::SIZE * RerankLane::SIZE])
                .to_hbm(&mut dev.pdma)
                .await?;
        Ok(Some(Self {
            base,
            q: HbmTensor::alloc(dev)?,
            qoff: staged(dev).await?,
            coff: staged(dev).await?,
            mask,
            zeros,
            units: HbmScalar::<i32>::from_host(0, &mut dev.pdma).await?,
        }))
    }

    /// One launch: `qtab` (bf16 query table, `I x K`), query and candidate byte offsets, units holding
    /// queries. Returns the query table buffer and the diagonal dot products `[T, UT, C, L]` in `out_buf`.
    async fn run<F>(
        &mut self,
        dev: &mut Device,
        kernel: F,
        qtab: Vec<u8>,
        qoff: &[i32],
        coff: &[i32],
        units: i32,
        mut out_buf: HugeBuf,
    ) -> eyre::Result<(Vec<u8>, HugeBuf)>
    where
        F: for<'a> DeviceFn<
                RerankArgs<'a, I, K, N, C, T, TJ>,
                Output = HbmTensor<f32, m![1], m![T, RerankUnit, C, RerankLane]>,
            >,
    {
        let t0 = std::time::Instant::now();
        let qtab = put_hbm(dev, qtab, &mut self.q).await?;
        let qoff_bytes = T::SIZE * RerankUnit::SIZE * RerankLane::SIZE * 4;
        let coff_bytes = TJ::SIZE * RerankUnit::SIZE * C::SIZE * 4;
        if self.qoff.0.len() != qoff_bytes {
            self.qoff.0 = crate::host::huge_buf(qoff_bytes);
        }
        if self.coff.0.len() != coff_bytes {
            self.coff.0 = crate::host::huge_buf(coff_bytes);
        }
        bytemuck::cast_slice_mut::<u8, i32>(&mut self.qoff.0).copy_from_slice(qoff);
        bytemuck::cast_slice_mut::<u8, i32>(&mut self.coff.0).copy_from_slice(coff);
        self.qoff.0 = put_hbm(dev, std::mem::take(&mut self.qoff.0), &mut self.qoff.1).await?;
        self.coff.0 = put_hbm(dev, std::mem::take(&mut self.coff.0), &mut self.coff.1).await?;
        HbmScalar::from_host(units, &mut dev.pdma)
            .output(&mut self.units)
            .await?;
        let t1 = std::time::Instant::now();
        let out = launch(
            kernel,
            (
                &mut *dev,
                &self.q,
                &self.base,
                &self.qoff.1,
                &self.coff.1,
                &self.mask,
                &self.zeros,
                &self.units,
            ),
        )
        .await?;
        let t2 = std::time::Instant::now();
        let out_bytes = T::SIZE * RerankUnit::SIZE * C::SIZE * RerankLane::SIZE * 4;
        if out_buf.capacity() < out_bytes {
            out_buf = HugeBuf::new(out_bytes);
        }
        out_buf.set_len(out_bytes);
        out.into_buffer()
            .to_host(&mut dev.pdma)
            .output(&mut out_buf[..])
            .await?;
        if log_launches() {
            let ms = |a: std::time::Instant, b: std::time::Instant| (b - a).as_secs_f64() * 1e3;
            eprintln!(
                "    rerank {units} units: uploads {:.2} ms, kernel {:.2} ms, readback {:.2} ms",
                ms(t0, t1),
                ms(t1, t2),
                ms(t2, std::time::Instant::now())
            );
        }
        Ok((qtab, out_buf))
    }
}

macro_rules! coarse_kernel {
    ($ty:ident => $m:ident) => {
        pub(super) struct $ty;
        impl CoarseKernel for $ty {
            type I = crate::kernel::distance::$m::I;
            type K = crate::kernel::distance::$m::K;
            type N = crate::kernel::distance::$m::N;
            const PARTS: usize = crate::kernel::distance::$m::PARTS;
            const KEYS: usize = crate::kernel::distance::$m::KEYS;

            #[inline]
            fn at(i: usize, part: usize, k: usize) -> usize {
                crate::kernel::distance::$m::at(i, part, k)
            }

            fn topology() -> Topology {
                crate::kernel::distance::$m::score.topology()
            }

            async fn score(
                dev: &mut Device,
                q: &HbmTensor<bf16, m![1], CoarseQueryMap<Self>>,
                c: &HbmTensor<bf16, m![1], CoarseCentroidsMap<Self>>,
                ids: &HbmTensor<i32, m![1], CoarseIdsMap<Self>>,
            ) -> eyre::Result<HbmBuffer> {
                Ok(launch(crate::kernel::distance::$m::score, (dev, q, c, ids))
                    .await?
                    .into_buffer())
            }
        }
    };
}

macro_rules! coarse8_kernel {
    ($ty:ident => $m:ident) => {
        pub(super) struct $ty;
        impl<Query: M> Coarse8Kernel<i8, Query> for $ty {
            const ENABLED: bool = true;
            const PARTS: usize = crate::kernel::distance::$m::PARTS;
            const KEYS: usize = crate::kernel::distance::$m::KEYS;
            type State = Coarse8<crate::kernel::distance::$m::K, crate::kernel::distance::$m::N>;

            #[inline]
            fn at(i: usize, part: usize, k: usize) -> usize {
                crate::kernel::distance::$m::at(i, part, k)
            }

            async fn centroids<P: Profile>(
                dev: &mut Device,
                quant: &engine::Quant<P>,
                c: &[f32],
                dim: usize,
            ) -> eyre::Result<Option<Self::State>> {
                coarse8_centroids(dev, quant, c, dim, crate::kernel::distance::$m::RS)
                    .await
                    .map(Some)
            }

            async fn run(
                dev: &mut Device,
                table: HbmTensor<i8, m![1], Query>,
                c: &Self::State,
                buf: HugeBuf,
            ) -> eyre::Result<(HbmTensor<i8, m![1], Query>, HugeBuf)> {
                coarse8_probe(dev, crate::kernel::distance::$m::score, table, c, buf).await
            }
        }
    };
}

macro_rules! rerank_kernel {
    ($ty:ident => $m:ident) => {
        pub(super) struct $ty;
        impl RerankKernel for $ty {
            const ENABLED: bool = true;
            const QUERIES: usize = crate::kernel::rerank::$m::QUERIES;
            const C: usize = crate::kernel::rerank::$m::CANDIDATES;
            const K: usize = crate::kernel::rerank::$m::Dim::SIZE;
            const QBYTES: usize = crate::kernel::rerank::$m::QueryRows::SIZE
                * crate::kernel::rerank::$m::Dim::SIZE
                * 2;
            const OBYTES: usize = crate::kernel::rerank::$m::LaunchTiles::SIZE
                * RerankUnit::SIZE
                * crate::kernel::rerank::$m::Candidates::SIZE
                * RerankLane::SIZE
                * 4;
            type State = RerankState<
                crate::kernel::rerank::$m::QueryRows,
                crate::kernel::rerank::$m::Dim,
                crate::kernel::rerank::$m::BaseRows,
                crate::kernel::rerank::$m::Candidates,
                crate::kernel::rerank::$m::LaunchTiles,
                crate::kernel::rerank::$m::TileSteps,
            >;

            async fn init(dev: &mut Device, lay: &Layout) -> eyre::Result<Option<Self::State>> {
                Self::State::initialize(dev, lay).await
            }

            async fn run(
                dev: &mut Device,
                st: &mut Self::State,
                qtab: Vec<u8>,
                qoff: &[i32],
                coff: &[i32],
                units: i32,
                out_buf: HugeBuf,
            ) -> eyre::Result<(Vec<u8>, HugeBuf)> {
                st.run(dev, crate::kernel::rerank::$m::rerank, qtab, qoff, coff, units, out_buf)
                    .await
            }
        }
    };
}

coarse_kernel!(ProbeBf16K160Q4096 => probe_bf16_k160_q4096);
coarse_kernel!(ProbeBf16K160Q64 => probe_bf16_k160_q64);
coarse_kernel!(ProbeBf16K128Q1024 => probe_bf16_k128_q1024);
coarse_kernel!(ProbeBf16K128Q64 => probe_bf16_k128_q64);
coarse_kernel!(ProbeBf16K992Q1024 => probe_bf16_k992_q1024);
coarse_kernel!(ProbeBf16K992Q4096 => probe_bf16_k992_q4096);
coarse_kernel!(ProbeBf16K992Q64 => probe_bf16_k992_q64);
coarse_kernel!(ProbeBf16K1568Q1024 => probe_bf16_k1568_q1024);
coarse_kernel!(ProbeBf16K1568Q64 => probe_bf16_k1568_q64);
coarse_kernel!(ProbeBf16K416Q1024 => probe_bf16_k416_q1024);

coarse8_kernel!(CoarseQ8D128 => coarse_q8_d128);
coarse8_kernel!(CoarseQ8D128Q8192 => coarse_q8_d128_q8192);
coarse8_kernel!(ProbeI8K960Q4096 => probe_i8_k960_q4096);
coarse8_kernel!(ProbeI8K1536Q4096 => probe_i8_k1536_q4096);
coarse8_kernel!(ProbeI8K960Q8192 => probe_i8_k960_q8192);

rerank_kernel!(RerankD128 => rerank_d128);
rerank_kernel!(RerankD960 => rerank_d960);

macro_rules! profile {
    (
        $name:ident,
        training = $training:ident,
        big = ($big_coarse:ident, $big_list:ident, $big_c8:ident, $big_rr:ident),
        small = ($small_coarse:ident, $small_list:ident),
        split = $split:literal,
        pca = $pca:literal,
        ahead = $ahead:literal
    ) => {
        pub(super) mod $name {
            use super::*;
            use crate::kernel::emeans::$training as training;
            use crate::kernel::ivf_topk::{$big_list as BigList, $small_list as SmallList};

            pub(in crate::ivf) struct Spec;

            pub(in crate::ivf) struct BigSpec;
            impl ShapeSpec for BigSpec {
                type Profile = Spec;
                type Coarse = $big_coarse;
                type List = BigList;
                type Coarse8 = $big_c8;
                type Rerank = $big_rr;
            }

            pub(in crate::ivf) struct SmallSpec;
            impl ShapeSpec for SmallSpec {
                type Profile = Spec;
                type Coarse = $small_coarse;
                type List = SmallList;
                type Coarse8 = NoCoarse8;
                type Rerank = NoRerank;
            }

            impl Profile for Spec {
                type Big = shape::Engine<BigSpec>;
                type Small = shape::Engine<SmallSpec>;
                type Code = list_scan::Code<BigList>;
                type BaseMap = list_scan::BaseMap<BigList>;
                type NormMap = list_scan::NormMap<BigList>;
                const ROWS: usize = list_scan::rows::<BigList>();
                const BLOCKS: usize = list_scan::ShardBlocks::<BigList>::SIZE;
                const RS: u32 = list_scan::score_shift::<BigList>();
                const E2M1: bool = list_scan::e2m1::<BigList>();
                const SCAN_DIM: usize = list_scan::Width::<BigList>::SIZE;
                const COARSE_DIM: usize = <$big_coarse as CoarseKernel>::K::SIZE - 4;
                const EMEANS_DIM: usize = training::S::SIZE - 8;
                const COARSE8: bool = <$big_c8 as Coarse8Kernel<
                    list_scan::Query<BigList>,
                    ScanQueryMap<BigList>,
                >>::ENABLED;
                const PCA: usize = $pca;
                const AHEAD: usize = $ahead;
                const SMALL_SPLIT: usize = $split;
                const HAS_SMALL: bool = true;

                fn topology() -> Topology {
                    <$big_coarse as CoarseKernel>::topology()
                }

                async fn train_emeans(
                    dev: &mut Device, metric: Metric, samples: &[f32], dim: usize,
                    centers: Vec<f32>, params: &Params, rng: &mut SmallRng,
                ) -> eyre::Result<Vec<f32>> {
                    if params.nlist == NLIST {
                        training::train(dev, metric, samples, dim, centers, params, rng).await
                    } else {
                        training::train_tiled(dev, metric, samples, dim, centers, params, rng, tiled::assign).await
                    }
                }
            }

            const _: () = assert!(<$big_coarse as CoarseKernel>::N::SIZE == NLIST);
        }
    };
    (
        $name:ident,
        training = $training:ident,
        big = ($big_coarse:ident, $big_list:ident, $big_c8:ident, $big_rr:ident),
        small = none,
        split = $split:literal,
        pca = $pca:literal,
        ahead = $ahead:literal
    ) => {
        pub(super) mod $name {
            use super::*;
            use crate::kernel::emeans::$training as training;
            use crate::kernel::ivf_topk::$big_list as BigList;

            pub(in crate::ivf) struct Spec;

            pub(in crate::ivf) struct BigSpec;
            impl ShapeSpec for BigSpec {
                type Profile = Spec;
                type Coarse = $big_coarse;
                type List = BigList;
                type Coarse8 = $big_c8;
                type Rerank = $big_rr;
            }

            impl Profile for Spec {
                type Big = shape::Engine<BigSpec>;
                type Small = shape::Engine<BigSpec>;
                type Code = list_scan::Code<BigList>;
                type BaseMap = list_scan::BaseMap<BigList>;
                type NormMap = list_scan::NormMap<BigList>;
                const ROWS: usize = list_scan::rows::<BigList>();
                const BLOCKS: usize = list_scan::ShardBlocks::<BigList>::SIZE;
                const RS: u32 = list_scan::score_shift::<BigList>();
                const E2M1: bool = list_scan::e2m1::<BigList>();
                const SCAN_DIM: usize = list_scan::Width::<BigList>::SIZE;
                const COARSE_DIM: usize = <$big_coarse as CoarseKernel>::K::SIZE - 4;
                const EMEANS_DIM: usize = training::S::SIZE - 8;
                const COARSE8: bool = <$big_c8 as Coarse8Kernel<
                    list_scan::Query<BigList>,
                    ScanQueryMap<BigList>,
                >>::ENABLED;
                const PCA: usize = $pca;
                const AHEAD: usize = $ahead;
                const SMALL_SPLIT: usize = $split;
                const HAS_SMALL: bool = false;

                fn topology() -> Topology {
                    <$big_coarse as CoarseKernel>::topology()
                }

                async fn train_emeans(
                    dev: &mut Device, metric: Metric, samples: &[f32], dim: usize,
                    centers: Vec<f32>, params: &Params, rng: &mut SmallRng,
                ) -> eyre::Result<Vec<f32>> {
                    if params.nlist == NLIST {
                        training::train(dev, metric, samples, dim, centers, params, rng).await
                    } else {
                        training::train_tiled(dev, metric, samples, dim, centers, params, rng, tiled::assign).await
                    }
                }
            }

            const _: () = assert!(<$big_coarse as CoarseKernel>::N::SIZE == NLIST);
        }
    };
}

profile!(
    d128_q4096,
    training = k160,
    big = (ProbeBf16K160Q4096, I8K128B6144Q4096, CoarseQ8D128, RerankD128),
    small = (ProbeBf16K160Q64, I8K128B6144Q64),
    split = 4, pca = 0, ahead = 3
);
// 8192-query 128-dim profile for higher sustained throughput on large batches.
profile!(
    d128_q8192,
    training = k160,
    big = (ProbeBf16K160Q4096, I8K128B6144Q8192, CoarseQ8D128Q8192, NoRerank),
    small = (ProbeBf16K160Q64, I8K128B6144Q64),
    split = 4, pca = 0, ahead = 3
);
profile!(
    d124_q4096_large,
    training = k128,
    big = (ProbeBf16K128Q1024, I8K128B49152Q4096, CoarseQ8D128, NoRerank),
    small = (ProbeBf16K128Q64, I8K128B49152Q64),
    split = 1, pca = 0, ahead = 2
);
profile!(
    d960_q1024,
    training = k992,
    big = (ProbeBf16K992Q1024, I8K960B24576Q1024, NoCoarse8, NoRerank),
    small = (ProbeBf16K992Q64, I8K960B24576Q64),
    split = 2, pca = 0, ahead = 2
);
profile!(
    d960_q4096,
    training = k992,
    big = (ProbeBf16K992Q4096, I8K960B24576Q4096, ProbeI8K960Q4096, NoRerank),
    small = (ProbeBf16K992Q64, I8K960B24576Q64),
    split = 2, pca = 0, ahead = 2
);
profile!(
    d1536_q1024,
    training = k1568,
    big = (ProbeBf16K1568Q1024, I8K1536B40960Q1024, NoCoarse8, NoRerank),
    small = (ProbeBf16K1568Q64, I8K1536B40960Q64),
    split = 2, pca = 0, ahead = 2
);
profile!(
    d1536_q4096,
    training = k1568,
    big = (ProbeBf16K1568Q1024, I8K1536B40960Q4096, ProbeI8K1536Q4096, NoRerank),
    small = (ProbeBf16K1568Q64, I8K1536B40960Q64),
    split = 2, pca = 0, ahead = 2
);
// The 8192-query profile trades single-batch latency for higher sustained throughput.
profile!(
    d960_q8192,
    training = k992,
    big = (ProbeBf16K992Q4096, I8K960B24576Q8192, ProbeI8K960Q8192, RerankD960),
    small = (ProbeBf16K992Q64, I8K960B24576Q64),
    split = 2, pca = 0, ahead = 3
);
profile!(
    d960_q1024_f4,
    training = k992,
    big = (ProbeBf16K992Q1024, F4K960B12288Q1024, NoCoarse8, NoRerank),
    small = (ProbeBf16K992Q64, F4K960B12288Q64),
    split = 2, pca = 0, ahead = 2
);
profile!(
    d1536_q1024_f4,
    training = k1568,
    big = (ProbeBf16K1568Q1024, F4K1536B20480Q1024, NoCoarse8, NoRerank),
    small = (ProbeBf16K1568Q64, F4K1536B20480Q64),
    split = 2, pca = 0, ahead = 2
);
// 1536 dimensions through PCA-384: 4x fewer scan bytes.
profile!(
    pca384_q1024,
    training = k416,
    big = (ProbeBf16K416Q1024, I8K384B12288Q1024, NoCoarse8, NoRerank),
    small = none,
    split = 0, pca = 384, ahead = 2
);
// 768-wide scan (Cohere / BGE / CLIP) without 960-dim zero-padding.
profile!(
    d768_q1024,
    training = k992,
    big = (ProbeBf16K992Q1024, I8K768B24576Q1024, NoCoarse8, NoRerank),
    small = (ProbeBf16K992Q64, I8K768B24576Q64),
    split = 2, pca = 0, ahead = 2
);
profile!(
    d3072_q1024_q4,
    training = k1568,
    big = (ProbeBf16K1568Q1024, F4K3072B20480Q1024, NoCoarse8, NoRerank),
    small = (ProbeBf16K1568Q64, F4K3072B20480Q64),
    split = 2, pca = 0, ahead = 2
);
profile!(
    d4096_q1024_q4,
    training = k1568,
    big = (ProbeBf16K1568Q1024, F4K4096B20480Q1024, NoCoarse8, NoRerank),
    small = (ProbeBf16K1568Q64, F4K4096B20480Q64),
    split = 2, pca = 0, ahead = 2
);
