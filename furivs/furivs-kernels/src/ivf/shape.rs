//! Generic IVF search shape engine: coarse probe, routing, list scan, and rerank for device batches
//! of up to `S::List::QueryRows::SIZE` queries.

use super::engine::{
    self, BufPool, Layout, NLIST, Overflow, merge_overflow, pooled, profiled, put_hbm, staged,
    take_buf,
};
use super::profiles::{Profile, SearchShape, log_launches};
use super::tiled::TiledCoarse;
use super::{Filter, Job, Next, Source, Stats};
use crate::host::{HugeBuf, augment, augment_row_bits, huge_buf};
use crate::kernel::ivf_topk::{self as list_scan, ScanProfile, TileUnits as LUT};
use crate::kernel::rerank::{
    QueryLanes as RerankLane, QuerySteps as RerankStep, TileUnits as RerankUnit,
};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceFn;
use furivs_core::metric::Metric;
use furivs_core::topk::{Neighbor, TopK};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, mpsc};
use std::time::Instant;

pub(super) type CoarseQueryMap<C> =
    m![{ Symbol<<C as CoarseKernel>::I> }, { Symbol<<C as CoarseKernel>::K> }];
pub(super) type CoarseCentroidsMap<C> =
    m![{ Symbol<<C as CoarseKernel>::N> }, { Symbol<<C as CoarseKernel>::K> }];
pub(super) type CoarseIdsMap<C> = m![{ Symbol<<C as CoarseKernel>::N> }];

pub(super) type ScanQueryMap<L> =
    m![{ Symbol<<L as ScanProfile>::QueryRows> }, { Symbol<list_scan::Width<L>> }];

type FullBlocksMap<L> = m![{ Symbol<list_scan::BlockAxis<list_scan::Full<L>>> }, LUT];
type FullSlotsMap<L> = m![
    { Symbol<list_scan::Tiles<L, list_scan::Full<L>>> },
    LUT,
    { Symbol<<L as ScanProfile>::UnitSlots> }
];
type TailBlocksMap<L> = m![{ Symbol<list_scan::BlockAxis<list_scan::Tail<L>>> }, LUT];
type TailSlotsMap<L> = m![
    { Symbol<list_scan::Tiles<L, list_scan::Tail<L>>> },
    LUT,
    { Symbol<<L as ScanProfile>::UnitSlots> }
];

/// BF16 coarse-probe kernel (`distance::probe_bf16_*`).
pub(super) trait CoarseKernel: Sized + Send + Sync + 'static {
    type I: AxisName;
    type K: AxisName;
    type N: AxisName;
    const PARTS: usize;
    const KEYS: usize;

    fn at(i: usize, part: usize, k: usize) -> usize;
    fn topology() -> Topology;
    async fn score(
        dev: &mut Device,
        q: &HbmTensor<bf16, m![1], CoarseQueryMap<Self>>,
        c: &HbmTensor<bf16, m![1], CoarseCentroidsMap<Self>>,
        ids: &HbmTensor<i32, m![1], CoarseIdsMap<Self>>,
    ) -> eyre::Result<HbmBuffer>;
}

/// Optional 8-bit coarse probe sharing the list scan's i8 query table.
pub(super) trait Coarse8Kernel<Code: MaterializableScalar, Query: M>:
    Sized + Send + Sync + 'static
{
    const ENABLED: bool;
    const PARTS: usize;
    const KEYS: usize;
    type State;

    fn at(i: usize, part: usize, k: usize) -> usize;

    async fn centroids<P: Profile>(
        dev: &mut Device,
        quant: &engine::Quant<P>,
        c: &[f32],
        dim: usize,
    ) -> eyre::Result<Option<Self::State>>;

    async fn run(
        dev: &mut Device,
        table: HbmTensor<Code, m![1], Query>,
        c: &Self::State,
        buf: HugeBuf,
    ) -> eyre::Result<(HbmTensor<Code, m![1], Query>, HugeBuf)>;
}

/// Disables the 8-bit coarse probe (uses the bf16 probe instead).
pub(super) struct NoCoarse8;

impl<Code: MaterializableScalar, Query: M> Coarse8Kernel<Code, Query> for NoCoarse8 {
    const ENABLED: bool = false;
    const PARTS: usize = 0;
    const KEYS: usize = 0;
    type State = ();

    fn at(_: usize, _: usize, _: usize) -> usize {
        unreachable!()
    }

    async fn centroids<P: Profile>(
        _: &mut Device,
        _: &engine::Quant<P>,
        _: &[f32],
        _: usize,
    ) -> eyre::Result<Option<Self::State>> {
        Ok(None)
    }

    async fn run(
        _: &mut Device,
        _: HbmTensor<Code, m![1], Query>,
        _: &Self::State,
        _: HugeBuf,
    ) -> eyre::Result<(HbmTensor<Code, m![1], Query>, HugeBuf)> {
        unreachable!()
    }
}

/// Optional on-device bf16 rerank kernel (`kernel::rerank::*`).
pub(super) trait RerankKernel: Sized + Send + Sync + 'static {
    const ENABLED: bool;
    const QUERIES: usize;
    const C: usize;
    const K: usize;
    const QBYTES: usize;
    const OBYTES: usize;
    type State;

    async fn init(dev: &mut Device, lay: &Layout) -> eyre::Result<Option<Self::State>>;

    async fn run(
        dev: &mut Device,
        st: &mut Self::State,
        qtab: Vec<u8>,
        qoff: &[i32],
        coff: &[i32],
        units: i32,
        out_buf: HugeBuf,
    ) -> eyre::Result<(Vec<u8>, HugeBuf)>;
}

/// Disables device-assisted reranking.
pub(super) struct NoRerank;

impl RerankKernel for NoRerank {
    const ENABLED: bool = false;
    const QUERIES: usize = 0;
    const C: usize = 0;
    const K: usize = 0;
    const QBYTES: usize = 0;
    const OBYTES: usize = 0;
    type State = ();

    async fn init(_: &mut Device, _: &Layout) -> eyre::Result<Option<Self::State>> {
        Ok(None)
    }

    async fn run(
        _: &mut Device,
        _: &mut Self::State,
        _: Vec<u8>,
        _: &[i32],
        _: &[i32],
        _: i32,
        _: HugeBuf,
    ) -> eyre::Result<(Vec<u8>, HugeBuf)> {
        unreachable!()
    }
}

/// Compile-time binding of a shape's coarse probe, list scan, optional 8-bit coarse probe, and
/// optional device rerank kernel.
pub(super) trait ShapeSpec: Sized + Send + Sync + 'static {
    type Profile: Profile<
        Code = list_scan::Code<Self::List>,
        BaseMap = list_scan::BaseMap<Self::List>,
        NormMap = list_scan::NormMap<Self::List>,
    >;
    type Coarse: CoarseKernel;
    type List: ScanProfile;
    type Coarse8: Coarse8Kernel<list_scan::Query<Self::List>, ScanQueryMap<Self::List>>;
    type Rerank: RerankKernel;
}

type CI<S> = <<S as ShapeSpec>::Coarse as CoarseKernel>::I;
type CK<S> = <<S as ShapeSpec>::Coarse as CoarseKernel>::K;
type CN<S> = <<S as ShapeSpec>::Coarse as CoarseKernel>::N;
type LB<S> = list_scan::ShardBlocks<<S as ShapeSpec>::List>;
type LI<S> = <<S as ShapeSpec>::List as ScanProfile>::QueryRows;
type LJ<S> = list_scan::UnitBlocks<<S as ShapeSpec>::List>;
type LK<S> = list_scan::Width<<S as ShapeSpec>::List>;
type LKT<S> = <<S as ShapeSpec>::List as ScanProfile>::TopK;
type LS<S> = <<S as ShapeSpec>::List as ScanProfile>::UnitSlots;
type LT<S> = list_scan::Tiles<<S as ShapeSpec>::List, list_scan::Full<<S as ShapeSpec>::List>>;
type L2T<S> = list_scan::Tiles<<S as ShapeSpec>::List, list_scan::Tail<<S as ShapeSpec>::List>>;
type ScanCode<S> = list_scan::Query<<S as ShapeSpec>::List>;
type BaseCode<S> = list_scan::Code<<S as ShapeSpec>::List>;
type ScanQuery<S> = HbmTensor<ScanCode<S>, m![1], ScanQueryMap<<S as ShapeSpec>::List>>;
type ScanBase<S> = HbmTensor<BaseCode<S>, m![1], list_scan::BaseMap<<S as ShapeSpec>::List>>;
type ScanNorm<S> = HbmTensor<i32, m![1], list_scan::NormMap<<S as ShapeSpec>::List>>;

/// Scan state and buffers reused across calls.
pub(in crate::ivf) struct Engine<S: ShapeSpec> {
    /// k-means assignment output (`assign` runs on `big` only).
    coarse_buf: HugeBuf,
    /// Scan time breakdown: `[0]` uploads & submission, `[1]` kernel wait, `[2]` D2H readbacks.
    sub: [f64; 3],
    core: Arc<[std::sync::atomic::AtomicU64; 2]>,
    /// Scan readback buffers kept across calls: a fresh buffer costs ~1 ms on its first readback.
    list_bufs: Vec<HugeBuf>,
    /// Reusable coarse-query HBM tensors (host THP buffers live in `coarse_bufs`).
    queries: Vec<HbmTensor<bf16, m![1], CoarseQueryMap<S::Coarse>>>,
    /// Reusable list-scan query-table HBM tensors (host THP buffers live in `table_bufs`).
    tables: Vec<ScanQuery<S>>,
    /// Launch inputs, two sets used in turn so one launch's are written while the previous runs.
    stage: [Box<Stage<S::List>>; 2],
    /// `0 .. NLIST`, the coarse keys' list field.
    list_ids: Option<HbmTensor<i32, m![1], CoarseIdsMap<S::Coarse>>>,
    centroids: Option<HbmTensor<bf16, m![1], CoarseCentroidsMap<S::Coarse>>>,
    c8: Option<<S::Coarse8 as Coarse8Kernel<ScanCode<S>, ScanQueryMap<S::List>>>::State>,
    tiled: Option<TiledCoarse>,
    coarse_pool: Vec<HugeBuf>,
    table_bufs: BufPool,
    coarse_bufs: BufPool,
    /// The device rerank (`rerank = <kernel>` families, after `set_rerank`), its bf16 query table
    /// buffers, and its pooled f32 dot-product readback buffers.
    dr: Option<<S::Rerank as RerankKernel>::State>,
    dr_qbufs: Vec<Vec<u8>>,
    dr_obufs: Vec<HugeBuf>,
}

type StagedOffsets<Layout> = (Vec<u8>, HbmTensor<i32, m![1], Layout>);

struct ScanStaging<Blocks: M, Slots: M> {
    blocks: StagedOffsets<Blocks>,
    norms: StagedOffsets<Blocks>,
    slots: StagedOffsets<Slots>,
}

struct Stage<L: ScanProfile> {
    full: Option<ScanStaging<FullBlocksMap<L>, FullSlotsMap<L>>>,
    tail: Option<ScanStaging<TailBlocksMap<L>, TailSlotsMap<L>>>,
    valid: Vec<HbmScalar<i32>>,
}

impl<L: ScanProfile> Default for Stage<L> {
    fn default() -> Self {
        Self {
            full: None,
            tail: None,
            valid: Vec::new(),
        }
    }
}

type ScanArgs<'a, S, Blocks, Slots> = (
    &'a mut Device,
    &'a ScanQuery<S>,
    &'a ScanBase<S>,
    &'a ScanNorm<S>,
    &'a HbmTensor<i32, m![1], Blocks>,
    &'a HbmTensor<i32, m![1], Blocks>,
    &'a HbmTensor<i32, m![1], Slots>,
    &'a HbmScalar<i32>,
    &'a HbmScalar<i32>,
    &'a HbmScalar<i32>,
    &'a HbmScalar<i32>,
    &'a HbmScalar<i32>,
    &'a HbmScalar<i32>,
    &'a HbmScalar<i32>,
    &'a HbmScalar<i32>,
);

struct PendingScan {
    result: Pin<Box<dyn Future<Output = Result<HbmBuffer, furiosa_opt_std::Error>>>>,
    valid: [i32; 8],
    nsteps: usize,
    started: Instant,
    buf: HugeBuf,
}

impl PendingScan {
    /// Awaits kernel completion and reads back the output into `self.buf`.
    /// Returns `(buf, kernel_wait_secs, readback_secs)`.
    async fn readback(self, device: &mut Device) -> eyre::Result<(HugeBuf, f64, f64)> {
        let t_wait = Instant::now();
        let out = self.result.await?;
        let kernel_s = t_wait.elapsed().as_secs_f64();
        if log_launches() {
            let steps = &self.valid[..self.nsteps];
            let ms = self.started.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "    launch {} units, per step {steps:?}: kernel {ms:.2} ms (from submission)",
                self.valid[0]
            );
        }
        let t_read = Instant::now();
        let mut buf = self.buf;
        assert!(buf.capacity() >= out.size());
        buf.set_len(out.size());
        out.to_host(&mut device.pdma).output(&mut buf[..]).await?;
        let readback_s = t_read.elapsed().as_secs_f64();
        Ok((buf, kernel_s, readback_s))
    }
}

#[allow(clippy::too_many_arguments)]
async fn stage_scan<S: ShapeSpec, F, Blocks: M, Slots: M, Output: M + 'static>(
    dev: &mut Device,
    kernel: F,
    staging: &mut Option<ScanStaging<Blocks, Slots>>,
    counts: &mut [HbmScalar<i32>],
    query: &ScanQuery<S>,
    base: &ScanBase<S>,
    norms: &ScanNorm<S>,
    block_ids: &[i32],
    slot_offsets: &[i32],
    valid: &[i32; 8],
    buf: HugeBuf,
) -> eyre::Result<PendingScan>
where
    F: for<'a> DeviceFn<ScanArgs<'a, S, Blocks, Slots>, Output = HbmTensor<i32, m![1], Output>>,
{
    let ScanStaging {
        blocks: (mut codes_buf, mut codes_hbm),
        norms: (mut norms_buf, mut norms_hbm),
        slots: (mut slots_buf, mut slots_hbm),
    } = match staging.take() {
        Some(staging) => staging,
        None => ScanStaging {
            blocks: staged(dev).await?,
            norms: staged(dev).await?,
            slots: staged(dev).await?,
        },
    };
    let rows = list_scan::rows::<S::List>();
    let code_bytes = (rows * S::Profile::CODE_BYTES) as i32;
    let norm_bytes = (rows * 4) as i32;
    let padding_norm = (LB::<S>::SIZE as i32 - 1) * norm_bytes;
    let n = block_ids.len();
    let codes_i32 = &mut bytemuck::cast_slice_mut::<u8, i32>(&mut codes_buf)[..n];
    let norms_i32 = &mut bytemuck::cast_slice_mut::<u8, i32>(&mut norms_buf)[..n];
    // The sparse gather skips unused code blocks. Their norms come from the padding block.
    for ((c, norm), &block) in codes_i32
        .iter_mut()
        .zip(norms_i32.iter_mut())
        .zip(block_ids)
    {
        *c = block.max(0) * code_bytes;
        *norm = if block < 0 {
            padding_norm
        } else {
            block * norm_bytes
        };
    }
    bytemuck::cast_slice_mut::<u8, i32>(&mut slots_buf).copy_from_slice(slot_offsets);
    codes_buf = put_hbm(dev, codes_buf, &mut codes_hbm).await?;
    norms_buf = put_hbm(dev, norms_buf, &mut norms_hbm).await?;
    slots_buf = put_hbm(dev, slots_buf, &mut slots_hbm).await?;
    // `counts[LJ::SIZE..]` are initialized to 0 in `Engine::init` and never read by the kernel.
    debug_assert!(valid[LJ::<S>::SIZE..].iter().all(|&v| v == 0));
    for (count, &n) in counts[..LJ::<S>::SIZE]
        .iter_mut()
        .zip(&valid[..LJ::<S>::SIZE])
    {
        HbmScalar::from_host(n, &mut dev.pdma).output(count).await?;
    }

    let stage = staging.insert(ScanStaging {
        blocks: (codes_buf, codes_hbm),
        norms: (norms_buf, norms_hbm),
        slots: (slots_buf, slots_hbm),
    });
    let [v0, v1, v2, v3, v4, v5, v6, v7] = &*counts else {
        unreachable!()
    };
    let started = Instant::now();
    let submitted = launch(
        kernel,
        (
            dev,
            query,
            base,
            norms,
            &stage.blocks.1,
            &stage.norms.1,
            &stage.slots.1,
            v0,
            v1,
            v2,
            v3,
            v4,
            v5,
            v6,
            v7,
        ),
    )
    .submit()
    .accepted()?;
    let result = Box::pin(async move { Ok(submitted.await?.into_buffer()) });
    Ok(PendingScan {
        result,
        valid: *valid,
        nsteps: LJ::<S>::SIZE,
        started,
        buf,
    })
}

/// A batch whose candidates are picked, waiting for its device rerank.
struct DrBatch {
    job: Job,
    t0: Instant,
    cands: Vec<Vec<(i32, u32)>>,
    qtab: Vec<u8>,
    qoff: Vec<i32>,
    coff: Vec<i32>,
}

/// Coarse-probe payload handed from Stage 1 (encode) to Stage 2 (probe + route).
enum EncodedCoarse {
    /// Fast path: pre-encoded bf16 coarse query chunks (empty when `S::Coarse8::ENABLED`).
    Compiled(Vec<Vec<u8>>),
    /// Tiled-coarse path: optional PCA-projected f32 rows (`None` without PCA, so Stage 2
    /// borrows the original query slice directly).
    Tiled(Option<Vec<f32>>),
}

/// A batch's scan query table (one byte per element) in a THP buffer (parallel in the calling pool).
fn encode_table<S: ShapeSpec>(
    quant: &engine::Quant<S::Profile>,
    rows: &[f32],
    dim: usize,
    pool: &BufPool,
) -> Vec<u8> {
    let mut buf = take_buf(pool, LI::<S>::SIZE * LK::<S>::SIZE);
    buf.par_chunks_mut(LK::<S>::SIZE)
        .enumerate()
        .for_each(|(i, o)| quant.query(o, rows.get(i * dim..(i + 1) * dim)));
    buf
}

/// A batch's coarse inputs, one bf16 buffer per chunk of `CI` queries.
fn encode_coarse<S: ShapeSpec>(
    rows: &[f32],
    dim: usize,
    metric: Metric,
    pool: &BufPool,
) -> Vec<Vec<u8>> {
    rows.chunks(CI::<S>::SIZE * dim)
        .map(|chunk| {
            let mut buf = take_buf(pool, CI::<S>::SIZE * CK::<S>::SIZE * 2);
            let words: &mut [u16] = bytemuck::cast_slice_mut(&mut buf);
            words
                .par_chunks_mut(CK::<S>::SIZE)
                .enumerate()
                .for_each(|(i, o)| {
                    augment_row_bits(o, chunk.get(i * dim..(i + 1) * dim), dim, false, metric)
                });
            buf
        })
        .collect()
}

#[inline]
fn probe_layout<S: ShapeSpec>() -> (usize, usize) {
    if S::Coarse8::ENABLED {
        (S::Coarse8::PARTS, S::Coarse8::KEYS)
    } else {
        (S::Coarse::PARTS, S::Coarse::KEYS)
    }
}

#[inline]
fn probe_at<S: ShapeSpec>(i: usize, part: usize, k: usize) -> usize {
    if S::Coarse8::ENABLED {
        S::Coarse8::at(i, part, k)
    } else {
        S::Coarse::at(i, part, k)
    }
}

impl<S: ShapeSpec> Engine<S> {
    /// Rows per block.
    const ROWS: usize = list_scan::rows::<S::List>();
    const SLOTS: usize = LS::<S>::SIZE;
    const UNITS: usize = LT::<S>::SIZE * LUT::SIZE;
    const UNITS2: usize = L2T::<S>::SIZE * LUT::SIZE;

    const CHECK: () = {
        assert!(list_scan::rows::<S::List>() == S::Profile::ROWS);
        assert!(list_scan::score_shift::<S::List>() == S::Profile::RS);
        assert!(LB::<S>::SIZE == S::Profile::BLOCKS);
        assert!(list_scan::e2m1::<S::List>() == S::Profile::E2M1);
        assert!(LB::<S>::SIZE * Self::ROWS * S::Profile::CODE_BYTES <= i32::MAX as usize);
        assert!(LB::<S>::SIZE * Self::ROWS * 4 <= i32::MAX as usize);
        assert!(LI::<S>::SIZE * LK::<S>::SIZE <= i32::MAX as usize);
        assert!(LJ::<S>::SIZE <= 8);
    };
}

impl<S: ShapeSpec> SearchShape<S::Profile> for Engine<S> {
    const MAX_BATCH: usize = LI::<S>::SIZE;

    /// Largest `nprobe` the device probe's merge supports.
    fn max_nprobe() -> usize {
        let (parts, keys) = probe_layout::<S>();
        NLIST.min(parts * keys)
    }

    fn has_rerank(&self) -> bool {
        self.dr.is_some()
    }

    fn clear_rerank(&mut self) {
        self.dr = None;
    }

    fn take_scan_time(&mut self) -> [f64; 3] {
        std::mem::take(&mut self.sub)
    }

    fn take_rerank_time(&self) -> [u64; 2] {
        std::array::from_fn(|i| self.core[i].swap(0, std::sync::atomic::Ordering::Relaxed))
    }

    fn new() -> Self {
        let () = Self::CHECK;
        Self {
            coarse_buf: HugeBuf::default(),
            sub: [0.0; 3],
            core: Arc::new(Default::default()),
            list_bufs: Vec::new(),
            queries: Vec::new(),
            tables: Vec::new(),
            stage: [Box::default(), Box::default()],
            list_ids: None,
            centroids: None,
            c8: None,
            tiled: None,
            coarse_pool: Vec::new(),
            table_bufs: Default::default(),
            coarse_bufs: Default::default(),
            dr: None,
            dr_qbufs: Vec::new(),
            dr_obufs: Vec::new(),
        }
    }

    /// Uploads the centroids the searches probe (`dim` dimensions, as the device sees them).
    async fn set_centroids(
        &mut self,
        dev: &mut Device,
        quant: &engine::Quant<S::Profile>,
        c: &[f32],
        dim: usize,
    ) -> eyre::Result<()> {
        self.init(dev).await?;
        if c.len() / dim == NLIST && dim <= CK::<S>::SIZE - 4 {
            self.centroids = Some(upload_centroids::<S::Coarse>(dev, quant.metric, c, dim).await?);
            self.c8 = S::Coarse8::centroids(dev, quant, c, dim).await?;
            self.tiled = None;
        } else {
            self.centroids = None;
            self.c8 = None;
            self.tiled = Some(TiledCoarse::new(dev, quant.metric, c, dim).await?);
        }
        Ok(())
    }

    /// Nearest of centroids `c` for every row.
    async fn assign(
        &mut self,
        dev: &mut Device,
        metric: Metric,
        rows: &[f32],
        dim: usize,
        c: &[f32],
    ) -> eyre::Result<Vec<u32>> {
        eyre::ensure!(
            dim > 0 && !c.is_empty() && c.len().is_multiple_of(dim),
            "invalid centroid matrix"
        );
        eyre::ensure!(rows.len().is_multiple_of(dim), "invalid query matrix");
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        if c.chunks(dim).skip(1).all(|row| row == &c[..dim]) {
            return Ok(vec![(c.len() / dim - 1) as u32; rows.len() / dim]);
        }
        if c.len() / dim != NLIST || dim > CK::<S>::SIZE - 4 {
            return TiledCoarse::new(dev, metric, c, dim)
                .await?
                .probe(dev, rows, 1)
                .await;
        }
        self.init(dev).await?;
        let c = upload_centroids::<S::Coarse>(dev, metric, c, dim).await?;
        let mut out = vec![0u32; rows.len() / dim];
        for (chunk, o) in rows
            .chunks(CI::<S>::SIZE * dim)
            .zip(out.chunks_mut(CI::<S>::SIZE))
        {
            let q = self.upload_queries(dev, metric, chunk, dim).await?;
            let buf = std::mem::take(&mut self.coarse_buf);
            self.coarse_buf = self.coarse_into(dev, &q, &c, buf).await?;
            let s: &[i32] = bytemuck::cast_slice(&self.coarse_buf);
            // The best of each partition's rank-0 keys (negated: the smallest value).
            o.par_iter_mut().enumerate().for_each(|(i, o)| {
                let v = (0..S::Coarse::PARTS)
                    .map(|p| s[S::Coarse::at(i, p, 0)])
                    .min()
                    .unwrap();
                *o = (-v & 0xFFF) as u32;
            });
            self.queries.push(q);
        }
        Ok(out)
    }

    /// One device batch, start to finish.
    async fn search_once(
        &mut self,
        cx: &mut engine::Ctx<'_, S::Profile>,
        queries: &[f32],
        k: usize,
        nprobe: usize,
        allow: Option<&Filter>,
    ) -> eyre::Result<Vec<Vec<Neighbor>>> {
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        let projected = cx.pca.map(|p| p.project(queries));
        let rows = projected.as_deref().unwrap_or(queries);
        let b = queries.len() / cx.dim;
        let dim = rows.len() / b;
        let dev = &mut *cx.device;
        // Timestamps for `st.call[0..6]`: table upload, coarse upload, coarse probe, probe+route, scan, rerank.
        let mut t = [Instant::now(); 7];
        let mut table = self.upload_table(dev, cx.quant, rows, dim).await?;
        t[1] = Instant::now();
        let mut probes = Vec::with_capacity(b * nprobe);
        let mut buf = self.coarse_pool.pop().unwrap_or_default();
        let host_max = if cx.params.host_coarse > 0 {
            cx.params.host_coarse
        } else if dim <= 128 {
            16
        } else {
            4
        };
        if b <= host_max {
            t[2] = Instant::now();
            probes = pooled(|| cx.host.probe(rows, nprobe));
            t[3] = Instant::now();
        } else if self.centroids.is_none() || nprobe > Self::max_nprobe() {
            if self.tiled.is_none() {
                self.tiled =
                    Some(TiledCoarse::new(dev, cx.quant.metric, &cx.host.centroids, dim).await?);
            }
            t[2] = Instant::now();
            probes = self.tiled.as_mut().unwrap().probe(dev, rows, nprobe).await?;
            t[3] = Instant::now();
        } else if let Some(c8) = &self.c8 {
            t[2] = Instant::now();
            (table, buf) = S::Coarse8::run(dev, table, c8, buf).await?;
            t[3] = Instant::now();
            profiled("coarse", b);
            probes = pooled(|| probe::<S>(bytemuck::cast_slice(&buf), b, nprobe));
        } else {
            for (c, chunk) in rows.chunks(CI::<S>::SIZE * dim).enumerate() {
                let q = self.upload_queries(dev, cx.quant.metric, chunk, dim).await?;
                t[2] = Instant::now();
                buf = self
                    .coarse_into(dev, &q, self.centroids.as_ref().unwrap(), buf)
                    .await?;
                t[3] = Instant::now();
                profiled("coarse", b);
                self.queries.push(q);
                probes.extend(pooled(|| {
                    probe::<S>(
                        bytemuck::cast_slice(&buf),
                        (b - c * CI::<S>::SIZE).min(CI::<S>::SIZE),
                        nprobe,
                    )
                }));
            }
        }
        self.coarse_pool.push(buf);
        let units = pooled(|| route::<S>(&probes, nprobe, cx.lay));
        t[4] = Instant::now();
        let mut list_pool = std::mem::take(&mut self.list_bufs);
        let bufs = self
            .scan(dev, &table, cx.shards, cx.norms, &units, &mut list_pool)
            .await?;
        t[5] = Instant::now();
        profiled("scan", b);
        self.tables.push(table);
        let found = pooled(|| {
            let mut found = rerank::<S>(
                cx.quant.metric,
                queries,
                cx.dim,
                0,
                true,
                cx.lay,
                &units,
                &bufs,
                k,
                cx.params.rerank.max(k),
                allow,
                &self.core,
            );
            merge_overflow(cx.overflow, cx.quant.metric, cx.dim, queries, &mut found, k, allow);
            found
        });
        list_pool.extend(bufs);
        self.list_bufs = list_pool;
        t[6] = Instant::now();
        let st = &mut *cx.stats;
        for (i, s) in st.call.iter_mut().enumerate() {
            *s += (t[i + 1] - t[i]).as_secs_f64();
        }
        st.batches += 1;
        st.units += units.block.len();
        st.latency.push((t[6] - t[0]).as_secs_f64());
        Ok(found)
    }

    /// Streams batches from `src` through a pipeline until it ends: each device step probes up to `ahead` batches
    /// past the one it scans, while the host encodes, routes and reranks other batches on the rayon pool. Each
    /// batch's results go to its `done` from the pool.
    ///
    /// Stat indices recorded here:
    /// - `st.device`: `[0]` query uploads, `[1]` coarse probe, `[2]` wait for routing, `[3]` scan + device rerank, `[4]` wait for encoding.
    /// - `st.host`: `[0]` probe merge, `[1]` routing, `[2]` host rerank / candidate selection.
    async fn stream<Src: Source>(
        &mut self,
        cx: &mut engine::Ctx<'_, S::Profile>,
        src: &mut Src,
    ) -> eyre::Result<()> {
        let od = cx.dim;
        let ddim = cx.pca.map_or(od, |p| p.dp);
        let (metric, rerank_min, ahead) = (cx.quant.metric, cx.params.rerank, cx.params.ahead);
        let dev = &mut *cx.device;
        let st = &mut *cx.stats;
        let (route_tx, route_rx) =
            mpsc::channel::<eyre::Result<(usize, Units, Vec<HugeBuf>, [f64; 2])>>();
        // Reranked batches hand back their scan buffers, optional latency (`None` for device rerank), and host time.
        let (back_tx, back_rx) =
            mpsc::channel::<eyre::Result<(Vec<HugeBuf>, Option<f64>, f64)>>();
        let (cand_tx, cand_rx) = mpsc::channel::<eyre::Result<DrBatch>>();
        // Completed device reranks hand back their pooled output buffer and end-to-end batch latency.
        let (dr_back_tx, dr_back_rx) = mpsc::channel::<eyre::Result<(HugeBuf, f64)>>();
        let (mut dr_sent, mut dr_done, mut dr_returned) = (0, 0, 0);
        let (dr_lay, dr_ov) = (cx.lay.clone(), cx.overflow.clone());
        let (enc_tx, enc_rx) = mpsc::channel::<eyre::Result<(usize, Vec<u8>, EncodedCoarse)>>();
        let mut enc_tx = Some(enc_tx);
        let mut route_tx = Some(route_tx);
        let mut cand_tx = Some(cand_tx);
        let mut back_tx = Some(back_tx);
        let mut dr_back_tx = Some(dr_back_tx);
        let (quant, pca, tp, cp) = (
            cx.quant.clone(),
            cx.pca.cloned(),
            self.table_bufs.clone(),
            self.coarse_bufs.clone(),
        );
        let mut list_pool = std::mem::take(&mut self.list_bufs);
        let mut jobs: BTreeMap<usize, (Job, Instant)> = BTreeMap::new();
        let (mut encoded, mut queued, mut routed) =
            (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
        let (mut fetched, mut probed, mut scanned, mut returned) = (0, 0, 0, 0);
        let mut ended = false;
        let back = |(bufs, l, r): (Vec<HugeBuf>, Option<f64>, f64),
                    pool: &mut Vec<HugeBuf>,
                    st: &mut Stats| {
            pool.extend(bufs);
            if let Some(l) = l {
                st.latency.push(l);
            }
            st.host[2] += r;
        };
        let result: eyre::Result<()> = async {
            loop {
                // Stage 1: keep encodes up to four batches ahead of probes; block only when none is in flight.
                while !ended && fetched < scanned + ahead + 4 {
                    let job = match src.next(fetched == scanned).await {
                        Next::Job(job) => job,
                        Next::End => {
                            ended = true;
                            enc_tx = None;
                            break;
                        }
                    };
                    let use_tiled = self.centroids.is_none() || job.nprobe > Self::max_nprobe();
                    let (tx, rows, range, quant, tp, cp, pca, id) = (
                        enc_tx.as_ref().unwrap().clone(),
                        job.rows.clone(),
                        job.range.clone(),
                        quant.clone(),
                        tp.clone(),
                        cp.clone(),
                        pca.clone(),
                        fetched,
                    );
                    rayon::spawn(move || {
                        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            let rows = &rows[range.start * od..range.end * od];
                            let projected = pca.as_ref().map(|p| p.project(rows));
                            let dev_rows = projected.as_deref().unwrap_or(rows);
                            let table = encode_table::<S>(&quant, dev_rows, ddim, &tp);
                            let coarse = if use_tiled {
                                EncodedCoarse::Tiled(projected)
                            } else if S::Coarse8::ENABLED {
                                EncodedCoarse::Compiled(Vec::new())
                            } else {
                                EncodedCoarse::Compiled(encode_coarse::<S>(
                                    dev_rows, ddim, metric, &cp,
                                ))
                            };
                            (id, table, coarse)
                        }))
                        .map_err(|_| eyre::eyre!("encode worker panicked"));
                        let _ = tx.send(res);
                    });
                    jobs.insert(fetched, (job, Instant::now()));
                    fetched += 1;
                }
                // Stage 2: probes run `ahead` batches past the scan so the device does not idle while the host routes.
                while probed < fetched && probed <= scanned + ahead {
                    let (b, nprobe) = {
                        let (j, _) = &jobs[&probed];
                        (j.range.len(), j.nprobe)
                    };
                    let te = Instant::now();
                    while !encoded.contains_key(&probed) {
                        let (id, t, c) = enc_rx.recv()??;
                        encoded.insert(id, (t, c));
                    }
                    let (table_bytes, coarse) = encoded.remove(&probed).unwrap();
                    let tt = Instant::now();
                    let mut table = self.put_table(dev, table_bytes).await?;
                    st.device[4] += (tt - te).as_secs_f64();
                    st.device[0] += tt.elapsed().as_secs_f64();
                    let (tx, lay, id) = (route_tx.as_ref().unwrap().clone(), cx.lay.clone(), probed);
                    match coarse {
                        EncodedCoarse::Tiled(projected) => {
                            if self.tiled.is_none() {
                                self.tiled = Some(
                                    TiledCoarse::new(dev, metric, &cx.host.centroids, ddim).await?,
                                );
                            }
                            let tb = Instant::now();
                            let probes = {
                                let (j, _) = &jobs[&probed];
                                let q_for_coarse = projected
                                    .as_deref()
                                    .unwrap_or(&j.rows[j.range.start * od..j.range.end * od]);
                                self.tiled
                                    .as_mut()
                                    .unwrap()
                                    .probe(dev, q_for_coarse, nprobe)
                                    .await?
                            };
                            st.device[1] += tb.elapsed().as_secs_f64();
                            queued.insert(probed, table);
                            rayon::spawn_fifo(move || {
                                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                                    || {
                                        let t1 = Instant::now();
                                        let units = route::<S>(&probes, nprobe, &lay);
                                        (id, units, Vec::new(), [0.0, t1.elapsed().as_secs_f64()])
                                    },
                                ))
                                .map_err(|_| eyre::eyre!("route worker panicked"));
                                let _ = tx.send(res);
                            });
                        }
                        EncodedCoarse::Compiled(coarse_bytes) => {
                            let mut bufs = Vec::new();
                            if let Some(c8) = &self.c8 {
                                let tb = Instant::now();
                                let buf = self.coarse_pool.pop().unwrap_or_default();
                                let out;
                                (table, out) = S::Coarse8::run(dev, table, c8, buf).await?;
                                bufs.push(out);
                                st.device[1] += tb.elapsed().as_secs_f64();
                            }
                            for chunk in coarse_bytes {
                                let ta = Instant::now();
                                let q = self.put_queries(dev, chunk).await?;
                                let tb = Instant::now();
                                let buf = self.coarse_pool.pop().unwrap_or_default();
                                bufs.push(
                                    self.coarse_into(dev, &q, self.centroids.as_ref().unwrap(), buf)
                                        .await?,
                                );
                                self.queries.push(q);
                                st.device[0] += (tb - ta).as_secs_f64();
                                st.device[1] += tb.elapsed().as_secs_f64();
                            }
                            queued.insert(probed, table);
                            // Use the global pool to fill the pipeline; the prep pool cannot route fast enough.
                            let route_job = move || {
                                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                                    || {
                                        let t = Instant::now();
                                        let chunk = if S::Coarse8::ENABLED {
                                            LI::<S>::SIZE
                                        } else {
                                            CI::<S>::SIZE
                                        };
                                        let probes: Vec<u32> = bufs
                                            .iter()
                                            .enumerate()
                                            .flat_map(|(c, buf)| {
                                                probe::<S>(
                                                    bytemuck::cast_slice(buf),
                                                    (b - c * chunk).min(chunk),
                                                    nprobe,
                                                )
                                            })
                                            .collect();
                                        let t1 = Instant::now();
                                        let units = route::<S>(&probes, nprobe, &lay);
                                        (
                                            id,
                                            units,
                                            bufs,
                                            [(t1 - t).as_secs_f64(), t1.elapsed().as_secs_f64()],
                                        )
                                    },
                                ))
                                .map_err(|_| eyre::eyre!("route worker panicked"));
                                let _ = tx.send(res);
                            };
                            rayon::spawn_fifo(route_job);
                        }
                    }
                    probed += 1;
                }
                if ended && probed == fetched {
                    route_tx = None;
                }
                while let Ok(r) = back_rx.try_recv() {
                    back(r?, &mut list_pool, st);
                    returned += 1;
                }
                while let Ok(r) = dr_back_rx.try_recv() {
                    let (out_buf, lat) = r?;
                    self.dr_obufs.push(out_buf);
                    st.latency.push(lat);
                    dr_returned += 1;
                }
                if scanned == probed {
                    if ended && fetched == scanned {
                        break;
                    }
                    continue;
                }
                // Stage 3: await routed units and run the list scan on the device.
                let tw = Instant::now();
                while !routed.contains_key(&scanned) {
                    let (id, units, bufs, t) = route_rx.recv()??;
                    st.host[0] += t[0];
                    st.host[1] += t[1];
                    routed.insert(id, (units, bufs));
                }
                let (units, bufs) = routed.remove(&scanned).unwrap();
                self.coarse_pool.extend(bufs);
                let q = queued.remove(&scanned).unwrap();
                let ts = Instant::now();
                st.device[2] += (ts - tw).as_secs_f64();
                let bufs = self
                    .scan(dev, &q, cx.shards, cx.norms, &units, &mut list_pool)
                    .await?;
                self.tables.push(q);
                st.device[3] += ts.elapsed().as_secs_f64();
                st.units += units.block.len();
                st.batches += 1;
                // Stage 4: dispatch rerank (device-assisted or host exact).
                let (job, t0) = jobs.remove(&scanned).unwrap();
                let device_rerank = S::Rerank::ENABLED
                    && self.dr.is_some()
                    && cx.params.device_rerank
                    && cx.pca.is_none()
                    && od == S::Rerank::K
                    && job.range.len() <= S::Rerank::QUERIES
                    && rerank_min.max(job.k) == S::Rerank::C;
                if device_rerank {
                    let (tx, back, lay) = (
                        cand_tx.as_ref().unwrap().clone(),
                        back_tx.as_ref().unwrap().clone(),
                        cx.lay.clone(),
                    );
                    let qtab = self
                        .dr_qbufs
                        .pop()
                        .unwrap_or_else(|| huge_buf(S::Rerank::QBYTES));
                    rayon::spawn(move || {
                        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            let t = Instant::now();
                            let nb = job.range.len();
                            let keys: Vec<&[i32]> =
                                bufs.iter().map(|b| bytemuck::cast_slice(b)).collect();
                            let cands: Vec<Vec<(i32, u32)>> = (0..nb)
                                .into_par_iter()
                                .map_init(Vec::new, |heads, i| {
                                    let mut cand = Vec::with_capacity(2 * S::Rerank::C);
                                    candidates_into::<S>(
                                        i,
                                        &keys,
                                        &lay,
                                        &units,
                                        S::Rerank::C,
                                        job.allow.as_ref(),
                                        heads,
                                        &mut cand,
                                    );
                                    cand
                                })
                                .collect();
                            drop(keys);
                            let mut qtab = qtab;
                            let rows = &job.rows[job.range.start * od..job.range.end * od];
                            bytemuck::cast_slice_mut::<u8, u16>(&mut qtab[..nb * od * 2])
                                .par_chunks_mut(od)
                                .zip(rows.par_chunks(od))
                                .for_each(|(out_row, in_row)| {
                                    for (o, &v) in out_row.iter_mut().zip(in_row) {
                                        *o = half::bf16::from_f32(v).to_bits().to_le();
                                    }
                                });
                            // `qoff [T, UT, L]` is query order; `coff [T * J + j, UT, C]` holds query `L*u + j`'s candidates.
                            let qoff: Vec<i32> = (0..S::Rerank::QUERIES)
                                .map(|q| if q < nb { (q * od * 2) as i32 } else { 0 })
                                .collect();
                            let mut coff = vec![0i32; S::Rerank::QUERIES * S::Rerank::C];
                            for (q, c) in cands.iter().enumerate() {
                                let (u, j) = (q / RerankLane::SIZE, q % RerankLane::SIZE);
                                let at = ((u / RerankUnit::SIZE * RerankStep::SIZE + j)
                                    * RerankUnit::SIZE
                                    + u % RerankUnit::SIZE)
                                    * S::Rerank::C;
                                for (o, &(_, row)) in
                                    coff[at..at + S::Rerank::C].iter_mut().zip(c)
                                {
                                    *o = (row as usize * od * 2) as i32;
                                }
                            }
                            (
                                (bufs, None, t.elapsed().as_secs_f64()),
                                DrBatch {
                                    job,
                                    t0,
                                    cands,
                                    qtab,
                                    qoff,
                                    coff,
                                },
                            )
                        }));
                        match res {
                            Ok((back_msg, dr_batch)) => {
                                let _ = back.send(Ok(back_msg));
                                let _ = tx.send(Ok(dr_batch));
                            }
                            Err(_) => {
                                let _ = back.send(Err(eyre::eyre!("dr-cand worker panicked")));
                                let _ = tx.send(Err(eyre::eyre!("dr-cand worker panicked")));
                            }
                        }
                    });
                    dr_sent += 1;
                } else {
                    let (tx, lay, ov, core) = (
                        back_tx.as_ref().unwrap().clone(),
                        cx.lay.clone(),
                        cx.overflow.clone(),
                        self.core.clone(),
                    );
                    rayon::spawn(move || {
                        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            let t = Instant::now();
                            let rows = &job.rows[job.range.start * od..job.range.end * od];
                            let mut found = rerank::<S>(
                                metric,
                                rows,
                                od,
                                0,
                                true,
                                &lay,
                                &units,
                                &bufs,
                                job.k,
                                rerank_min.max(job.k),
                                job.allow.as_ref(),
                                &core,
                            );
                            merge_overflow(
                                &ov,
                                metric,
                                od,
                                rows,
                                &mut found,
                                job.k,
                                job.allow.as_ref(),
                            );
                            (job.done)(found);
                            (
                                bufs,
                                Some(t0.elapsed().as_secs_f64()),
                                t.elapsed().as_secs_f64(),
                            )
                        }))
                        .map_err(|_| eyre::eyre!("rerank worker panicked"));
                        let _ = tx.send(res);
                    });
                }
                scanned += 1;
                while let Ok(b) = cand_rx.try_recv() {
                    self.dr_launch(
                        dev,
                        st,
                        b?,
                        (od, metric, &dr_lay, &dr_ov),
                        dr_back_tx.as_ref().unwrap().clone(),
                    )
                    .await?;
                    dr_done += 1;
                }
            }
            // Drop parent senders before draining so any panicked worker closes its channel instead of deadlocking.
            enc_tx = None;
            route_tx = None;
            cand_tx = None;
            back_tx = None;
            while dr_done < dr_sent {
                let b = cand_rx.recv()??;
                self.dr_launch(
                    dev,
                    st,
                    b,
                    (od, metric, &dr_lay, &dr_ov),
                    dr_back_tx.as_ref().unwrap().clone(),
                )
                .await?;
                dr_done += 1;
            }
            dr_back_tx = None;
            while dr_returned < dr_sent {
                let (out_buf, lat) = dr_back_rx.recv()??;
                self.dr_obufs.push(out_buf);
                st.latency.push(lat);
                dr_returned += 1;
            }
            while returned < scanned {
                back(back_rx.recv()??, &mut list_pool, st);
                returned += 1;
            }
            Ok(())
        }
        .await;
        if result.is_err() {
            drop(enc_tx);
            drop(route_tx);
            drop(cand_tx);
            drop(back_tx);
            drop(dr_back_tx);
            while enc_rx.recv().is_ok() {}
            while let Ok(r) = route_rx.recv() {
                if let Ok((_, _, bufs, _)) = r {
                    self.coarse_pool.extend(bufs);
                }
            }
            while cand_rx.recv().is_ok() {}
            while let Ok(r) = back_rx.recv() {
                if let Ok((bufs, _, _)) = r {
                    list_pool.extend(bufs);
                }
            }
            while let Ok(r) = dr_back_rx.recv() {
                if let Ok((out_buf, _)) = r {
                    self.dr_obufs.push(out_buf);
                }
            }
        }
        self.list_bufs = list_pool;
        result
    }

    /// Uploads the bf16 rows for the device rerank (a no-op without a rerank kernel, or when the rows don't fit).
    async fn set_rerank(&mut self, dev: &mut Device, lay: &Layout) -> eyre::Result<()> {
        self.dr = S::Rerank::init(dev, lay).await?;
        Ok(())
    }
}

async fn drain_pending(dev: &mut Device, pending: Option<PendingScan>) {
    if let Some(p) = pending {
        let _ = p.readback(dev).await;
    }
}

impl<S: ShapeSpec> Engine<S> {
    async fn init(&mut self, dev: &mut Device) -> eyre::Result<()> {
        if self.list_ids.is_none() {
            let ids = HostTensor::<i32, CoarseIdsMap<S::Coarse>>::from_vec(0..CN::<S>::SIZE as i32);
            self.list_ids = Some(ids.to_hbm(&mut dev.pdma).await?);
        }
        for st in &mut self.stage {
            while st.valid.len() < 8 {
                st.valid
                    .push(HbmScalar::<i32>::from_host(0, &mut dev.pdma).await?);
            }
        }
        Ok(())
    }

    /// The best lists of up to `CI` augmented queries against centroids `c`, as negated keys read into
    /// `buf` in the native layout (index with `S::Coarse::at`; the list is `key & 0xFFF`).
    async fn coarse_into(
        &self,
        dev: &mut Device,
        q: &HbmTensor<bf16, m![1], CoarseQueryMap<S::Coarse>>,
        c: &HbmTensor<bf16, m![1], CoarseCentroidsMap<S::Coarse>>,
        mut buf: HugeBuf,
    ) -> eyre::Result<HugeBuf> {
        let out = S::Coarse::score(dev, q, c, self.list_ids.as_ref().unwrap()).await?;
        let bytes = out.size();
        debug_assert_eq!(
            bytes,
            CI::<S>::SIZE * S::Coarse::PARTS * S::Coarse::KEYS * 4
        );
        if buf.capacity() < bytes {
            buf = HugeBuf::new(bytes);
        }
        buf.set_len(bytes);
        out.to_host(&mut dev.pdma).output(&mut buf[..]).await?;
        Ok(buf)
    }

    /// Scans `units` launch by launch; returns one output buffer per launch, taken from `pool`.
    async fn scan(
        &mut self,
        dev: &mut Device,
        q: &ScanQuery<S>,
        shards: &[engine::Shard<S::Profile>],
        norms: Option<&[engine::NormT<S::Profile>]>,
        units: &Units,
        pool: &mut Vec<HugeBuf>,
    ) -> eyre::Result<Vec<HugeBuf>> {
        let mut bufs = Vec::new();
        let mut pending: Option<PendingScan> = None;
        let full_bytes = Self::UNITS * Self::SLOTS * LKT::<S>::SIZE * 4;
        // Submit the current scan before reading back the previous one. Alternate staging sets so
        // uploading the next offsets cannot overwrite inputs still in use by the previous scan.
        for (i, (shard, blocks, slots, valid)) in units.launches.iter().enumerate() {
            let t = Instant::now();
            let stage = &mut self.stage[i % 2];
            let (base, norm, ..) = &shards[*shard];
            let norm = norms.map_or(norm, |tables| &tables[*shard]);
            let buf = pool.pop().unwrap_or_else(|| HugeBuf::new(full_bytes));
            let next_res = if blocks.len() == Self::UNITS * LJ::<S>::SIZE {
                stage_scan::<S, _, _, _, _>(
                    dev,
                    list_scan::scan,
                    &mut stage.full,
                    &mut stage.valid,
                    q,
                    base,
                    norm,
                    blocks,
                    slots,
                    valid,
                    buf,
                )
                .await
            } else {
                stage_scan::<S, _, _, _, _>(
                    dev,
                    list_scan::scan,
                    &mut stage.tail,
                    &mut stage.valid,
                    q,
                    base,
                    norm,
                    blocks,
                    slots,
                    valid,
                    buf,
                )
                .await
            };
            let next = match next_res {
                Ok(next) => next,
                Err(err) => {
                    drain_pending(dev, pending.take()).await;
                    return Err(err);
                }
            };
            self.sub[0] += t.elapsed().as_secs_f64();
            if let Some(previous) = pending.replace(next) {
                match previous.readback(dev).await {
                    Ok((b, kernel_s, readback_s)) => {
                        bufs.push(b);
                        self.sub[1] += kernel_s;
                        self.sub[2] += readback_s;
                    }
                    Err(err) => {
                        drain_pending(dev, pending.take()).await;
                        return Err(err);
                    }
                }
            }
        }
        if let Some(last) = pending.take() {
            let (b, kernel_s, readback_s) = last.readback(dev).await?;
            bufs.push(b);
            self.sub[1] += kernel_s;
            self.sub[2] += readback_s;
        }
        Ok(bufs)
    }

    /// Augments on the prep pool. Return the tensor to `queries` once the kernels that read it have run.
    async fn upload_queries(
        &mut self,
        dev: &mut Device,
        metric: Metric,
        rows: &[f32],
        dim: usize,
    ) -> eyre::Result<HbmTensor<bf16, m![1], CoarseQueryMap<S::Coarse>>> {
        let mut buf = take_buf(&self.coarse_bufs, CI::<S>::SIZE * CK::<S>::SIZE * 2);
        let words: &mut [u16] = bytemuck::cast_slice_mut(&mut buf);
        crate::host::prep_pool().install(|| {
            words
                .par_chunks_mut(CK::<S>::SIZE)
                .enumerate()
                .for_each(|(i, o)| {
                    augment_row_bits(o, rows.get(i * dim..(i + 1) * dim), dim, false, metric)
                })
        });
        self.put_queries(dev, buf).await
    }

    /// Uploads pre-encoded coarse queries ([`encode_coarse`]), returning the host THP buffer to `coarse_bufs`.
    async fn put_queries(
        &mut self,
        dev: &mut Device,
        bytes: Vec<u8>,
    ) -> eyre::Result<HbmTensor<bf16, m![1], CoarseQueryMap<S::Coarse>>> {
        let mut hbm = match self.queries.pop() {
            Some(hbm) => hbm,
            None => HbmTensor::alloc(dev)?,
        };
        let buf = put_hbm(dev, bytes, &mut hbm).await?;
        self.coarse_bufs.lock().unwrap().push(buf);
        Ok(hbm)
    }

    /// Uploads a pre-encoded scan query table ([`encode_table`]), returning the host THP buffer to `table_bufs`.
    async fn put_table(&mut self, dev: &mut Device, bytes: Vec<u8>) -> eyre::Result<ScanQuery<S>> {
        let mut hbm = match self.tables.pop() {
            Some(hbm) => hbm,
            None => HbmTensor::alloc(dev)?,
        };
        let buf = put_hbm(dev, bytes, &mut hbm).await?;
        self.table_bufs.lock().unwrap().push(buf);
        Ok(hbm)
    }

    /// The list scan's query table for one batch; return it to `tables` after the scan. Small batches
    /// encode on the calling thread.
    async fn upload_table(
        &mut self,
        dev: &mut Device,
        quant: &engine::Quant<S::Profile>,
        rows: &[f32],
        dim: usize,
    ) -> eyre::Result<ScanQuery<S>> {
        let mut buf = take_buf(&self.table_bufs, LI::<S>::SIZE * LK::<S>::SIZE);
        let row = |(i, o): (usize, &mut [u8])| quant.query(o, rows.get(i * dim..(i + 1) * dim));
        if rows.len() / dim > 64 {
            buf.par_chunks_mut(LK::<S>::SIZE).enumerate().for_each(row);
        } else {
            buf.chunks_mut(LK::<S>::SIZE).enumerate().for_each(row);
        }
        self.put_table(dev, buf).await
    }

    /// Launches one batch's device rerank, then finishes it on the pool: distances from the dot products and the
    /// rows' norms, top `k`.
    /// `ctx`: the original dimension, metric, layout and overflow.
    async fn dr_launch(
        &mut self,
        dev: &mut Device,
        st: &mut Stats,
        b: DrBatch,
        ctx: (usize, Metric, &Arc<Layout>, &Arc<Overflow>),
        dr_back_tx: mpsc::Sender<eyre::Result<(HugeBuf, f64)>>,
    ) -> eyre::Result<()> {
        let t = Instant::now();
        let DrBatch {
            job,
            t0,
            cands,
            qtab,
            qoff,
            coff,
        } = b;
        let units = job.range.len().div_ceil(RerankLane::SIZE) as i32;
        let out_buf = self
            .dr_obufs
            .pop()
            .unwrap_or_else(|| HugeBuf::new(S::Rerank::OBYTES));
        let (qtab, out_buf) =
            S::Rerank::run(dev, self.dr.as_mut().unwrap(), qtab, &qoff, &coff, units, out_buf)
                .await?;
        self.dr_qbufs.push(qtab);
        st.device[3] += t.elapsed().as_secs_f64();
        let (od, metric, lay, ov) = (ctx.0, ctx.1, ctx.2.clone(), ctx.3.clone());
        rayon::spawn(move || {
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let dots: &[f32] = bytemuck::cast_slice(&out_buf);
                let rows = &job.rows[job.range.start * od..job.range.end * od];
                let mut found: Vec<Vec<Neighbor>> = cands
                    .par_iter()
                    .enumerate()
                    .map(|(q, c)| {
                        let (u, j) = (q / RerankLane::SIZE, q % RerankLane::SIZE);
                        let qv = &rows[q * od..(q + 1) * od];
                        let qn = if metric == Metric::L2 {
                            furivs_core::metric::dot(qv, qv)
                        } else {
                            0.0
                        };
                        let mut top = TopK::new(job.k);
                        for (ci, &(_, at)) in c.iter().enumerate() {
                            let id = lay.rows[at as usize];
                            if id == u32::MAX {
                                continue;
                            }
                            // `[T, UT, C, L]`: lane `j` holds query `L*u + j`'s diagonal dot product.
                            let dot = dots[(u * S::Rerank::C + ci) * RerankLane::SIZE + j];
                            let d = if metric == Metric::L2 {
                                qn + lay.norm2[at as usize] - 2.0 * dot
                            } else {
                                -dot
                            };
                            top.push(d, id);
                        }
                        top.into_sorted()
                    })
                    .collect();
                merge_overflow(&ov, metric, od, rows, &mut found, job.k, job.allow.as_ref());
                (job.done)(found);
                (out_buf, t0.elapsed().as_secs_f64())
            }))
            .map_err(|_| eyre::eyre!("dr-finish worker panicked"));
            let _ = dr_back_tx.send(res);
        });
        Ok(())
    }
}

async fn upload_centroids<C: CoarseKernel>(
    dev: &mut Device,
    metric: Metric,
    c: &[f32],
    dim: usize,
) -> eyre::Result<HbmTensor<bf16, m![1], CoarseCentroidsMap<C>>> {
    let c = augment(c, dim, C::N::SIZE, C::K::SIZE, true, metric);
    Ok(HostTensor::<bf16, CoarseCentroidsMap<C>>::from_vec(c)
        .to_hbm(&mut dev.pdma)
        .await?)
}

/// Work units: up to `J` consecutive blocks of a list and up to `S` queries (`u32::MAX` = empty slot).
struct Units {
    /// First block and block count of each unit.
    block: Vec<i32>,
    nblk: Vec<u8>,
    slots: Vec<u32>,
    /// Kernel inputs per launch: shard, local block ids (`-1` = unused step) and slot byte offsets padded to
    /// the launch's capacity (`UNITS` or `UNITS2`), and per block step `j` the number of units with more
    /// than `j` blocks (units are ordered by block count).
    launches: Vec<(usize, Vec<i32>, Vec<i32>, [i32; 8])>,
    /// Per unit, `launch * UNITS + position in launch`.
    loc: Vec<u32>,
    /// Per query `q`, its (unit, slot) pairs are `pairs[start[q]..start[q + 1]]`.
    start: Vec<usize>,
    pairs: Vec<(u32, u8)>,
}

/// Groups each list's probing queries into units of `S`, one set per block of the list.
fn route<S: ShapeSpec>(probes: &[u32], nprobe: usize, lay: &Layout) -> Units {
    let slots_per_unit = Engine::<S>::SLOTS;
    let units_cap = Engine::<S>::UNITS;
    let units2_cap = Engine::<S>::UNITS2;
    let lb = LB::<S>::SIZE;
    let lj = LJ::<S>::SIZE;
    let lk = LK::<S>::SIZE;

    let nlist = lay.blocks.len();
    let nq = probes.len() / nprobe;
    let mut cnt = vec![0usize; nlist + 1];
    for &l in probes {
        cnt[l as usize + 1] += 1;
    }
    for l in 0..nlist {
        cnt[l + 1] += cnt[l];
    }
    // `pos[i]`: probe `i`'s position among its list's probing queries (slot chunk `pos / S`, slot `pos % S`).
    let mut by_list = vec![0u32; probes.len()];
    let mut pos = vec![0u32; probes.len()];
    let mut cur = cnt.clone();
    for (i, &l) in probes.iter().enumerate() {
        let c = &mut cur[l as usize];
        by_list[*c] = (i / nprobe) as u32;
        pos[i] = (*c - cnt[l as usize]) as u32;
        *c += 1;
    }
    // Flat block-run table: list `l`'s runs sit in `segs[seg_off[l]..seg_off[l + 1]]`.
    let mut seg_off = Vec::with_capacity(nlist + 1);
    let mut segs = Vec::with_capacity(nlist * 2);
    seg_off.push(0);
    for blocks in &lay.blocks {
        let mut b = blocks.start;
        while b < blocks.end {
            let local = b as usize % lb;
            if local == lb - 1 {
                b += 1;
                continue;
            }
            let end = blocks.end.min(b + (lb - 1 - local).min(lj) as u32);
            segs.push(b..end);
            b = end;
        }
        seg_off.push(segs.len());
    }
    let runs = |l: usize| seg_off[l + 1] - seg_off[l];
    let chunks = |l: usize| (cnt[l + 1] - cnt[l]).div_ceil(slots_per_unit);
    // Unit ids go list by list, then block run, then slot chunk: unit `(l, r, c)` is `ubase[l] + r * chunks(l) + c`.
    let mut ubase = vec![0usize; nlist + 1];
    for l in 0..nlist {
        ubase[l + 1] = ubase[l] + runs(l) * chunks(l);
    }
    let nu = ubase[nlist];
    let mut start = vec![0usize; nq + 1];
    for (q, p) in probes.chunks(nprobe).enumerate() {
        start[q + 1] = start[q] + p.iter().map(|&l| runs(l as usize)).sum::<usize>();
    }
    let mut u = Units {
        block: Vec::with_capacity(nu),
        nblk: Vec::with_capacity(nu),
        slots: vec![u32::MAX; nu * slots_per_unit],
        launches: Vec::new(),
        loc: Vec::new(),
        pairs: vec![(0, 0); start[nq]],
        start,
    };
    let mut owner = Vec::with_capacity(nu);
    for l in (0..nlist).filter(|&l| cnt[l + 1] > cnt[l]) {
        for bl in &segs[seg_off[l]..seg_off[l + 1]] {
            let b = bl.start;
            for c in 0..chunks(l) {
                u.block.push(b as i32);
                u.nblk.push((bl.end - b) as u8);
                owner.push((l as u32, c as u32));
            }
        }
    }
    // Minimum lengths keep small calls on one thread: a split wakes every pool worker (~50-100 us).
    u.slots
        .par_chunks_mut(slots_per_unit)
        .with_min_len(1024)
        .zip(&owner)
        .for_each(|(o, &(l, c))| {
            let q = &by_list[cnt[l as usize]..cnt[l as usize + 1]];
            let q = &q[c as usize * slots_per_unit..q.len().min((c as usize + 1) * slots_per_unit)];
            o[..q.len()].copy_from_slice(q);
        });
    let mut rest = &mut u.pairs[..];
    let mut per_query = Vec::with_capacity(nq);
    for q in 0..nq {
        let (h, t) = rest.split_at_mut(u.start[q + 1] - u.start[q]);
        per_query.push(h);
        rest = t;
    }
    per_query
        .into_par_iter()
        .with_min_len(64)
        .enumerate()
        .for_each(|(q, out)| {
            let mut k = 0;
            for i in q * nprobe..(q + 1) * nprobe {
                let l = probes[i] as usize;
                let (c, sl) = (
                    pos[i] as usize / slots_per_unit,
                    (pos[i] as usize % slots_per_unit) as u8,
                );
                for r in 0..runs(l) {
                    out[k] = ((ubase[l] + r * chunks(l) + c) as u32, sl);
                    k += 1;
                }
            }
        });
    // Units come in block order, so each shard's units are contiguous.
    u.loc = vec![0; u.block.len()];
    let mut i = 0;
    while i < u.block.len() {
        let shard = u.block[i] as usize / lb;
        let n = u.block[i..]
            .iter()
            .take(units_cap)
            .take_while(|&&b| b as usize / lb == shard)
            .count();
        // A `launch2` launch for a tail that fits one (compute runs over a launch's every unit, filled or
        // not); more small launches cost more in per-launch transfers than they save.
        let cap = if n > units2_cap { units_cap } else { units2_cap };
        let n = n.min(cap);
        let launch = u.launches.len();
        // 8-bucket counting sort by descending `nblk` (1..=LJ::SIZE <= 8), preserving relative order.
        debug_assert!(lj <= 8);
        let mut bucket = [0usize; 9];
        for v in i..i + n {
            bucket[u.nblk[v] as usize] += 1;
        }
        let mut off = [0usize; 9];
        let mut acc = 0usize;
        for nb in (1..=lj).rev() {
            off[nb] = acc;
            acc += bucket[nb];
        }
        let mut order = vec![0usize; n];
        for v in i..i + n {
            let nb = u.nblk[v] as usize;
            order[off[nb]] = v;
            off[nb] += 1;
        }
        // `[T, J, UT]`: block `j` of the unit at position `p`.
        let mut bv = vec![-1i32; cap * lj];
        let mut sv = vec![0i32; cap * slots_per_unit];
        let mut valid = [0i32; 8];
        for (p, &v) in order.iter().enumerate() {
            let (b, nb) = (u.block[v] as usize, u.nblk[v] as usize);
            for j in 0..nb {
                bv[(p / LUT::SIZE * lj + j) * LUT::SIZE + p % LUT::SIZE] = ((b + j) % lb) as i32;
            }
            valid[..nb].iter_mut().for_each(|c| *c += 1);
            u.loc[v] = (launch * units_cap + p) as u32;
        }
        sv.par_chunks_mut(slots_per_unit)
            .with_min_len(1024)
            .zip(&order)
            .for_each(|(o, &v)| {
                for (o, &q) in o
                    .iter_mut()
                    .zip(&u.slots[v * slots_per_unit..(v + 1) * slots_per_unit])
                {
                    *o = if q == u32::MAX {
                        0
                    } else {
                        q as i32 * lk as i32
                    };
                }
            });
        u.launches.push((shard, bv, sv, valid));
        i += n;
    }
    u
}

/// Top `nprobe` lists per query: a merge of the device's per-partition lists, each already in rank order.
/// A heap of partition heads reads only the keys it takes (`parts + nprobe` of `parts * keys`).
fn probe<S: ShapeSpec>(s: &[i32], b: usize, nprobe: usize) -> Vec<u32> {
    use std::cmp::Reverse;
    let (parts, keys) = probe_layout::<S>();
    assert!(
        nprobe <= parts * keys,
        "nprobe ({nprobe}) exceeds device probe capacity ({})",
        parts * keys
    );
    if b == 0 || nprobe == 0 {
        return Vec::new();
    }
    let mut out = vec![0u32; b * nprobe];
    out.par_chunks_mut(nprobe)
        .with_min_len(8)
        .enumerate()
        .for_each_init(
            || std::collections::BinaryHeap::<Reverse<(i32, u32, u32)>>::with_capacity(parts),
            |heap, (i, o)| {
                heap.clear();
                // Negated keys: the smallest head is the best list left.
                heap.extend((0..parts).map(|p| Reverse((s[probe_at::<S>(i, p, 0)], p as u32, 0))));
                for o in o.iter_mut() {
                    let Reverse((v, p, k)) = heap.pop().unwrap();
                    *o = (-v & 0xFFF) as u32;
                    if (k as usize) + 1 < keys {
                        heap.push(Reverse((
                            s[probe_at::<S>(i, p as usize, k as usize + 1)],
                            p,
                            k + 1,
                        )));
                    }
                }
            },
        );
    out
}

/// The `rerank` best device keys of query `i` across its units, as (key, block row); with `allow`, only rows
/// whose id it admits.
#[allow(dead_code)]
fn candidates<S: ShapeSpec>(
    i: usize,
    keys: &[&[i32]],
    lay: &Layout,
    units: &Units,
    rerank: usize,
    allow: Option<&Filter>,
) -> Vec<(i32, u32)> {
    let mut heads = Vec::new();
    let mut cand = Vec::with_capacity(2 * rerank);
    candidates_into::<S>(i, keys, lay, units, rerank, allow, &mut heads, &mut cand);
    cand
}

/// Scratch-reusing version of [`candidates`] for parallel batch rerank (avoids per-query `Vec` allocations).
#[allow(clippy::too_many_arguments)]
fn candidates_into<S: ShapeSpec>(
    i: usize,
    keys: &[&[i32]],
    lay: &Layout,
    units: &Units,
    rerank: usize,
    allow: Option<&Filter>,
    heads: &mut Vec<(i32, u32, u32, u8, u8)>,
    cand: &mut Vec<(i32, u32)>,
) {
    heads.clear();
    cand.clear();
    if rerank == 0 {
        return;
    }
    let units_cap = Engine::<S>::UNITS;
    let slots_per_unit = Engine::<S>::SLOTS;
    let rows = Engine::<S>::ROWS;
    let lkt = LKT::<S>::SIZE;

    let pairs = &units.pairs[units.start[i]..units.start[i + 1]];
    // `[T, UT, S / 8, KT, S % 8]`, negated keys, best first, 0 = none: a slot's keys sit 32 bytes apart.
    let slot = |u: usize, s: usize| {
        let at = units.loc[u] as usize;
        &keys[at / units_cap][(at % units_cap * (slots_per_unit / 8) + s / 8) * lkt * 8 + s % 8..]
    };
    // The key holds the row's global index mod 1024; the unit's first block fixes the step. Padding rows never
    // give valid keys, so no row lookup here (a cache miss per key) unless a filter needs the id.
    let row = |u: usize, v: i32| {
        let (id, b, per) = (
            (v.checked_neg()? & 0x3FF) as usize,
            units.block[u] as usize,
            1024 / rows,
        );
        let j = (id / rows + per - b % per) % per;
        let at = (b + j) * rows + id % rows;
        (j < units.nblk[u] as usize && allow.is_none_or(|a| a.allows(lay.rows[at])))
            .then_some(at as u32)
    };
    #[cfg(target_arch = "x86_64")]
    for &(u, s) in pairs {
        // SAFETY: prefetch has no side effects.
        unsafe {
            std::arch::x86_64::_mm_prefetch(
                slot(u as usize, s as usize).as_ptr().cast(),
                std::arch::x86_64::_MM_HINT_T0,
            )
        };
    }
    // Every key of the best `rerank` is at least the `rerank`-th best slot head (the heads are keys too), and a
    // slot's keys are sorted, so only slots whose head reaches it are read past their first valid key.
    for &(u, s) in pairs {
        let k = slot(u as usize, s as usize);
        for t in 0..lkt {
            let v = k[t * 8];
            if v == i32::MIN {
                continue;
            }
            if v >= 0 {
                break;
            }
            if let Some(at) = row(u as usize, v) {
                heads.push((-v, at, u, s, (t + 1) as u8));
                break;
            }
        }
    }
    let floor = if heads.len() >= rerank {
        heads
            .select_nth_unstable_by(rerank - 1, |a, b| b.0.cmp(&a.0))
            .1
            .0
            .max(1)
    } else {
        1
    };
    for &(head_key, at, u, s, next_t) in heads.iter() {
        if head_key < floor {
            continue;
        }
        cand.push((head_key, at));
        let k = slot(u as usize, s as usize);
        for t in next_t as usize..lkt {
            let v = k[t * 8];
            if v == i32::MIN {
                continue;
            }
            if v >= 0 || -v < floor {
                break;
            }
            if let Some(at) = row(u as usize, v) {
                cand.push((-v, at));
            }
        }
    }
    let n = rerank.min(cand.len());
    if n < cand.len() {
        if let Some(q) = keyq() {
            cand.select_nth_unstable_by(n, |a, b| (b.0 >> q).cmp(&(a.0 >> q)));
        } else {
            cand.select_nth_unstable_by(n, |a, b| b.0.cmp(&a.0));
        }
        cand.truncate(n);
    }
}

/// `KEYQ=n` (experiment): select candidates by `key >> n`, as a device merge that packs the probe index into a
/// key's low bits would.
fn keyq() -> Option<u32> {
    static Q: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *Q.get_or_init(|| std::env::var("KEYQ").ok().and_then(|v| v.parse().ok()))
}

/// Exact top `k` of each query in `queries` (original vectors): the `rerank` best device keys across the
/// query's units, reranked in f32. `queries` are the batch's queries from `first` on; `par`: spread them over the pool. With `allow`, candidates
/// whose id it excludes are dropped before the exact rerank.
#[allow(clippy::too_many_arguments)]
fn rerank<S: ShapeSpec>(
    metric: Metric,
    queries: &[f32],
    dim: usize,
    first: usize,
    par: bool,
    lay: &Layout,
    units: &Units,
    bufs: &[HugeBuf],
    k: usize,
    rerank: usize,
    allow: Option<&Filter>,
    core: &[std::sync::atomic::AtomicU64; 2],
) -> Vec<Vec<Neighbor>> {
    if lay.rows.is_empty() || queries.is_empty() {
        return vec![Vec::new(); queries.len() / dim];
    }
    let keys: Vec<&[i32]> = bufs.iter().map(|b| bytemuck::cast_slice(b)).collect();
    let bf16 = !lay.data16.is_empty();
    let one = |(heads, cand): &mut (Vec<(i32, u32, u32, u8, u8)>, Vec<(i32, u32)>),
               (i, q): (usize, &[f32])| {
        let i = first + i;
        let t_a = Instant::now();
        candidates_into::<S>(i, &keys, lay, units, rerank, allow, heads, cand);
        #[cfg(target_arch = "x86_64")]
        for &(_, at) in cand.iter() {
            let p = if bf16 {
                lay.data16[at as usize * dim..].as_ptr().cast()
            } else {
                lay.data[at as usize * dim..].as_ptr().cast()
            };
            // SAFETY: prefetch has no side effects.
            unsafe { std::arch::x86_64::_mm_prefetch(p, std::arch::x86_64::_MM_HINT_T0) };
        }
        let t_b = Instant::now();
        core[0].fetch_add(
            (t_b - t_a).as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        let mut top = TopK::new(k);
        if bf16 {
            let row_bytes = dim * 2;
            for (idx, &(_, at)) in cand.iter().enumerate() {
                #[cfg(target_arch = "x86_64")]
                if let Some(&(_, next_at)) = cand.get(idx + 1) {
                    let base = lay.data16[next_at as usize * dim..].as_ptr().cast::<i8>();
                    // SAFETY: prefetch has no side effects and offsets stay within the row.
                    unsafe {
                        for off in [0usize, 64] {
                            if off < row_bytes {
                                std::arch::x86_64::_mm_prefetch(
                                    base.add(off),
                                    std::arch::x86_64::_MM_HINT_T0,
                                );
                            }
                        }
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                let _ = (idx, row_bytes);
                let id = lay.rows[at as usize];
                if id == u32::MAX {
                    continue;
                }
                let d = distance_bf16(metric, q, &lay.data16[at as usize * dim..][..dim]);
                top.push(d, id);
            }
        } else {
            let row_bytes = dim * 4;
            for (idx, &(_, at)) in cand.iter().enumerate() {
                #[cfg(target_arch = "x86_64")]
                if let Some(&(_, next_at)) = cand.get(idx + 1) {
                    let base = lay.data[next_at as usize * dim..].as_ptr().cast::<i8>();
                    // SAFETY: prefetch has no side effects and offsets stay within the row.
                    unsafe {
                        for off in [0usize, 64, 128, 192] {
                            if off < row_bytes {
                                std::arch::x86_64::_mm_prefetch(
                                    base.add(off),
                                    std::arch::x86_64::_MM_HINT_T0,
                                );
                            }
                        }
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                let _ = (idx, row_bytes);
                let id = lay.rows[at as usize];
                if id == u32::MAX {
                    continue;
                }
                let d = metric.distance(q, &lay.data[at as usize * dim..][..dim]);
                top.push(d, id);
            }
        }
        core[1].fetch_add(
            t_b.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        top.into_sorted()
    };
    if par {
        queries
            .par_chunks(dim)
            .enumerate()
            .map_init(|| (Vec::new(), Vec::with_capacity(2 * rerank)), one)
            .collect()
    } else {
        let mut scratch = (Vec::new(), Vec::with_capacity(2 * rerank));
        queries
            .chunks(dim)
            .enumerate()
            .map(|item| one(&mut scratch, item))
            .collect()
    }
}

/// `metric` between `q` and a bf16 row (bits), accumulated in f32 over 16 lanes.
fn distance_bf16(metric: Metric, q: &[f32], x: &[u16]) -> f32 {
    let mut acc = [0f32; 16];
    let (qc, qt) = q.as_chunks::<16>();
    let (xc, xt) = x.as_chunks::<16>();
    let f = |b: u16| f32::from_bits((b as u32) << 16);
    match metric {
        Metric::L2 => {
            for (a, b) in qc.iter().zip(xc) {
                for l in 0..16 {
                    let d = a[l] - f(b[l]);
                    acc[l] += d * d;
                }
            }
            let tail: f32 = qt
                .iter()
                .zip(xt)
                .map(|(&a, &b)| {
                    let d = a - f(b);
                    d * d
                })
                .sum();
            acc.iter().sum::<f32>() + tail
        }
        Metric::InnerProduct => {
            for (a, b) in qc.iter().zip(xc) {
                for l in 0..16 {
                    acc[l] += a[l] * f(b[l]);
                }
            }
            let tail: f32 = qt.iter().zip(xt).map(|(&a, &b)| a * f(b)).sum();
            -(acc.iter().sum::<f32>() + tail)
        }
    }
}
