//! Runtime row and feature tiling on the existing full-score kernels.

use crate::host::HugeBuf;
use crate::kernel::distance::{
    scores_bf16_k128_q1024 as k128,
    scores_bf16_k160_q1024 as k160,
    scores_bf16_k416_q1024 as k416,
    scores_bf16_k992_q1024 as k992,
    scores_bf16_k1568_q1024 as k1568,
};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceFn;
use furivs_core::metric::Metric;
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::future::Future;
use std::pin::Pin;
use std::sync::mpsc;

type Launch<'a> = Pin<Box<dyn Future<Output = eyre::Result<HbmBuffer>> + 'a>>;

#[derive(Clone, Copy)]
enum ScoreLayout {
    K128,
    K160,
    K416,
    K992,
    K1568,
}

#[derive(Clone, Copy)]
struct ScoreKernel {
    width: usize,
    queries: usize,
    rows: usize,
    layout: ScoreLayout,
    launch: for<'a> fn(&'a mut Device, &'a HbmBuffer, &'a HbmBuffer) -> Launch<'a>,
}

impl ScoreKernel {
    const fn new<I: AxisName, K: AxisName, N: AxisName>(
        layout: ScoreLayout,
        launch: for<'a> fn(&'a mut Device, &'a HbmBuffer, &'a HbmBuffer) -> Launch<'a>,
    ) -> Self {
        Self {
            width: K::SIZE,
            queries: I::SIZE,
            rows: N::SIZE,
            layout,
            launch,
        }
    }
}

type ScoreArgs<'a, I, K, N> = (
    &'a mut Device,
    &'a HbmTensor<bf16, m![1], m![I, K]>,
    &'a HbmTensor<bf16, m![1], m![N, K]>,
);

async fn launch_score<F, I: AxisName, K: AxisName, N: AxisName, Out: M>(
    kernel: F,
    dev: &mut Device,
    query: &HbmBuffer,
    base: &HbmBuffer,
) -> eyre::Result<HbmBuffer>
where
    F: for<'a> DeviceFn<ScoreArgs<'a, I, K, N>, Output = HbmTensor<f32, m![1], Out>>,
{
    let query = HbmTensor::<bf16, m![1], m![I, K]>::try_from(query.alias(..)?)?;
    let base = HbmTensor::<bf16, m![1], m![N, K]>::try_from(base.alias(..)?)?;
    Ok(launch(kernel, (dev, &query, &base)).await?.into_buffer())
}

const KERNELS: [ScoreKernel; 5] = [
    ScoreKernel::new::<k128::I, k128::K, k128::N>(ScoreLayout::K128, |d, q, b| {
        Box::pin(launch_score(k128::score, d, q, b))
    }),
    ScoreKernel::new::<k160::I, k160::K, k160::N>(ScoreLayout::K160, |d, q, b| {
        Box::pin(launch_score(k160::score, d, q, b))
    }),
    ScoreKernel::new::<k416::I, k416::K, k416::N>(ScoreLayout::K416, |d, q, b| {
        Box::pin(launch_score(k416::score, d, q, b))
    }),
    ScoreKernel::new::<k992::I, k992::K, k992::N>(ScoreLayout::K992, |d, q, b| {
        Box::pin(launch_score(k992::score, d, q, b))
    }),
    ScoreKernel::new::<k1568::I, k1568::K, k1568::N>(ScoreLayout::K1568, |d, q, b| {
        Box::pin(launch_score(k1568::score, d, q, b))
    }),
];

const ROWS: usize = KERNELS[0].rows;
const QUERIES: usize = KERNELS[0].queries;
const MAX_FEATURES: usize = KERNELS[KERNELS.len() - 1].width - 4;
const _: () = {
    let mut i = 1;
    while i < KERNELS.len() {
        assert!(KERNELS[i].rows == ROWS && KERNELS[i].queries == QUERIES);
        assert!(KERNELS[i - 1].width < KERNELS[i].width);
        i += 1;
    }
};

#[derive(Clone, Copy)]
struct Candidate {
    distance: f32,
    id: u32,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for Candidate {}
impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then_with(|| other.id.cmp(&self.id))
    }
}

struct Features {
    start: usize,
    count: usize,
    kernel: ScoreKernel,
    query: HbmBuffer,
    query_host: HugeBuf,
}

struct RowTile {
    valid: usize,
    features: Vec<HbmBuffer>,
}

struct HostState {
    sums: Vec<f32>,
    best1: Vec<Option<Candidate>>,
    best: Vec<BinaryHeap<Candidate>>,
    tmp: Vec<u32>,
    result: Vec<u32>,
}

#[derive(Clone, Copy)]
struct TileMeta {
    tile: usize,
    valid: usize,
    ft: usize,
    is_first_of_chunk: bool,
    is_last_ft: bool,
    is_last_of_chunk: bool,
    multi: bool,
    queries: usize,
    nprobe: usize,
    layout: ScoreLayout,
}

struct PendingHost {
    slot: usize,
    rx: mpsc::Receiver<eyre::Result<(HugeBuf, HostState)>>,
}

fn finish_pending(
    output: &mut [HugeBuf; 2],
    pending: &mut Option<PendingHost>,
) -> eyre::Result<Option<HostState>> {
    let Some(p) = pending.take() else {
        return Ok(None);
    };
    let (buf, st) = p
        .rx
        .recv()
        .map_err(|_| eyre::eyre!("tiled coarse host worker channel closed"))??;
    output[p.slot] = buf;
    Ok(Some(st))
}

/// A BF16 score matrix computed over fixed-size row tiles and independently packed feature tiles.
pub(crate) struct TiledCoarse {
    rows: Vec<RowTile>,
    features: Vec<Features>,
    output: [HugeBuf; 2],
    metric: Metric,
    dim: usize,
    nlist: usize,
}

impl TiledCoarse {
    pub(crate) fn max_batch() -> usize {
        QUERIES
    }

    pub(crate) async fn new(
        dev: &mut Device,
        metric: Metric,
        centers: &[f32],
        dim: usize,
    ) -> eyre::Result<Self> {
        eyre::ensure!(
            dim > 0 && centers.len().is_multiple_of(dim),
            "invalid centroid matrix"
        );
        let nlist = centers.len() / dim;
        eyre::ensure!(
            (1..=u32::MAX as usize).contains(&nlist),
            "centroids must use u32 IDs"
        );

        let mut features = Vec::new();
        for start in (0..dim).step_by(MAX_FEATURES) {
            let count = (dim - start).min(MAX_FEATURES);
            let kernel = *KERNELS.iter().find(|k| k.width - 4 >= count).unwrap();
            let query_bytes = QUERIES * kernel.width * size_of::<bf16>();
            let query = HbmBuffer::alloc(dev, query_bytes)?;
            features.push(Features {
                start,
                count,
                kernel,
                query,
                query_host: HugeBuf::new(query_bytes),
            });
        }

        let mut rows = Vec::new();
        let mut pack_buf = Vec::new();
        for chunk in centers.chunks(ROWS.saturating_mul(dim)) {
            let mut packed = Vec::with_capacity(features.len());
            for f in &features {
                pack_buf.resize(ROWS * f.kernel.width, 0);
                pack_into(
                    &mut pack_buf,
                    chunk,
                    dim,
                    f.start,
                    f.count,
                    f.kernel.width,
                    true,
                    metric,
                );
                let bytes = bytemuck::cast_slice(&pack_buf);
                packed.push(HostBufferSlice::from(bytes).to_hbm(&mut dev.pdma).await?);
            }
            rows.push(RowTile {
                valid: chunk.len() / dim,
                features: packed,
            });
        }
        let out_bytes = QUERIES * ROWS * size_of::<f32>();
        Ok(Self {
            rows,
            features,
            output: [HugeBuf::new(out_bytes), HugeBuf::new(out_bytes)],
            metric,
            dim,
            nlist,
        })
    }

    pub(crate) async fn probe(
        &mut self,
        dev: &mut Device,
        rows: &[f32],
        nprobe: usize,
    ) -> eyre::Result<Vec<u32>> {
        eyre::ensure!(
            nprobe > 0 && nprobe <= self.nlist,
            "nprobe exceeds list count"
        );
        eyre::ensure!(rows.len().is_multiple_of(self.dim), "invalid query matrix");
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let total_queries = rows.len() / self.dim;
        let num_chunks = total_queries.div_ceil(QUERIES);
        let num_tiles = self.rows.len();
        let num_features = self.features.len();
        let multi = num_features > 1;

        let mut host = Some(HostState {
            sums: Vec::new(),
            best1: Vec::new(),
            best: Vec::new(),
            tmp: Vec::new(),
            result: Vec::with_capacity(total_queries * nprobe),
        });
        let mut pending: Option<PendingHost> = None;
        let mut step = 0usize;

        for (chunk_idx, chunk) in rows.chunks(QUERIES.saturating_mul(self.dim)).enumerate() {
            let queries = chunk.len() / self.dim;
            let is_last_chunk = chunk_idx + 1 == num_chunks;
            for f in &mut self.features {
                let words: &mut [u16] = bytemuck::cast_slice_mut(&mut f.query_host[..]);
                pack_into(
                    words,
                    chunk,
                    self.dim,
                    f.start,
                    f.count,
                    f.kernel.width,
                    false,
                    self.metric,
                );
                if let Err(err) = HostBufferSlice::from(&f.query_host[..])
                    .to_hbm(&mut dev.pdma)
                    .output(&mut f.query)
                    .await
                {
                    let _ = finish_pending(&mut self.output, &mut pending);
                    return Err(err.into());
                }
            }
            for (tile, base) in self.rows.iter().enumerate() {
                let is_last_tile = tile + 1 == num_tiles;
                for (ft, (f, centers)) in self.features.iter().zip(&base.features).enumerate() {
                    let is_last_ft = ft + 1 == num_features;
                    let is_last_of_chunk = is_last_tile && is_last_ft;
                    let is_last_launch = is_last_chunk && is_last_of_chunk;
                    let slot = step % 2;
                    step += 1;

                    let launch_res = async {
                        let scores = (f.kernel.launch)(dev, &f.query, centers).await?;
                        let out_bytes = scores.size();
                        assert_eq!(
                            out_bytes,
                            QUERIES * ROWS * size_of::<f32>(),
                            "tiled coarse score buffer size mismatch"
                        );
                        if self.output[slot].capacity() < out_bytes {
                            self.output[slot] = HugeBuf::new(out_bytes);
                        }
                        self.output[slot].set_len(out_bytes);
                        scores
                            .to_host(&mut dev.pdma)
                            .output(&mut self.output[slot][..])
                            .await?;
                        Ok::<(), eyre::Report>(())
                    }
                    .await;
                    if let Err(err) = launch_res {
                        let _ = finish_pending(&mut self.output, &mut pending);
                        return Err(err);
                    }

                    if let Some(st) = finish_pending(&mut self.output, &mut pending)? {
                        host = Some(st);
                    }

                    let meta = TileMeta {
                        tile,
                        valid: base.valid,
                        ft,
                        is_first_of_chunk: tile == 0 && ft == 0,
                        is_last_ft,
                        is_last_of_chunk,
                        multi,
                        queries,
                        nprobe,
                        layout: f.kernel.layout,
                    };

                    if is_last_launch {
                        process_tile(host.as_mut().unwrap(), &self.output[slot], meta);
                    } else {
                        let buf = std::mem::take(&mut self.output[slot]);
                        let mut st = host.take().unwrap();
                        let (tx, rx) = mpsc::channel();
                        rayon::spawn(move || {
                            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                process_tile(&mut st, &buf, meta);
                                (buf, st)
                            }))
                            .map_err(|_| eyre::eyre!("tiled coarse host worker panicked"));
                            let _ = tx.send(res);
                        });
                        pending = Some(PendingHost { slot, rx });
                    }
                }
            }
        }
        if let Some(st) = finish_pending(&mut self.output, &mut pending)? {
            host = Some(st);
        }
        Ok(host.unwrap().result)
    }
}

fn process_tile(host: &mut HostState, buf: &[u8], meta: TileMeta) {
    let scores: &[f32] = bytemuck::cast_slice(buf);
    match meta.layout {
        ScoreLayout::K128 => process_tile_with(host, scores, meta, k128::at),
        ScoreLayout::K160 => process_tile_with(host, scores, meta, k160::at),
        ScoreLayout::K416 => process_tile_with(host, scores, meta, k416::at),
        ScoreLayout::K992 => process_tile_with(host, scores, meta, k992::at),
        ScoreLayout::K1568 => process_tile_with(host, scores, meta, k1568::at),
    }
}

fn process_tile_with(
    host: &mut HostState,
    scores: &[f32],
    meta: TileMeta,
    at: impl Fn(usize, usize) -> usize + Copy + Sync,
) {
    let queries = meta.queries;
    let nprobe = meta.nprobe;
    if meta.is_first_of_chunk {
        if nprobe == 1 {
            host.best1.clear();
            host.best1.resize(queries, None);
        } else {
            if host.best.len() < queries {
                host.best
                    .resize_with(queries, || BinaryHeap::with_capacity(nprobe));
            }
            for heap in &mut host.best[..queries] {
                heap.clear();
            }
        }
    }
    if !meta.multi {
        let start = meta.tile * ROWS;
        if nprobe == 1 {
            if queries == 1 {
                rank_one(
                    &mut host.best1[0],
                    start,
                    (0..meta.valid).map(|r| scores[at(0, r)]),
                );
            } else {
                host.best1[..queries]
                    .par_iter_mut()
                    .enumerate()
                    .for_each(|(q, slot)| {
                        rank_one(slot, start, (0..meta.valid).map(|r| scores[at(q, r)]));
                    });
            }
        } else if queries == 1 {
            rank(
                &mut host.best[0],
                nprobe,
                start,
                (0..meta.valid).map(|r| scores[at(0, r)]),
            );
        } else {
            host.best[..queries]
                .par_iter_mut()
                .enumerate()
                .for_each(|(q, heap)| {
                    rank(
                        heap,
                        nprobe,
                        start,
                        (0..meta.valid).map(|r| scores[at(q, r)]),
                    );
                });
        }
    } else {
        if meta.ft == 0 {
            host.sums.resize(queries * meta.valid, 0.0);
            host.sums
                .par_chunks_mut(meta.valid)
                .enumerate()
                .for_each(|(q, row)| {
                    for (r, sum) in row.iter_mut().enumerate() {
                        *sum = scores[at(q, r)];
                    }
                });
        } else {
            host.sums
                .par_chunks_mut(meta.valid)
                .enumerate()
                .for_each(|(q, row)| {
                    for (r, sum) in row.iter_mut().enumerate() {
                        *sum += scores[at(q, r)];
                    }
                });
        }
        if meta.is_last_ft {
            let start = meta.tile * ROWS;
            if nprobe == 1 {
                host.best1[..queries]
                    .par_iter_mut()
                    .zip(host.sums.par_chunks(meta.valid))
                    .for_each(|(slot, row)| {
                        rank_one(slot, start, row.iter().copied());
                    });
            } else {
                host.best[..queries]
                    .par_iter_mut()
                    .zip(host.sums.par_chunks(meta.valid))
                    .for_each(|(heap, row)| {
                        rank(heap, nprobe, start, row.iter().copied());
                    });
            }
        }
    }
    if meta.is_last_of_chunk {
        if nprobe == 1 {
            host.result
                .extend(host.best1[..queries].iter().map(|c| c.unwrap().id));
        } else {
            for heap in &mut host.best[..queries] {
                host.tmp.clear();
                while let Some(c) = heap.pop() {
                    host.tmp.push(c.id);
                }
                host.result.extend(host.tmp.drain(..).rev());
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_into(
    data: &mut [u16],
    rows: &[f32],
    dim: usize,
    start: usize,
    count: usize,
    width: usize,
    base: bool,
    metric: Metric,
) {
    let n = rows.len() / dim;
    data.par_chunks_mut(width).enumerate().for_each(|(i, out)| {
        let features = (i < n).then(|| {
            let offset = i * dim + start;
            &rows[offset..offset + count]
        });
        crate::host::augment_row_bits(out, features, count, base, metric);
    });
}

fn rank_one(best: &mut Option<Candidate>, start: usize, scores: impl Iterator<Item = f32>) {
    for (local, distance) in scores.enumerate() {
        let candidate = Candidate {
            distance,
            id: (start + local) as u32,
        };
        if best.is_none_or(|b| candidate < b) {
            *best = Some(candidate);
        }
    }
}

fn rank(
    heap: &mut BinaryHeap<Candidate>,
    nprobe: usize,
    start: usize,
    scores: impl Iterator<Item = f32>,
) {
    for (local, distance) in scores.enumerate() {
        let candidate = Candidate {
            distance,
            id: (start + local) as u32,
        };
        if heap.len() < nprobe {
            heap.push(candidate);
        } else if candidate < *heap.peek().unwrap() {
            *heap.peek_mut().unwrap() = candidate;
        }
    }
}

pub(super) fn assign<'a>(
    dev: &'a mut Device,
    metric: Metric,
    rows: &'a [f32],
    dim: usize,
    centers: &'a [f32],
) -> Pin<Box<dyn Future<Output = eyre::Result<Vec<u32>>> + 'a>> {
    Box::pin(async move {
        if rows.is_empty() {
            eyre::ensure!(
                dim > 0 && centers.len().is_multiple_of(dim),
                "invalid centroid matrix"
            );
            let nlist = centers.len() / dim;
            eyre::ensure!(
                (1..=u32::MAX as usize).contains(&nlist),
                "centroids must use u32 IDs"
            );
            return Ok(Vec::new());
        }
        TiledCoarse::new(dev, metric, centers, dim)
            .await?
            .probe(dev, rows, 1)
            .await
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(flavor = "current_thread")]
    #[ignore = "requires RNGD"]
    async fn logical_lists_cross_device_tiles() -> eyre::Result<()> {
        let mut device = Device::new(k160::score.topology())?;
        // Identical centers test global tie-breaking and exclusion of the padded tile tail.
        let centers = vec![0f32; (ROWS + 3) * 4];
        let mut coarse = TiledCoarse::new(&mut device, Metric::L2, &centers, 4).await?;
        let found = coarse.probe(&mut device, &[0.; 4], ROWS + 3).await?;
        assert_eq!(found, (0..ROWS as u32 + 3).rev().collect::<Vec<_>>());
        // Lists in a later tile must compete by score rather than tile or local ID.
        let mut centers = vec![16f32; (ROWS + 3) * 4];
        centers[(ROWS + 1) * 4..(ROWS + 2) * 4].fill(0.);
        let mut coarse = TiledCoarse::new(&mut device, Metric::L2, &centers, 4).await?;
        assert_eq!(
            coarse.probe(&mut device, &[0.; 4], 1).await?,
            vec![ROWS as u32 + 1]
        );
        let centers: Vec<f32> = (0..ROWS + 3)
            .flat_map(|j| {
                [
                    (j % 16) as f32,
                    (j / 16 % 16) as f32,
                    (j / 256 % 16) as f32,
                    (j / 4096) as f32,
                ]
            })
            .collect();
        let ids = [
            0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256, 511, 512, 1023, 1024, 4095,
            4096, 4097, 4098,
        ];
        let queries: Vec<f32> = ids
            .iter()
            .flat_map(|&j| centers[j * 4..(j + 1) * 4].iter().copied())
            .collect();
        let mut coarse = TiledCoarse::new(&mut device, Metric::L2, &centers, 4).await?;
        assert_eq!(
            coarse.probe(&mut device, &queries, 1).await?,
            ids.map(|i| i as u32)
        );
        Ok(())
    }
}
