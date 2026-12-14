//! BF16 group-min scan on RNGD, followed by exact distances for shortlisted groups.

use crate::host::{HugeBuf, augment};
use crate::ivf::device::{SharedDevice, shared_device};
use crate::ivf::tiled::TiledCoarse;
use crate::kernel::distance::group_min_bf16_k160_n1015808::{GROUP, I, K, N, scan};
use crate::kernel::distance::scan32k::{self, I as SmallI, K as SmallK, N as SmallN};
use furiosa_opt_std::prelude::*;
use furivs_core::{
    dataset::Matrix,
    metric::Metric,
    topk::{Neighbor, TopK},
};
use rayon::prelude::*;
use std::ops::Range;
use std::sync::{Arc, mpsc};
use std::time::Instant;

enum Tile {
    Small(HbmTensor<bf16, m![1], m![SmallN, SmallK]>),
    Large(HbmTensor<bf16, m![1], m![N, K]>),
}

impl Tile {
    fn capacity(&self) -> usize {
        match self {
            Self::Small(_) => scan32k::N::SIZE,
            Self::Large(_) => N::SIZE,
        }
    }

    fn output_bytes(&self) -> usize {
        self.capacity() / GROUP * I::SIZE * size_of::<f32>()
    }

    async fn scan(
        &self,
        dev: &mut Device,
        queries: &HbmTensor<bf16, m![1], m![I, K]>,
        small_queries: Option<&HbmTensor<bf16, m![1], m![SmallI, SmallK]>>,
    ) -> eyre::Result<HbmBuffer> {
        Ok(match self {
            Self::Small(vectors) => {
                let scores = launch(
                    scan32k::scan,
                    (
                        &mut *dev,
                        small_queries.expect("small query tensor"),
                        vectors,
                    ),
                )
                .await?;
                scores.into_buffer()
            }
            Self::Large(vectors) => {
                let scores = launch(scan, (&mut *dev, queries, vectors)).await?;
                scores.into_buffer()
            }
        })
    }
}

enum Storage {
    GroupMin(Vec<Tile>),
    FullScores(TiledCoarse),
}

/// A flat index with BF16 candidate selection and FP32 rerank.
pub struct FlatIndex {
    base: Arc<Matrix<f32>>,
    metric: Metric,
    device: SharedDevice,
    storage: Storage,
    stats: FlatStats,
}

#[derive(Clone, Debug, Default)]
pub struct FlatStats {
    pub latency: Vec<f64>,
    pub upload: f64,
    pub scan: f64,
    pub readback: f64,
    pub rerank: f64,
}

impl FlatStats {
    pub fn merge(&mut self, other: FlatStats) {
        self.latency.extend(other.latency);
        self.upload += other.upload;
        self.scan += other.scan;
        self.readback += other.readback;
        self.rerank += other.rerank;
    }
}

struct Batch {
    start: usize,
    count: usize,
    submitted: Instant,
    rows: Range<usize>,
    last_tile: bool,
    scores: HugeBuf,
}

impl FlatIndex {
    pub async fn build(base: Matrix<f32>, metric: Metric) -> eyre::Result<Self> {
        eyre::ensure!(
            (1..=u32::MAX as usize).contains(&base.n),
            "flat scan needs a nonempty base with u32 row IDs"
        );
        eyre::ensure!(base.dim > 0, "flat scan requires a positive dimension");
        eyre::ensure!(
            base.n.checked_mul(base.dim) == Some(base.data.len()),
            "invalid base matrix length"
        );
        eyre::ensure!(
            base.data.iter().all(|v| v.is_finite()),
            "vectors must be finite"
        );
        let device = shared_device(scan.topology())?;
        let storage = {
            let mut dev = device.lock().await;
            if base.dim > K::SIZE - 4 {
                Storage::FullScores(TiledCoarse::new(&mut dev, metric, &base.data, base.dim).await?)
            } else {
                Storage::GroupMin(upload_tiles(&mut dev, &base, metric).await?)
            }
        };
        Ok(Self {
            base: Arc::new(base),
            metric,
            device,
            storage,
            stats: FlatStats::default(),
        })
    }

    pub fn dim(&self) -> usize {
        self.base.dim
    }

    pub fn len(&self) -> usize {
        self.base.n
    }

    pub fn is_empty(&self) -> bool {
        self.base.n == 0
    }

    pub fn metric(&self) -> Metric {
        self.metric
    }

    pub fn take_stats(&mut self) -> FlatStats {
        std::mem::take(&mut self.stats)
    }

    pub async fn search(&mut self, queries: &[f32], k: usize) -> eyre::Result<Vec<Vec<Neighbor>>> {
        self.search_shared(Arc::new(queries.to_vec()), k).await
    }

    pub async fn search_shared(
        &mut self,
        queries: Arc<Vec<f32>>,
        k: usize,
    ) -> eyre::Result<Vec<Vec<Neighbor>>> {
        let dim = self.base.dim;
        eyre::ensure!(
            queries.len().is_multiple_of(dim),
            "queries must contain rows of {dim} values"
        );
        eyre::ensure!(
            queries.iter().all(|v| v.is_finite()),
            "queries must be finite"
        );
        eyre::ensure!(k > 0, "k must be positive");
        let nq = queries.len() / dim;
        if nq == 0 {
            return Ok(Vec::new());
        }
        let k = k.min(self.base.n);
        let tiles = match &mut self.storage {
            Storage::GroupMin(tiles) => tiles,
            Storage::FullScores(coarse) => {
                let (found, stats) =
                    search_full_scores(&self.device, coarse, &self.base, self.metric, &queries, k)
                        .await?;
                self.stats.merge(stats);
                return Ok(found);
            }
        };
        let base = self.base.clone();
        let metric = self.metric;
        let base_rows = base.n;
        let single_tile = tiles.len() == 1;
        let max_output = tiles.iter().map(Tile::output_bytes).max().unwrap_or(0);
        let host_queries = queries.clone();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Batch>(1);
        let (free_tx, free_rx) = mpsc::channel::<HugeBuf>();
        for _ in 0..2 {
            free_tx.send(HugeBuf::new(max_output))?;
        }
        let worker = std::thread::spawn(move || {
            let groups = base.n.div_ceil(GROUP);
            let mut found = vec![Vec::new(); nq];
            let mut latency = Vec::new();
            let mut rerank = 0.0;
            let mut best = Vec::new();
            for Batch {
                start,
                count,
                submitted,
                rows,
                last_tile,
                scores,
            } in ready_rx
            {
                let t = Instant::now();
                let mins: &[f32] = bytemuck::cast_slice(&scores);
                if single_tile {
                    found[start..start + count]
                        .par_iter_mut()
                        .enumerate()
                        .for_each(|(i, hits)| {
                            let mut top = TopK::new(k.min(groups));
                            collect_groups(&mut top, mins, i, 0, groups);
                            let q = &host_queries[(start + i) * dim..(start + i + 1) * dim];
                            *hits = rerank_groups(&base, metric, q, top, k);
                        });
                } else {
                    let first_group = rows.start / GROUP;
                    let tile_groups = rows.len().div_ceil(GROUP);
                    if first_group == 0 {
                        best.resize_with(count, || None);
                    }
                    best.par_iter_mut()
                        .zip(&mut found[start..start + count])
                        .enumerate()
                        .for_each(|(i, (best, hits))| {
                            let top = best.get_or_insert_with(|| TopK::new(k.min(groups)));
                            collect_groups(top, mins, i, first_group, tile_groups);
                            if last_tile {
                                let q = &host_queries[(start + i) * dim..(start + i + 1) * dim];
                                *hits = rerank_groups(&base, metric, q, best.take().unwrap(), k);
                            }
                        });
                }
                rerank += t.elapsed().as_secs_f64();
                if last_tile {
                    latency.push(submitted.elapsed().as_secs_f64());
                }
                let _ = free_tx.send(scores);
            }
            (found, latency, rerank)
        });
        let has_small_tile = tiles.iter().any(|t| matches!(t, Tile::Small(_)));
        let mut stats = FlatStats::default();
        let device_result: eyre::Result<()> = async {
            let mut dev = self.device.lock().await;
            for start in (0..nq).step_by(I::SIZE) {
                let count = (nq - start).min(I::SIZE);
                let submitted = Instant::now();
                let q = augment(
                    &queries[start * dim..(start + count) * dim],
                    dim,
                    I::SIZE,
                    K::SIZE,
                    false,
                    metric,
                );
                let q_hbm = HostTensor::<bf16, m![I, K]>::from_vec(q)
                    .to_hbm(&mut dev.pdma)
                    .await?;
                // Both kernels consume the same packed query image under different axis names.
                let (q_hbm, small_q) = if has_small_tile {
                    let buffer = q_hbm.into_buffer();
                    let small_q = HbmTensor::try_from(buffer.alias(..)?)?;
                    (HbmTensor::try_from(buffer)?, Some(small_q))
                } else {
                    (q_hbm, None)
                };
                stats.upload += submitted.elapsed().as_secs_f64();
                let mut row_start = 0;
                for tile in tiles.iter() {
                    let row_end = (row_start + tile.capacity()).min(base_rows);
                    let t = Instant::now();
                    let scores = tile.scan(&mut dev, &q_hbm, small_q.as_ref()).await?;
                    stats.scan += t.elapsed().as_secs_f64();
                    let t = Instant::now();
                    let mut host = free_rx.recv()?;
                    host.set_len(tile.output_bytes());
                    scores.to_host(&mut dev.pdma).output(&mut host[..]).await?;
                    stats.readback += t.elapsed().as_secs_f64();
                    ready_tx.send(Batch {
                        start,
                        count,
                        submitted,
                        rows: row_start..row_end,
                        last_tile: row_end == base_rows,
                        scores: host,
                    })?;
                    row_start = row_end;
                }
            }
            Ok(())
        }
        .await;
        drop(ready_tx);
        let result = worker.join();
        device_result?;
        let (found, latency, rerank) =
            result.map_err(|_| eyre::eyre!("flat rerank worker panicked"))?;
        stats.latency = latency;
        stats.rerank = rerank;
        self.stats.merge(stats);
        Ok(found)
    }
}

#[inline]
fn collect_groups(best: &mut TopK, mins: &[f32], i: usize, first_group: usize, n: usize) {
    let q_block = i / 128;
    let q_lane = i % 128;
    let q_blocks = I::SIZE / 128;
    for g in 0..n {
        let at = (((g / 32) * q_blocks + q_block) * 32 + g % 32) * 128 + q_lane;
        best.push(mins[at], (first_group + g) as u32);
    }
}

#[inline]
fn rerank_groups(
    base: &Matrix<f32>,
    metric: Metric,
    query: &[f32],
    groups: TopK,
    k: usize,
) -> Vec<Neighbor> {
    let mut top = TopK::new(k);
    for g in groups.into_sorted() {
        let first = g.id as usize * GROUP;
        for j in first..(first + GROUP).min(base.n) {
            top.push(metric.distance(query, base.row(j)), j as u32);
        }
    }
    top.into_sorted()
}

async fn upload_tiles(
    dev: &mut Device,
    base: &Matrix<f32>,
    metric: Metric,
) -> eyre::Result<Vec<Tile>> {
    let mut tiles = Vec::new();
    for rows in base.data.chunks(N::SIZE * base.dim) {
        let tile = if rows.len() / base.dim <= scan32k::N::SIZE {
            let padded = augment(rows, base.dim, scan32k::N::SIZE, K::SIZE, true, metric);
            Tile::Small(
                HostTensor::<bf16, m![SmallN, SmallK]>::from_vec(padded)
                    .to_hbm(&mut dev.pdma)
                    .await?,
            )
        } else {
            let padded = augment(rows, base.dim, N::SIZE, K::SIZE, true, metric);
            Tile::Large(
                HostTensor::<bf16, m![N, K]>::from_vec(padded)
                    .to_hbm(&mut dev.pdma)
                    .await?,
            )
        };
        tiles.push(tile);
    }
    Ok(tiles)
}

async fn search_full_scores(
    device: &SharedDevice,
    coarse: &mut TiledCoarse,
    base: &Matrix<f32>,
    metric: Metric,
    queries: &[f32],
    k: usize,
) -> eyre::Result<(Vec<Vec<Neighbor>>, FlatStats)> {
    let mut stats = FlatStats::default();
    let mut found = Vec::with_capacity(queries.len() / base.dim);
    let candidates = k.max(20).min(base.n);
    let mut dev = device.lock().await;
    for batch in queries.chunks(TiledCoarse::max_batch().saturating_mul(base.dim)) {
        let started = Instant::now();
        let ids = coarse.probe(&mut dev, batch, candidates).await?;
        // This path times candidate selection as a whole, including its input and output transfers.
        stats.scan += started.elapsed().as_secs_f64();
        let rerank = Instant::now();
        let hits: Vec<_> = batch
            .par_chunks_exact(base.dim)
            .zip(ids.par_chunks_exact(candidates))
            .map(|(query, ids)| {
                let mut top = TopK::new(k);
                for &id in ids {
                    top.push(metric.distance(query, base.row(id as usize)), id);
                }
                top.into_sorted()
            })
            .collect();
        found.extend(hits);
        stats.rerank += rerank.elapsed().as_secs_f64();
        stats.latency.push(started.elapsed().as_secs_f64());
    }
    Ok((found, stats))
}
