use super::device::{SharedDevice, shared_device};
use super::positions::Positions;
use super::profiles::{Profile, SearchShape};
use super::{Filter, Job, Next, Params, Source, Stats, IndexReader, get, put};
use crate::host::{Pca, huge_buf};
use furiosa_opt_std::prelude::*;
use furivs_core::dataset::Matrix;
use furivs_core::metric::Metric;
use furivs_core::topk::Neighbor;
use rand::rngs::SmallRng;
use rand::seq::index::sample;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::sync::Arc;
use std::time::Instant;

pub(super) const NLIST: usize = 4096;

pub(super) type NormT<P> = HbmTensor<i32, m![1], <P as Profile>::NormMap>;
pub(super) type Shard<P> = (
    HbmTensor<<P as Profile>::Code, m![1], <P as Profile>::BaseMap>,
    NormT<P>,
    HbmBuffer,
    HbmBuffer,
);

/// The e2m1 magnitudes (codes 0-7; bit 3 is the sign) and the midpoints between them.
const E2M1_LEVELS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
const E2M1_MIDS: [f32; 7] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];
/// e2m1 queries are `f8(q' * Q4 / scale)`: the largest e2m1 level (6) maps near the f8e4m3 maximum (448).
const Q4: f32 = 64.0;

/// What a shape's search reads and records.
pub(super) struct Ctx<'a, P: Profile> {
    pub(super) device: &'a mut Device,
    pub(super) quant: &'a Arc<Quant<P>>,
    pub(super) pca: Option<&'a Arc<Pca>>,
    /// Original vector dimension.
    pub(super) dim: usize,
    pub(super) lay: &'a Arc<Layout>,
    pub(super) shards: &'a [Shard<P>],
    /// Norm tables that replace the shards' for this search (a filter's: excluded rows are padding).
    pub(super) norms: Option<&'a [NormT<P>]>,
    pub(super) host: &'a HostCoarse,
    pub(super) overflow: &'a Arc<Overflow>,
    pub(super) params: &'a Params,
    pub(super) stats: &'a mut Stats,
}

/// Scalar quantization with one global scale. Rows are centered by the mean (L2 only; it doesn't change L2
/// ranks). i8: scaled by `1 / scale` into i8 (base and query), so `q'.x' ~ t * q8.x8` with `t = scale^2`; the
/// device ranks by `q8.x8 - n` (larger is closer) with the integer `n = round(|x'|^2 / (2t))`, i.e. by
/// `2 q'.x' - |x'|^2` (inner product: `n = 0`). e2m1: the base rounds to `scale * e2m1` and the query is
/// `f8(Q4 * q' / scale)`, so `q'.x' ~ (scale^2 / Q4) * dot`, and `n = round(Q4 |x'|^2 / (2 scale^2))`.
pub(super) struct Quant<P: Profile> {
    profile: std::marker::PhantomData<P>,
    pub(super) metric: Metric,
    mean: Vec<f32>,
    scale: f32,
}

impl<P: Profile> Quant<P> {
    fn fit(base: &Matrix<f32>, metric: Metric, clip: f64) -> eyre::Result<Self> {
        eyre::ensure!(clip.is_finite() && clip > 0.0 && clip <= 1.0, "clip {clip} must be in (0.0, 1.0]");
        let dim = base.dim;
        let n = base.n as f64;
        let mean: Vec<f32> = if metric == Metric::L2 {
            let sum = base.data.par_chunks(dim).fold(|| vec![0f64; dim], |mut s, r| {
                s.iter_mut().zip(r).for_each(|(s, &v)| *s += v as f64);
                s
            });
            let sum = sum.reduce(|| vec![0f64; dim], |mut a, b| {
                a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                a
            });
            sum.iter().map(|s| (s / n) as f32).collect()
        } else {
            vec![0.0; dim]
        };
        // Clip rare outliers to preserve resolution. A global scale avoids starving low-variance query dimensions.
        let rows: Vec<usize> = (0..base.n).step_by((base.n / 65536).max(1)).collect();
        let amax = (0..dim)
            .into_par_iter()
            .map(|d| {
                let mut v: Vec<f32> = rows.iter().map(|&r| (base.row(r)[d] - mean[d]).abs()).collect();
                let k = ((v.len() as f64 * clip) as usize).min(v.len() - 1);
                *v.select_nth_unstable_by(k, f32::total_cmp).1
            })
            .reduce(|| 0.0, f32::max);
        Ok(Self { profile: std::marker::PhantomData, metric, mean, scale: if amax == 0.0 { 1.0 } else { (amax / if P::E2M1 { 6.0 } else { 127.0 }).max(f32::MIN_POSITIVE) } })
    }

    pub(super) fn base(&self, o: &mut [u8], r: &[f32]) -> eyre::Result<i32> {
        o.fill(0);
        let mut n = 0f64;
        for (d, &v) in r.iter().enumerate() {
            let c = v - self.mean[d];
            if P::E2M1 {
                let a = (c / self.scale).abs();
                let level = E2M1_MIDS.iter().filter(|&&m| a > m).count();
                // The norm of the quantized row, so that its error offsets the dot's.
                n += (E2M1_LEVELS[level] as f64).powi(2);
                o[d / 2] |= (level as u8 | if c < 0.0 { 8 } else { 0 }) << (4 * (d % 2));
            } else {
                n += (c as f64 / self.scale as f64).powi(2);
                o[d] = (c / self.scale).round_ties_even().clamp(-127.0, 127.0) as i8 as u8;
            }
        }
        let t = if P::E2M1 { 2.0 / Q4 as f64 } else { 2.0 };
        let n = if self.metric == Metric::L2 { (n / t).round() as f32 } else { 0.0 };
        // Keys hold `(dot - n) >> RS` in 21 bits; `|dot| <= dim * 127^2`. e2m1 dots are far below their bound
        // (`dim * 448 * 6`), so e2m1 shapes size `RS` for typical scores and only the norm must fit: a rare dot
        // beyond the range saturates its key, a bad candidate the exact rerank drops.
        let dot = if P::E2M1 { 0.0 } else { r.len() as f32 * 127.0 * 127.0 };
        eyre::ensure!(n.is_finite() && n + dot <= (1u64 << (20 + P::RS)) as f32, "vector norm {n} exceeds quantization range");
        Ok(n as i32)
    }

    /// Writes the query codes of `r` into `o` (one byte per dimension: i8, or f8e4m3 bits).
    pub(super) fn query(&self, o: &mut [u8], r: Option<&[f32]>) {
        o.fill(0);
        let Some(r) = r else { return };
        let inv = 1.0 / self.scale;
        if P::E2M1 {
            for ((o, &v), &m) in o.iter_mut().zip(r).zip(&self.mean) {
                *o = f8e4m3_bits((v - m) * inv * Q4);
            }
        } else {
            // Ties-to-even rounding vectorizes; `round` does not.
            for ((o, &v), &m) in o.iter_mut().zip(r).zip(&self.mean) {
                *o = ((v - m) * inv).round_ties_even().clamp(-127.0, 127.0) as i8 as u8;
            }
        }
    }
}

/// The f8e4m3 (finite, max 448) bit pattern nearest `v`, ties to even; saturates beyond 448.
fn f8e4m3_bits(v: f32) -> u8 {
    let sign = if v.is_sign_negative() { 0x80 } else { 0 };
    let a = v.abs();
    if a >= 448.0 {
        return sign | 0x7e;
    }
    if a < 2f32.powi(-6) {
        // Subnormal: multiples of 2^-9 (8 rounds up into the smallest normal).
        return sign | (a * 512.0).round_ties_even() as u8;
    }
    // Normal: keep 3 of the 23 mantissa bits, rounding the other 20 to nearest even (a carry into the
    // exponent is the right result).
    let b = a.to_bits();
    let (mut e, mut m) = ((b >> 23) as i32 - 127 + 7, (b >> 20) & 7);
    let rest = b & 0xf_ffff;
    if rest > 0x8_0000 || (rest == 0x8_0000 && m & 1 == 1) {
        m += 1;
        if m == 8 {
            (e, m) = (e + 1, 0);
        }
    }
    sign | ((e as u8) << 3) | m as u8
}

/// Encode buffers handed back after their upload: fresh THP buffers fault in (and may compact) for
/// milliseconds.
pub(super) type BufPool = Arc<std::sync::Mutex<Vec<Vec<u8>>>>;

pub(super) fn take_buf(pool: &BufPool, bytes: usize) -> Vec<u8> {
    pool.lock().unwrap().pop().filter(|b| b.len() == bytes).unwrap_or_else(|| huge_buf(bytes))
}

/// Uploads `buf` into the existing `hbm` and hands the buffer back.
pub(super) async fn put_hbm<D: MaterializableScalar, E: M>(device: &mut Device, buf: Vec<u8>, hbm: &mut HbmTensor<D, m![1], E>) -> eyre::Result<Vec<u8>> {
    let host = HostTensor::<D, E>::from_buf(buf);
    host.to_hbm(&mut device.pdma).output(hbm).await?;
    Ok(host.into_inner().into_buf())
}

/// A zeroed THP buffer and a device tensor of the same size.
pub(super) async fn staged<D: MaterializableScalar, E: M>(device: &mut Device) -> eyre::Result<(Vec<u8>, HbmTensor<D, m![1], E>)> {
    let buf = huge_buf(D::size_in_bytes_from_length(E::SIZE));
    let hbm = HostTensor::<D, E>::from_buf(buf.clone()).to_hbm(&mut device.pdma).await?;
    Ok((buf, hbm))
}

/// A zero-variance sample is already solved. Avoid EMA donor perturbations and BF16 rounding
/// choosing different coarse lists for otherwise identical vectors.
fn constant_centroids(base: &Matrix<f32>, metric: Metric, nlist: usize) -> Option<Vec<f32>> {
    if base.n == 0 || base.dim == 0 { return None; }
    let first = base.row(0);
    if !base.data.chunks(base.dim).skip(1).all(|row| row == first) { return None; }
    let mut center = first.to_vec();
    if metric == Metric::InnerProduct {
        let norm = center.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
        if norm > 0.0 { center.iter_mut().for_each(|v| *v = (*v as f64 / norm) as f32); }
    }
    Some(center.repeat(nlist))
}

/// Selectable Lloyd/e-means training on a sample; assignment runs on the device.
async fn train_centroids<P: Profile>(big: &mut P::Big, dev: &mut Device, metric: Metric, base: &Matrix<f32>, params: &Params) -> eyre::Result<Vec<f32>> {
    eyre::ensure!(base.n > 0 && params.train > 0, "training sample must not be empty");
    let nlist = params.nlist;
    eyre::ensure!(nlist > 0 && nlist <= u32::MAX as usize, "nlist must be positive and fit u32");
    if let Some(c) = constant_centroids(base, metric, nlist) { return Ok(c); }
    let dim = base.dim;
    let mut rng = SmallRng::seed_from_u64(params.seed);
    let selected = sample(&mut rng, base.n, params.train.min(base.n));
    let mut train = Vec::with_capacity(selected.len() * dim);
    for i in selected.iter() { train.extend_from_slice(base.row(i)); }
    let nt = train.len() / dim;
    // Fewer rows than lists: centroids repeat, and the duplicates stay empty.
    let picks: Vec<usize> = if nt >= nlist { sample(&mut rng, nt, nlist).into_vec() } else { (0..nlist).map(|l| l % nt).collect() };
    let mut c = Vec::with_capacity(nlist * dim);
    for &i in &picks { c.extend_from_slice(&train[i * dim..(i + 1) * dim]); }
    if params.clustering == super::Clustering::EMeans {
        if params.emeans_device && dim <= P::EMEANS_DIM && dim <= P::COARSE_DIM {
            return P::train_emeans(dev, metric, &train, dim, c, params, &mut rng).await;
        }
        use furivs_core::emeans::{EMeans, schedule, cosine_step};
        eyre::ensure!(params.emeans_epochs > 0, "emeans_epochs must be positive");
        let (batch, peak) = schedule(nt, nlist, params.emeans_epochs, params.emeans_batch);
        let steps = nt.div_ceil(batch).checked_mul(params.emeans_epochs)
            .ok_or_else(|| eyre::eyre!("too many e-means updates"))?;
        if std::env::var_os("EMEANS_LOG").is_some() || std::env::var_os("LAUNCHES").is_some() {
            eprintln!("e-means: {nt} training rows, {} epochs, batch {batch}, peak step {peak:.6}, {steps} updates", params.emeans_epochs);
        }
        let spherical = metric == Metric::InnerProduct;
        let mut state = EMeans::new(&c, dim);
        let mut order: Vec<usize> = (0..nt).collect();
        let mut step = 0;
        for epoch in 0..params.emeans_epochs {
            order.shuffle(&mut rng);
            for ids in order.chunks(batch) {
                let rows: Vec<f32> = ids.iter().flat_map(|&i| train[i * dim..(i + 1) * dim].iter().copied()).collect();
                let a = big.assign(dev, metric, &rows, dim, &c).await?;
                state.update(&rows, &a, cosine_step(peak, step, steps), epoch + 1 == params.emeans_epochs);
                step += 1;
                if step % 5 == 0 { state.revive(|| rng.random::<f64>()); }
                c = state.centroids(false, spherical);
            }
        }
        return Ok(state.centroids(true, spherical));
    }
    for _ in 0..params.iters {
        let a = big.assign(dev, metric, &train, dim, &c).await?;
        // Group points by cluster, then sum each cluster in parallel (no per-thread nlist x dim buffers).
        let mut members = vec![Vec::new(); nlist];
        for (i, &l) in a.iter().enumerate() {
            members[l as usize].push(i);
        }
        let empty: Vec<usize> = (0..nlist).filter(|&l| members[l].is_empty()).collect();
        c.par_chunks_mut(dim).zip(&members).filter(|(_, m)| !m.is_empty()).for_each(|(dst, m)| {
            let mut sum = vec![0f64; dim];
            for &i in m {
                sum.iter_mut().zip(&train[i * dim..(i + 1) * dim]).for_each(|(s, &v)| *s += v as f64);
            }
            dst.iter_mut().zip(&sum).for_each(|(d, &s)| *d = (s / m.len() as f64) as f32);
        });
        for l in empty {
            let r = rng.random_range(0..nt);
            c[l * dim..(l + 1) * dim].copy_from_slice(&train[r * dim..(r + 1) * dim]);
        }
        if metric == Metric::InnerProduct {
            c.par_chunks_mut(dim).for_each(|dst| {
                let norm = dst.iter().map(|v| v * v).sum::<f32>().sqrt().max(f32::MIN_POSITIVE);
                dst.iter_mut().for_each(|v| *v /= norm);
            });
        }
    }
    Ok(c)
}

/// The base in list-major blocks of `ROWS` rows.
pub(super) struct Layout {
    /// Original row id per block row, `u32::MAX` for padding.
    pub(super) rows: Vec<u32>,
    /// f32 rows in block order, so a reranked group is one contiguous read.
    pub(super) data: Vec<f32>,
    /// Blocks of each list.
    pub(super) blocks: Vec<std::ops::Range<u32>>,
    /// Block row of each id, `u32::MAX` when it isn't in the layout (deleted, or in the overflow).
    pub(super) pos: Positions,
    /// `data` as bf16 bits when `Params::rerank_bf16`: the rerank reads half the bytes.
    pub(super) data16: Vec<u16>,
    /// `|x|^2` per block row when the device reranks (it returns dot products).
    pub(super) norm2: Vec<f32>,
    /// Transient PCA-projected `data` handed from `build`/`load`/`rebuild` into `prepare` (taken and freed during shard upload).
    pub(super) projected: Vec<f32>,
}

fn bf16_bits(v: &[f32]) -> Vec<u16> {
    v.par_iter().map(|&x| half::bf16::from_f32(x).to_bits()).collect()
}

/// Inserted vectors searched exactly on the host (their list had no free row).
#[derive(Clone, Default)]
pub(super) struct Overflow {
    pub(super) ids: Vec<u32>,
    pub(super) data: Vec<f32>,
}

/// Merges the overflow's exact distances into each query's results (`dim`: original dimension).
pub(super) fn merge_overflow(ov: &Overflow, metric: Metric, dim: usize, queries: &[f32], hits: &mut [Vec<Neighbor>], k: usize, allow: Option<&Filter>) {
    if ov.ids.is_empty() || hits.is_empty() {
        return;
    }
    let merge_one = |(h, q): (&mut Vec<Neighbor>, &[f32])| {
        let mut top = furivs_core::topk::TopK::new(k);
        for n in h.iter() {
            top.push(n.dist, n.id);
        }
        for (&id, v) in ov.ids.iter().zip(ov.data.chunks(dim)).filter(|(id, _)| allow.is_none_or(|a| a.allows(**id))) {
            top.push(metric.distance(q, v), id);
        }
        *h = top.into_sorted();
    };
    if hits.len() == 1 {
        merge_one((&mut hits[0], &queries[..dim]));
    } else {
        hits.par_iter_mut().zip(queries.par_chunks(dim)).for_each(merge_one);
    }
}

/// Block row of each of `n` ids.
fn positions(rows: &[u32], _n: usize) -> Positions {
    let mut pos = Positions::new();
    for (i, &r) in rows.iter().enumerate().filter(|(_, r)| **r != u32::MAX) {
        pos.insert(r, i as u32);
    }
    pos
}

/// Writes block row `row`'s codes into `o` and returns its norm-table entry (`v`: the row as the device sees
/// it, `None` for padding): `nm = ((n >> RS) << 10) - (C << 10) - (row mod 1024)`, the norm and the key's row
/// field in one table.
fn encode_row<P: Profile>(quant: &Quant<P>, o: &mut [u8], v: Option<&[f32]>, row: usize) -> i32 {
    let Some(v) = v else {
        o.fill(0);
        return i32::MAX / 2;
    };
    let norm = quant.base(o, v).expect("validated quantization range");
    ((norm >> P::RS) << 10) - (1 << 30) - (row % 1024) as i32
}

fn layout<P: Profile>(assign: &[u32], base: &Matrix<f32>, reserve: f64, nlist: usize) -> eyre::Result<Layout> {
    let mut lists = vec![Vec::new(); nlist];
    for (i, &l) in assign.iter().enumerate() {
        lists[l as usize].push(i as u32);
    }
    layout_lists::<P>(&lists, |id| base.row(id as usize), base.dim, base.n, reserve)
}

/// Lays out the ids of each list (`row(id)`: its vector; `n`: ids issued) with `reserve` spare rows per list row
/// for inserts.
fn layout_lists<'a, P: Profile>(lists: &[Vec<u32>], row: impl Fn(u32) -> &'a [f32] + Sync, dim: usize, n: usize, reserve: f64) -> eyre::Result<Layout> {
    eyre::ensure!(reserve.is_finite() && reserve >= 0.0, "reserve must be finite and nonnegative");
    let mut rows = Vec::new();
    let mut blocks = Vec::with_capacity(lists.len());
    for l in lists {
        // Keep the last block of each shard for unused scan steps.
        let len = l.len().checked_add((l.len() as f64 * reserve).ceil() as usize)
            .ok_or_else(|| eyre::eyre!("list reserve capacity overflow"))?;
        let (b, nb) = (rows.len() / P::ROWS, len.div_ceil(P::ROWS));
        eyre::ensure!(len < u32::MAX as usize, "list row count exceeds addressable storage");
        if nb < P::BLOCKS && b % P::BLOCKS + nb >= P::BLOCKS {
            rows.resize((b + 1).next_multiple_of(P::BLOCKS) * P::ROWS, u32::MAX);
        }
        if rows.len() / P::ROWS % P::BLOCKS == P::BLOCKS - 1 && nb > 0 {
            rows.resize(rows.len() + P::ROWS, u32::MAX);
        }
        let b0 = (rows.len() / P::ROWS) as u32;
        // Shuffled within the list: the scan's top-k keeps one row per group of consecutive rows, and consecutive
        // ids are often near-duplicates.
        let mut l = l.clone();
        l.shuffle(&mut SmallRng::seed_from_u64(b0 as u64));
        let mut used = 0;
        let mut left = nb;
        while left > 0 {
            let b = rows.len() / P::ROWS;
            if b % P::BLOCKS == P::BLOCKS - 1 {
                rows.resize(rows.len() + P::ROWS, u32::MAX);
                continue;
            }
            let take = left.min(P::BLOCKS - 1 - b % P::BLOCKS);
            let end = (used + take * P::ROWS).min(l.len());
            rows.extend_from_slice(&l[used..end]);
            used = end;
            let size = (b + take).checked_mul(P::ROWS).filter(|&n| n < u32::MAX as usize)
                .ok_or_else(|| eyre::eyre!("layout exceeds addressable storage"))?;
            rows.resize(size, u32::MAX);
            left -= take;
        }
        blocks.push(b0..(rows.len() / P::ROWS) as u32);
    }
    let mut data = vec![0f32; rows.len() * dim];
    data.par_chunks_mut(dim).zip(&rows).filter(|(_, r)| **r != u32::MAX).for_each(|(o, &r)| o.copy_from_slice(row(r)));
    let pos = positions(&rows, n);
    Ok(Layout { rows, data, blocks, pos, data16: Vec::new(), norm2: Vec::new(), projected: Vec::new() })
}

/// The coarse probe on the host, for tiny batches: it saves a launch and its transfers; one query against
/// 4096 centroids is ~4M multiply-adds.
pub(super) struct HostCoarse {
    pub(super) centroids: Vec<f32>,
    /// `|c|^2` (L2) or 0 (inner product).
    pub(super) norms: Vec<f32>,
    pub(super) dim: usize,
}

impl HostCoarse {
    fn new(centroids: &[f32], dim: usize, metric: Metric) -> Self {
        let norms = centroids.chunks(dim).map(|c| if metric == Metric::L2 { c.iter().map(|v| v * v).sum() } else { 0.0 }).collect();
        Self { centroids: centroids.to_vec(), norms, dim }
    }

    pub(super) fn probe(&self, rows: &[f32], nprobe: usize) -> Vec<u32> {
        use faer::{MatMut, MatRef, Par};
        let nlist = self.centroids.len() / self.dim;
        let nprobe = nprobe.min(nlist);
        let (dim, b) = (self.dim, rows.len() / self.dim);
        if b == 0 || nprobe == 0 {
            return Vec::new();
        }
        // Query-major scores `|c|^2 - 2 q.c`: a GEMM `Q C^T` from 8 queries, a centroid loop below (the GEMM's
        // fork-join costs more than it saves there).
        let mut score = vec![0f32; b * nlist];
        if b >= 8 {
            let c = MatRef::from_row_major_slice(&self.centroids, nlist, dim);
            let q = MatRef::from_row_major_slice(rows, b, dim);
            let o = MatMut::from_row_major_slice_mut(&mut score, b, nlist);
            faer::linalg::matmul::matmul(o, faer::Accum::Replace, q, c.transpose(), -2.0, Par::rayon(0));
            score.par_chunks_mut(nlist).for_each(|o| o.iter_mut().zip(&self.norms).for_each(|(v, &n)| *v += n));
        } else {
            for (q, o) in rows.chunks(dim).zip(score.chunks_mut(nlist)) {
                o.par_chunks_mut(64).enumerate().for_each(|(ci, o)| {
                    for (k, o) in o.iter_mut().enumerate() {
                        let l = ci * 64 + k;
                        *o = self.norms[l] - 2.0 * furivs_core::metric::dot(q, &self.centroids[l * dim..(l + 1) * dim]);
                    }
                });
            }
        }
        let select_one = |sc: &[f32], o: &mut [u32]| {
            if nprobe == 1 {
                // Zero-allocation argmin; device coarse keys prefer the larger centroid id on ties.
                let (mut best_id, mut best_s) = (0u32, sc[0]);
                for (id, &s) in sc.iter().enumerate().skip(1) {
                    if s.total_cmp(&best_s) != std::cmp::Ordering::Greater {
                        best_id = id as u32;
                        best_s = s;
                    }
                }
                o[0] = best_id;
            } else {
                let mut ids: Vec<u32> = (0..nlist as u32).collect();
                // Device coarse keys prefer the larger centroid id when distances tie.
                ids.select_nth_unstable_by(nprobe - 1, |a, c| sc[*a as usize].total_cmp(&sc[*c as usize]).then_with(|| c.cmp(a)));
                o.copy_from_slice(&ids[..nprobe]);
            }
        };
        let mut out = vec![0u32; b * nprobe];
        if b == 1 {
            select_one(&score, &mut out);
        } else {
            out.par_chunks_mut(nprobe).zip(score.par_chunks(nlist)).for_each(|(o, sc)| select_one(sc, o));
        }
        out
    }
}

/// An IVF index of this kernel family on one device.
pub(super) struct Engine<P: Profile> {
    device: SharedDevice,
    big: P::Big,
    small: Option<P::Small>,
    quant: Arc<Quant<P>>,
    /// Projection of the vectors the device sees (rerank uses the originals), when `PCA > 0`.
    pca: Option<Arc<Pca>>,
    params: Params,
    /// Original vector dimension, ids issued, and vectors live (not deleted).
    dim: usize,
    n: usize,
    live: usize,
    centroids: Vec<f32>,
    lay: Arc<Layout>,
    shards: Vec<Shard<P>>,
    /// The shards' norm tables on the host, for filtered copies.
    norms_host: Vec<Vec<i32>>,
    /// The last filter's norm tables on the device.
    filtered: Option<(Filter, Vec<NormT<P>>, usize)>,
    host: HostCoarse,
    /// Inserted vectors that found no free row in their list, searched exactly on the host.
    overflow: Arc<Overflow>,
    stats: Stats,
    poisoned: bool,
}

struct Prepared<P: Profile> {
    big: P::Big,
    small: Option<P::Small>,
    lay: Arc<Layout>,
    shards: Vec<Shard<P>>,
    norms_host: Vec<Vec<i32>>,
    host: HostCoarse,
    live: usize,
}

impl<P: Profile> Engine<P> {
    pub async fn build(base: &Matrix<f32>, metric: Metric, params: &Params) -> eyre::Result<Self> {
        let t = Instant::now();
        eyre::ensure!(base.n > 0 && base.n < u32::MAX as usize, "base of {} vectors", base.n);
        eyre::ensure!(base.dim > 0 && base.n.checked_mul(base.dim) == Some(base.data.len()), "invalid base dimensions");
        eyre::ensure!(base.data.iter().all(|v| v.is_finite()), "vectors must be finite");
        eyre::ensure!(P::PCA == 0 || base.dim >= P::PCA, "P::PCA dimension exceeds input dimension");
        let pca = (P::PCA > 0).then(|| Arc::new(Pca::fit(base, P::PCA, 20_000)));
        let projected = pca.as_ref().map(|p| Matrix { n: base.n, dim: p.dp, data: p.project(&base.data) });
        let bdev = projected.as_ref().unwrap_or(base);
        check_dim::<P>(bdev.dim)?;
        let quant = Quant::fit(bdev, metric, if P::E2M1 { params.clip4 } else { params.clip })?;
        validate_codes(&quant, &bdev.data, None)?;
        let shared = shared_device(P::topology())?;
        let mut device = shared.lock().await;
        let mut big = P::Big::new();
        let centroids = train_centroids::<P>(&mut big, &mut device, metric, bdev, params).await?;
        let t_train = t.elapsed().as_secs_f64();
        let assign = big.assign(&mut device, metric, &bdev.data, bdev.dim, &centroids).await?;
        let mut lay = layout::<P>(&assign, base, params.reserve, params.nlist)?;
        if let Some(proj) = projected {
            let dp = proj.dim;
            let mut out = vec![0f32; lay.rows.len() * dp];
            out.par_chunks_mut(dp).zip(&lay.rows)
                .filter(|(_, r)| **r != u32::MAX)
                .for_each(|(o, &r)| o.copy_from_slice(proj.row(r as usize)));
            lay.projected = out;
        }
        drop(device);
        let mut index = Self::assemble(shared, big, quant, pca, params, base.dim, base.n, centroids, lay).await?;
        index.stats.build = [t_train, t.elapsed().as_secs_f64()];
        Ok(index)
    }

    /// Builds storage while retaining the previous index until every upload and warm-up succeeds.
    #[allow(clippy::too_many_arguments)]
    async fn prepare(
        device: &mut Device, mut big: P::Big, quant: &Arc<Quant<P>>,
        pca: Option<&Arc<Pca>>, params: &Params, dim: usize, centroids: &[f32], lay: Layout,
    ) -> eyre::Result<Prepared<P>> {
        let mut lay = lay;
        if params.rerank_bf16 {
            lay.data16 = bf16_bits(&lay.data);
        }
        if params.device_rerank {
            big.set_rerank(device, &lay).await?;
            if big.has_rerank() {
                lay.norm2 = lay.data.par_chunks(dim).map(|r| furivs_core::metric::dot(r, r)).collect();
            }
        }
        let preprojected = std::mem::take(&mut lay.projected);
        let projected = if !preprojected.is_empty() {
            Some(preprojected)
        } else {
            pca.as_ref().map(|p| p.project(&lay.data))
        };
        let rows = projected.as_deref().unwrap_or(&lay.data);
        let ddim = pca.as_ref().map_or(dim, |p| p.dp);
        let nb = lay.rows.len() / P::ROWS;
        let mut shards: Vec<Shard<P>> = Vec::new();
        let mut norms_host = Vec::new();
        for s in 0..nb.div_ceil(P::BLOCKS) {
            let k = P::CODE_BYTES;
            let mut x = vec![0u8; P::BLOCKS * P::ROWS * k];
            let mut n = vec![0i32; P::BLOCKS * P::ROWS];
            x.par_chunks_mut(k).zip(&mut n).enumerate().for_each(|(i, (o, n))| {
                let row = s * P::BLOCKS * P::ROWS + i;
                let valid = lay.rows.get(row).is_some_and(|&r| r != u32::MAX);
                *n = encode_row(&quant, o, valid.then(|| &rows[row * ddim..(row + 1) * ddim]), row);
            });
            let x: HbmTensor<P::Code, m![1], P::BaseMap> = HostTensor::<P::Code, P::BaseMap>::from_buf(x).to_hbm(&mut device.pdma).await?;
            norms_host.push(n.clone());
            let n: NormT<P> = HostTensor::<i32, P::NormMap>::from_vec(n).to_hbm(&mut device.pdma).await?;
            let xb = x.into_buffer();
            let nb = n.into_buffer();
            let x = HbmTensor::try_from(xb.alias(..)?)?;
            let n = HbmTensor::try_from(nb.alias(..)?)?;
            shards.push((x, n, xb, nb));
        }
        drop(projected);
        big.set_centroids(device, &quant, &centroids, ddim).await?;
        let small = if P::HAS_SMALL {
            let mut s = P::Small::new();
            s.set_centroids(device, &quant, &centroids, ddim).await?;
            Some(s)
        } else {
            None
        };
        let host = HostCoarse::new(&centroids, ddim, quant.metric);
        let live = lay.pos.len();
        let mut prepared = Prepared { big, small, lay: Arc::new(lay), shards, norms_host, host, live };
        let mut rows = Vec::with_capacity(P::MAX_BATCH.min(prepared.live) * dim);
        for (_, v) in prepared.lay.rows.iter().zip(prepared.lay.data.chunks(dim))
            .filter(|(r, _)| **r != u32::MAX).take(P::MAX_BATCH)
        {
            rows.extend_from_slice(v);
        }
        if rows.is_empty() { return Ok(prepared); }
        let nprobe = 32.min(centroids.len() / ddim).min(P::Big::max_nprobe()).min(P::Small::max_nprobe());
        let overflow = Arc::default();
        let mut stats = Stats::default();
        let mut cx = Ctx { device, quant, pca, dim, lay: &prepared.lay, shards: &prepared.shards,
            norms: None, host: &prepared.host, overflow: &overflow, params, stats: &mut stats };
        prepared.big.search_once(&mut cx, &rows, 10, nprobe, None).await?;
        if let Some(s) = &mut prepared.small {
            for b in [P::Small::MAX_BATCH, 16, 1] {
                s.search_once(&mut cx, &rows[..rows.len().min(b * dim)], 10, nprobe, None).await?;
            }
        }
        Ok(prepared)
    }

    #[allow(clippy::too_many_arguments)]
    async fn assemble(
        shared: SharedDevice, big: P::Big, quant: Quant<P>, pca: Option<Arc<Pca>>,
        params: &Params, dim: usize, n: usize, centroids: Vec<f32>, lay: Layout,
    ) -> eyre::Result<Self> {
        let mut device = shared.lock().await;
        let quant = Arc::new(quant);
        let params = Params { ahead: if params.ahead == 0 { P::AHEAD } else { params.ahead }, ..params.clone() };
        let Prepared { big, small, lay, shards, norms_host, host, live } =
            Self::prepare(&mut device, big, &quant, pca.as_ref(), &params, dim, &centroids, lay).await?;
        drop(device);
        Ok(Self { device: shared, big, small, quant, pca, params, dim, n, live, centroids, lay, shards,
            norms_host, host, filtered: None, overflow: Default::default(), stats: Stats::default(), poisoned: false })
    }

    pub(super) fn save(&self, w: &mut impl std::io::Write) -> eyre::Result<()> {
        let q = &self.quant;
        let metric = match q.metric {
            Metric::L2 => 0u32,
            Metric::InnerProduct => 1,
        };
        put(w, &[metric, self.dim as u32, self.n as u32])?;
        put(w, &[self.centroids.len() as u64 / self.quant.mean.len() as u64])?;
        put(w, &q.mean)?;
        put(w, &[q.scale])?;
        match &self.pca {
            Some(p) => {
                put(w, &[p.dp as u32])?;
                put(w, p.axes())?;
            }
            None => put(w, &[0u32])?,
        }
        put(w, &self.centroids)?;
        put(w, &self.lay.rows)?;
        put(w, &self.lay.blocks.iter().flat_map(|b| [b.start, b.end]).collect::<Vec<u32>>())?;
        put(w, &self.lay.data)?;
        put(w, &self.overflow.ids)?;
        put(w, &self.overflow.data)
    }

    /// Reads the body [`Self::save`] wrote (`version` 1: without the overflow).
    pub(super) async fn load(r: &mut IndexReader, params: &Params, version: u8) -> eyre::Result<Self> {
        let t = Instant::now();
        let head = super::get_exact::<u32>(r, 3)?;
        let (metric, dim, n) = (head[0], head[1] as usize, head[2] as usize);
        eyre::ensure!(metric <= 1 && dim > 0 && n < u32::MAX as usize, "corrupt header");
        let nlist = if version >= 3 {
            let nlist = super::get_exact::<u64>(r, 1)?[0];
            eyre::ensure!(nlist > 0 && nlist <= u32::MAX as u64, "invalid list count");
            nlist as usize
        } else { NLIST };
        let params = Params { nlist, ..params.clone() };
        let metric = if metric == 0 { Metric::L2 } else { Metric::InnerProduct };
        let mean = super::get_limit::<f32>(r, P::SCAN_DIM)?;
        check_dim::<P>(mean.len())?;
        let scale = super::get_exact::<f32>(r, 1)?[0];
        eyre::ensure!(scale.is_finite() && scale >= f32::MIN_POSITIVE, "invalid quantization scale");
        let dp = super::get_exact::<u32>(r, 1)?[0] as usize;
        eyre::ensure!((P::PCA == 0 && dp == 0 && mean.len() == dim) ||
            (P::PCA > 0 && dp == P::PCA && dp <= dim && mean.len() == dp), "invalid projection dimensions");
        let pca = if dp > 0 {
            let len = dim.checked_mul(dp).ok_or_else(|| eyre::eyre!("projection length overflow"))?;
            let axes = super::get_exact::<f32>(r, len)?;
            eyre::ensure!(axes.iter().all(|v| v.is_finite()), "nonfinite projection");
            Some(Arc::new(Pca::from_axes(axes, dim, dp)))
        } else { None };
        let centroids = super::get_exact::<f32>(r, nlist.checked_mul(mean.len()).ok_or_else(|| eyre::eyre!("centroid size overflow"))?)?;
        let rows = get::<u32>(r)?;
        eyre::ensure!(rows.len() < u32::MAX as usize && rows.len() % P::ROWS == 0, "invalid row count");
        let ranges = super::get_exact::<u32>(r, nlist.checked_mul(2).ok_or_else(|| eyre::eyre!("list range size overflow"))?)?;
        let blocks: Vec<_> = ranges.chunks_exact(2).map(|b| b[0]..b[1]).collect();
        let mut end = 0;
        for b in &blocks {
            let (start, stop) = (b.start as usize, b.end as usize);
            eyre::ensure!(start >= end && stop >= start && stop <= rows.len() / P::ROWS, "invalid list range");
            eyre::ensure!(rows[start * P::ROWS..stop * P::ROWS].iter().enumerate()
                .all(|(i, &id)| (start + i / P::ROWS) % P::BLOCKS != P::BLOCKS - 1 || id == u32::MAX),
                "live row in shard padding");
            eyre::ensure!(rows[end * P::ROWS..start * P::ROWS].iter().all(|&id| id == u32::MAX), "live row outside lists");
            end = stop;
        }
        eyre::ensure!(rows[end * P::ROWS..].iter().all(|&id| id == u32::MAX), "live row outside lists");
        let data_len = rows.len().checked_mul(dim).ok_or_else(|| eyre::eyre!("row data length overflow"))?;
        let data = super::get_exact::<f32>(r, data_len)?;
        let (overflow_ids, overflow) = if version >= 2 {
            let ids = super::get_limit::<u32>(r, n)?;
            let len = ids.len().checked_mul(dim).ok_or_else(|| eyre::eyre!("overflow length overflow"))?;
            (ids, super::get_exact::<f32>(r, len)?)
        } else { Default::default() };
        eyre::ensure!(r.remaining == 0, "trailing index data");
        let mut seen = std::collections::HashSet::new();
        for &id in rows.iter().filter(|&&id| id != u32::MAX).chain(&overflow_ids) {
            eyre::ensure!((id as usize) < n && seen.insert(id), "invalid or duplicate vector id {id}");
        }
        eyre::ensure!(mean.iter().chain(&centroids).chain(&data).chain(&overflow).all(|v| v.is_finite()), "nonfinite index data");
        let pos = positions(&rows, n);
        let mut lay = Layout { rows, data, blocks, pos, data16: Vec::new(), norm2: Vec::new(), projected: Vec::new() };
        let quant = Quant { profile: std::marker::PhantomData, metric, mean, scale };
        let projected = pca.as_ref().map(|p| p.project(&lay.data));
        let encoded = projected.as_deref().unwrap_or(&lay.data);
        validate_codes(&quant, encoded, Some(&lay.rows))?;
        if P::COARSE8 { validate_codes(&quant, &centroids, None)?; }
        if let Some(projected) = projected {
            lay.projected = projected;
        }
        let device = shared_device(P::topology())?;
        let mut index = Self::assemble(device, P::Big::new(), quant, pca, &params, dim, n, centroids, lay).await?;
        index.live += overflow_ids.len();
        index.overflow = Arc::new(Overflow { ids: overflow_ids, data: overflow });
        index.stats.build = [0.0, t.elapsed().as_secs_f64()];
        Ok(index)
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Live vectors (inserted and not deleted).
    pub fn len(&self) -> usize {
        self.live
    }

    /// Vectors held in the host overflow (inserted where their list had no free row).
    pub fn overflow_len(&self) -> usize {
        self.overflow.ids.len()
    }

    /// Adds row-major `vectors` and returns their ids (the next unused ones). Each goes to a free (padding) row
    /// of its nearest list, written into device memory in place; one whose list is full goes to the host
    /// overflow, which every search scans exactly. Lists come from the host probe for a few vectors and from
    /// the device's coarse kernel for more.
    pub async fn insert(&mut self, vectors: &[f32]) -> eyre::Result<Vec<u32>> {
        let shared = self.device.clone();
        let mut device = shared.lock().await;
        self.healthy()?;
        eyre::ensure!(vectors.len() % self.dim == 0, "vectors of {} floats aren't rows of {}", vectors.len(), self.dim);
        let count = vectors.len() / self.dim;
        if count == 0 { return Ok(Vec::new()); }
        eyre::ensure!(count < u32::MAX as usize - self.n, "ids exhausted");
        eyre::ensure!(Arc::strong_count(&self.lay) == 1, "layout is in use");
        eyre::ensure!(vectors.iter().all(|v| v.is_finite()), "vectors must be finite");
        let projected = self.pca.as_ref().map(|p| p.project(vectors));
        let dev_rows = projected.as_deref().unwrap_or(vectors);
        let ddim = self.quant.mean.len();
        let in_range: Vec<bool> = dev_rows.chunks(ddim).map(|d| row_in_quant_range(&self.quant, d)).collect();
        let lists = if !in_range.iter().any(|&ok| ok) {
            Vec::new()
        } else if count <= 64 {
            pooled(|| self.host.probe(dev_rows, 1))
        } else {
            self.big.assign(&mut device, self.quant.metric, dev_rows, ddim, &self.centroids).await?
        };
        let mut cursors: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        let mut changes = Vec::new();
        let mut slots = Vec::with_capacity(count);
        for (i, d) in dev_rows.chunks(ddim).enumerate() {
            let free = if in_range[i] {
                let list = lists[i];
                let blocks = &self.lay.blocks[list as usize];
                let end = blocks.end as usize * P::ROWS;
                let cursor = cursors.entry(list).or_insert(blocks.start as usize * P::ROWS);
                let free = (*cursor..end)
                    .find(|&r| r / P::ROWS % P::BLOCKS != P::BLOCKS - 1 && self.lay.rows[r] == u32::MAX);
                if let Some(row) = free {
                    *cursor = row + 1;
                    let mut after = vec![0; P::CODE_BYTES];
                    let after_norm = encode_row(&self.quant, &mut after, Some(d), row);
                    // Padding codes are ignored by searches. Zero is the canonical padding representation.
                    changes.push(super::RowChange { row, before: vec![0; P::CODE_BYTES],
                        before_norm: self.norms_host[row / (P::BLOCKS * P::ROWS)][row % (P::BLOCKS * P::ROWS)], after, after_norm });
                } else {
                    *cursor = end;
                }
                free
            } else {
                // Out-of-range outlier: route directly to exact-FP32 host overflow.
                None
            };
            slots.push(free);
        }
        self.update_rows(&mut device, &changes)?;
        // No fallible operations or awaits after this point.
        self.filtered = None;
        self.big.clear_rerank();
        let lay = Arc::get_mut(&mut self.lay).unwrap();
        let over = Arc::make_mut(&mut self.overflow);
        for (i, (v, slot)) in vectors.chunks(self.dim).zip(slots).enumerate() {
            let id = (self.n + i) as u32;
            if let Some(row) = slot {
                lay.rows[row] = id;
                lay.data[row * self.dim..(row + 1) * self.dim].copy_from_slice(v);
                if !lay.data16.is_empty() {
                    lay.data16[row * self.dim..(row + 1) * self.dim].copy_from_slice(&bf16_bits(v));
                }
                lay.pos.insert(id, row as u32);
            } else {
                over.ids.push(id);
                over.data.extend_from_slice(v);
            }
        }
        let ids = (self.n as u32..(self.n + count) as u32).collect();
        self.n += count;
        self.live += count;
        drop(device);
        if self.params.auto_compact_overflow > 0 && self.overflow.ids.len() >= self.params.auto_compact_overflow {
            let projected = self.pca.as_ref().map(|p| p.project(&self.overflow.data));
            let over_dev = projected.as_deref().unwrap_or(&self.overflow.data);
            let compactable = over_dev
                .chunks(self.quant.mean.len())
                .filter(|r| row_in_quant_range(&self.quant, r))
                .count();
            if compactable >= self.params.auto_compact_overflow {
                self.compact().await?;
            }
        }
        Ok(ids)
    }

    /// Unknown and duplicate ids are skipped. Host metadata commits after every device write succeeds.
    pub async fn delete(&mut self, ids: &[u32]) -> eyre::Result<usize> {
        let shared = self.device.clone();
        let mut device = shared.lock().await;
        self.healthy()?;
        eyre::ensure!(Arc::strong_count(&self.lay) == 1, "layout is in use");
        let mut seen = std::collections::HashSet::new();
        let mut over_pos: Option<std::collections::HashMap<u32, usize>> = (ids.len() > 1 && !self.overflow.ids.is_empty())
            .then(|| self.overflow.ids.iter().enumerate().map(|(i, &id)| (id, i)).collect());
        let mut changes = Vec::new();
        let mut removed = Vec::new();
        for &id in ids {
            if !seen.insert(id) { continue; }
            if let Some(row) = self.lay.pos.get(id) {
                let row = row as usize;
                // Preserve exact device bytes: PCA matmul reduction order can differ by batch size.
                let before = read_code::<P>(&mut device, &self.shards, row)?;
                let before_norm = self.norms_host[row / (P::BLOCKS * P::ROWS)][row % (P::BLOCKS * P::ROWS)];
                let mut after = vec![0; P::CODE_BYTES];
                let after_norm = encode_row(&self.quant, &mut after, None, row);
                changes.push(super::RowChange { row, before, before_norm, after, after_norm });
                removed.push(id);
            } else if over_pos.as_ref().map_or_else(|| self.overflow.ids.contains(&id), |m| m.contains_key(&id)) {
                removed.push(id);
            }
        }
        self.update_rows(&mut device, &changes)?;
        self.filtered = None;
        self.big.clear_rerank();
        let lay = Arc::get_mut(&mut self.lay).unwrap();
        let over = Arc::make_mut(&mut self.overflow);
        for &id in &removed {
            if let Some(row) = lay.pos.remove(id) {
                lay.rows[row as usize] = u32::MAX;
            } else {
                let idx = match &mut over_pos {
                    Some(m) => m.remove(&id),
                    None => over.ids.iter().position(|&o| o == id),
                };
                if let Some(i) = idx {
                    over.ids.swap_remove(i);
                    if let (Some(m), Some(&moved)) = (&mut over_pos, over.ids.get(i)) {
                        m.insert(moved, i);
                    }
                    let last = over.data.len() - self.dim;
                    over.data.copy_within(last.., i * self.dim);
                    over.data.truncate(last);
                }
            }
        }
        self.live -= removed.len();
        Ok(removed.len())
    }

    fn update_rows(&mut self, device: &mut Device, changes: &[super::RowChange]) -> eyre::Result<()> {
        if let Err((error, restored)) = super::apply_updates(changes, |row, code, norm|
            write_row::<P>(device, &mut self.shards, row, code, norm)) {
            self.poisoned = !restored;
            return Err(error.wrap_err(if restored { "device update failed; previous index restored" }
                else { "device update and rollback failed; device state requires recovery" }));
        }
        for c in changes {
            self.norms_host[c.row / (P::BLOCKS * P::ROWS)][c.row % (P::BLOCKS * P::ROWS)] = c.after_norm;
        }
        Ok(())
    }

    /// Reclaims deleted rows and moves the overflow into lists under the current centroids, with
    /// `Params::reserve` spare rows. Retains the previous index until uploads and warm-up succeed.
    /// Requires enough device memory to retain both layouts until commit.
    pub async fn compact(&mut self) -> eyre::Result<()> {
        let shared = self.device.clone();
        let mut device = shared.lock().await;
        let t = Instant::now();
        let (lay, over, dim) = (&self.lay, &self.overflow, self.dim);
        let mut lists: Vec<Vec<u32>> = lay.blocks.iter().map(|b| lay.rows[b.start as usize * P::ROWS..b.end as usize * P::ROWS]
            .iter().copied().filter(|&r| r != u32::MAX).collect()).collect();
        let mut new_overflow = Overflow::default();
        if !over.ids.is_empty() {
            let projected = self.pca.as_ref().map(|p| p.project(&over.data));
            let dev_rows = projected.as_deref().unwrap_or(&over.data);
            let ddim = self.quant.mean.len();
            let mut compact_ids = Vec::with_capacity(over.ids.len());
            let mut compact_dev = Vec::with_capacity(dev_rows.len());
            for ((&id, orig), dev_row) in over.ids.iter().zip(over.data.chunks(dim)).zip(dev_rows.chunks(ddim)) {
                if row_in_quant_range(&self.quant, dev_row) {
                    compact_ids.push(id);
                    compact_dev.extend_from_slice(dev_row);
                } else {
                    new_overflow.ids.push(id);
                    new_overflow.data.extend_from_slice(orig);
                }
            }
            if !compact_ids.is_empty() {
                let over_lists = if compact_ids.len() <= 64 {
                    pooled(|| self.host.probe(&compact_dev, 1))
                } else {
                    self.big.assign(&mut device, self.quant.metric, &compact_dev, ddim, &self.centroids).await?
                };
                for (&id, &l) in compact_ids.iter().zip(&over_lists) {
                    lists[l as usize].push(id);
                }
            }
        }
        let over_pos: std::collections::HashMap<u32, usize> = over.ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        let row = |id: u32| match lay.pos.get(id) {
            None => {
                let i = over_pos[&id];
                &over.data[i * dim..(i + 1) * dim]
            }
            Some(p) => &lay.data[p as usize * dim..(p as usize + 1) * dim],
        };
        let new = layout_lists::<P>(&lists, row, dim, self.n, self.params.reserve)?;
        let Prepared { big, small, lay, shards, norms_host, host, live } = Self::prepare(
            &mut device, P::Big::new(), &self.quant, self.pca.as_ref(),
            &self.params, dim, &self.centroids, new).await?;
        #[cfg(test)]
        super::update_tests::compact()?;
        self.big = big;
        self.small = small;
        self.lay = lay;
        self.shards = shards;
        self.norms_host = norms_host;
        self.host = host;
        self.live = live + new_overflow.ids.len();
        self.overflow = Arc::new(new_overflow);
        self.filtered = None;
        self.poisoned = false;
        self.stats = Stats::default();
        self.stats.build = [0.0, t.elapsed().as_secs_f64()];
        Ok(())
    }

    /// Retrains and replaces storage while preserving every live ID and the next issued ID.
    pub async fn rebuild(&mut self, params: &Params) -> eyre::Result<()> {
        eyre::ensure!(params.nlist > 0 && params.nlist <= u32::MAX as usize, "nlist must be positive and fit u32");
        let t = Instant::now();
        let mut ids = Vec::with_capacity(self.live);
        let mut data = Vec::with_capacity(self.live * self.dim);
        for (&id, row) in self.lay.rows.iter().zip(self.lay.data.chunks(self.dim)) {
            if id != u32::MAX { ids.push(id); data.extend_from_slice(row); }
        }
        ids.extend_from_slice(&self.overflow.ids);
        data.extend_from_slice(&self.overflow.data);
        let base = Matrix { n: ids.len(), dim: self.dim, data };
        let (pca, projected, quant) = if base.n == 0 {
            (self.pca.clone(), None, self.quant.clone())
        } else {
            let pca = (P::PCA > 0).then(|| Arc::new(Pca::fit(&base, P::PCA, 20_000)));
            let projected = pca.as_ref().map(|p| Matrix { n: base.n, dim: p.dp, data: p.project(&base.data) });
            let bdev = projected.as_ref().unwrap_or(&base);
            let quant = Arc::new(Quant::fit(bdev, self.quant.metric, if P::E2M1 { params.clip4 } else { params.clip })?);
            validate_codes(&quant, &bdev.data, None)?;
            (pca, projected, quant)
        };
        let shared = self.device.clone();
        let mut device = shared.lock().await;
        let mut big = P::Big::new();
        let (centroids, assign) = if base.n == 0 {
            (self.centroids[..self.quant.mean.len()].repeat(params.nlist), Vec::new())
        } else {
            let bdev = projected.as_ref().unwrap_or(&base);
            let centroids = train_centroids::<P>(&mut big, &mut device, quant.metric, bdev, params).await?;
            let assign = big.assign(&mut device, quant.metric, &bdev.data, bdev.dim, &centroids).await?;
            (centroids, assign)
        };
        let mut lists = vec![Vec::new(); params.nlist];
        for (&id, &list) in ids.iter().zip(&assign) { lists[list as usize].push(id); }
        let rows: std::collections::HashMap<_, _> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        let mut new = layout_lists::<P>(&lists, |id| base.row(rows[&id]), self.dim, self.n, params.reserve)?;
        if let Some(proj) = projected {
            let dp = proj.dim;
            let mut out = vec![0f32; new.rows.len() * dp];
            out.par_chunks_mut(dp).zip(&new.rows)
                .filter(|(_, r)| **r != u32::MAX)
                .for_each(|(o, &r)| o.copy_from_slice(proj.row(rows[&r])));
            new.projected = out;
        }
        let params = Params { ahead: if params.ahead == 0 { P::AHEAD } else { params.ahead }, ..params.clone() };
        let ready = Self::prepare(&mut device, big, &quant, pca.as_ref(), &params, self.dim, &centroids, new).await?;
        #[cfg(test)]
        super::update_tests::compact()?;
        self.big = ready.big;
        self.small = ready.small;
        self.lay = ready.lay;
        self.shards = ready.shards;
        self.norms_host = ready.norms_host;
        self.host = ready.host;
        self.live = ready.live;
        self.quant = quant;
        self.pca = pca;
        self.centroids = centroids;
        self.params = params;
        self.overflow = Default::default();
        self.filtered = None;
        self.poisoned = false;
        self.stats = Stats::default();
        self.stats.build = [0.0, t.elapsed().as_secs_f64()];
        Ok(())
    }

    pub fn params(&self) -> &Params { &self.params }

    /// Reads the device shards back and counts block rows whose codes or norm entry differ from a fresh
    /// encoding of the layout (0 when inserts and deletes reached the device intact).
    pub async fn verify_device(&mut self) -> eyre::Result<usize> {
        let shared = self.device.clone();
        let mut device = shared.lock().await;
        let projected = self.pca.as_ref().map(|p| p.project(&self.lay.data));
        let rows = projected.as_deref().unwrap_or(&self.lay.data);
        let ddim = self.pca.as_ref().map_or(self.dim, |p| p.dp);
        let k = P::CODE_BYTES;
        let mut bad = 0;
        for (s, (x, n, ..)) in self.shards.iter().enumerate() {
            let xb = x.to_host::<P::BaseMap>(&mut device.pdma).await?.into_inner().into_buf();
            let nb = n.to_host::<P::NormMap>(&mut device.pdma).await?.into_inner().into_buf();
            let norms: &[i32] = bytemuck::cast_slice(&nb);
            let codes = &xb[..];
            bad += (0..P::BLOCKS * P::ROWS)
                .into_par_iter()
                .filter(|&i| {
                    let row = s * P::BLOCKS * P::ROWS + i;
                    let valid = self.lay.rows.get(row).is_some_and(|&r| r != u32::MAX);
                    let mut o = vec![0u8; k];
                    let nm = encode_row(&self.quant, &mut o, valid.then(|| &rows[row * ddim..(row + 1) * ddim]), row);
                    norms[i] != nm || (valid && codes[i * k..(i + 1) * k] != o[..])
                })
                .count();
        }
        Ok(bad)
    }

    pub fn metric(&self) -> Metric {
        self.quant.metric
    }

    pub fn take_stats(&mut self) -> Stats {
        let mut s = std::mem::take(&mut self.stats);
        let mut sub = self.big.take_scan_time();
        if let Some(small) = &mut self.small {
            sub.iter_mut().zip(small.take_scan_time()).for_each(|(a, b)| *a += b);
        }
        s.scan = sub;
        let big = self.big.take_rerank_time();
        let small = self.small.as_ref().map_or([0; 2], SearchShape::take_rerank_time);
        s.rerank_core = std::array::from_fn(|i| (big[i] + small[i]) as f64 * 1e-9);
        s
    }

    fn healthy(&self) -> eyre::Result<()> {
        eyre::ensure!(!self.poisoned, "device update rollback failed; save and reload the index or compact it before searching");
        Ok(())
    }

    fn check(&self, len: usize, k: usize, nprobe: usize) -> eyre::Result<()> {
        self.healthy()?;
        let max = self.centroids.len() / self.quant.mean.len();
        eyre::ensure!(len % self.dim == 0, "queries of {len} floats aren't rows of {}", self.dim);
        eyre::ensure!(k >= 1 && nprobe >= 1, "k and nprobe must be positive");
        eyre::ensure!(nprobe <= max, "nprobe {nprobe} exceeds {max}");
        Ok(())
    }

    /// Whether this search runs through the single-batch path rather than the streamed pipeline.
    fn use_once(&self, nq: usize, _nprobe: usize) -> bool {
        let (batch, _) = self.batch(nq);
        nq <= batch
    }

    pub async fn search(&mut self, queries: &[f32], k: usize, nprobe: usize) -> eyre::Result<Vec<Vec<Neighbor>>> {
        let nprobe = nprobe.min(self.params.nlist);
        self.check(queries.len(), k, nprobe)?;
        eyre::ensure!(queries.iter().all(|v| v.is_finite()), "queries must be finite");
        if self.lay.rows.is_empty() {
            let mut hits = vec![Vec::new(); queries.len() / self.dim];
            merge_overflow(&self.overflow, self.quant.metric, self.dim, queries, &mut hits, k, None);
            return Ok(hits);
        }
        if queries.is_empty() { return Ok(Vec::new()); }
        let nq = queries.len() / self.dim;
        if self.use_once(nq, nprobe) {
            self.search_once(queries, k, nprobe, None).await
        } else {
            self.search_pipelined(Arc::new(queries.to_vec()), k, nprobe, None).await
        }
    }

    pub async fn search_shared(&mut self, queries: Arc<Vec<f32>>, k: usize, nprobe: usize) -> eyre::Result<Vec<Vec<Neighbor>>> {
        self.search_filtered(queries, k, nprobe, None).await
    }

    pub async fn search_filtered(&mut self, queries: Arc<Vec<f32>>, k: usize, nprobe: usize, allow: Option<Filter>) -> eyre::Result<Vec<Vec<Neighbor>>> {
        let nprobe = nprobe.min(self.params.nlist);
        self.check(queries.len(), k, nprobe)?;
        eyre::ensure!(queries.iter().all(|v| v.is_finite()), "queries must be finite");
        if queries.is_empty() { return Ok(Vec::new()); }
        if self.lay.rows.is_empty() {
            let mut hits = vec![Vec::new(); queries.len() / self.dim];
            merge_overflow(&self.overflow, self.quant.metric, self.dim, &queries, &mut hits, k, allow.as_ref());
            return Ok(hits);
        }
        let mut nprobe = nprobe;
        let mut expected = 0;
        if let Some(a) = &allow {
            let allowed = self.filtered.as_ref().filter(|(f, _, _)| Arc::ptr_eq(&f.0, &a.0))
                .map(|f| f.2).unwrap_or_else(|| {
                    self.lay.rows.par_iter().filter(|&&id| id != u32::MAX && a.allows(id)).count()
                        + self.overflow.ids.iter().filter(|&&id| a.allows(id)).count()
                });
            expected = k.min(allowed);
            if allowed <= 4096 {
                // Empty norm vec marks an exact-only cached filter (never passed to device scans).
                self.filtered = Some((a.clone(), Vec::new(), allowed));
                return Ok(self.exact_filtered(&queries, k, a));
            }
            self.filter_norms(a).await?;
            nprobe = ((nprobe as f64 * (self.live as f64 / allowed as f64).sqrt()).ceil() as usize)
                .min(self.params.nlist);
        }
        let nq = queries.len() / self.dim;
        let mut hits = if self.use_once(nq, nprobe) {
            self.search_once(&queries, k, nprobe, allow.clone()).await?
        } else {
            self.search_pipelined(queries.clone(), k, nprobe, allow.clone()).await?
        };
        if let Some(a) = &allow {
            let underfilled: Vec<usize> = hits.iter().enumerate()
                .filter_map(|(i, h)| (h.len() < expected).then_some(i))
                .collect();
            if !underfilled.is_empty() {
                let rows = self.allowed_rows(a);
                let metric = self.quant.metric;
                let dim = self.dim;
                let fallback: Vec<Vec<Neighbor>> = underfilled.par_iter()
                    .map(|&i| Self::exact_filtered_one(metric, &queries[i * dim..(i + 1) * dim], &rows, k))
                    .collect();
                for (i, h) in underfilled.into_iter().zip(fallback) {
                    hits[i] = h;
                }
            }
        }
        Ok(hits)
    }

    fn allowed_rows(&self, allow: &Filter) -> Vec<(u32, &[f32])> {
        self.lay.rows.iter().zip(self.lay.data.chunks(self.dim))
            .chain(self.overflow.ids.iter().zip(self.overflow.data.chunks(self.dim)))
            .filter_map(|(&id, row)| (id != u32::MAX && allow.allows(id)).then_some((id, row)))
            .collect()
    }

    fn exact_filtered_one(metric: Metric, q: &[f32], rows: &[(u32, &[f32])], k: usize) -> Vec<Neighbor> {
        let mut top = furivs_core::topk::TopK::new(k);
        for &(id, row) in rows {
            top.push(metric.distance(q, row), id);
        }
        top.into_sorted()
    }

    fn exact_filtered(&self, queries: &[f32], k: usize, allow: &Filter) -> Vec<Vec<Neighbor>> {
        let rows = self.allowed_rows(allow);
        let metric = self.quant.metric;
        queries.par_chunks(self.dim).map(|q| Self::exact_filtered_one(metric, q, &rows, k)).collect()
    }

    /// Uploads norm tables where the rows `allow` excludes are padding, so the device ranks only allowed rows
    /// (kept while later searches pass the same filter).
    async fn filter_norms(&mut self, allow: &Filter) -> eyre::Result<()> {
        let shared = self.device.clone();
        let mut device = shared.lock().await;
        if self.filtered.as_ref().is_some_and(|(f, tables, _)| Arc::ptr_eq(&f.0, &allow.0) && tables.len() == self.norms_host.len()) {
            return Ok(());
        }
        self.filtered = None;
        let mut tables = Vec::with_capacity(self.norms_host.len());
        let mut lay_allowed = 0usize;
        for (s, n) in self.norms_host.iter().enumerate() {
            let rows = &self.lay.rows;
            let mut f = n.clone();
            lay_allowed += f.par_iter_mut().enumerate().map(|(i, v)| {
                let r = rows.get(s * P::BLOCKS * P::ROWS + i).copied().unwrap_or(u32::MAX);
                if r == u32::MAX {
                    0
                } else if allow.allows(r) {
                    1
                } else {
                    *v = i32::MAX / 2;
                    0
                }
            }).sum::<usize>();
            tables.push(HostTensor::<i32, P::NormMap>::from_vec(f).to_hbm(&mut device.pdma).await?);
        }
        let allowed = lay_allowed + self.overflow.ids.iter().filter(|&&id| allow.allows(id)).count();
        self.filtered = Some((allow.clone(), tables, allowed));
        Ok(())
    }

    /// Device batch size for a search of `nq` queries, and whether the small shapes run it: up to
    /// `SMALL_SPLIT` small batches can pipeline faster than one launch of the big shapes, whose compute runs
    /// over all of their units, filled or not.
    fn batch(&self, nq: usize) -> (usize, bool) {
        static SMALL_SPLIT_ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let batch = if self.params.batch == 0 { P::MAX_BATCH } else { self.params.batch.min(P::MAX_BATCH) };
        let split = SMALL_SPLIT_ENV
            .get_or_init(|| std::env::var("SMALL_SPLIT").ok().and_then(|v| v.parse().ok()))
            .unwrap_or(P::SMALL_SPLIT);
        let small = self.small.is_some() && nq.min(batch) <= split.max(1) * P::Small::MAX_BATCH;
        (if small { batch.min(P::Small::MAX_BATCH) } else { batch }, small)
    }

    fn search_parts<'a>(
        &'a mut self, device: &'a mut Device, filtered: bool,
    ) -> (Ctx<'a, P>, &'a mut P::Big, &'a mut Option<P::Small>) {
        let norms = self.filtered.as_ref()
            .filter(|(_, tables, _)| filtered && tables.len() == self.norms_host.len())
            .map(|f| &f.1[..]);
        let cx = Ctx {
            device, norms, quant: &self.quant, pca: self.pca.as_ref(), dim: self.dim,
            lay: &self.lay, shards: &self.shards, host: &self.host, overflow: &self.overflow,
            params: &self.params, stats: &mut self.stats,
        };
        (cx, &mut self.big, &mut self.small)
    }

    async fn search_once(&mut self, queries: &[f32], k: usize, nprobe: usize, allow: Option<Filter>) -> eyre::Result<Vec<Vec<Neighbor>>> {
        let shared = self.device.clone();
        let mut device = shared.lock().await;
        let (batch, small) = self.batch(queries.len() / self.dim);
        if queries.len() / self.dim > batch {
            let mut hits = Vec::with_capacity(queries.len() / self.dim);
            for chunk in queries.chunks(batch * self.dim) {
                let (mut cx, big, small_shape) = self.search_parts(&mut device, allow.is_some());
                let found = match small_shape {
                    Some(s) if small => s.search_once(&mut cx, chunk, k, nprobe, allow.as_ref()).await?,
                    _ => big.search_once(&mut cx, chunk, k, nprobe, allow.as_ref()).await?,
                };
                hits.extend(found);
            }
            return Ok(hits);
        }
        let (mut cx, big, small_shape) = self.search_parts(&mut device, allow.is_some());
        match small_shape {
            Some(s) if small => s.search_once(&mut cx, queries, k, nprobe, allow.as_ref()).await,
            _ => big.search_once(&mut cx, queries, k, nprobe, allow.as_ref()).await,
        }
    }

    /// Batches of the device batch size through the streamed pipeline.
    async fn search_pipelined(&mut self, queries: Arc<Vec<f32>>, k: usize, nprobe: usize, allow: Option<Filter>) -> eyre::Result<Vec<Vec<Neighbor>>> {
        let nq = queries.len() / self.dim;
        let (batch, small) = self.batch(nq);
        let (tx, rx) = std::sync::mpsc::channel();
        let mut jobs: std::collections::VecDeque<Job> = (0..nq)
            .step_by(batch)
            .map(|s| {
                let tx = tx.clone();
                Job { rows: queries.clone(), range: s..(s + batch).min(nq), k, nprobe, allow: allow.clone(), done: Box::new(move |h| drop(tx.send((s, h)))) }
            })
            .collect();
        drop(tx);
        self.stream(small, allow.is_some(), &mut Fixed(&mut jobs)).await?;
        let mut found = vec![Vec::new(); nq];
        for (s, h) in rx {
            for (o, h) in found[s..].iter_mut().zip(h) {
                *o = h;
            }
        }
        Ok(found)
    }

    /// `filtered`: scan with the filter's norm tables (`filter_norms`).
    async fn stream<S: Source>(&mut self, small: bool, filtered: bool, src: &mut S) -> eyre::Result<()> {
        let shared = self.device.clone();
        let mut device = shared.lock().await;
        let (mut cx, big, small_shape) = self.search_parts(&mut device, filtered);
        match small_shape {
            Some(s) if small => s.stream(&mut cx, src).await,
            _ => big.stream(&mut cx, src).await,
        }
    }

}

/// A fixed list of batches.
struct Fixed<'a>(&'a mut std::collections::VecDeque<Job>);

impl Source for Fixed<'_> {
    async fn next(&mut self, _: bool) -> Next {
        self.0.pop_front().map_or(Next::End, Next::Job)
    }
}

fn read_code<P: Profile>(device: &mut Device, shards: &[Shard<P>], row: usize) -> eyre::Result<Vec<u8>> {
    use std::{future::Future, task::{Context, Poll, Waker}};
    let (s, i) = (row / (P::BLOCKS * P::ROWS), row % (P::BLOCKS * P::ROWS));
    let mut bytes = vec![0; P::CODE_BYTES];
    let transfer = shards[s].2.slice(.., i * P::CODE_BYTES..(i + 1) * P::CODE_BYTES)?
        .to_host(&mut device.pdma).output(&mut bytes[..]).submit();
    match std::pin::pin!(transfer).as_mut().poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(result) => { result?; }
        Poll::Pending => eyre::bail!("SDK returned a pending unpinned host read"),
    }
    Ok(bytes)
}

fn write_row<P: Profile>(device: &mut Device, shards: &mut [Shard<P>], row: usize, code: &[u8], nm: i32) -> eyre::Result<()> {
    use std::{future::Future, task::{Context, Poll, Waker}};
    let (s, i) = (row / (P::BLOCKS * P::ROWS), row % (P::BLOCKS * P::ROWS));
    let (_, _, x, n) = &mut shards[s];
    let norm = nm.to_le_bytes();
    #[cfg(test)]
    let fail = super::update_tests::row_write();
    #[cfg(not(test))]
    let fail = false;
    let mut pairs = vec![(code, x.slice_mut(.., i * code.len()..(i + 1) * code.len())?)];
    if !fail { pairs.push((&norm[..], n.slice_mut(.., i * 4..(i + 1) * 4)?)); }
    let transfer = device.pdma.to_hbm(pairs).submit();
    // SDK 0.10 guarantees borrowed, unpinned host writes finish inside submit().
    // The journal observes each completed write before committing host metadata.
    match std::pin::pin!(transfer).as_mut().poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(result) => { result?; eyre::ensure!(!fail, "injected failure between code and norm writes"); Ok(()) }
        Poll::Pending => eyre::bail!("SDK returned a pending unpinned host transfer"),
    }
}

/// Returns `true` if `row` (already in device/projected space) encodes within the profile's quantization key range.
fn row_in_quant_range<P: Profile>(quant: &Quant<P>, row: &[f32]) -> bool {
    if !row.iter().all(|v| v.is_finite()) {
        return false;
    }
    let mut n = 0f64;
    if quant.metric == Metric::L2 {
        for (d, &v) in row.iter().enumerate() {
            let c = v - quant.mean[d];
            if P::E2M1 {
                let a = (c / quant.scale).abs();
                let level = E2M1_MIDS.iter().filter(|&&m| a > m).count();
                n += (E2M1_LEVELS[level] as f64).powi(2);
            } else {
                n += (c as f64 / quant.scale as f64).powi(2);
            }
        }
    }
    let t = if P::E2M1 { 2.0 / Q4 as f64 } else { 2.0 };
    let n = if quant.metric == Metric::L2 { (n / t).round() as f32 } else { 0.0 };
    let dot = if P::E2M1 { 0.0 } else { row.len() as f32 * 127.0 * 127.0 };
    n.is_finite() && n + dot <= (1u64 << (20 + P::RS)) as f32
}

fn validate_codes<P: Profile>(quant: &Quant<P>, data: &[f32], rows: Option<&[u32]>) -> eyre::Result<()> {
    eyre::ensure!(data.iter().all(|v| v.is_finite()), "vectors must be finite");
    data.par_chunks(quant.mean.len()).enumerate().try_for_each_init(|| vec![0; P::CODE_BYTES], |code, (i, v)| {
        if rows.is_none_or(|rows| rows[i] != u32::MAX) {
            quant.base(code, v)?;
        }
        Ok(())
    })
}

fn check_dim<P: Profile>(dim: usize) -> eyre::Result<()> {
    let max_dim = if P::PCA > 0 { P::SCAN_DIM.min(P::COARSE_DIM) } else { P::MAX_DIM };
    eyre::ensure!(dim > 0 && dim <= max_dim, "dimension {dim} doesn't fit the kernel shapes");
    Ok(())
}

/// Runs `f` as one job on the global pool. From the device thread (not a pool worker) every parallel call
/// injects its own job and waits for a worker to wake; inside a job, nested parallel calls stay in the pool.
pub(super) fn pooled<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    static POOLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *POOLED.get_or_init(|| !std::env::var("POOLED").is_ok_and(|v| v == "0")) {
        rayon::scope(|_| f())
    } else {
        f()
    }
}

/// With profiling on, reports the device spans of the first call per batch size and phase.
pub(super) fn profiled(what: &str, b: usize) {
    let spans = crate::host::profile::take();
    if spans.is_empty() {
        return;
    }
    thread_local! {
        static SEEN: std::cell::RefCell<std::collections::HashSet<(String, usize)>> = Default::default();
    }
    if SEEN.with_borrow_mut(|s| s.insert((what.to_owned(), b))) {
        crate::host::profile::report(&format!("{what} batch {b}"), &spans, 12);
        if std::env::var("PROFILE_FIELDS").is_ok() {
            for s in spans.iter().filter(|s| s.name != "Task").take(40) {
                eprintln!("      {} {} [{}, {}] {}", s.name, s.cluster, s.begin, s.end, s.fields);
            }
        }
    }
}

#[cfg(test)]
mod quant_safety_tests {
    use super::*;
    use super::super::profiles::d128_q4096::Spec as P;
    #[test]
    fn constant_training_is_exact_and_spherical_when_requested() {
        for value in [0.0, 7.5] {
            let base = Matrix { n: 4, dim: 4, data: vec![value; 16] };
            assert_eq!(constant_centroids(&base, Metric::L2, NLIST).unwrap(), vec![value; NLIST * 4]);
            let ip = constant_centroids(&base, Metric::InnerProduct, NLIST).unwrap();
            assert!(ip.iter().all(|&v| v == if value == 0.0 { 0.0 } else { 0.5 }));
        }
        let base = Matrix { n: 2, dim: 2, data: vec![0.0, 0.0, 1.0, 0.0] };
        assert!(constant_centroids(&base, Metric::L2, NLIST).is_none());
    }
    #[test]
    fn coarse_distance_ties_match_device_centroid_ids() {
        let host = HostCoarse::new(&vec![0.0; NLIST * 4], 4, Metric::L2);
        for count in [1, 16] {
            assert_eq!(host.probe(&vec![0.0; count * 4], 1), vec![(NLIST - 1) as u32; count]);
            for result in host.probe(&vec![0.0; count * 4], 8).chunks(8) {
                let mut ids = result.to_vec();
                ids.sort_unstable();
                assert_eq!(ids, ((NLIST - 8) as u32..NLIST as u32).collect::<Vec<_>>());
            }
        }
    }
    #[test]
    fn excessive_reserve_returns_error() {
        let rows = [0.0];
        assert!(layout_lists::<P>(&[vec![0]], |_| &rows, 1, 1, f64::MAX).is_err());
    }
    #[test]
    fn zero_constant_and_tiny_rows_have_finite_norms() -> eyre::Result<()> {
        // Test Quant<P> directly: these cases must be accepted before any device work.
        for value in [0.0, 3.0, 1e-30] {
            let base = Matrix { n: 4, dim: 4, data: vec![value; 16] };
            let q = Quant::<P>::fit(&base, Metric::L2, 1.0)?;
            assert_eq!(q.scale, 1.0);
            assert_eq!(q.base(&mut vec![0; P::CODE_BYTES], base.row(0))?, 0);
        }
        let q: Quant<P> = Quant { profile: std::marker::PhantomData, metric: Metric::L2, mean: vec![0.0; 4], scale: f32::MIN_POSITIVE };
        assert!(q.base(&mut vec![0; P::CODE_BYTES], &[1e-38; 4]).is_ok());
        assert!(row_in_quant_range(&q, &[1e-38; 4]));
        assert_eq!(q.base(&mut vec![0; P::CODE_BYTES], &[f32::MAX; 4]).is_ok(), P::E2M1);
        assert_eq!(row_in_quant_range(&q, &[f32::MAX; 4]), P::E2M1);
        assert!(!row_in_quant_range(&q, &[f32::NAN; 4]));
        Ok(())
    }
    #[test]
    fn quant_fit_rejects_invalid_clip() {
        let base = Matrix { n: 4, dim: 4, data: vec![1.0; 16] };
        for bad in [0.0, -0.5, 1.01, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(Quant::<P>::fit(&base, Metric::L2, bad).is_err(), "accepted invalid clip {bad}");
        }
    }
    #[test]
    fn f8e4m3_bits_matches_device_rounding() {
        let decode = |b: u8| {
            let (e, m) = ((b >> 3 & 15) as i32, (b & 7) as f32);
            let a = if e == 0 { m / 512.0 } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
            if b & 0x80 != 0 { -a } else { a }
        };
        for i in 0..20000 {
            let v = (i as f32 - 10000.0) * 0.0457;
            assert_eq!(decode(f8e4m3_bits(v)), f8e4m3::from_f32(v).to_f32(), "f8e4m3 rounding of {v}");
        }
    }
}
