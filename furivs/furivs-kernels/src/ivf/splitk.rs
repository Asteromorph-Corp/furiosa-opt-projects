//! Split-K IVF index on RNGD for arbitrary-dimension `f4e2m1` embeddings (`dim > 4096`).
//!
//! Splits wide vectors into `n_chunks = dim.div_ceil(2048)` chunks of 2048 dimensions each,
//! accumulating `f32` partial dot products across chunks via `kernel::splitk::{first, accum, finalize}`
//! with `1 / n_chunks` query and norm scaling so `i32` keys never overflow at any dimension.

use super::device::{SharedDevice, shared_device};
use super::engine::{HostCoarse, Layout, NLIST, Overflow, merge_overflow, pooled, put_hbm, staged};
use super::positions::Positions;
use super::tiled::{self, TiledCoarse};
use super::{
    Clustering, Filter, IndexReader, Params, RowChange, Stats, apply_updates, get, get_exact,
    get_limit, put,
};
use crate::host::{HugeBuf, huge_buf};
use crate::kernel::splitk::{
    self as k, ChunkDim, LaunchTiles, QueryRows, ShardBlocks, TileBlockOffsets, TileUnits,
    UnitBlocks, UnitRows, UnitSlots,
};
use furiosa_opt_std::prelude::*;
use furivs_core::dataset::Matrix;
use furivs_core::metric::Metric;
use furivs_core::topk::{Neighbor, TopK};
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::seq::index::sample;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;

pub(super) const MAX_BATCH: usize = QueryRows::SIZE;
const BLOCKS: usize = ShardBlocks::SIZE;
const ROWS: usize = k::ROWS;
const ROWS_PER_SHARD: usize = BLOCKS * ROWS;
const SLOTS: usize = UnitSlots::SIZE;
const UNITS: usize = k::UNITS;
const OUT_BYTES: usize = LaunchTiles::SIZE * TileUnits::SIZE * UnitSlots::SIZE * k::TopK::SIZE * 4;

/// The e2m1 magnitudes (codes 0-7; bit 3 is the sign) and the midpoints between them.
const E2M1_LEVELS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
const E2M1_MIDS: [f32; 7] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];
/// e2m1 queries are `f8(q' * Q4 / (scale * n_chunks))`.
const Q4: f32 = 64.0;

/// The f8e4m3 (finite, max 448) bit pattern nearest `v`, ties to even; saturates beyond 448.
fn f8e4m3_bits(v: f32) -> u8 {
    let sign = if v.is_sign_negative() { 0x80 } else { 0 };
    let a = v.abs();
    if a >= 448.0 {
        return sign | 0x7e;
    }
    if a < 2f32.powi(-6) {
        return sign | (a * 512.0).round_ties_even() as u8;
    }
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

fn bf16_bits(v: &[f32]) -> Vec<u16> {
    v.par_iter().map(|&x| half::bf16::from_f32(x).to_bits()).collect()
}

fn host_coarse(centroids: &[f32], dim: usize, metric: Metric) -> HostCoarse {
    let norms = centroids
        .chunks(dim)
        .map(|c| if metric == Metric::L2 { c.iter().map(|v| v * v).sum() } else { 0.0 })
        .collect();
    HostCoarse { centroids: centroids.to_vec(), norms, dim }
}

fn positions(rows: &[u32]) -> Positions {
    let mut pos = Positions::new();
    for (i, &r) in rows.iter().enumerate().filter(|(_, r)| **r != u32::MAX) {
        pos.insert(r, i as u32);
    }
    pos
}

/// Global 4-bit `f4e2m1` quantizer with `1 / n_chunks` overflow-free scaling across chunks.
struct SplitKQuant {
    metric: Metric,
    dim: usize,
    n_chunks: usize,
    mean: Vec<f32>,
    scale: f32,
}

impl SplitKQuant {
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
        let rows: Vec<usize> = (0..base.n).step_by((base.n / 65536).max(1)).collect();
        let amax = (0..dim)
            .into_par_iter()
            .map(|d| {
                let mut v: Vec<f32> = rows.iter().map(|&r| (base.row(r)[d] - mean[d]).abs()).collect();
                let idx = ((v.len() as f64 * clip) as usize).min(v.len() - 1);
                *v.select_nth_unstable_by(idx, f32::total_cmp).1
            })
            .reduce(|| 0.0, f32::max);
        let scale = if amax == 0.0 { 1.0 } else { (amax / 6.0).max(f32::MIN_POSITIVE) };
        Ok(Self { metric, dim, n_chunks: dim.div_ceil(ChunkDim::SIZE), mean, scale })
    }

    /// Encodes one chunk of a single base row into `out` (`k::CODE_BYTES` bytes) and returns its
    /// quantized squared norm contribution.
    fn encode_base_chunk(&self, chunk: usize, out: &mut [u8], v: &[f32]) -> f64 {
        out.fill(0);
        let start = chunk * ChunkDim::SIZE;
        let end = (start + ChunkDim::SIZE).min(self.dim);
        let mut n_sq = 0f64;
        for (local_d, (&val, &m)) in v[start..end].iter().zip(&self.mean[start..end]).enumerate() {
            let c = val - m;
            let a = (c / self.scale).abs();
            let level = E2M1_MIDS.iter().filter(|&&mid| a > mid).count();
            if self.metric == Metric::L2 {
                n_sq += (E2M1_LEVELS[level] as f64).powi(2);
            }
            out[local_d / 2] |= (level as u8 | if c < 0.0 { 8 } else { 0 }) << (4 * (local_d % 2));
        }
        n_sq
    }

    /// Converts total quantized squared norm `n_sq` across all chunks into the packed norm-table entry:
    /// `nm = ((norm >> SHIFT) << 10) - (1 << 30) - (row % 1024)`.
    ///
    /// With `norm = round((32 / n_chunks) * n_sq)`, `norm <= 32 * 36 * 2048 = 2,359,296`,
    /// so `(norm >> 3) <= 294,912 < 2^20` and `nm` never overflows `i32` at any dimension.
    fn pack_norm(&self, n_sq: f64, row: usize) -> i32 {
        let norm_i64 = if self.metric == Metric::L2 {
            ((32.0 / self.n_chunks as f64) * n_sq).round() as i64
        } else {
            0
        };
        (((norm_i64 >> k::SHIFT) << 10) - (1i64 << 30) - (row % 1024) as i64) as i32
    }

    /// Encodes all chunks of a single row into `out` (`n_chunks * k::CODE_BYTES`) and returns its norm entry.
    fn encode_row(&self, out: &mut [u8], v: Option<&[f32]>, row: usize) -> i32 {
        out.fill(0);
        let Some(v) = v else {
            return i32::MAX / 2;
        };
        let mut n_sq = 0f64;
        for c in 0..self.n_chunks {
            let dst = &mut out[c * k::CODE_BYTES..(c + 1) * k::CODE_BYTES];
            n_sq += self.encode_base_chunk(c, dst, v);
        }
        self.pack_norm(n_sq, row)
    }

    /// Encodes one chunk of a query batch into `out` (`QueryRows * ChunkDim` bytes of `f8e4m3`).
    fn encode_query_chunk(&self, chunk: usize, out: &mut [u8], rows: &[f32]) {
        let start = chunk * ChunkDim::SIZE;
        let end = (start + ChunkDim::SIZE).min(self.dim);
        let len = end - start;
        let inv = Q4 / (self.scale * self.n_chunks as f32);
        let nq = rows.len() / self.dim;
        out.par_chunks_mut(ChunkDim::SIZE).enumerate().for_each(|(i, o)| {
            o.fill(0);
            if i < nq {
                let q = &rows[i * self.dim + start..i * self.dim + end];
                let m = &self.mean[start..end];
                for ((b, &v), &mv) in o[..len].iter_mut().zip(q).zip(m) {
                    *b = f8e4m3_bits((v - mv) * inv);
                }
            }
        });
    }
}

struct SplitKShard {
    chunks: Vec<k::BaseChunk>,
    chunk_bufs: Vec<HbmBuffer>,
    norms: k::NormTable,
    norms_buf: HbmBuffer,
}

struct SplitKPrepared {
    lay: Arc<Layout>,
    shards: Vec<SplitKShard>,
    norms_host: Vec<Vec<i32>>,
    coarse: TiledCoarse,
    host: HostCoarse,
    live: usize,
    q_tables: Vec<k::QueryTable>,
}

struct SplitKUnits {
    block: Vec<i32>,
    nblk: Vec<u8>,
    slots: Vec<u32>,
    launches: Vec<(usize, Vec<i32>, Vec<i32>, [i32; 4])>,
    loc: Vec<u32>,
    start: Vec<usize>,
    pairs: Vec<(u32, u8)>,
}

/// Groups each list's probing queries into units of `S = 8` and up to `J = 4` consecutive blocks.
fn route_splitk(probes: &[u32], nprobe: usize, lay: &Layout) -> SplitKUnits {
    let nlist = lay.blocks.len();
    let nq = probes.len() / nprobe;
    let mut cnt = vec![0usize; nlist + 1];
    for &l in probes {
        cnt[l as usize + 1] += 1;
    }
    for l in 0..nlist {
        cnt[l + 1] += cnt[l];
    }
    let mut by_list = vec![0u32; probes.len()];
    let mut pos = vec![0u32; probes.len()];
    let mut cur = cnt.clone();
    for (i, &l) in probes.iter().enumerate() {
        let c = &mut cur[l as usize];
        by_list[*c] = (i / nprobe) as u32;
        pos[i] = (*c - cnt[l as usize]) as u32;
        *c += 1;
    }
    let mut seg_off = Vec::with_capacity(nlist + 1);
    let mut segs = Vec::with_capacity(nlist * 2);
    seg_off.push(0);
    for blocks in &lay.blocks {
        let mut b = blocks.start;
        while b < blocks.end {
            let local = b as usize % BLOCKS;
            if local == BLOCKS - 1 {
                b += 1;
                continue;
            }
            let end = blocks.end.min(b + (BLOCKS - 1 - local).min(UnitBlocks::SIZE) as u32);
            segs.push(b..end);
            b = end;
        }
        seg_off.push(segs.len());
    }
    let runs = |l: usize| seg_off[l + 1] - seg_off[l];
    let chunks = |l: usize| (cnt[l + 1] - cnt[l]).div_ceil(SLOTS);
    let mut ubase = vec![0usize; nlist + 1];
    for l in 0..nlist {
        ubase[l + 1] = ubase[l] + runs(l) * chunks(l);
    }
    let nu = ubase[nlist];
    let mut start = vec![0usize; nq + 1];
    for (q, p) in probes.chunks(nprobe).enumerate() {
        start[q + 1] = start[q] + p.iter().map(|&l| runs(l as usize)).sum::<usize>();
    }
    let mut u = SplitKUnits {
        block: Vec::with_capacity(nu),
        nblk: Vec::with_capacity(nu),
        slots: vec![u32::MAX; nu * SLOTS],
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
    u.slots
        .par_chunks_mut(SLOTS)
        .with_min_len(1024)
        .zip(&owner)
        .for_each(|(o, &(l, c))| {
            let q = &by_list[cnt[l as usize]..cnt[l as usize + 1]];
            let q = &q[c as usize * SLOTS..q.len().min((c as usize + 1) * SLOTS)];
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
            let mut idx = 0;
            for i in q * nprobe..(q + 1) * nprobe {
                let l = probes[i] as usize;
                let (c, sl) = (pos[i] as usize / SLOTS, (pos[i] as usize % SLOTS) as u8);
                for r in 0..runs(l) {
                    out[idx] = ((ubase[l] + r * chunks(l) + c) as u32, sl);
                    idx += 1;
                }
            }
        });
    u.loc = vec![0; u.block.len()];
    let mut i = 0;
    while i < u.block.len() {
        let shard = u.block[i] as usize / BLOCKS;
        let n = u.block[i..]
            .iter()
            .take(UNITS)
            .take_while(|&&b| b as usize / BLOCKS == shard)
            .count();
        let launch_idx = u.launches.len();
        let mut bucket = [0usize; 5];
        for v in i..i + n {
            bucket[u.nblk[v] as usize] += 1;
        }
        let mut off = [0usize; 5];
        let mut acc = 0usize;
        for nb in (1..=UnitBlocks::SIZE).rev() {
            off[nb] = acc;
            acc += bucket[nb];
        }
        let mut order = vec![0usize; n];
        for v in i..i + n {
            let nb = u.nblk[v] as usize;
            order[off[nb]] = v;
            off[nb] += 1;
        }
        let mut bv = vec![-1i32; UNITS * UnitBlocks::SIZE];
        let mut sv = vec![0i32; UNITS * SLOTS];
        let mut valid = [0i32; 4];
        for (p, &v) in order.iter().enumerate() {
            let (b, nb) = (u.block[v] as usize, u.nblk[v] as usize);
            for j in 0..nb {
                bv[(p / TileUnits::SIZE * UnitBlocks::SIZE + j) * TileUnits::SIZE
                    + p % TileUnits::SIZE] = ((b + j) % BLOCKS) as i32;
            }
            valid[..nb].iter_mut().for_each(|c| *c += 1);
            u.loc[v] = (launch_idx * UNITS + p) as u32;
        }
        sv.par_chunks_mut(SLOTS)
            .with_min_len(1024)
            .zip(&order)
            .for_each(|(o, &v)| {
                for (o, &q) in o.iter_mut().zip(&u.slots[v * SLOTS..(v + 1) * SLOTS]) {
                    *o = if q == u32::MAX { 0 } else { q as i32 * ChunkDim::SIZE as i32 };
                }
            });
        u.launches.push((shard, bv, sv, valid));
        i += n;
    }
    u
}

fn candidates_into(
    i: usize,
    keys: &[&[i32]],
    lay: &Layout,
    units: &SplitKUnits,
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
    let lkt = k::TopK::SIZE;
    let pairs = &units.pairs[units.start[i]..units.start[i + 1]];
    let slot = |u: usize, s: usize| {
        let at = units.loc[u] as usize;
        &keys[at / UNITS][(at % UNITS) * lkt * 8 + s..]
    };
    let row = |u: usize, v: i32| {
        let per = 1024 / ROWS;
        let id = (v.checked_neg()? & 0x3FF) as usize;
        let b = units.block[u] as usize;
        let j = (id / ROWS + per - b % per) % per;
        let at = (b + j) * ROWS + id % ROWS;
        (j < units.nblk[u] as usize && allow.is_none_or(|a| a.allows(lay.rows[at])))
            .then_some(at as u32)
    };
    for &(u, s) in pairs {
        let k_slice = slot(u as usize, s as usize);
        for t in 0..lkt {
            let v = k_slice[t * 8];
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
        heads.select_nth_unstable_by(rerank - 1, |a, b| b.0.cmp(&a.0)).1.0.max(1)
    } else {
        1
    };
    for &(head_key, at, u, s, next_t) in heads.iter() {
        if head_key < floor {
            continue;
        }
        cand.push((head_key, at));
        let k_slice = slot(u as usize, s as usize);
        for t in next_t as usize..lkt {
            let v = k_slice[t * 8];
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
        cand.select_nth_unstable_by(n, |a, b| b.0.cmp(&a.0));
        cand.truncate(n);
    }
}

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
            let tail: f32 = qt.iter().zip(xt).map(|(&a, &b)| { let d = a - f(b); d * d }).sum();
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

#[allow(clippy::too_many_arguments)]
fn rerank_batch(
    metric: Metric,
    queries: &[f32],
    dim: usize,
    lay: &Layout,
    units: &SplitKUnits,
    bufs: &[HugeBuf],
    k_top: usize,
    rerank: usize,
    allow: Option<&Filter>,
) -> Vec<Vec<Neighbor>> {
    if lay.rows.is_empty() || queries.is_empty() {
        return vec![Vec::new(); queries.len() / dim];
    }
    let keys: Vec<&[i32]> = bufs.iter().map(|b| bytemuck::cast_slice(b)).collect();
    let bf16 = !lay.data16.is_empty();
    let one = |(heads, cand): &mut (Vec<(i32, u32, u32, u8, u8)>, Vec<(i32, u32)>),
               (i, q): (usize, &[f32])| {
        candidates_into(i, &keys, lay, units, rerank, allow, heads, cand);
        let mut top = TopK::new(k_top);
        if bf16 {
            for &(_, at) in cand.iter() {
                let id = lay.rows[at as usize];
                if id == u32::MAX {
                    continue;
                }
                let d = distance_bf16(metric, q, &lay.data16[at as usize * dim..][..dim]);
                top.push(d, id);
            }
        } else {
            for &(_, at) in cand.iter() {
                let id = lay.rows[at as usize];
                if id == u32::MAX {
                    continue;
                }
                let d = metric.distance(q, &lay.data[at as usize * dim..][..dim]);
                top.push(d, id);
            }
        }
        top.into_sorted()
    };
    if queries.len() / dim == 1 {
        let mut scratch = (Vec::new(), Vec::with_capacity(2 * rerank));
        vec![one(&mut scratch, (0, queries))]
    } else {
        queries
            .par_chunks(dim)
            .enumerate()
            .map_init(|| (Vec::new(), Vec::with_capacity(2 * rerank)), one)
            .collect()
    }
}

fn constant_centroids(base: &Matrix<f32>, metric: Metric, nlist: usize) -> Option<Vec<f32>> {
    if base.n == 0 || base.dim == 0 {
        return None;
    }
    let first = base.row(0);
    if !base.data.chunks(base.dim).skip(1).all(|row| row == first) {
        return None;
    }
    let mut center = first.to_vec();
    if metric == Metric::InnerProduct {
        let norm = center.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
        if norm > 0.0 {
            center.iter_mut().for_each(|v| *v = (*v as f64 / norm) as f32);
        }
    }
    Some(center.repeat(nlist))
}

async fn train_centroids(
    dev: &mut Device,
    metric: Metric,
    base: &Matrix<f32>,
    params: &Params,
) -> eyre::Result<Vec<f32>> {
    eyre::ensure!(base.n > 0 && params.train > 0, "training sample must not be empty");
    let nlist = params.nlist;
    eyre::ensure!(nlist > 0 && nlist <= u32::MAX as usize, "nlist must be positive and fit u32");
    if let Some(c) = constant_centroids(base, metric, nlist) {
        return Ok(c);
    }
    let dim = base.dim;
    let mut rng = SmallRng::seed_from_u64(params.seed);
    let selected = sample(&mut rng, base.n, params.train.min(base.n));
    let mut train = Vec::with_capacity(selected.len() * dim);
    for i in selected.iter() {
        train.extend_from_slice(base.row(i));
    }
    let nt = train.len() / dim;
    let picks: Vec<usize> = if nt >= nlist {
        sample(&mut rng, nt, nlist).into_vec()
    } else {
        (0..nlist).map(|l| l % nt).collect()
    };
    let mut c = Vec::with_capacity(nlist * dim);
    for &i in &picks {
        c.extend_from_slice(&train[i * dim..(i + 1) * dim]);
    }
    if params.clustering == Clustering::EMeans {
        use furivs_core::emeans::{EMeans, cosine_step, schedule};
        eyre::ensure!(params.emeans_epochs > 0, "emeans_epochs must be positive");
        let (batch, peak) = schedule(nt, nlist, params.emeans_epochs, params.emeans_batch);
        let steps = nt
            .div_ceil(batch)
            .checked_mul(params.emeans_epochs)
            .ok_or_else(|| eyre::eyre!("too many e-means updates"))?;
        let spherical = metric == Metric::InnerProduct;
        let mut state = EMeans::new(&c, dim);
        let mut order: Vec<usize> = (0..nt).collect();
        let mut step = 0;
        for epoch in 0..params.emeans_epochs {
            order.shuffle(&mut rng);
            for ids in order.chunks(batch) {
                let rows: Vec<f32> =
                    ids.iter().flat_map(|&i| train[i * dim..(i + 1) * dim].iter().copied()).collect();
                let a = tiled::assign(dev, metric, &rows, dim, &c).await?;
                state.update(&rows, &a, cosine_step(peak, step, steps), epoch + 1 == params.emeans_epochs);
                step += 1;
                if step % 5 == 0 {
                    state.revive(|| rng.random::<f64>());
                }
                c = state.centroids(false, spherical);
            }
        }
        return Ok(state.centroids(true, spherical));
    }
    for _ in 0..params.iters {
        let a = tiled::assign(dev, metric, &train, dim, &c).await?;
        let mut members = vec![Vec::new(); nlist];
        for (i, &l) in a.iter().enumerate() {
            members[l as usize].push(i);
        }
        let empty: Vec<usize> = (0..nlist).filter(|&l| members[l].is_empty()).collect();
        c.par_chunks_mut(dim)
            .zip(&members)
            .filter(|(_, m)| !m.is_empty())
            .for_each(|(dst, m)| {
                let mut sum = vec![0f64; dim];
                for &i in m {
                    sum.iter_mut()
                        .zip(&train[i * dim..(i + 1) * dim])
                        .for_each(|(s, &v)| *s += v as f64);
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

fn layout_lists<'a>(
    lists: &[Vec<u32>],
    row: impl Fn(u32) -> &'a [f32] + Sync,
    dim: usize,
    reserve: f64,
) -> eyre::Result<Layout> {
    eyre::ensure!(reserve.is_finite() && reserve >= 0.0, "reserve must be finite and nonnegative");
    let mut rows = Vec::new();
    let mut blocks = Vec::with_capacity(lists.len());
    for l in lists {
        let len = l
            .len()
            .checked_add((l.len() as f64 * reserve).ceil() as usize)
            .ok_or_else(|| eyre::eyre!("list reserve capacity overflow"))?;
        let (b, nb) = (rows.len() / ROWS, len.div_ceil(ROWS));
        eyre::ensure!(len < u32::MAX as usize, "list row count exceeds addressable storage");
        if nb < BLOCKS && b % BLOCKS + nb >= BLOCKS {
            rows.resize((b + 1).next_multiple_of(BLOCKS) * ROWS, u32::MAX);
        }
        if rows.len() / ROWS % BLOCKS == BLOCKS - 1 && nb > 0 {
            rows.resize(rows.len() + ROWS, u32::MAX);
        }
        let b0 = (rows.len() / ROWS) as u32;
        let mut l = l.clone();
        l.shuffle(&mut SmallRng::seed_from_u64(b0 as u64));
        let mut used = 0;
        let mut left = nb;
        while left > 0 {
            let b = rows.len() / ROWS;
            if b % BLOCKS == BLOCKS - 1 {
                rows.resize(rows.len() + ROWS, u32::MAX);
                continue;
            }
            let take = left.min(BLOCKS - 1 - b % BLOCKS);
            let end = (used + take * ROWS).min(l.len());
            rows.extend_from_slice(&l[used..end]);
            used = end;
            let size = (b + take)
                .checked_mul(ROWS)
                .filter(|&n| n < u32::MAX as usize)
                .ok_or_else(|| eyre::eyre!("layout exceeds addressable storage"))?;
            rows.resize(size, u32::MAX);
            left -= take;
        }
        blocks.push(b0..(rows.len() / ROWS) as u32);
    }
    let mut data = vec![0f32; rows.len() * dim];
    data.par_chunks_mut(dim)
        .zip(&rows)
        .filter(|(_, r)| **r != u32::MAX)
        .for_each(|(o, &r)| o.copy_from_slice(row(r)));
    let pos = positions(&rows);
    Ok(Layout {
        rows,
        data,
        blocks,
        pos,
        data16: Vec::new(),
        norm2: Vec::new(),
        projected: Vec::new(),
    })
}

fn read_code(
    device: &mut Device,
    shards: &[SplitKShard],
    n_chunks: usize,
    row: usize,
) -> eyre::Result<Vec<u8>> {
    use std::{
        future::Future,
        task::{Context, Poll, Waker},
    };
    let (s, i) = (row / ROWS_PER_SHARD, row % ROWS_PER_SHARD);
    let mut bytes = vec![0u8; n_chunks * k::CODE_BYTES];
    for c in 0..n_chunks {
        let dst = &mut bytes[c * k::CODE_BYTES..(c + 1) * k::CODE_BYTES];
        let transfer = shards[s].chunk_bufs[c]
            .slice(.., i * k::CODE_BYTES..(i + 1) * k::CODE_BYTES)?
            .to_host(&mut device.pdma)
            .output(dst)
            .submit();
        match std::pin::pin!(transfer).as_mut().poll(&mut Context::from_waker(Waker::noop())) {
            Poll::Ready(result) => {
                result?;
            }
            Poll::Pending => eyre::bail!("SDK returned a pending unpinned host read"),
        }
    }
    Ok(bytes)
}

fn write_row(
    device: &mut Device,
    shards: &mut [SplitKShard],
    n_chunks: usize,
    row: usize,
    code: &[u8],
    nm: i32,
) -> eyre::Result<()> {
    use std::{
        future::Future,
        task::{Context, Poll, Waker},
    };
    let (s, i) = (row / ROWS_PER_SHARD, row % ROWS_PER_SHARD);
    let shard = &mut shards[s];
    let norm = nm.to_le_bytes();
    let mut pairs = Vec::with_capacity(n_chunks + 1);
    for (c, buf) in shard.chunk_bufs.iter_mut().enumerate() {
        let src = &code[c * k::CODE_BYTES..(c + 1) * k::CODE_BYTES];
        pairs.push((src, buf.slice_mut(.., i * k::CODE_BYTES..(i + 1) * k::CODE_BYTES)?));
    }
    pairs.push((&norm[..], shard.norms_buf.slice_mut(.., i * 4..(i + 1) * 4)?));
    let transfer = device.pdma.to_hbm(pairs).submit();
    match std::pin::pin!(transfer).as_mut().poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(result) => {
            result?;
            Ok(())
        }
        Poll::Pending => eyre::bail!("SDK returned a pending unpinned host transfer"),
    }
}

/// Split-K IVF index supporting arbitrary embedding dimensions (`dim >= 1`, default for `dim > 4096`).
pub(super) struct SplitKIndex {
    device: SharedDevice,
    quant: Arc<SplitKQuant>,
    params: Params,
    dim: usize,
    n: usize,
    live: usize,
    centroids: Vec<f32>,
    lay: Arc<Layout>,
    shards: Vec<SplitKShard>,
    norms_host: Vec<Vec<i32>>,
    filtered: Option<(Filter, Vec<k::NormTable>, usize)>,
    coarse: TiledCoarse,
    host: HostCoarse,
    overflow: Arc<Overflow>,
    stats: Stats,
    poisoned: bool,
    // Reusable device & host staging buffers for Split-K scans.
    q_tables: Vec<k::QueryTable>,
    q_buf: Vec<u8>,
    partials: [k::PartialDots; 2],
    blocks_buf: Vec<u8>,
    blocks_hbm: k::BlockOffsets,
    norms_buf: Vec<u8>,
    norms_hbm: k::BlockOffsets,
    slots_buf: Vec<u8>,
    slots_hbm: k::SlotOffsets,
    valid_scalars: [HbmScalar<i32>; 4],
    out_bufs: Vec<HugeBuf>,
}

impl SplitKIndex {
    pub(super) async fn build(
        base: &Matrix<f32>,
        metric: Metric,
        params: &Params,
    ) -> eyre::Result<Self> {
        let t = Instant::now();
        eyre::ensure!(base.n > 0 && base.n < u32::MAX as usize, "base of {} vectors", base.n);
        eyre::ensure!(
            base.dim > 0 && base.n.checked_mul(base.dim) == Some(base.data.len()),
            "invalid base dimensions"
        );
        eyre::ensure!(base.data.iter().all(|v| v.is_finite()), "vectors must be finite");
        let quant = SplitKQuant::fit(base, metric, params.clip4)?;
        let shared = shared_device(k::topology())?;
        let mut device = shared.lock().await;
        let centroids = train_centroids(&mut device, metric, base, params).await?;
        let t_train = t.elapsed().as_secs_f64();
        let assign = tiled::assign(&mut device, metric, &base.data, base.dim, &centroids).await?;
        let mut lists = vec![Vec::new(); params.nlist];
        for (i, &l) in assign.iter().enumerate() {
            lists[l as usize].push(i as u32);
        }
        let lay = layout_lists(&lists, |id| base.row(id as usize), base.dim, params.reserve)?;
        drop(device);
        let mut index = Self::assemble(shared, quant, params, base.dim, base.n, centroids, lay).await?;
        index.stats.build = [t_train, t.elapsed().as_secs_f64()];
        Ok(index)
    }

    async fn prepare(
        device: &mut Device,
        quant: &SplitKQuant,
        params: &Params,
        dim: usize,
        centroids: &[f32],
        mut lay: Layout,
    ) -> eyre::Result<SplitKPrepared> {
        if params.rerank_bf16 {
            lay.data16 = bf16_bits(&lay.data);
        }
        let nb = lay.rows.len() / ROWS;
        let n_shards = nb.div_ceil(BLOCKS);
        let mut shards = Vec::with_capacity(n_shards);
        let mut norms_host = Vec::with_capacity(n_shards);
        for s in 0..n_shards {
            let mut n_sq = vec![0f64; ROWS_PER_SHARD];
            let mut chunks = Vec::with_capacity(quant.n_chunks);
            let mut chunk_bufs = Vec::with_capacity(quant.n_chunks);
            for c in 0..quant.n_chunks {
                let mut x = vec![0u8; ROWS_PER_SHARD * k::CODE_BYTES];
                x.par_chunks_mut(k::CODE_BYTES)
                    .zip(&mut n_sq)
                    .enumerate()
                    .for_each(|(i, (o, sq))| {
                        let row = s * ROWS_PER_SHARD + i;
                        if lay.rows.get(row).is_some_and(|&r| r != u32::MAX) {
                            *sq += quant.encode_base_chunk(c, o, &lay.data[row * dim..(row + 1) * dim]);
                        }
                    });
                let tensor: k::BaseChunk =
                    HostTensor::<f4e2m1, m![ShardBlocks, UnitRows % 32, ChunkDim]>::from_buf(x)
                        .to_hbm(&mut device.pdma)
                        .await?;
                let buf = tensor.into_buffer();
                let view = HbmTensor::try_from(buf.alias(..)?)?;
                chunks.push(view);
                chunk_bufs.push(buf);
            }
            let n: Vec<i32> = n_sq
                .par_iter()
                .enumerate()
                .map(|(i, &sq)| {
                    let row = s * ROWS_PER_SHARD + i;
                    if lay.rows.get(row).is_some_and(|&r| r != u32::MAX) {
                        quant.pack_norm(sq, row)
                    } else {
                        i32::MAX / 2
                    }
                })
                .collect();
            norms_host.push(n.clone());
            let n_tensor: k::NormTable =
                HostTensor::<i32, m![ShardBlocks, UnitRows % 32]>::from_vec(n)
                    .to_hbm(&mut device.pdma)
                    .await?;
            let norms_buf = n_tensor.into_buffer();
            let norms = HbmTensor::try_from(norms_buf.alias(..)?)?;
            shards.push(SplitKShard { chunks, chunk_bufs, norms, norms_buf });
        }
        let mut q_tables = Vec::with_capacity(quant.n_chunks);
        for _ in 0..quant.n_chunks {
            let (_, qh) = staged::<f8e4m3, m![QueryRows, ChunkDim]>(device).await?;
            q_tables.push(qh);
        }
        let coarse = TiledCoarse::new(device, quant.metric, centroids, dim).await?;
        let host = host_coarse(centroids, dim, quant.metric);
        let live = lay.pos.len();
        Ok(SplitKPrepared { lay: Arc::new(lay), shards, norms_host, coarse, host, live, q_tables })
    }

    async fn assemble(
        shared: SharedDevice,
        quant: SplitKQuant,
        params: &Params,
        dim: usize,
        n: usize,
        centroids: Vec<f32>,
        lay: Layout,
    ) -> eyre::Result<Self> {
        let mut device = shared.lock().await;
        let quant = Arc::new(quant);
        let prepared = Self::prepare(&mut device, &quant, params, dim, &centroids, lay).await?;
        let (_, p0) =
            staged::<f32, m![LaunchTiles, TileUnits, UnitSlots / 8, UnitRows, UnitSlots % 8]>(
                &mut device,
            )
            .await?;
        let (_, p1) =
            staged::<f32, m![LaunchTiles, TileUnits, UnitSlots / 8, UnitRows, UnitSlots % 8]>(
                &mut device,
            )
            .await?;
        let (blocks_buf, blocks_hbm) =
            staged::<i32, m![TileBlockOffsets, TileUnits]>(&mut device).await?;
        let (norms_buf, norms_hbm) =
            staged::<i32, m![TileBlockOffsets, TileUnits]>(&mut device).await?;
        let (slots_buf, slots_hbm) =
            staged::<i32, m![LaunchTiles, TileUnits, UnitSlots]>(&mut device).await?;
        let valid_scalars = [
            HbmScalar::from_host(0i32, &mut device.pdma).await?,
            HbmScalar::from_host(0i32, &mut device.pdma).await?,
            HbmScalar::from_host(0i32, &mut device.pdma).await?,
            HbmScalar::from_host(0i32, &mut device.pdma).await?,
        ];
        drop(device);
        let mut index = Self {
            device: shared,
            quant,
            params: params.clone(),
            dim,
            n,
            live: prepared.live,
            centroids,
            lay: prepared.lay,
            shards: prepared.shards,
            norms_host: prepared.norms_host,
            filtered: None,
            coarse: prepared.coarse,
            host: prepared.host,
            overflow: Arc::default(),
            stats: Stats::default(),
            poisoned: false,
            q_tables: prepared.q_tables,
            q_buf: huge_buf(QueryRows::SIZE * ChunkDim::SIZE),
            partials: [p0, p1],
            blocks_buf,
            blocks_hbm,
            norms_buf,
            norms_hbm,
            slots_buf,
            slots_hbm,
            valid_scalars,
            out_bufs: Vec::new(),
        };
        // Warm up kernels with one sample query if the index is non-empty.
        if let Some((_, v)) = index.lay.rows.iter().zip(index.lay.data.chunks(dim)).find(|(r, _)| **r != u32::MAX) {
            let sample_q = v.to_vec();
            let nprobe = 8.min(index.nlist());
            let _ = index.search(&sample_q, 10, nprobe).await?;
            index.stats = Stats::default();
        }
        Ok(index)
    }

    pub(super) fn save(&self, w: &mut impl std::io::Write) -> eyre::Result<()> {
        let metric = match self.quant.metric {
            Metric::L2 => 0u32,
            Metric::InnerProduct => 1,
        };
        put(w, &[metric, self.dim as u32, self.n as u32])?;
        put(w, &[self.nlist() as u64])?;
        put(w, &self.quant.mean)?;
        put(w, &[self.quant.scale])?;
        put(w, &[0u32])?;
        put(w, &self.centroids)?;
        put(w, &self.lay.rows)?;
        put(w, &self.lay.blocks.iter().flat_map(|b| [b.start, b.end]).collect::<Vec<u32>>())?;
        put(w, &self.lay.data)?;
        put(w, &self.overflow.ids)?;
        put(w, &self.overflow.data)
    }

    pub(super) async fn load(
        r: &mut IndexReader,
        params: &Params,
        version: u8,
    ) -> eyre::Result<Self> {
        let t = Instant::now();
        let head = get_exact::<u32>(r, 3)?;
        let (metric, dim, n) = (head[0], head[1] as usize, head[2] as usize);
        eyre::ensure!(metric <= 1 && dim > 0 && n < u32::MAX as usize, "corrupt header");
        let nlist = if version >= 3 {
            let nlist = get_exact::<u64>(r, 1)?[0];
            eyre::ensure!(nlist > 0 && nlist <= u32::MAX as u64, "invalid list count");
            nlist as usize
        } else {
            NLIST
        };
        let params = Params { nlist, ..params.clone() };
        let metric = if metric == 0 { Metric::L2 } else { Metric::InnerProduct };
        let mean = get_exact::<f32>(r, dim)?;
        let scale = get_exact::<f32>(r, 1)?[0];
        eyre::ensure!(scale.is_finite() && scale >= f32::MIN_POSITIVE, "invalid quantization scale");
        let dp = get_exact::<u32>(r, 1)?[0] as usize;
        eyre::ensure!(dp == 0, "splitk_f4 does not support PCA projection");
        let centroids = get_exact::<f32>(
            r,
            nlist.checked_mul(dim).ok_or_else(|| eyre::eyre!("centroid size overflow"))?,
        )?;
        let rows = get::<u32>(r)?;
        eyre::ensure!(rows.len() < u32::MAX as usize && rows.len() % ROWS == 0, "invalid row count");
        let ranges = get_exact::<u32>(
            r,
            nlist.checked_mul(2).ok_or_else(|| eyre::eyre!("list range size overflow"))?,
        )?;
        let blocks: Vec<_> = ranges.chunks_exact(2).map(|b| b[0]..b[1]).collect();
        let mut end = 0;
        for b in &blocks {
            let (start, stop) = (b.start as usize, b.end as usize);
            eyre::ensure!(start >= end && stop >= start && stop <= rows.len() / ROWS, "invalid list range");
            eyre::ensure!(
                rows[start * ROWS..stop * ROWS]
                    .iter()
                    .enumerate()
                    .all(|(i, &id)| (start + i / ROWS) % BLOCKS != BLOCKS - 1 || id == u32::MAX),
                "live row in shard padding"
            );
            eyre::ensure!(rows[end * ROWS..start * ROWS].iter().all(|&id| id == u32::MAX), "live row outside lists");
            end = stop;
        }
        eyre::ensure!(rows[end * ROWS..].iter().all(|&id| id == u32::MAX), "live row outside lists");
        let data_len = rows.len().checked_mul(dim).ok_or_else(|| eyre::eyre!("row data length overflow"))?;
        let data = get_exact::<f32>(r, data_len)?;
        let (overflow_ids, overflow) = if version >= 2 {
            let ids = get_limit::<u32>(r, n)?;
            let len = ids.len().checked_mul(dim).ok_or_else(|| eyre::eyre!("overflow length overflow"))?;
            (ids, get_exact::<f32>(r, len)?)
        } else {
            Default::default()
        };
        eyre::ensure!(r.remaining == 0, "trailing index data");
        let mut seen = HashSet::new();
        for &id in rows.iter().filter(|&&id| id != u32::MAX).chain(&overflow_ids) {
            eyre::ensure!((id as usize) < n && seen.insert(id), "invalid or duplicate vector id {id}");
        }
        eyre::ensure!(
            mean.iter().chain(&centroids).chain(&data).chain(&overflow).all(|v| v.is_finite()),
            "nonfinite index data"
        );
        let pos = positions(&rows);
        let lay = Layout {
            rows,
            data,
            blocks,
            pos,
            data16: Vec::new(),
            norm2: Vec::new(),
            projected: Vec::new(),
        };
        let quant = SplitKQuant { metric, dim, n_chunks: dim.div_ceil(ChunkDim::SIZE), mean, scale };
        let device = shared_device(k::topology())?;
        let mut index = Self::assemble(device, quant, &params, dim, n, centroids, lay).await?;
        index.live += overflow_ids.len();
        index.overflow = Arc::new(Overflow { ids: overflow_ids, data: overflow });
        index.stats.build = [0.0, t.elapsed().as_secs_f64()];
        Ok(index)
    }

    pub(super) fn dim(&self) -> usize {
        self.dim
    }

    pub(super) fn len(&self) -> usize {
        self.live
    }

    pub(super) fn nlist(&self) -> usize {
        self.centroids.len() / self.dim
    }

    pub(super) fn overflow_len(&self) -> usize {
        self.overflow.ids.len()
    }

    pub(super) fn metric(&self) -> Metric {
        self.quant.metric
    }

    pub(super) fn params(&self) -> &Params {
        &self.params
    }

    pub(super) fn take_stats(&mut self) -> Stats {
        std::mem::take(&mut self.stats)
    }

    fn healthy(&self) -> eyre::Result<()> {
        eyre::ensure!(
            !self.poisoned,
            "device update rollback failed; save and reload the index or compact it before searching"
        );
        Ok(())
    }

    fn check(&self, len: usize, k_top: usize, nprobe: usize) -> eyre::Result<()> {
        self.healthy()?;
        let max = self.nlist();
        eyre::ensure!(len % self.dim == 0, "queries of {len} floats aren't rows of {}", self.dim);
        eyre::ensure!(k_top >= 1 && nprobe >= 1, "k and nprobe must be positive");
        eyre::ensure!(nprobe <= max, "nprobe {nprobe} exceeds {max}");
        Ok(())
    }

    fn batch_size(&self) -> usize {
        if self.params.batch == 0 {
            QueryRows::SIZE
        } else {
            self.params.batch.min(QueryRows::SIZE)
        }
    }

    fn host_coarse_limit(&self) -> usize {
        if self.params.host_coarse == 0 {
            4
        } else {
            self.params.host_coarse
        }
    }

    pub(super) async fn search(
        &mut self,
        queries: &[f32],
        k_top: usize,
        nprobe: usize,
    ) -> eyre::Result<Vec<Vec<Neighbor>>> {
        let nprobe = nprobe.min(self.nlist());
        self.check(queries.len(), k_top, nprobe)?;
        eyre::ensure!(queries.iter().all(|v| v.is_finite()), "queries must be finite");
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        if self.lay.rows.is_empty() {
            let mut hits = vec![Vec::new(); queries.len() / self.dim];
            merge_overflow(&self.overflow, self.quant.metric, self.dim, queries, &mut hits, k_top, None);
            return Ok(hits);
        }
        self.search_batches(queries, k_top, nprobe, None).await
    }

    pub(super) async fn search_shared(
        &mut self,
        queries: Arc<Vec<f32>>,
        k_top: usize,
        nprobe: usize,
    ) -> eyre::Result<Vec<Vec<Neighbor>>> {
        self.search_filtered(queries, k_top, nprobe, None).await
    }

    pub(super) async fn search_filtered(
        &mut self,
        queries: Arc<Vec<f32>>,
        k_top: usize,
        nprobe: usize,
        allow: Option<Filter>,
    ) -> eyre::Result<Vec<Vec<Neighbor>>> {
        let nprobe = nprobe.min(self.nlist());
        self.check(queries.len(), k_top, nprobe)?;
        eyre::ensure!(queries.iter().all(|v| v.is_finite()), "queries must be finite");
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        if self.lay.rows.is_empty() {
            let mut hits = vec![Vec::new(); queries.len() / self.dim];
            merge_overflow(&self.overflow, self.quant.metric, self.dim, &queries, &mut hits, k_top, allow.as_ref());
            return Ok(hits);
        }
        let mut nprobe = nprobe;
        let mut expected = 0;
        if let Some(a) = &allow {
            let allowed = self
                .filtered
                .as_ref()
                .filter(|(f, _, _)| Arc::ptr_eq(&f.0, &a.0))
                .map(|f| f.2)
                .unwrap_or_else(|| {
                    self.lay.rows.par_iter().filter(|&&id| id != u32::MAX && a.allows(id)).count()
                        + self.overflow.ids.iter().filter(|&&id| a.allows(id)).count()
                });
            expected = k_top.min(allowed);
            if allowed <= 4096 {
                self.filtered = Some((a.clone(), Vec::new(), allowed));
                return Ok(self.exact_filtered(&queries, k_top, a));
            }
            self.filter_norms(a).await?;
            nprobe = ((nprobe as f64 * (self.live as f64 / allowed as f64).sqrt()).ceil() as usize)
                .min(self.nlist());
        }
        let mut hits = self.search_batches(&queries, k_top, nprobe, allow.as_ref()).await?;
        if let Some(a) = &allow {
            let underfilled: Vec<usize> = hits
                .iter()
                .enumerate()
                .filter_map(|(i, h)| (h.len() < expected).then_some(i))
                .collect();
            if !underfilled.is_empty() {
                let rows = self.allowed_rows(a);
                let metric = self.quant.metric;
                let dim = self.dim;
                let fallback: Vec<Vec<Neighbor>> = underfilled
                    .par_iter()
                    .map(|&i| Self::exact_filtered_one(metric, &queries[i * dim..(i + 1) * dim], &rows, k_top))
                    .collect();
                for (i, h) in underfilled.into_iter().zip(fallback) {
                    hits[i] = h;
                }
            }
        }
        Ok(hits)
    }

    async fn search_batches(
        &mut self,
        queries: &[f32],
        k_top: usize,
        nprobe: usize,
        allow: Option<&Filter>,
    ) -> eyre::Result<Vec<Vec<Neighbor>>> {
        let batch = self.batch_size();
        let nq = queries.len() / self.dim;
        let mut all_hits = Vec::with_capacity(nq);
        for chunk in queries.chunks(batch * self.dim) {
            let hits = self.search_one_batch(chunk, k_top, nprobe, allow).await?;
            all_hits.extend(hits);
        }
        Ok(all_hits)
    }

    async fn search_one_batch(
        &mut self,
        queries: &[f32],
        k_top: usize,
        nprobe: usize,
        allow: Option<&Filter>,
    ) -> eyre::Result<Vec<Vec<Neighbor>>> {
        let t0 = Instant::now();
        let nq = queries.len() / self.dim;
        let shared = self.device.clone();
        let mut device = shared.lock().await;

        // 1. Coarse probe (host for tiny batches, TiledCoarse on NPU otherwise).
        let t_probe = Instant::now();
        let probes = if nq <= self.host_coarse_limit() {
            pooled(|| self.host.probe(queries, nprobe))
        } else {
            self.coarse.probe(&mut device, queries, nprobe).await?
        };
        self.stats.call[2] += t_probe.elapsed().as_secs_f64();

        // 2. Route queries into Split-K work units.
        let t_route = Instant::now();
        let units = pooled(|| route_splitk(&probes, nprobe, &self.lay));
        self.stats.call[3] += t_route.elapsed().as_secs_f64();
        self.stats.batches += 1;
        self.stats.units += units.block.len();

        if units.launches.is_empty() {
            let mut hits = vec![Vec::new(); nq];
            merge_overflow(&self.overflow, self.quant.metric, self.dim, queries, &mut hits, k_top, allow);
            self.stats.latency.push(t0.elapsed().as_secs_f64());
            return Ok(hits);
        }

        // 3. Encode & upload all feature chunks of the query batch once.
        let t_q = Instant::now();
        let n_chunks = self.quant.n_chunks;
        let q_bytes = QueryRows::SIZE * ChunkDim::SIZE;
        for c in 0..n_chunks {
            if self.q_buf.len() != q_bytes {
                self.q_buf = huge_buf(q_bytes);
            }
            let q_buf = &mut self.q_buf;
            let quant = &self.quant;
            pooled(|| quant.encode_query_chunk(c, q_buf, queries));
            let buf = std::mem::take(&mut self.q_buf);
            self.q_buf = put_hbm(&mut device, buf, &mut self.q_tables[c]).await?;
        }
        self.stats.call[0] += t_q.elapsed().as_secs_f64();

        // 4. Execute Split-K scan launches.
        let t_scan = Instant::now();
        let use_filtered = allow.is_some()
            && self.filtered.as_ref().is_some_and(|(_, t, _)| t.len() == self.shards.len());
        let code_bytes = (ROWS * k::CODE_BYTES) as i32;
        let norm_bytes = (ROWS * 4) as i32;
        let padding_norm = (BLOCKS as i32 - 1) * norm_bytes;
        let blocks_bytes = TileBlockOffsets::SIZE * TileUnits::SIZE * 4;
        let slots_bytes = LaunchTiles::SIZE * TileUnits::SIZE * UnitSlots::SIZE * 4;
        let mut out_bufs = Vec::with_capacity(units.launches.len());

        for (shard_idx, block_ids, slot_offsets, valid) in &units.launches {
            let t_up = Instant::now();
            if self.blocks_buf.len() != blocks_bytes {
                self.blocks_buf = huge_buf(blocks_bytes);
            }
            if self.norms_buf.len() != blocks_bytes {
                self.norms_buf = huge_buf(blocks_bytes);
            }
            if self.slots_buf.len() != slots_bytes {
                self.slots_buf = huge_buf(slots_bytes);
            }
            let codes_i32 = bytemuck::cast_slice_mut::<u8, i32>(&mut self.blocks_buf);
            let norms_i32 = bytemuck::cast_slice_mut::<u8, i32>(&mut self.norms_buf);
            for ((c_off, n_off), &blk) in codes_i32.iter_mut().zip(norms_i32.iter_mut()).zip(block_ids) {
                *c_off = blk.max(0) * code_bytes;
                *n_off = if blk < 0 { padding_norm } else { blk * norm_bytes };
            }
            bytemuck::cast_slice_mut::<u8, i32>(&mut self.slots_buf).copy_from_slice(slot_offsets);

            let b_buf = std::mem::take(&mut self.blocks_buf);
            self.blocks_buf = put_hbm(&mut device, b_buf, &mut self.blocks_hbm).await?;
            let n_buf = std::mem::take(&mut self.norms_buf);
            self.norms_buf = put_hbm(&mut device, n_buf, &mut self.norms_hbm).await?;
            let s_buf = std::mem::take(&mut self.slots_buf);
            self.slots_buf = put_hbm(&mut device, s_buf, &mut self.slots_hbm).await?;
            for (scalar, &v) in self.valid_scalars.iter_mut().zip(valid) {
                HbmScalar::from_host(v, &mut device.pdma).output(scalar).await?;
            }
            self.stats.scan[0] += t_up.elapsed().as_secs_f64();

            let t_kern = Instant::now();
            let shard = &self.shards[*shard_idx];
            let norms_ref = if use_filtered {
                &self.filtered.as_ref().unwrap().1[*shard_idx]
            } else {
                &shard.norms
            };
            let [v0, v1, v2, v3] = &self.valid_scalars;
            let [p0, p1] = &mut self.partials;
            let scan_out = if n_chunks == 1 {
                launch(
                    k::finalize,
                    (
                        &mut *device,
                        &self.q_tables[0],
                        &shard.chunks[0],
                        norms_ref,
                        &self.blocks_hbm,
                        &self.norms_hbm,
                        &self.slots_hbm,
                        v0,
                        v1,
                        v2,
                        v3,
                        &*p0,
                    ),
                )
                .await?
            } else {
                launch(
                    k::first,
                    (
                        &mut *device,
                        &self.q_tables[0],
                        &shard.chunks[0],
                        &self.blocks_hbm,
                        &self.slots_hbm,
                        v0,
                        v1,
                        v2,
                        v3,
                        p0,
                    ),
                )
                .await?;
                let mut cur = 0usize;
                for c in 1..n_chunks - 1 {
                    if cur == 0 {
                        launch(
                            k::accum,
                            (
                                &mut *device,
                                &self.q_tables[c],
                                &shard.chunks[c],
                                &self.blocks_hbm,
                                &self.slots_hbm,
                                v0,
                                v1,
                                v2,
                                v3,
                                &*p0,
                                p1,
                            ),
                        )
                        .await?;
                        cur = 1;
                    } else {
                        launch(
                            k::accum,
                            (
                                &mut *device,
                                &self.q_tables[c],
                                &shard.chunks[c],
                                &self.blocks_hbm,
                                &self.slots_hbm,
                                v0,
                                v1,
                                v2,
                                v3,
                                &*p1,
                                p0,
                            ),
                        )
                        .await?;
                        cur = 0;
                    }
                }
                let prev = if cur == 0 { &*p0 } else { &*p1 };
                launch(
                    k::finalize,
                    (
                        &mut *device,
                        &self.q_tables[n_chunks - 1],
                        &shard.chunks[n_chunks - 1],
                        norms_ref,
                        &self.blocks_hbm,
                        &self.norms_hbm,
                        &self.slots_hbm,
                        v0,
                        v1,
                        v2,
                        v3,
                        prev,
                    ),
                )
                .await?
            };
            self.stats.scan[1] += t_kern.elapsed().as_secs_f64();

            let t_read = Instant::now();
            let out_hbm = scan_out.into_buffer();
            let mut buf = self.out_bufs.pop().unwrap_or_else(|| HugeBuf::new(OUT_BYTES));
            if buf.capacity() < out_hbm.size() {
                buf = HugeBuf::new(out_hbm.size());
            }
            buf.set_len(out_hbm.size());
            out_hbm.to_host(&mut device.pdma).output(&mut buf[..]).await?;
            self.stats.scan[2] += t_read.elapsed().as_secs_f64();
            out_bufs.push(buf);
        }
        self.stats.call[4] += t_scan.elapsed().as_secs_f64();
        drop(device);

        // 5. Exact rerank + overflow merge on host.
        let t_rerank = Instant::now();
        let rerank = self.params.rerank.max(k_top);
        let mut hits = pooled(|| {
            rerank_batch(
                self.quant.metric,
                queries,
                self.dim,
                &self.lay,
                &units,
                &out_bufs,
                k_top,
                rerank,
                allow,
            )
        });
        merge_overflow(&self.overflow, self.quant.metric, self.dim, queries, &mut hits, k_top, allow);
        self.out_bufs.extend(out_bufs);
        self.stats.call[5] += t_rerank.elapsed().as_secs_f64();
        self.stats.latency.push(t0.elapsed().as_secs_f64());
        Ok(hits)
    }

    fn allowed_rows(&self, allow: &Filter) -> Vec<(u32, &[f32])> {
        self.lay
            .rows
            .iter()
            .zip(self.lay.data.chunks(self.dim))
            .chain(self.overflow.ids.iter().zip(self.overflow.data.chunks(self.dim)))
            .filter_map(|(&id, row)| (id != u32::MAX && allow.allows(id)).then_some((id, row)))
            .collect()
    }

    fn exact_filtered_one(metric: Metric, q: &[f32], rows: &[(u32, &[f32])], k_top: usize) -> Vec<Neighbor> {
        let mut top = TopK::new(k_top);
        for &(id, row) in rows {
            top.push(metric.distance(q, row), id);
        }
        top.into_sorted()
    }

    fn exact_filtered(&self, queries: &[f32], k_top: usize, allow: &Filter) -> Vec<Vec<Neighbor>> {
        let rows = self.allowed_rows(allow);
        let metric = self.quant.metric;
        queries
            .par_chunks(self.dim)
            .map(|q| Self::exact_filtered_one(metric, q, &rows, k_top))
            .collect()
    }

    async fn filter_norms(&mut self, allow: &Filter) -> eyre::Result<()> {
        let shared = self.device.clone();
        let mut device = shared.lock().await;
        if self
            .filtered
            .as_ref()
            .is_some_and(|(f, tables, _)| Arc::ptr_eq(&f.0, &allow.0) && tables.len() == self.norms_host.len())
        {
            return Ok(());
        }
        self.filtered = None;
        let mut tables = Vec::with_capacity(self.norms_host.len());
        let mut lay_allowed = 0usize;
        for (s, n) in self.norms_host.iter().enumerate() {
            let rows = &self.lay.rows;
            let mut f = n.clone();
            lay_allowed += f
                .par_iter_mut()
                .enumerate()
                .map(|(i, v)| {
                    let r = rows.get(s * ROWS_PER_SHARD + i).copied().unwrap_or(u32::MAX);
                    if r == u32::MAX {
                        0
                    } else if allow.allows(r) {
                        1
                    } else {
                        *v = i32::MAX / 2;
                        0
                    }
                })
                .sum::<usize>();
            tables.push(
                HostTensor::<i32, m![ShardBlocks, UnitRows % 32]>::from_vec(f)
                    .to_hbm(&mut device.pdma)
                    .await?,
            );
        }
        let allowed = lay_allowed + self.overflow.ids.iter().filter(|&&id| allow.allows(id)).count();
        self.filtered = Some((allow.clone(), tables, allowed));
        Ok(())
    }

    pub(super) async fn insert(&mut self, vectors: &[f32]) -> eyre::Result<Vec<u32>> {
        let shared = self.device.clone();
        let mut device = shared.lock().await;
        self.healthy()?;
        eyre::ensure!(
            vectors.len() % self.dim == 0,
            "vectors of {} floats aren't rows of {}",
            vectors.len(),
            self.dim
        );
        let count = vectors.len() / self.dim;
        if count == 0 {
            return Ok(Vec::new());
        }
        eyre::ensure!(count < u32::MAX as usize - self.n, "ids exhausted");
        eyre::ensure!(Arc::strong_count(&self.lay) == 1, "layout is in use");
        eyre::ensure!(vectors.iter().all(|v| v.is_finite()), "vectors must be finite");
        let lists = if count <= 64 {
            pooled(|| self.host.probe(vectors, 1))
        } else {
            self.coarse.probe(&mut device, vectors, 1).await?
        };
        let row_code_bytes = self.quant.n_chunks * k::CODE_BYTES;
        let mut cursors: HashMap<u32, usize> = HashMap::new();
        let mut changes = Vec::new();
        let mut slots = Vec::with_capacity(count);
        for (i, d) in vectors.chunks(self.dim).enumerate() {
            let list = lists[i];
            let blocks = &self.lay.blocks[list as usize];
            let end = blocks.end as usize * ROWS;
            let cursor = cursors.entry(list).or_insert(blocks.start as usize * ROWS);
            let free = (*cursor..end)
                .find(|&r| r / ROWS % BLOCKS != BLOCKS - 1 && self.lay.rows[r] == u32::MAX);
            if let Some(row) = free {
                *cursor = row + 1;
                let mut after = vec![0u8; row_code_bytes];
                let after_norm = self.quant.encode_row(&mut after, Some(d), row);
                changes.push(RowChange {
                    row,
                    before: vec![0u8; row_code_bytes],
                    before_norm: self.norms_host[row / ROWS_PER_SHARD][row % ROWS_PER_SHARD],
                    after,
                    after_norm,
                });
            } else {
                *cursor = end;
            }
            slots.push(free);
        }
        self.update_rows(&mut device, &changes)?;
        self.filtered = None;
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
        if self.params.auto_compact_overflow > 0
            && self.overflow.ids.len() >= self.params.auto_compact_overflow
        {
            self.compact().await?;
        }
        Ok(ids)
    }

    pub(super) async fn delete(&mut self, ids: &[u32]) -> eyre::Result<usize> {
        let shared = self.device.clone();
        let mut device = shared.lock().await;
        self.healthy()?;
        eyre::ensure!(Arc::strong_count(&self.lay) == 1, "layout is in use");
        let mut seen = HashSet::new();
        let mut over_pos: Option<HashMap<u32, usize>> = (ids.len() > 1 && !self.overflow.ids.is_empty())
            .then(|| self.overflow.ids.iter().enumerate().map(|(i, &id)| (id, i)).collect());
        let row_code_bytes = self.quant.n_chunks * k::CODE_BYTES;
        let mut changes = Vec::new();
        let mut removed = Vec::new();
        for &id in ids {
            if !seen.insert(id) {
                continue;
            }
            if let Some(row) = self.lay.pos.get(id) {
                let row = row as usize;
                let before = read_code(&mut device, &self.shards, self.quant.n_chunks, row)?;
                let before_norm = self.norms_host[row / ROWS_PER_SHARD][row % ROWS_PER_SHARD];
                let mut after = vec![0u8; row_code_bytes];
                let after_norm = self.quant.encode_row(&mut after, None, row);
                changes.push(RowChange { row, before, before_norm, after, after_norm });
                removed.push(id);
            } else if over_pos
                .as_ref()
                .map_or_else(|| self.overflow.ids.contains(&id), |m| m.contains_key(&id))
            {
                removed.push(id);
            }
        }
        self.update_rows(&mut device, &changes)?;
        self.filtered = None;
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

    fn update_rows(&mut self, device: &mut Device, changes: &[RowChange]) -> eyre::Result<()> {
        let n_chunks = self.quant.n_chunks;
        if let Err((error, restored)) = apply_updates(changes, |row, code, norm| {
            write_row(device, &mut self.shards, n_chunks, row, code, norm)
        }) {
            self.poisoned = !restored;
            return Err(error.wrap_err(if restored {
                "device update failed; previous index restored"
            } else {
                "device update and rollback failed; device state requires recovery"
            }));
        }
        for c in changes {
            self.norms_host[c.row / ROWS_PER_SHARD][c.row % ROWS_PER_SHARD] = c.after_norm;
        }
        Ok(())
    }

    pub(super) async fn compact(&mut self) -> eyre::Result<()> {
        let shared = self.device.clone();
        let mut device = shared.lock().await;
        let t = Instant::now();
        let (lay, over, dim) = (&self.lay, &self.overflow, self.dim);
        let mut lists: Vec<Vec<u32>> = lay
            .blocks
            .iter()
            .map(|b| {
                lay.rows[b.start as usize * ROWS..b.end as usize * ROWS]
                    .iter()
                    .copied()
                    .filter(|&r| r != u32::MAX)
                    .collect()
            })
            .collect();
        if !over.ids.is_empty() {
            let over_lists = if over.ids.len() <= 64 {
                pooled(|| self.host.probe(&over.data, 1))
            } else {
                self.coarse.probe(&mut device, &over.data, 1).await?
            };
            for (&id, &l) in over.ids.iter().zip(&over_lists) {
                lists[l as usize].push(id);
            }
        }
        let over_pos: HashMap<u32, usize> =
            over.ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        let row = |id: u32| match lay.pos.get(id) {
            None => {
                let i = over_pos[&id];
                &over.data[i * dim..(i + 1) * dim]
            }
            Some(p) => &lay.data[p as usize * dim..(p as usize + 1) * dim],
        };
        let new = layout_lists(&lists, row, dim, self.params.reserve)?;
        let prepared =
            Self::prepare(&mut device, &self.quant, &self.params, dim, &self.centroids, new).await?;
        self.lay = prepared.lay;
        self.shards = prepared.shards;
        self.norms_host = prepared.norms_host;
        self.coarse = prepared.coarse;
        self.host = prepared.host;
        self.live = prepared.live;
        self.q_tables = prepared.q_tables;
        self.overflow = Arc::default();
        self.filtered = None;
        self.poisoned = false;
        self.stats = Stats::default();
        self.stats.build = [0.0, t.elapsed().as_secs_f64()];
        Ok(())
    }

    pub(super) async fn rebuild(&mut self, params: &Params) -> eyre::Result<()> {
        eyre::ensure!(
            params.nlist > 0 && params.nlist <= u32::MAX as usize,
            "nlist must be positive and fit u32"
        );
        let t = Instant::now();
        let mut ids = Vec::with_capacity(self.live);
        let mut data = Vec::with_capacity(self.live * self.dim);
        for (&id, row) in self.lay.rows.iter().zip(self.lay.data.chunks(self.dim)) {
            if id != u32::MAX {
                ids.push(id);
                data.extend_from_slice(row);
            }
        }
        ids.extend_from_slice(&self.overflow.ids);
        data.extend_from_slice(&self.overflow.data);
        let base = Matrix { n: ids.len(), dim: self.dim, data };
        let quant = if base.n == 0 {
            self.quant.clone()
        } else {
            Arc::new(SplitKQuant::fit(&base, self.quant.metric, params.clip4)?)
        };
        let shared = self.device.clone();
        let mut device = shared.lock().await;
        let (centroids, assign) = if base.n == 0 {
            (self.centroids[..self.dim].repeat(params.nlist), Vec::new())
        } else {
            let centroids = train_centroids(&mut device, quant.metric, &base, params).await?;
            let assign = tiled::assign(&mut device, quant.metric, &base.data, self.dim, &centroids).await?;
            (centroids, assign)
        };
        let mut lists = vec![Vec::new(); params.nlist];
        for (&id, &list) in ids.iter().zip(&assign) {
            lists[list as usize].push(id);
        }
        let rows_map: HashMap<_, _> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        let new = layout_lists(&lists, |id| base.row(rows_map[&id]), self.dim, params.reserve)?;
        let ready = Self::prepare(&mut device, &quant, params, self.dim, &centroids, new).await?;
        self.lay = ready.lay;
        self.shards = ready.shards;
        self.norms_host = ready.norms_host;
        self.coarse = ready.coarse;
        self.host = ready.host;
        self.live = ready.live;
        self.q_tables = ready.q_tables;
        self.quant = quant;
        self.centroids = centroids;
        self.params = params.clone();
        self.overflow = Arc::default();
        self.filtered = None;
        self.poisoned = false;
        self.stats = Stats::default();
        self.stats.build = [0.0, t.elapsed().as_secs_f64()];
        Ok(())
    }

    pub(super) async fn verify_device(&mut self) -> eyre::Result<usize> {
        let shared = self.device.clone();
        let mut device = shared.lock().await;
        let n_chunks = self.quant.n_chunks;
        let mut bad = 0usize;
        for (s, shard) in self.shards.iter().enumerate() {
            let nb = shard
                .norms
                .to_host::<m![ShardBlocks, UnitRows % 32]>(&mut device.pdma)
                .await?
                .into_inner()
                .into_buf();
            let norms: &[i32] = bytemuck::cast_slice(&nb);
            let mut chunk_bytes = Vec::with_capacity(n_chunks);
            for c in &shard.chunks {
                let xb = c
                    .to_host::<m![ShardBlocks, UnitRows % 32, ChunkDim]>(&mut device.pdma)
                    .await?
                    .into_inner()
                    .into_buf();
                chunk_bytes.push(xb);
            }
            bad += (0..ROWS_PER_SHARD)
                .into_par_iter()
                .filter(|&i| {
                    let row = s * ROWS_PER_SHARD + i;
                    let valid = self.lay.rows.get(row).is_some_and(|&r| r != u32::MAX);
                    let mut expected = vec![0u8; n_chunks * k::CODE_BYTES];
                    let nm = self.quant.encode_row(
                        &mut expected,
                        valid.then(|| &self.lay.data[row * self.dim..(row + 1) * self.dim]),
                        row,
                    );
                    if norms[i] != nm {
                        return true;
                    }
                    if valid {
                        for c in 0..n_chunks {
                            let got = &chunk_bytes[c][i * k::CODE_BYTES..(i + 1) * k::CODE_BYTES];
                            let exp = &expected[c * k::CODE_BYTES..(c + 1) * k::CODE_BYTES];
                            if got != exp {
                                return true;
                            }
                        }
                    }
                    false
                })
                .count();
        }
        Ok(bad)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_packing_never_overflows_at_extreme_dimensions() -> eyre::Result<()> {
        for dim in [128usize, 2048, 4097, 6144, 8192, 16384, 100_000] {
            let n_chunks = dim.div_ceil(ChunkDim::SIZE);
            let quant = SplitKQuant {
                metric: Metric::L2,
                dim,
                n_chunks,
                mean: vec![0.0; dim],
                scale: 1.0,
            };
            // Worst-case e2m1 magnitude (6.0) in every single dimension.
            let max_n_sq = (dim as f64) * 36.0;
            let nm = quant.pack_norm(max_n_sq, 42);
            // Key with dot = 0 must remain strictly positive (bias 1 << 30 exceeds max shifted norm).
            let key_zero_dot = 0i32.saturating_sub(nm);
            assert!(key_zero_dot > 0, "dim={dim}: key_zero_dot={key_zero_dot} <= 0");
            assert_eq!((key_zero_dot & 0x3FF) as usize, 42);
        }
        Ok(())
    }

    #[test]
    fn route_and_key_decode_roundtrip() {
        let lists = vec![vec![0u32, 1, 2, 3], vec![4u32, 5, 6, 7]];
        let data = vec![1.0f32; 8 * 4];
        let lay = layout_lists(&lists, |id| &data[id as usize * 4..(id as usize + 1) * 4], 4, 0.0).unwrap();
        let probes = vec![0u32, 1, 1, 0];
        let units = route_splitk(&probes, 2, &lay);
        assert_eq!(units.launches.len(), 1);
        assert_eq!(units.block.len(), 2);
        // Simulate finalize output for unit 0 (block 0, row 3) and unit 1 (block 1, row 35).
        let mut buf = vec![0i32; OUT_BYTES / 4];
        let q = SplitKQuant { metric: Metric::InnerProduct, dim: 4, n_chunks: 1, mean: vec![0.0; 4], scale: 1.0 };
        let nm_row3 = q.pack_norm(0.0, 3);
        let key_row3 = ((1000i32 >> k::SHIFT) << 10).saturating_sub(nm_row3);
        let at0 = units.loc[0] as usize;
        buf[(at0 % UNITS) * k::TopK::SIZE * 8 + 0] = -key_row3;
        let mut heads = Vec::new();
        let mut cand = Vec::new();
        candidates_into(0, &[&buf[..]], &lay, &units, 4, None, &mut heads, &mut cand);
        assert!(cand.iter().any(|&(_, row)| row == 3), "expected row 3 in {cand:?}");
    }
}
