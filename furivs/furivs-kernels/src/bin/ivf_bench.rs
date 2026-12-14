//! End-to-end IVF on RNGD through `furivs_kernels::ivf::Index`. Usage:
//! ivf_bench <texmex-dir> <name> [nprobe,...] [batch]
//! PROFILE overrides shape selection. METRIC selects l2 or ip.
//! `SCENARIOS=1`: batch-size latency scenarios at the first nprobe. `SAVE=<path>` writes the built index;
//! `LOAD=<path>` opens one instead of building. `CONCURRENCY=1,4,..`: that many concurrent clients with one query
//! each in flight, served through `ivf::Server` (dynamic batching), at the first nprobe. `UPDATES=1`: build on 90% of
//! the base, insert the rest, delete each query's nearest neighbour, save and reload. `POWER=1`: after each nprobe,
//! 12 s of sustained search with the RNGD board power (hwmon) averaged over its last 10 s. `FILTER=1`: filtered search
//! (50%, 10%, 1% of ids allowed) against exact filtered ground truth on the first 1000 queries.

use furivs_core::dataset::{Dataset, recall_at_k};
use furivs_core::metric::Metric;
use furivs_kernels::ivf::{Family, Filter, Index, Params, Server, Stats};
use std::sync::Arc;
use std::time::Instant;

/// Keeps freed memory mapped: glibc's munmap of large buffers takes the mmap lock that the driver's
/// page pinning for PCIe transfers also needs, which stalled transfers by milliseconds.
#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

const K: usize = 10;
const PASSES: usize = 3;

#[tokio::main(flavor = "current_thread")]
async fn main() -> eyre::Result<()> {
    furivs_kernels::host::profile::init();
    // `DEVICE_CORES`: physical cores kept for the device thread (default 2); the rest search.
    let device_cores = std::env::var("DEVICE_CORES").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
    let host_threads = furivs_kernels::host::split_cores(device_cores)?;
    let args: Vec<String> = std::env::args().collect();
    eyre::ensure!(args.len() >= 3, "usage: ivf_bench <texmex-dir> <name> [nprobe,...] [batch]");
    let mut ds = Dataset::load_texmex(&args[1], &args[2])?;
    eyre::ensure!(ds.groundtruth.dim >= K, "ground truth must contain at least {K} IDs per query");
    eyre::ensure!(ds.queries.n > 0, "benchmark needs at least one query");
    // `REPEAT=n`: the query set n times over (no dedup), as the GPU baselines' batch-10000 runs over GIST's
    // 1000 queries; recall still counts every query against its ground truth.
    if let Ok(v) = std::env::var("REPEAT") {
        let n: usize = v.parse().map_err(|e| eyre::eyre!("invalid REPEAT={v:?}: {e}"))?;
        eyre::ensure!(n > 0, "REPEAT must be positive");
        ds.queries.data = ds.queries.data.repeat(n);
        ds.queries.n *= n;
        ds.groundtruth.data = ds.groundtruth.data.repeat(n);
        ds.groundtruth.n *= n;
    }
    let profile = std::env::var("PROFILE").ok();
    let family = match &profile {
        Some(name) => Family::from_name(name).ok_or_else(|| eyre::eyre!("unknown kernel profile {name:?}"))?,
        None => Family::pick(ds.base.dim, ds.base.n)?,
    };
    let metric = match std::env::var("METRIC").as_deref().unwrap_or("l2") {
        "l2" => Metric::L2,
        "ip" => Metric::InnerProduct,
        metric => eyre::bail!("unknown metric {metric:?}; expected l2 or ip"),
    };
    let nprobes = args.get(3).map_or(Ok(vec![32]), |s| s.split(',').map(str::parse::<usize>).collect())?;
    eyre::ensure!(nprobes.iter().all(|&probe| probe > 0), "nprobe must be positive");
    let batch = args.get(4).map(|b| b.parse()).transpose()?.unwrap_or(1000);
    let params = params_from_env(Params { batch, ..Params::default() })?;

    if std::env::var("FILTER").is_ok() {
        return filtered(ds, family, metric, params, nprobes[0]).await;
    }
    if std::env::var("UPDATES").is_ok() {
        return updates(ds, family, metric, params, nprobes[0]).await;
    }
    if let Ok(levels) = std::env::var("CONCURRENCY") {
        let levels: Vec<usize> = levels
            .split(',')
            .map(|v| v.parse().map_err(|e| eyre::eyre!("invalid CONCURRENCY level {v:?}: {e}")))
            .collect::<eyre::Result<_>>()?;
        eyre::ensure!(!levels.is_empty() && levels.iter().all(|&c| c > 0), "CONCURRENCY levels must be positive");
        return concurrency(ds, family, metric, params, nprobes[0], &levels).await;
    }
    let t = Instant::now();
    let load = std::env::var("LOAD").ok();
    let mut index = match &load {
        Some(path) => Index::load(path, &params).await?,
        None => Index::build_with(family, &ds.base, metric, &params).await?,
    };
    eyre::ensure!(profile.is_none() || index.family() == family, "loaded index uses {}", index.family().name());
    eyre::ensure!(index.metric() == metric, "METRIC must match the loaded index and ground truth");
    let st = index.take_stats();
    println!(
        "{} ivf-rngd {:?} {} ({host_threads} host threads): {:.1} s ({:?} training {:.1} s)",
        ds.name,
        index.family(),
        if load.is_some() { "load" } else { "build" },
        t.elapsed().as_secs_f64(),
        params.clustering,
        st.build[0]
    );
    if let Ok(path) = std::env::var("SAVE") {
        let t = Instant::now();
        index.save(&path)?;
        println!("saved {path} in {:.1} s", t.elapsed().as_secs_f64());
    }
    if std::env::var("SCENARIOS").is_ok() {
        return scenarios(&mut index, &ds, nprobes[0]).await;
    }

    let nq = ds.queries.n;
    let queries = Arc::new(std::mem::take(&mut ds.queries.data));
    for &nprobe in &nprobes {
        let (mut walls, mut st, mut found) = (Vec::new(), Stats::default(), Vec::new());
        // Pass 0 warms up (untimed); QPS is the median of the timed passes, p95 over all their batches.
        for pass in 0..=PASSES {
            let t = Instant::now();
            let hits = index.search_shared(queries.clone(), K, nprobe).await?;
            walls.push(t.elapsed().as_secs_f64());
            let s = index.take_stats();
            if pass == 0 {
                walls.clear();
                continue;
            }
            st.merge(s);
            found = hit_ids(hits);
        }
        walls.sort_by(f64::total_cmp);
        st.latency.sort_by(f64::total_cmp);
        let p95 = percentile(&st.latency, 0.95);
        let per = st.batches as f64;
        println!(
            "  nprobe {nprobe:3}: R@10 {:.4}, QPS {:.0} (median of {PASSES}), p95 batch {:.2} ms, {:.0} units per batch",
            recall_at_k(&found, &ds.groundtruth, K),
            nq as f64 / walls[walls.len() / 2],
            p95 * 1e3,
            st.units as f64 / per,
        );
        if std::env::var("POWER").is_ok() {
            // Sustained load: passes for at least 12 s, power averaged over the last 10 s (the sensor lags).
            let power = furivs_kernels::host::power::start();
            let (t, cpu, threads, mut n) = (Instant::now(), furivs_kernels::host::cpu_seconds(), furivs_kernels::host::thread_cpu(), 0);
            while t.elapsed().as_secs_f64() < 12.0 {
                index.search_shared(queries.clone(), K, nprobe).await?;
                n += nq;
            }
            let wall = t.elapsed().as_secs_f64();
            let (qps, cores) = (n as f64 / wall, (furivs_kernels::host::cpu_seconds() - cpu) / wall);
            let mut by: Vec<(String, f64)> = furivs_kernels::host::thread_cpu().into_iter().map(|(k, v)| (k.clone(), (v - threads.get(&k).copied().unwrap_or(0.0)) / wall)).collect();
            by.sort_by(|a, b| b.1.total_cmp(&a.1));
            println!("    host threads (busy cores by name): {}", by.iter().filter(|x| x.1 > 0.05).map(|(k, v)| format!("{k} {v:.2}")).collect::<Vec<_>>().join(", "));
            match power.and_then(|p| p.stop(2.0)) {
                Some(w) => println!("    sustained {qps:.0} QPS at {w:.0} W board power ({:.0} QPS/W), host {cores:.1} busy cores", qps / w),
                None => println!("    sustained {qps:.0} QPS (no power sensor), host {cores:.1} busy cores"),
            }
        }
        let ms = |v: f64| v * 1e3 / per;
        let us = |v: f64| v * 1e6 / (nq * PASSES) as f64;
        if st.device[3] > 0.0 {
            println!("    host jobs per batch: probe {:.2} ms, route {:.2} ms, rerank {:.2} ms", ms(st.host[0]), ms(st.host[1]), ms(st.host[2]));
            println!(
                "    device loop per batch: wait encode {:.2} ms, upload q {:.2} ms, coarse {:.2} ms, wait route {:.2} ms, scan {:.2} ms",
                ms(st.device[4]),
                ms(st.device[0]),
                ms(st.device[1]),
                ms(st.device[2]),
                ms(st.device[3])
            );
        } else {
            let c = st.call;
            println!("    per batch (ms): table up {:.2}, coarse up {:.2}, coarse {:.2}, probe+route {:.2}, scan {:.2}, rerank {:.2}", ms(c[0]), ms(c[1]), ms(c[2]), ms(c[3]), ms(c[4]), ms(c[5]));
        }
        println!("    rerank core time per query: candidates {:.1} us, rows {:.1} us", us(st.rerank_core[0]), us(st.rerank_core[1]));
        println!("    scan per batch: uploads {:.2} ms, kernels {:.2} ms, readbacks {:.2} ms", ms(st.scan[0]), ms(st.scan[1]), ms(st.scan[2]));
    }
    Ok(())
}

/// Batch-size and concurrency scenarios at one nprobe. Concurrency `c` is a closed loop of `c` clients
/// with one query each in flight, served by batching every pending request: each round is a call of
/// batch `c`, so its numbers equal batch-`c` calls (no overlap between rounds).
async fn scenarios(index: &mut Index, ds: &Dataset, nprobe: usize) -> eyre::Result<()> {
    let dim = ds.queries.dim;
    let row = |b0: usize, n: usize| &ds.queries.data[b0 * dim..(b0 + n) * dim];
    let max = index.family().max_batch();
    index.search(row(0, 100.min(ds.queries.n).min(max)), K, nprobe).await?;
    for b in [1, 4, 16, 64, 128, 256, 1024].into_iter().filter(|&b| b <= max) {
        // Small batches run on the first 1000 queries to bound the time.
        let nq = if b < 64 { 1000.min(ds.queries.n) } else { ds.queries.n };
        index.take_stats();
        let (mut lat, mut found) = (Vec::new(), vec![Vec::new(); nq]);
        for b0 in (0..nq).step_by(b) {
            let n = b.min(nq - b0);
            let t = Instant::now();
            let hits = index.search(row(b0, n), K, nprobe).await?;
            lat.push(t.elapsed().as_secs_f64());
            for (o, h) in found[b0..b0 + n].iter_mut().zip(hits) {
                *o = h.into_iter().map(|n| n.id).collect();
            }
        }
        let total: f64 = lat.iter().sum();
        let st = index.take_stats();
        if std::env::var("STEPS").is_ok() {
            let us = |v: f64| v / st.batches as f64 * 1e6;
            let (c, s) = (st.call, st.scan);
            eprintln!(
                "    per call (us): table up {:.0}, coarse up {:.0}, coarse {:.0}, probe+route {:.0}, scan {:.0} (uploads {:.0}, kernels {:.0}, readbacks {:.0}), rerank {:.0}",
                us(c[0]), us(c[1]), us(c[2]), us(c[3]), us(c[4]), us(s[0]), us(s[1]), us(s[2]), us(c[5])
            );
        }
        lat.sort_by(f64::total_cmp);
        let gt = furivs_core::dataset::Matrix { n: nq, dim: ds.groundtruth.dim, data: ds.groundtruth.data[..nq * ds.groundtruth.dim].to_vec() };
        println!(
            "  nprobe {nprobe} batch/concurrency {b:4}: R@10 {:.4}, QPS {:.0}, p50 {:.2} ms, p95 {:.2} ms",
            recall_at_k(&found, &gt, K),
            nq as f64 / total,
            percentile(&lat, 0.5) * 1e3,
            percentile(&lat, 0.95) * 1e3,
        );
    }
    Ok(())
}

/// Closed-loop clients: each of `c` clients sends one query, waits for its answer, then sends the next.
async fn concurrency(mut ds: Dataset, family: Family, metric: Metric, params: Params, nprobe: usize, levels: &[usize]) -> eyre::Result<()> {
    let base = std::mem::replace(&mut ds.base, furivs_core::dataset::Matrix { n: 0, dim: 0, data: Vec::new() });
    let load = std::env::var("LOAD").ok();
    let t = Instant::now();
    let server = Server::start(
        move || async move {
            match load {
                Some(path) => Index::load(path, &params).await,
                None => Index::build_with(family, &base, metric, &params).await,
            }
        },
        0,
    )?;
    println!("{} ivf-rngd {family:?} served ({:.1} s to open)", ds.name, t.elapsed().as_secs_f64());
    let (dim, queries) = (ds.queries.dim, Arc::new(std::mem::take(&mut ds.queries.data)));
    for &c in levels {
        // Low concurrency runs on the first 1000 queries to bound the time; one untimed warmup pass first.
        let nq = if c < 16 { 1000.min(ds.queries.n) } else { ds.queries.n };
        let mut found = vec![Vec::new(); nq];
        let (mut lat, mut wall, mut watts) = (Vec::new(), 0.0, None);
        for _pass in 0..2 {
            server.take_stats().await?;
            let power = furivs_kernels::host::power::start();
            let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let t = Instant::now();
            let mut clients = tokio::task::JoinSet::new();
            for _ in 0..c {
                let (server, queries, next) = (server.clone(), queries.clone(), next.clone());
                clients.spawn(async move {
                    let mut out = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= nq {
                            return eyre::Ok(out);
                        }
                        let t = Instant::now();
                        let hits = server.search(queries[i * dim..(i + 1) * dim].to_vec(), K, nprobe).await?;
                        out.push((i, hits.into_iter().next().unwrap().into_iter().map(|n| n.id).collect::<Vec<u32>>(), t.elapsed().as_secs_f64()));
                    }
                });
            }
            lat.clear();
            for r in clients.join_all().await {
                for (i, ids, l) in r? {
                    found[i] = ids;
                    lat.push(l);
                }
            }
            wall = t.elapsed().as_secs_f64();
            watts = power.and_then(|p| p.stop(2.0));
        }
        let st = server.take_stats().await?;
        lat.sort_by(f64::total_cmp);
        let gt = furivs_core::dataset::Matrix { n: nq, dim: ds.groundtruth.dim, data: ds.groundtruth.data[..nq * ds.groundtruth.dim].to_vec() };
        println!(
            "  nprobe {nprobe} clients {c:4}: R@10 {:.4}, QPS {:.0}, p50 {:.2} ms, p95 {:.2} ms, {:.1} queries per device batch, {}",
            recall_at_k(&found, &gt, K),
            nq as f64 / wall,
            percentile(&lat, 0.5) * 1e3,
            percentile(&lat, 0.95) * 1e3,
            nq as f64 / st.batches.max(1) as f64,
            watts.map_or("no power sensor".into(), |w| format!("{w:.0} W, {:.0} QPS/W", nq as f64 / wall / w)),
        );
    }
    Ok(())
}

/// Inserts, deletes and an index file round trip, checked against the ground truth.
async fn updates(ds: Dataset, family: Family, metric: Metric, params: Params, nprobe: usize) -> eyre::Result<()> {
    let (n, dim) = (ds.base.n, ds.base.dim);
    let first = n * 9 / 10;
    let part = furivs_core::dataset::Matrix { n: first, dim, data: ds.base.data[..first * dim].to_vec() };
    let t = Instant::now();
    let mut index = Index::build_with(family, &part, metric, &params).await?;
    println!("{} built on {first} of {n} vectors in {:.1} s", ds.name, t.elapsed().as_secs_f64());
    println!("  device rows differing from the layout after build: {}", index.verify_device().await?);
    let t = Instant::now();
    let ids = index.insert(&ds.base.data[first * dim..]).await?;
    let dt = t.elapsed().as_secs_f64();
    eyre::ensure!(ids.first() == Some(&(first as u32)) && ids.len() == n - first, "unexpected ids");
    println!("  inserted {} in {:.2} s ({:.0} vectors/s), {} in the host overflow", ids.len(), dt, ids.len() as f64 / dt, index.overflow_len());
    let queries = Arc::new(ds.queries.data.clone());
    println!("  device rows differing from the layout after inserts: {}", index.verify_device().await?);
    let found = hit_ids(index.search_shared(queries.clone(), K, nprobe).await?);
    println!("  after inserts: R@10 {:.4} (nprobe {nprobe}), {} live", recall_at_k(&found, &ds.groundtruth, K), index.len());

    // Each query's true nearest neighbour.
    let gone: Vec<u32> = (0..ds.queries.n).map(|q| ds.groundtruth.row(q)[0] as u32).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    let t = Instant::now();
    let removed = index.delete(&gone).await?;
    println!("  deleted {removed} in {:.1} ms, {} live", t.elapsed().as_secs_f64() * 1e3, index.len());
    println!("  device rows differing from the layout after deletes: {}", index.verify_device().await?);
    let found = hit_ids(index.search_shared(queries.clone(), K, nprobe).await?);
    let returned = found.iter().flatten().filter(|id| gone.binary_search(id).is_ok()).count();
    // Recall against the ground truth without the deleted ids (the first 10 survivors of each row's 100).
    let gt: Vec<i32> = (0..ds.queries.n).flat_map(|q| ds.groundtruth.row(q).iter().copied().filter(|&g| gone.binary_search(&(g as u32)).is_err()).take(K).collect::<Vec<_>>()).collect();
    let gt = furivs_core::dataset::Matrix { n: ds.queries.n, dim: K, data: gt };
    println!("  after deletes: R@10 {:.4} vs the remaining ground truth, {returned} deleted ids returned", recall_at_k(&found, &gt, K));

    let twice = hit_ids(index.search_shared(queries.clone(), K, nprobe).await?);
    println!("  same search again: {} of {} result lists identical", twice.iter().zip(&found).filter(|(a, b)| a == b).count(), found.len());
    let pid = std::process::id();
    let path = std::env::temp_dir().join(format!("furivs_updates_{pid}.ivf"));
    let t = Instant::now();
    index.compact().await?;
    println!("  compacted in {:.1} s: overflow {}, device rows differing {}", t.elapsed().as_secs_f64(), index.overflow_len(), index.verify_device().await?);
    let compacted = hit_ids(index.search_shared(queries.clone(), K, nprobe).await?);
    println!("  after compact: R@10 {:.4}, {} live", recall_at_k(&compacted, &gt, K), index.len());
    let found = compacted;
    println!("  before save: overflow {}", index.overflow_len());
    index.save(&path)?;
    drop(index);
    let mut index = Index::load(&path, &params).await?;
    let path2 = std::env::temp_dir().join(format!("furivs_updates2_{pid}.ivf"));
    index.save(&path2)?;
    println!("  save -> load -> save: files {}", if std::fs::read(&path)? == std::fs::read(&path2)? { "identical" } else { "DIFFER" });
    std::fs::remove_file(&path2)?;
    println!("  device rows differing from the layout after reload: {}", index.verify_device().await?);
    let again = hit_ids(index.search_shared(queries, K, nprobe).await?);
    std::fs::remove_file(&path)?;
    let (mut lost_new, mut lost_old) = (0, 0);
    for (a, b) in again.iter().zip(&found) {
        for id in b.iter().filter(|id| !a.contains(id)) {
            if *id as usize >= first { lost_new += 1 } else { lost_old += 1 }
        }
    }
    println!("  ids lost on reload: {lost_new} inserted, {lost_old} original; overflow {}", index.overflow_len());
    println!(
        "  reloaded: {} live, R@10 {:.4}, {} of {} result lists identical",
        index.len(),
        recall_at_k(&again, &gt, K),
        again.iter().zip(&found).filter(|(a, b)| a == b).count(),
        found.len()
    );
    Ok(())
}

/// Filtered search: recall against the exact top 10 among the allowed ids, at the given nprobe and with 4x the
/// rerank depth and twice the nprobe.
async fn filtered(ds: Dataset, family: Family, metric: Metric, params: Params, nprobe: usize) -> eyre::Result<()> {
    use rayon::prelude::*;
    let load = std::env::var("LOAD").ok();
    let mut index = match &load {
        Some(path) => Index::load(path, &params).await?,
        None => Index::build_with(family, &ds.base, metric, &params).await?,
    };
    let (n, dim) = (ds.base.n, ds.base.dim);
    let nq = 1000.min(ds.queries.n);
    let queries = Arc::new(ds.queries.data[..nq * dim].to_vec());
    for permille in [500u64, 100, 10] {
        // A fixed pseudo-random subset of the ids.
        let allowed = |id: u32| (id as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 54 < permille * 1024 / 1000;
        let allow = Filter::from_ids((0..n as u32).filter(|&i| allowed(i)));
        let gt: Vec<Vec<u32>> = (0..nq)
            .into_par_iter()
            .map(|q| {
                furivs_core::flat::search_filtered(&ds.base, ds.queries.row(q), K, metric, allowed)
                    .into_iter().map(|neighbor| neighbor.id).collect()
            })
            .collect();
        let recall = |found: &[Vec<furivs_core::topk::Neighbor>]| {
            let hits: usize = found.iter().zip(&gt).map(|(f, g)| f.iter().filter(|x| g.contains(&x.id)).count()).sum();
            let bad = found.iter().flatten().filter(|x| !allowed(x.id)).count();
            (hits as f64 / (nq * K) as f64, bad)
        };
        let t = Instant::now();
        let found = index.search_filtered(queries.clone(), K, nprobe, allow.clone()).await?;
        let dt = t.elapsed().as_secs_f64();
        let (r, bad) = recall(&found);
        let short = found.iter().filter(|f| f.len() < K).count();
        let nprobe2 = (2 * nprobe).min(params.nlist).min(256);
        let found2 = index.search_filtered(queries.clone(), K, nprobe2, allow.clone()).await?;
        let (r2, _) = recall(&found2);
        println!(
            "  {:4.1}% allowed: R@10 {r:.4} (nprobe {nprobe}, {:.1} ms for {nq}, {short} short, {bad} disallowed returned); nprobe {nprobe2}: {r2:.4}",
            permille as f64 / 10.0,
            dt * 1e3,
        );
    }
    Ok(())
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() as f64 * p).ceil() as usize).saturating_sub(1)]
}

fn hit_ids(hits: Vec<Vec<furivs_core::topk::Neighbor>>) -> Vec<Vec<u32>> {
    hits.into_iter().map(|h| h.into_iter().map(|n| n.id).collect()).collect()
}

fn parse_bool_env(name: &str) -> eyre::Result<Option<bool>> {
    let Ok(v) = std::env::var(name) else { return Ok(None) };
    match v.as_str() {
        "1" | "true" => Ok(Some(true)),
        "0" | "false" => Ok(Some(false)),
        _ => eyre::bail!("{name} must be 0, 1, false, or true (got {v:?})"),
    }
}

fn params_from_env(mut params: Params) -> eyre::Result<Params> {
    fn var<T: std::str::FromStr>(name: &str, v: &mut T) -> eyre::Result<()>
    where
        T::Err: std::fmt::Display,
    {
        if let Ok(s) = std::env::var(name) {
            *v = s.parse().map_err(|e| eyre::eyre!("invalid {name}={s:?}: {e}"))?;
        }
        Ok(())
    }
    if let Ok(value) = std::env::var("CLUSTERING") {
        params.clustering = value.parse().map_err(|e: String| eyre::eyre!(e))?;
    }
    if let Some(b) = parse_bool_env("EMEANS_DEVICE")? {
        params.emeans_device = b;
    }
    var("EMEANS_EPOCHS", &mut params.emeans_epochs)?;
    var("EMEANS_BATCH", &mut params.emeans_batch)?;
    var("NLIST", &mut params.nlist)?;
    var("TRAIN", &mut params.train)?;
    var("ITERS", &mut params.iters)?;
    var("QPCT", &mut params.clip)?;
    var("QPCT4", &mut params.clip4)?;
    var("RERANK", &mut params.rerank)?;
    var("AHEAD", &mut params.ahead)?;
    var("HOST_COARSE", &mut params.host_coarse)?;
    var("RESERVE", &mut params.reserve)?;
    if let Some(b) = parse_bool_env("RERANK_BF16")? {
        params.rerank_bf16 = b;
    }
    if let Some(b) = parse_bool_env("DEVICE_RERANK")? {
        params.device_rerank = b;
    }
    Ok(params)
}
