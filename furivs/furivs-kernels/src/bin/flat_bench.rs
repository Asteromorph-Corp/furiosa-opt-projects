//! Usage: flat_bench <texmex-dir> <name> [k] [l2|ip].

use furivs_core::{dataset::{Dataset, recall_at_k}, metric::Metric};
use furivs_kernels::flat::FlatIndex;
use std::{sync::Arc, time::Instant};

/// Keeps freed memory mapped: glibc's munmap of large buffers takes the mmap lock that the driver's
/// page pinning for PCIe transfers also needs, which stalled transfers by milliseconds.
#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[tokio::main]
async fn main() -> eyre::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    eyre::ensure!(args.len() >= 3, "usage: flat_bench <texmex-dir> <name> [k] [l2|ip]");
    let ds = Dataset::load_texmex(&args[1], &args[2])?;
    let k = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(10);
    eyre::ensure!((1..=ds.groundtruth.dim).contains(&k), "k must be positive and fit the ground truth");
    let metric = match args.get(4).map(String::as_str).unwrap_or("l2") {
        "l2" => Metric::L2,
        "ip" => Metric::InnerProduct,
        m => eyre::bail!("unknown metric {m}"),
    };
    let nq = ds.queries.n;
    eyre::ensure!(nq > 0, "benchmark needs at least one query");
    let t = Instant::now();
    let mut index = FlatIndex::build(ds.base, metric).await?;
    let build = t.elapsed().as_secs_f64();
    index.search(&ds.queries.data[..ds.queries.data.len().min(1024 * ds.queries.dim)], k).await?;
    index.take_stats();
    let t = Instant::now();
    let hits = index.search_shared(Arc::new(ds.queries.data), k).await?;
    let wall = t.elapsed().as_secs_f64();
    let found: Vec<_> = hits.into_iter().map(|h| h.into_iter().map(|n| n.id).collect()).collect();
    let mut stats = index.take_stats();
    stats.latency.sort_by(f64::total_cmp);
    let p95 = stats.latency[(stats.latency.len() * 95).div_ceil(100) - 1];
    let ms = |s| s * 1e3 / stats.latency.len() as f64;
    println!(
        "{} flat-rngd: R@{k} {:.4}, QPS {:.0}, p95 batch {:.2} ms, build {:.2} s | per batch: upload {:.2} ms, device {:.2} ms, readback {:.2} ms, rerank {:.2} ms",
        ds.name, recall_at_k(&found, &ds.groundtruth, k), nq as f64 / wall, p95 * 1e3, build,
        ms(stats.upload), ms(stats.scan), ms(stats.readback), ms(stats.rerank),
    );
    Ok(())
}
