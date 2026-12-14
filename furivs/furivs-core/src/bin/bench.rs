//! Benchmark driver. Usage: furivs-bench <texmex-dir> <name> [k]

use furivs_core::dataset::{Dataset, recall_at_k};
use furivs_core::{flat, metric::Metric};
use std::time::Instant;

fn main() -> eyre::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    eyre::ensure!(args.len() >= 3, "usage: furivs-bench <texmex-dir> <name> [k]");
    let (dir, name) = (&args[1], &args[2]);
    let k: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(10);

    let ds = Dataset::load_texmex(dir, name)?;
    println!("{}: base {}x{}, queries {}", ds.name, ds.base.n, ds.base.dim, ds.queries.n);

    let t = Instant::now();
    let res = flat::search(&ds.base, &ds.queries, k, Metric::L2);
    let secs = t.elapsed().as_secs_f64();
    let ids: Vec<Vec<u32>> = res.iter().map(|r| r.iter().map(|n| n.id).collect()).collect();
    println!(
        "cpu-flat threads={} recall@{k}={:.4} qps={:.1}",
        rayon::current_num_threads(),
        recall_at_k(&ids, &ds.groundtruth, k),
        ds.queries.n as f64 / secs
    );
    Ok(())
}
