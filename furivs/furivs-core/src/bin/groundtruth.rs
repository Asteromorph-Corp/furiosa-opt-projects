//! Usage: groundtruth <base.fvecs> <query.fvecs> <l2|ip> <k> <out.ivecs>

use furivs_core::dataset::{read_fvecs, write_ivecs};
use furivs_core::{flat, metric::Metric};

fn main() -> eyre::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    eyre::ensure!(
        a.len() >= 6,
        "usage: groundtruth <base.fvecs> <query.fvecs> <l2|ip> <k> <out.ivecs>"
    );
    let metric = match a[3].as_str() {
        "l2" => Metric::L2,
        "ip" => Metric::InnerProduct,
        m => eyre::bail!("unknown metric {m}"),
    };
    let base = read_fvecs(&a[1], None)?;
    let queries = read_fvecs(&a[2], None)?;
    eyre::ensure!(
        base.dim == queries.dim,
        "base/query dim mismatch: {} != {}",
        base.dim,
        queries.dim
    );
    let res = flat::search(&base, &queries, a[4].parse()?, metric);
    let ids: Vec<Vec<u32>> = res.iter().map(|r| r.iter().map(|n| n.id).collect()).collect();
    write_ivecs(&a[5], &ids)
}
