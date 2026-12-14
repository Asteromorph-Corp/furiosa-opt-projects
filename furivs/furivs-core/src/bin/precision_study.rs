//! How much does RNGD operand precision cost exact (brute-force) search?
//!
//! Simulates the device scoring path `||x||^2 - 2 q.x` (||q||^2 is constant per
//! query) with operands rounded to each RNGD contraction dtype and f32/i32
//! accumulation, then measures Recall@10 against the supplied ground truth,
//! optionally after an exact f32 rerank of the top `R` candidates.
//!
//! Usage: precision-study <texmex-dir> <name> [n_queries]

use furivs_core::dataset::{Dataset, Matrix, recall_at_k};
use furivs_core::precision::{self, OperandFormat};

const K: usize = 10;
const RERANKS: [usize; 3] = [0, 50, 200];

fn main() -> eyre::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    eyre::ensure!(args.len() >= 3, "usage: precision-study <texmex-dir> <name> [n_queries]");
    let (dir, name) = (&args[1], &args[2]);
    let nq: usize = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(1000);
    let ds = Dataset::load_texmex(dir, name)?;
    let nq = nq.min(ds.queries.n);
    let gt = Matrix {
        n: nq,
        dim: ds.groundtruth.dim,
        data: ds.groundtruth.data[..nq * ds.groundtruth.dim].to_vec(),
    };

    let dim = ds.base.dim;
    let queries = Matrix {
        n: nq,
        dim,
        data: ds.queries.data[..nq * dim].to_vec(),
    };
    let (base, queries) = precision::center_for_l2(&ds.base, &queries);
    drop(ds);
    let base_amax = base.data.iter().fold(0f32, |m, x| m.max(x.abs()));
    println!(
        "{name}: base {}x{dim}, queries {nq}, centered amax {base_amax:.3}",
        base.n
    );

    let fmts = [
        OperandFormat::F32,
        OperandFormat::Bf16,
        OperandFormat::Bf16OutBf16,
        OperandFormat::F8E4M3,
        OperandFormat::F8E5M2,
        OperandFormat::Int8,
        OperandFormat::Int4,
    ];
    let depth = RERANKS.into_iter().max().unwrap().max(K);
    for fmt in fmts {
        let cands = precision::candidates(&base, &queries, fmt, depth);
        let mut line = format!("{:<14}", format!("{fmt:?}"));
        for r in RERANKS {
            let found = precision::rerank(&base, &queries, &cands, K, r);
            line += &format!("  R@10(rerank {r:>3})={:.4}", recall_at_k(&found, &gt, K));
        }
        println!("{line}");
    }
    Ok(())
}
