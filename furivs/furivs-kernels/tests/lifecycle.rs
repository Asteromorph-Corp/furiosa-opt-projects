use furivs_core::dataset::Matrix;
use furivs_core::metric::Metric;
use furivs_kernels::ivf::{Family, Index, Params};

#[tokio::test(flavor = "current_thread")]
#[ignore = "requires RNGD"]
async fn independent_live_indexes_share_the_device() -> eyre::Result<()> {
    let params = Params { nlist: 1, ..Params::default() };
    let a = Matrix { n: 64, dim: 4, data: vec![0.; 256] };
    let b = Matrix { n: 64, dim: 4, data: vec![7.5; 256] };
    let mut first = Index::build(&a, Metric::L2, &params).await?;
    let mut second = Index::build(&b, Metric::L2, &params).await?;
    first.take_stats();
    second.take_stats();
    first.search(&a.data[..4], 1, 1).await?;
    assert_eq!(second.take_stats().rerank_core, [0.; 2]);
    assert!(first.take_stats().rerank_core.iter().any(|&t| t > 0.));
    let (left, right) = tokio::join!(first.search(&a.data[..4], 1, 1), second.search(&a.data[..4], 1, 1));
    assert_eq!(left?[0][0].dist, 0.);
    assert_eq!(right?[0][0].dist, 225.);
    assert_eq!(first.insert(&[1.; 4]).await?, vec![64]);
    drop(first);
    assert_eq!(second.search(&b.data[..4], 1, 1).await?[0][0].dist, 0.);
    assert_eq!(second.insert(&[7.5; 4]).await?, vec![64]);
    Ok(())
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "requires RNGD"]
async fn one_list_crosses_shards_and_keeps_padding_reserved() -> eyre::Result<()> {
    // One row beyond the old SIFT shard capacity, plus a partial final block.
    let n = 6144 * 256 + 13;
    let base = Matrix { n, dim: 4, data: vec![0.; n * 4] };
    let params = Params { nlist: 1, ..Params::default() };
    let mut index = Index::build_with(Family::Sift, &base, Metric::L2, &params).await?;
    assert_eq!(index.len(), n);
    assert_eq!(index.verify_device().await?, 0);
    // Keep the target beyond one compressed score bucket so this checks routing, not ANN ties.
    let id = index.insert(&[16.; 4]).await?[0];
    assert_eq!(id as usize, n);
    assert_eq!(index.overflow_len(), 0);
    let hits = index.search(&[16.; 4], 1, 1).await?;
    assert_eq!(hits[0][0].id, id);
    assert_eq!(hits[0][0].dist, 0.);
    assert_eq!(index.verify_device().await?, 0);
    assert_eq!(index.delete(&[id]).await?, 1);
    index.compact().await?;
    assert_eq!(index.len(), n);
    assert_eq!(index.verify_device().await?, 0);
    let path = std::env::temp_dir().join(format!("furivs-cross-shard-{}.ivf", std::process::id()));
    index.save(&path)?;
    let mut loaded = Index::load(&path, &params).await?;
    assert_eq!(loaded.len(), n);
    assert_eq!(loaded.verify_device().await?, 0);
    assert_eq!(loaded.search(&[0.; 4], 1, 1).await?[0][0].dist, 0.);
    std::fs::remove_file(path)?;
    Ok(())
}
