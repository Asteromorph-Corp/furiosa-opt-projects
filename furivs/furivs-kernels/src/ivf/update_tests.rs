//! RNGD recovery tests and their one-shot failure hooks.

use super::{Family, Index, Params};
use furivs_core::{dataset::Matrix, metric::Metric};

thread_local! {
    static WRITE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    static COMPACT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
fn fail_row_write(n: usize) {
    WRITE.set(Some(n));
}
fn fail_compact() {
    COMPACT.set(true);
}
pub(super) fn row_write() -> bool {
    WRITE.with(|w| match w.get() {
        Some(0) => {
            w.set(None);
            true
        }
        Some(n) => {
            w.set(Some(n - 1));
            false
        }
        None => false,
    })
}
pub(super) fn compact() -> eyre::Result<()> {
    eyre::ensure!(
        !COMPACT.replace(false),
        "injected compact failure after upload and warm-up"
    );
    Ok(())
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "requires RNGD"]
async fn update_recovery() -> eyre::Result<()> {
    let base = Matrix {
        n: 4096,
        dim: 32,
        data: (0..4096 * 32)
            .map(|i| {
                let x = (i as u32).wrapping_mul(1664525).wrapping_add(1013904223);
                ((x ^ (x >> 13)).wrapping_mul(2246822519) >> 8) as f32 / 16777216.0
            })
            .collect(),
    };
    let params = Params {
        train: 4096,
        iters: 1,
        reserve: 1.0,
        clip: 1.0,
        ..Params::default()
    };
    let mut index = Index::build_with(Family::D128Q4096, &base, Metric::L2, &params).await?;
    let queries = &base.data[..32 * 16];
    let before = index.search(queries, 10, 32).await?;
    let signature = |hits: Vec<Vec<furivs_core::topk::Neighbor>>| {
        hits.into_iter()
            .map(|h| {
                h.into_iter()
                    .map(|n| (n.id, n.dist.to_bits()))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    let before = signature(before);
    for n in [0, 1, 2] {
        fail_row_write(n);
        assert!(index.insert(&base.data[..32 * 3]).await.is_err());
        assert_eq!(index.len(), 4096);
        assert_eq!(index.overflow_len(), 0);
        assert_eq!(index.verify_device().await?, 0);
        assert_eq!(signature(index.search(queries, 10, 32).await?), before);
        println!(
            "PASS insert partial DMA failure at row {n}: count, ids, search and device restored"
        );
    }
    for n in [0, 1, 2] {
        fail_row_write(n);
        assert!(index.delete(&[0, 1, 2]).await.is_err());
        assert_eq!(index.len(), 4096);
        assert_eq!(index.verify_device().await?, 0);
        assert_eq!(signature(index.search(queries, 10, 32).await?), before);
        println!("PASS delete partial DMA failure at row {n}: count, search and device restored");
    }
    fail_compact();
    assert!(index.compact().await.is_err());
    assert_eq!(index.len(), 4096);
    assert_eq!(index.verify_device().await?, 0);
    assert_eq!(signature(index.search(queries, 10, 32).await?), before);
    println!("PASS compact failure after uploads: previous index remains searchable");
    fail_compact();
    assert!(index.rebuild(&params).await.is_err());
    assert_eq!(index.len(), 4096);
    assert_eq!(index.verify_device().await?, 0);
    assert_eq!(signature(index.search(queries, 10, 32).await?), before);
    println!("PASS rebuild failure after uploads: previous index and IDs retained");
    assert!(index.insert(&[]).await?.is_empty());
    assert_eq!(
        index.insert(&base.data[..32 * 3]).await?,
        vec![4096, 4097, 4098]
    );
    assert_eq!(index.delete(&[0, 0, 1, u32::MAX]).await?, 2);
    assert_eq!(index.len(), 4097);
    assert_eq!(index.verify_device().await?, 0);
    index.compact().await?;
    assert_eq!(index.len(), 4097);
    assert_eq!(index.verify_device().await?, 0);
    let file =
        std::env::temp_dir().join(format!("furivs-update-recovery-{}.ivf", std::process::id()));
    index.save(&file)?;
    drop(index);
    let mut index = Index::load(&file, &params).await?;
    assert_eq!(index.len(), 4097);
    assert_eq!(index.verify_device().await?, 0);
    std::fs::remove_file(file)?;
    index.delete(&(0..4099).collect::<Vec<_>>()).await?;
    index.compact().await?;
    assert_eq!(index.len(), 0);
    assert!(
        index
            .search(queries, 10, 32)
            .await?
            .iter()
            .all(Vec::is_empty)
    );
    assert_eq!(index.insert(&base.data[..32]).await?, vec![4099]);
    assert_eq!(index.search(&base.data[..32], 1, 32).await?[0][0].id, 4099);
    println!("PASS empty compact and insertion into host overflow");
    println!("PASS successful updates, duplicate delete, compact and reload");
    Ok(())
}
