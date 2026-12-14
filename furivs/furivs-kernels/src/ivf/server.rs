//! Concurrent serving: one device thread owns the [`Index`] and batches whatever requests are pending when
//! it becomes free (dynamic batching), so concurrent clients share device batches instead of queuing for
//! `&mut Index` one by one.

use super::{Filter, Index, Params, Stats};
use furivs_core::topk::Neighbor;
use std::collections::VecDeque;
use std::future::Future;
use std::sync::Arc;
use tokio::sync::{mpsc, oneshot};

type Reply = oneshot::Sender<eyre::Result<Vec<Vec<Neighbor>>>>;

enum Msg {
    Search { queries: Vec<f32>, k: usize, nprobe: usize, reply: Reply },
    SearchFiltered { queries: Vec<f32>, k: usize, nprobe: usize, allow: Filter, reply: Reply },
    Insert(Vec<f32>, oneshot::Sender<eyre::Result<Vec<u32>>>),
    Delete(Vec<u32>, oneshot::Sender<eyre::Result<usize>>),
    Stats(oneshot::Sender<Stats>),
    Rebuild(Option<Params>, oneshot::Sender<eyre::Result<()>>),
}

/// A handle to a served index; clone it for each client.
#[derive(Clone)]
pub struct Server {
    tx: mpsc::UnboundedSender<Msg>,
    dim: usize,
}

impl Server {
    /// Opens the index with `open` on a new thread (the device thread: it inherits the caller's CPU set, see
    /// [`crate::host::split_cores`]) and serves it until every handle is dropped. `max_batch` caps the queries
    /// of one device batch (0: the family's largest).
    pub fn start<F, Fut>(open: F, max_batch: usize) -> eyre::Result<Self>
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = eyre::Result<Index>>,
    {
        let (tx, rx) = mpsc::unbounded_channel();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        std::thread::Builder::new().name("furivs-device".into()).spawn(move || {
            let rt = match tokio::runtime::Builder::new_current_thread().enable_all().build() {
                Ok(rt) => rt,
                Err(e) => {
                    let _ = ready_tx.send(Err(e.into()));
                    return;
                }
            };
            rt.block_on(async move {
                match open().await {
                    Ok(index) => {
                        let _ = ready_tx.send(Ok(index.dim()));
                        serve(index, rx, max_batch).await;
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                    }
                }
            });
        })?;
        let dim = ready_rx.recv()??;
        Ok(Self { tx, dim })
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    fn check_search(&self, queries: &[f32], k: usize, nprobe: usize) -> eyre::Result<()> {
        eyre::ensure!(queries.len().is_multiple_of(self.dim), "queries of {} floats aren't rows of {}", queries.len(), self.dim);
        eyre::ensure!(k >= 1 && nprobe >= 1, "k and nprobe must be positive");
        eyre::ensure!(queries.iter().all(|v| v.is_finite()), "queries must be finite");
        Ok(())
    }

    /// The `k` nearest of each query (row-major), as [`Index::search`].
    pub async fn search(&self, queries: Vec<f32>, k: usize, nprobe: usize) -> eyre::Result<Vec<Vec<Neighbor>>> {
        self.check_search(&queries, k, nprobe)?;
        let (reply, rx) = oneshot::channel();
        self.tx.send(Msg::Search { queries, k, nprobe, reply }).map_err(|_| eyre::eyre!("server stopped"))?;
        rx.await?
    }

    /// The `k` nearest allowed neighbors of each query (row-major), as [`Index::search_filtered`].
    pub async fn search_filtered(&self, queries: Vec<f32>, k: usize, nprobe: usize, allow: Filter) -> eyre::Result<Vec<Vec<Neighbor>>> {
        self.check_search(&queries, k, nprobe)?;
        let (reply, rx) = oneshot::channel();
        self.tx.send(Msg::SearchFiltered { queries, k, nprobe, allow, reply }).map_err(|_| eyre::eyre!("server stopped"))?;
        rx.await?
    }

    /// Adds vectors and returns their ids, as [`Index::insert`]; searches sent after it see them.
    pub async fn insert(&self, vectors: Vec<f32>) -> eyre::Result<Vec<u32>> {
        let (reply, rx) = oneshot::channel();
        self.tx.send(Msg::Insert(vectors, reply)).map_err(|_| eyre::eyre!("server stopped"))?;
        rx.await?
    }

    /// Removes vectors by id, as [`Index::delete`]; searches sent after it don't return them.
    pub async fn delete(&self, ids: Vec<u32>) -> eyre::Result<usize> {
        let (reply, rx) = oneshot::channel();
        self.tx.send(Msg::Delete(ids, reply)).map_err(|_| eyre::eyre!("server stopped"))?;
        rx.await?
    }

    /// Retrains the live index; earlier updates complete first and later searches see the replacement.
    pub async fn rebuild(&self, params: Option<Params>) -> eyre::Result<()> {
        let (reply, rx) = oneshot::channel();
        self.tx.send(Msg::Rebuild(params, reply)).map_err(|_| eyre::eyre!("server stopped"))?;
        rx.await?
    }

    /// The index's stats since the last call, as [`Index::take_stats`].
    pub async fn take_stats(&self) -> eyre::Result<Stats> {
        let (reply, rx) = oneshot::channel();
        self.tx.send(Msg::Stats(reply)).map_err(|_| eyre::eyre!("server stopped"))?;
        Ok(rx.await?)
    }
}

async fn serve(mut index: Index, mut rx: mpsc::UnboundedReceiver<Msg>, max_batch: usize) {
    let dim = index.dim();
    let max_batch = if max_batch == 0 { index.family().max_batch() } else { max_batch };
    let mut pending: VecDeque<Msg> = Default::default();
    // Clients active at the end of the last batch (its queries and those that queued meanwhile), and its
    // service time.
    let (mut active, mut last_t) = (0usize, std::time::Duration::ZERO);
    loop {
        if pending.is_empty() {
            match rx.recv().await {
                Some(m) => pending.push_back(m),
                None => return,
            }
        }
        while let Ok(m) = rx.try_recv() {
            pending.push_back(m);
        }
        // Wait briefly for the just-served clients to rejoin, preventing closed-loop clients from
        // splitting into cohorts of smaller batches.
        if !pending.is_empty() && pending.iter().all(is_search) {
            let deadline = tokio::time::Instant::now() + (last_t / 4).min(std::time::Duration::from_micros(300));
            while queued(&pending, dim) < active.min(max_batch) {
                match tokio::time::timeout_at(deadline, rx.recv()).await {
                    Ok(Some(m)) => {
                        let search = is_search(&m);
                        pending.push_back(m);
                        if !search {
                            break;
                        }
                    }
                    _ => break,
                }
            }
        }
        // One batch: the oldest search's filter (if any) and every pending compatible search (nprobe within 2x
        // of the batch's [min_np, max_np] range) up to `max_batch` queries (at least the oldest), run at the
        // largest k and largest nprobe among them. Searches don't move past an update.
        let (nprobe, allow) = match pending.pop_front() {
            Some(Msg::Search { queries, k, nprobe, reply }) => {
                pending.push_front(Msg::Search { queries, k, nprobe, reply });
                (nprobe, None)
            }
            Some(Msg::SearchFiltered { queries, k, nprobe, allow, reply }) => {
                let target = allow.clone();
                pending.push_front(Msg::SearchFiltered { queries, k, nprobe, allow, reply });
                (nprobe, Some(target))
            }
            Some(Msg::Insert(v, reply)) => {
                let _ = reply.send(index.insert(&v).await);
                continue;
            }
            Some(Msg::Delete(ids, reply)) => {
                let _ = reply.send(index.delete(&ids).await);
                continue;
            }
            Some(Msg::Rebuild(params, reply)) => {
                let params = params.unwrap_or_else(|| index.params().clone());
                let _ = reply.send(index.rebuild(&params).await);
                continue;
            }
            Some(Msg::Stats(reply)) => {
                let _ = reply.send(index.take_stats());
                continue;
            }
            None => continue,
        };
        let (mut batch, mut rest) = (Vec::new(), VecDeque::new());
        let (mut n, mut barrier) = (0, false);
        let (mut min_np, mut max_np) = (nprobe, nprobe);
        for m in pending.drain(..) {
            barrier |= !is_search(&m);
            match (&allow, m) {
                (None, Msg::Search { queries, k, nprobe: p, reply })
                    if !barrier
                        && (batch.is_empty()
                            || (nprobe_compatible(min_np, max_np, p).is_some()
                                && n + queries.len() / dim <= max_batch)) =>
                {
                    min_np = min_np.min(p);
                    max_np = max_np.max(p);
                    n += queries.len() / dim;
                    batch.push((queries, k, reply));
                }
                (Some(target), Msg::SearchFiltered { queries, k, nprobe: p, allow: a, reply })
                    if !barrier
                        && Arc::ptr_eq(&a.0, &target.0)
                        && (batch.is_empty()
                            || (nprobe_compatible(min_np, max_np, p).is_some()
                                && n + queries.len() / dim <= max_batch)) =>
                {
                    min_np = min_np.min(p);
                    max_np = max_np.max(p);
                    n += queries.len() / dim;
                    batch.push((queries, k, reply));
                }
                (_, m) => rest.push_back(m),
            }
        }
        pending = rest;
        let k = batch.iter().map(|b| b.1).max().unwrap();
        let mut replies = Vec::with_capacity(batch.len());
        let rows: Vec<f32> = if batch.len() == 1 {
            let (queries, req_k, reply) = batch.pop().unwrap();
            replies.push((queries.len() / dim, req_k, reply));
            queries
        } else {
            let total: usize = batch.iter().map(|b| b.0.len()).sum();
            let mut rows = Vec::with_capacity(total);
            for (queries, req_k, reply) in batch.drain(..) {
                replies.push((queries.len() / dim, req_k, reply));
                rows.extend_from_slice(&queries);
            }
            rows
        };
        let t = std::time::Instant::now();
        let result = match allow {
            None => {
                let res = index.search(&rows, k, max_np).await;
                drop(rows);
                res
            }
            Some(allow) => index.search_filtered(Arc::new(rows), k, max_np, allow).await,
        };
        last_t = t.elapsed();
        // Before the replies go out, so none of this batch's clients is counted twice.
        while let Ok(m) = rx.try_recv() {
            pending.push_back(m);
        }
        active = n + queued(&pending, dim);
        match result {
            Ok(mut hits) => {
                for (count, req_k, reply) in replies.into_iter().rev() {
                    let mut mine = hits.split_off(hits.len() - count);
                    mine.iter_mut().for_each(|h| h.truncate(req_k));
                    let _ = reply.send(Ok(mine));
                }
            }
            Err(e) => {
                let msg = format!("{e:#}");
                for (_, _, reply) in replies {
                    let _ = reply.send(Err(eyre::eyre!("{msg}")));
                }
            }
        }
    }
}

fn is_search(m: &Msg) -> bool {
    matches!(m, Msg::Search { .. } | Msg::SearchFiltered { .. })
}

fn nprobe_compatible(min_np: usize, max_np: usize, p: usize) -> Option<(usize, usize)> {
    let (cand_min, cand_max) = (min_np.min(p), max_np.max(p));
    (cand_max <= cand_min.saturating_mul(2)).then_some((cand_min, cand_max))
}

/// Queries queued in searches ahead of the first update that are compatible with the oldest search.
fn queued(p: &VecDeque<Msg>, dim: usize) -> usize {
    let (mut min_np, mut max_np, allow) = match p.front() {
        Some(Msg::Search { nprobe, .. }) => (*nprobe, *nprobe, None),
        Some(Msg::SearchFiltered { nprobe, allow, .. }) => (*nprobe, *nprobe, Some(allow)),
        _ => return 0,
    };
    let mut total = 0;
    for m in p.iter() {
        match (allow, m) {
            (None, Msg::Search { queries, nprobe, .. }) => {
                if let Some((cand_min, cand_max)) = nprobe_compatible(min_np, max_np, *nprobe) {
                    min_np = cand_min;
                    max_np = cand_max;
                    total += queries.len() / dim;
                }
            }
            (Some(target), Msg::SearchFiltered { queries, nprobe, allow: a, .. })
                if Arc::ptr_eq(&a.0, &target.0) =>
            {
                if let Some((cand_min, cand_max)) = nprobe_compatible(min_np, max_np, *nprobe) {
                    min_np = cand_min;
                    max_np = cand_max;
                    total += queries.len() / dim;
                }
            }
            (_, m) if is_search(m) => {}
            _ => break,
        }
    }
    total
}
