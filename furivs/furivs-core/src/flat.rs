//! Exact brute-force search on CPU: the correctness oracle for device kernels.

use crate::dataset::Matrix;
use crate::metric::Metric;
use crate::topk::{Neighbor, TopK};
use rayon::prelude::*;

const QUERY_TILE: usize = 8;
const BASE_TILE: usize = 256;

pub fn search(base: &Matrix<f32>, queries: &Matrix<f32>, k: usize, metric: Metric) -> Vec<Vec<Neighbor>> {
    assert_eq!(base.dim, queries.dim);
    assert!(base.dim > 0);
    if queries.n == 0 {
        return Vec::new();
    }
    if k == 0 || base.n == 0 {
        return vec![Vec::new(); queries.n];
    }
    let dim = base.dim;
    let effective_k = k.min(base.n);
    let threads = rayon::current_num_threads().max(1);
    let q_tile_rows = (queries.n / threads).clamp(1, QUERY_TILE);

    queries
        .data
        .par_chunks(q_tile_rows * dim)
        .flat_map_iter(|q_tile| {
            let nq = q_tile.len() / dim;
            let mut tops: Vec<TopK> = (0..nq).map(|_| TopK::new(effective_k)).collect();
            for (tile_idx, b_tile) in base.data.chunks(BASE_TILE * dim).enumerate() {
                let base_offset = tile_idx * BASE_TILE;
                for (row_idx, b_row) in b_tile.chunks_exact(dim).enumerate() {
                    let id = (base_offset + row_idx) as u32;
                    for (q_row, top) in q_tile.chunks_exact(dim).zip(&mut tops) {
                        top.push(metric.distance(q_row, b_row), id);
                    }
                }
            }
            tops.into_iter().map(TopK::into_sorted)
        })
        .collect()
}

/// Exact nearest neighbors among rows accepted by the predicate.
pub fn search_filtered(
    base: &Matrix<f32>,
    query: &[f32],
    k: usize,
    metric: Metric,
    allowed: impl Fn(u32) -> bool,
) -> Vec<Neighbor> {
    assert_eq!(query.len(), base.dim);
    assert!(base.dim > 0);
    if k == 0 || base.n == 0 {
        return Vec::new();
    }
    let mut top = TopK::new(k.min(base.n));
    for (i, vector) in base.rows().enumerate() {
        let id = i as u32;
        if allowed(id) {
            top.push(metric.distance(query, vector), id);
        }
    }
    top.into_sorted()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiled_search_matches_reference_l2_and_ip() {
        let dim = 19;
        let nb = 600;
        let nq = 23;
        let base = Matrix {
            n: nb,
            dim,
            data: (0..nb * dim).map(|i| ((i * 37 % 97) as f32 - 48.0) * 0.1).collect(),
        };
        let queries = Matrix {
            n: nq,
            dim,
            data: (0..nq * dim).map(|i| ((i * 53 % 89) as f32 - 44.0) * 0.1).collect(),
        };
        for metric in [Metric::L2, Metric::InnerProduct] {
            for k in [0, 1, 10, 650] {
                let got = search(&base, &queries, k, metric);
                let expected: Vec<Vec<Neighbor>> = queries
                    .rows()
                    .map(|q| search_filtered(&base, q, k, metric, |_| true))
                    .collect();
                assert_eq!(got, expected, "metric={metric:?} k={k}");
            }
        }
    }

    #[test]
    fn empty_queries_returns_empty() {
        let base = Matrix { n: 2, dim: 4, data: vec![0.0; 8] };
        let queries = Matrix { n: 0, dim: 4, data: Vec::new() };
        assert!(search(&base, &queries, 5, Metric::L2).is_empty());
    }
}
