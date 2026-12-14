//! CPU simulation of reduced-precision L2 scoring and exact reranking.
use crate::{
    dataset::Matrix,
    metric::{dot, l2_sq, norm_sq},
    topk::TopK,
};
use half::bf16;
use rayon::prelude::*;
use std::borrow::Cow;

fn round_f8(x: f32, man: i32, min_exp: i32, max: f32) -> f32 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let a = x.abs().min(max);
    let exp_bits = ((a.to_bits() >> 23) & 0xff) as i32;
    let e = if exp_bits == 0 {
        min_exp
    } else {
        (exp_bits - 127).max(min_exp)
    };
    let step = f32::from_bits(((e - man + 127) as u32) << 23);
    ((a / step).round_ties_even() * step).min(max).copysign(x)
}

#[derive(Clone, Copy, Debug)]
pub enum OperandFormat {
    F32,
    Bf16,
    /// bf16 operands, but scores written back as bf16 (the base-template default cast).
    Bf16OutBf16,
    F8E4M3,
    F8E5M2,
    /// Symmetric integer quantization with a global scale for base, per-query scale for query.
    Int8,
    Int4,
}

#[inline]
fn quantize_scalar(x: f32, fmt: OperandFormat, scale: f32) -> f32 {
    match fmt {
        OperandFormat::F32 => x,
        OperandFormat::Bf16 | OperandFormat::Bf16OutBf16 => bf16::from_f32(x).to_f32(),
        OperandFormat::F8E4M3 => round_f8(x / scale, 3, -6, 448.0) * scale,
        OperandFormat::F8E5M2 => round_f8(x / scale, 2, -14, 57344.0) * scale,
        OperandFormat::Int8 | OperandFormat::Int4 => {
            let lim = if matches!(fmt, OperandFormat::Int8) {
                127
            } else {
                7
            };
            ((x / scale).round() as i32).clamp(-lim - 1, lim) as f32 * scale
        }
    }
}

fn amax(v: &[f32]) -> f32 {
    v.iter().fold(0f32, |m, x| m.max(x.abs()))
}

fn par_amax(v: &[f32]) -> f32 {
    v.par_chunks(4096).map(amax).reduce(|| 0f32, f32::max)
}

fn fmt_scale(fmt: OperandFormat, amax: f32) -> f32 {
    if amax == 0.0 {
        return 1.0;
    }
    match fmt {
        OperandFormat::F8E4M3 => amax / 448.0,
        OperandFormat::F8E5M2 => amax / 57344.0,
        OperandFormat::Int8 => amax / 127.0,
        OperandFormat::Int4 => amax / 7.0,
        _ => 1.0,
    }
}

pub fn center_for_l2(base: &Matrix<f32>, queries: &Matrix<f32>) -> (Matrix<f32>, Matrix<f32>) {
    assert_eq!(base.dim, queries.dim);
    assert!(base.dim > 0);
    let dim = base.dim;
    let mean_f64 = base
        .data
        .par_chunks(4096 * dim)
        .map(|chunk| {
            let mut acc = vec![0f64; dim];
            for r in chunk.chunks_exact(dim) {
                for (m, &x) in acc.iter_mut().zip(r) {
                    *m += x as f64;
                }
            }
            acc
        })
        .reduce(
            || vec![0f64; dim],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
                a
            },
        );
    let denom = base.n.max(1) as f64;
    let mean: Vec<f32> = mean_f64.iter().map(|&m| (m / denom) as f32).collect();
    let center = |m: &Matrix<f32>| -> Matrix<f32> {
        let mut data = vec![0f32; m.data.len()];
        data.par_chunks_exact_mut(dim)
            .zip(m.data.par_chunks_exact(dim))
            .for_each(|(dst, src)| {
                for ((d, &x), &mu) in dst.iter_mut().zip(src).zip(&mean) {
                    *d = x - mu;
                }
            });
        Matrix { n: m.n, dim, data }
    };
    let queries = center(queries);
    let base = center(base);
    (base, queries)
}

/// Both matrices must use the same coordinate system.
pub fn candidates(
    base: &Matrix<f32>,
    queries: &Matrix<f32>,
    fmt: OperandFormat,
    count: usize,
) -> Vec<Vec<u32>> {
    assert_eq!(base.dim, queries.dim);
    if count == 0 {
        return vec![Vec::new(); queries.n];
    }
    let dim = base.dim;
    let qbase: Cow<'_, [f32]> = if matches!(fmt, OperandFormat::F32) {
        Cow::Borrowed(&base.data)
    } else {
        let bscale = fmt_scale(fmt, par_amax(&base.data));
        Cow::Owned(
            base.data
                .par_iter()
                .map(|&x| quantize_scalar(x, fmt, bscale))
                .collect(),
        )
    };
    // Norms come from the original f32 vectors (precomputed at build time on host).
    let norms: Vec<f32> = base.data.par_chunks_exact(dim).map(norm_sq).collect();

    queries
        .data
        .par_chunks_exact(dim)
        .map(|q| {
            let qq: Cow<'_, [f32]> = if matches!(fmt, OperandFormat::F32) {
                Cow::Borrowed(q)
            } else {
                let qscale = fmt_scale(fmt, amax(q));
                Cow::Owned(q.iter().map(|&x| quantize_scalar(x, fmt, qscale)).collect())
            };
            let mut top = TopK::new(count.min(base.n));
            for (i, x) in qbase.chunks_exact(dim).enumerate() {
                let mut s = norms[i] - 2.0 * dot(&qq, x);
                if let OperandFormat::Bf16OutBf16 = fmt {
                    s = bf16::from_f32(s).to_f32();
                }
                top.push(s, i as u32);
            }
            top.into_sorted().into_iter().map(|n| n.id).collect()
        })
        .collect()
}

/// With a zero rerank depth, return candidates in their original order.
pub fn rerank(
    base: &Matrix<f32>,
    queries: &Matrix<f32>,
    cands: &[Vec<u32>],
    k: usize,
    r: usize,
) -> Vec<Vec<u32>> {
    assert_eq!(base.dim, queries.dim);
    assert_eq!(queries.n, cands.len());
    if k == 0 {
        return vec![Vec::new(); queries.n];
    }
    if r == 0 {
        cands
            .iter()
            .map(|c| c.iter().take(k).copied().collect())
            .collect()
    } else {
        cands
            .par_iter()
            .zip(queries.data.par_chunks_exact(queries.dim))
            .map(|(c, q)| {
                let mut top = TopK::new(k);
                for &id in c.iter().take(r) {
                    top.push(l2_sq(q, base.row(id as usize)), id);
                }
                top.into_sorted().into_iter().map(|n| n.id).collect()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_f8_special_values_powers_and_ties_to_even() {
        assert!(round_f8(f32::NAN, 3, -6, 448.0).is_nan());
        assert_eq!(round_f8(f32::INFINITY, 3, -6, 448.0), f32::INFINITY);
        assert_eq!(round_f8(f32::NEG_INFINITY, 3, -6, 448.0), f32::NEG_INFINITY);
        assert_eq!(round_f8(0.0, 3, -6, 448.0), 0.0);
        assert_eq!(round_f8(1000.0, 3, -6, 448.0), 448.0);
        assert_eq!(round_f8(-1000.0, 3, -6, 448.0), -448.0);

        // Exact powers of two across normal range.
        for exp in -6..=8 {
            let v = 2f32.powi(exp);
            assert_eq!(round_f8(v, 3, -6, 448.0), v);
            assert_eq!(round_f8(-v, 3, -6, 448.0), -v);
        }

        // Ties-to-even for E4M3 (step = 1/8 on [1, 2)):
        // 1.0625 is halfway between 1.0 (even) and 1.125 (odd) -> 1.0.
        assert_eq!(round_f8(1.0625, 3, -6, 448.0), 1.0);
        // 1.1875 is halfway between 1.125 (odd) and 1.25 (even) -> 1.25.
        assert_eq!(round_f8(1.1875, 3, -6, 448.0), 1.25);
        assert_eq!(round_f8(-1.0625, 3, -6, 448.0), -1.0);
        assert_eq!(round_f8(-1.1875, 3, -6, 448.0), -1.25);
        // Subnormal f32 input rounds to 0 cleanly without NaN.
        assert_eq!(round_f8(f32::from_bits(1), 3, -6, 448.0), 0.0);
    }
}
