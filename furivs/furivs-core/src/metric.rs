//! Distance metrics. All are "smaller is closer".

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    /// Squared Euclidean distance.
    L2,
    /// Negative inner product.
    InnerProduct,
}

/// Independent accumulators so the reduction vectorizes without fast-math.
const LANES: usize = 16;

#[inline]
fn sum_lanes(acc: [f32; LANES]) -> f32 {
    let mut s8 = [0f32; 8];
    for i in 0..8 {
        s8[i] = acc[i] + acc[i + 8];
    }
    let mut s4 = [0f32; 4];
    for i in 0..4 {
        s4[i] = s8[i] + s8[i + 4];
    }
    let s2 = [s4[0] + s4[2], s4[1] + s4[3]];
    s2[0] + s2[1]
}

#[inline]
fn reduce(a: &[f32], b: &[f32], f: impl Fn(f32, f32) -> f32) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut acc = [0f32; LANES];
    let (ac, at) = a.as_chunks::<LANES>();
    let (bc, bt) = b.as_chunks::<LANES>();
    for (x, y) in ac.iter().zip(bc) {
        for l in 0..LANES {
            acc[l] += f(x[l], y[l]);
        }
    }
    sum_lanes(acc) + at.iter().zip(bt).map(|(&x, &y)| f(x, y)).sum::<f32>()
}

#[inline]
pub fn l2_sq(a: &[f32], b: &[f32]) -> f32 {
    reduce(a, b, |x, y| (x - y) * (x - y))
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    reduce(a, b, |x, y| x * y)
}

#[inline]
pub fn norm_sq(a: &[f32]) -> f32 {
    let mut acc = [0f32; LANES];
    let (ac, at) = a.as_chunks::<LANES>();
    for x in ac {
        for l in 0..LANES {
            acc[l] += x[l] * x[l];
        }
    }
    sum_lanes(acc) + at.iter().map(|&x| x * x).sum::<f32>()
}

impl Metric {
    #[inline]
    pub fn distance(self, a: &[f32], b: &[f32]) -> f32 {
        match self {
            Metric::L2 => l2_sq(a, b),
            Metric::InnerProduct => -dot(a, b),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_scalar_reference_across_lengths() {
        for len in [0, 1, 7, 15, 16, 17, 31, 32, 33, 128, 131] {
            let a: Vec<f32> = (0..len).map(|i| (i as f32 - 10.0) * 0.25).collect();
            let b: Vec<f32> = (0..len).map(|i| (i as f32 * 0.5) - 3.0).collect();

            let ref_l2: f32 = a.iter().zip(&b).map(|(&x, &y)| (x - y) * (x - y)).sum();
            let ref_dot: f32 = a.iter().zip(&b).map(|(&x, &y)| x * y).sum();
            let ref_norm: f32 = a.iter().map(|&x| x * x).sum();

            assert!((l2_sq(&a, &b) - ref_l2).abs() <= 1e-4 * ref_l2.abs().max(1.0), "len={len}");
            assert!((dot(&a, &b) - ref_dot).abs() <= 1e-4 * ref_dot.abs().max(1.0), "len={len}");
            assert_eq!(norm_sq(&a), dot(&a, &a), "len={len}");
            assert!((norm_sq(&a) - ref_norm).abs() <= 1e-4 * ref_norm.abs().max(1.0), "len={len}");
            assert_eq!(Metric::L2.distance(&a, &b), l2_sq(&a, &b));
            assert_eq!(Metric::InnerProduct.distance(&a, &b), -dot(&a, &b));
        }
    }

    #[test]
    #[should_panic]
    fn mismatched_lengths_panic() {
        let _ = l2_sq(&[1.0, 2.0], &[1.0]);
    }
}
