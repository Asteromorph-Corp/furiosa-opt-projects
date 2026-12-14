//! Host statistics for e-means (arXiv:2611.09501v1, Algorithm 1).
//! Assignment and shuffling are supplied by the caller, allowing NPU assignment.

/// Paper Table 2: batch knee (rounded to a power of two) and peak EMA step.
pub fn schedule(n: usize, k: usize, epochs: usize, batch: usize) -> (usize, f64) {
    if n == 0 || k == 0 || epochs == 0 {
        return (batch.min(n).max(1), 1.0);
    }
    let (nf, kf, tf) = (n as f64, k as f64, epochs as f64);
    let knee = 0.035 * kf.powf(0.13) * nf.powf(0.88) * tf.powf(0.81)
        / if n > 2_000_000 { 8.0 } else { 1.0 };
    let b = if batch == 0 {
        2f64.powf(knee.log2().round()).max(1.0) as usize
    } else {
        batch
    }
    .min(n)
    .max(1);
    let alpha =
        (0.824 * kf.powf(-0.46) * (b as f64).powf(0.90) * nf.powf(-0.45) * tf.powf(-0.11)).min(1.0);
    (b, alpha)
}

pub fn cosine_step(peak: f64, step: usize, steps: usize) -> f64 {
    if steps == 0 {
        return peak;
    }
    let t = step.min(steps) as f64 / steps as f64;
    peak * (0.1 + 0.45 * (1.0 + (std::f64::consts::PI * t).cos()))
}

/// Decayed counts/sums plus the final epoch's unweighted statistics.
pub struct EMeans {
    dim: usize,
    counts: Vec<f64>,
    sums: Vec<f64>,
    last_counts: Vec<usize>,
    last_sums: Vec<f64>,
}

impl EMeans {
    pub fn new(centroids: &[f32], dim: usize) -> Self {
        assert!(dim > 0 && centroids.len().is_multiple_of(dim));
        let k = centroids.len() / dim;
        Self {
            dim,
            counts: vec![1e-10; k],
            sums: centroids.iter().map(|&x| x as f64 * 1e-10).collect(),
            last_counts: vec![0; k],
            last_sums: vec![0.0; centroids.len()],
        }
    }

    pub fn update(&mut self, rows: &[f32], assignments: &[u32], alpha: f64, last_epoch: bool) {
        assert_eq!(rows.len(), assignments.len() * self.dim);
        let decay = 1.0 - alpha;
        self.counts.iter_mut().for_each(|n| *n *= decay);
        self.sums.iter_mut().for_each(|s| *s *= decay);
        let dim = self.dim;
        if last_epoch {
            for (row, &id) in rows.chunks_exact(dim).zip(assignments) {
                let j = id as usize;
                self.counts[j] += alpha;
                self.last_counts[j] += 1;
                let sum = &mut self.sums[j * dim..(j + 1) * dim];
                let last_sum = &mut self.last_sums[j * dim..(j + 1) * dim];
                for ((s, ls), &x) in sum.iter_mut().zip(last_sum).zip(row) {
                    let xf = x as f64;
                    *s += alpha * xf;
                    *ls += xf;
                }
            }
        } else {
            for (row, &id) in rows.chunks_exact(dim).zip(assignments) {
                let j = id as usize;
                self.counts[j] += alpha;
                let sum = &mut self.sums[j * dim..(j + 1) * dim];
                for (s, &x) in sum.iter_mut().zip(row) {
                    *s += alpha * x as f64;
                }
            }
        }
    }

    /// Appendix H: weighted donor sampling without replacement and BF16-epsilon splits.
    /// `random` returns a uniform value in [0, 1).
    pub fn revive(&mut self, mut random: impl FnMut() -> f64) {
        if self.counts.is_empty() {
            return;
        }
        let threshold = 0.1 * self.counts.iter().sum::<f64>() / self.counts.len() as f64;
        let mut total = 0.0;
        let mut weights: Vec<f64> = self
            .counts
            .iter()
            .map(|&n| {
                if n >= threshold {
                    total += n;
                    n
                } else {
                    0.0
                }
            })
            .collect();
        let dead: Vec<usize> = (0..self.counts.len())
            .filter(|&j| self.counts[j] < threshold)
            .collect();
        for j in dead {
            if total <= 0.0 {
                break;
            } // Tiny datasets can have more dead clusters than donors.
            let mut target = random() * total;
            let Some(donor) = weights
                .iter()
                .position(|&w| {
                    target -= w;
                    target < 0.0
                })
                .or_else(|| weights.iter().rposition(|&w| w > 0.0))
            else {
                break;
            };
            total -= weights[donor];
            weights[donor] = 0.0;
            let half = self.counts[donor] * 0.5;
            let inv_count = 1.0 / self.counts[donor];
            for d in 0..self.dim {
                let c = self.sums[donor * self.dim + d] * inv_count;
                let delta = if d % 2 == 0 {
                    1.0 / 128.0
                } else {
                    -1.0 / 128.0
                };
                self.sums[j * self.dim + d] = c * (1.0 + delta) * half;
                self.sums[donor * self.dim + d] = c * (1.0 - delta) * half;
            }
            self.counts[j] = half;
            self.counts[donor] = half;
            // Final-epoch statistics deliberately keep the recorded assignment IDs.
        }
    }

    pub fn centroids(&self, finalize: bool, spherical: bool) -> Vec<f32> {
        let mut c = Vec::with_capacity(self.sums.len());
        for (j, (sum, last_sum)) in self
            .sums
            .chunks_exact(self.dim)
            .zip(self.last_sums.chunks_exact(self.dim))
            .enumerate()
        {
            if finalize && self.last_counts[j] > 0 {
                let inv = 1.0 / self.last_counts[j] as f64;
                c.extend(last_sum.iter().map(|&s| (s * inv) as f32));
            } else {
                let inv = 1.0 / self.counts[j].max(f64::MIN_POSITIVE);
                c.extend(sum.iter().map(|&s| (s * inv) as f32));
            }
        }
        if spherical {
            for row in c.chunks_exact_mut(self.dim) {
                let norm = row
                    .iter()
                    .map(|&x| (x as f64).powi(2))
                    .sum::<f64>()
                    .sqrt()
                    .max(f64::MIN_POSITIVE);
                let inv_norm = 1.0 / norm;
                row.iter_mut().for_each(|x| *x = (*x as f64 * inv_norm) as f32);
            }
        }
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ema_and_last_epoch_mean() {
        let mut state = EMeans::new(&[100., 200.], 1);
        state.update(&[2., 4.], &[0, 1], 0.5, false);
        state.update(&[6., 8.], &[0, 0], 0.5, true);
        let c = state.centroids(false, false);
        assert!((c[0] - 6.).abs() < 1e-5); // (.5 + 3 + 4) / (.25 + 1)
        assert_eq!(state.centroids(true, false), vec![7., 4.]);
    }
    #[test]
    fn split_conserves_mass_and_sum() {
        let mut state = EMeans::new(&[0., 0., 0., 0.], 2);
        state.update(&[8., 16.], &[0], 0.5, false);
        let mass: f64 = state.counts.iter().sum();
        let sum: f64 = state.sums.iter().sum();
        state.revive(|| 0.5);
        assert!((state.counts.iter().sum::<f64>() - mass).abs() < 1e-8);
        assert!((state.sums.iter().sum::<f64>() - sum).abs() < 1e-8);
        let c = state.centroids(false, false);
        assert!(c[0] < c[2] && c[1] > c[3]);
        assert!(state.centroids(true, true).iter().all(|x| x.is_finite()));
    }
    #[test]
    fn separated_clusters_converge_with_tail_batches() {
        let rows = [-11., -10., -9., 9., 10., 11., 10.];
        let mut c = vec![-11., 9.];
        let mut state = EMeans::new(&c, 1);
        let batches = rows.len().div_ceil(3);
        for epoch in 0..3 {
            for (b, chunk) in rows.chunks(3).enumerate() {
                let ids: Vec<u32> = chunk
                    .iter()
                    .map(|&x| {
                        if (x - c[0]).abs() <= (x - c[1]).abs() {
                            0
                        } else {
                            1
                        }
                    })
                    .collect();
                state.update(
                    chunk,
                    &ids,
                    cosine_step(0.3, epoch * batches + b, 3 * batches),
                    epoch == 2,
                );
                if (epoch * batches + b + 1) % 5 == 0 {
                    state.revive(|| 0.5);
                }
                c = state.centroids(false, false);
            }
        }
        let result = state.centroids(true, false);
        assert_eq!(result, vec![-10., 10.]);
    }

    #[test]
    fn revival_uses_snapshot_of_dead_clusters() {
        let mut state = EMeans::new(&[0., 4., 8.], 1);
        state.counts = vec![0., 0.4, 9.6];
        state.sums = vec![0., 1.6, 76.8];
        state.revive(|| 0.02); // Split the small live donor; it becomes small enough to be dead later.
        assert_eq!(state.counts, vec![0.2, 0.2, 9.6]);
    }

    #[test]
    fn paper_schedule_and_caps() {
        let (b, a) = schedule(262144, 4096, 3, 0);
        assert!(b.is_power_of_two() && b <= 262144 && a > 0.0 && a <= 1.0);
        assert_eq!(schedule(5, 4096, 3, 100).0, 5);
        assert_eq!(cosine_step(a, 0, 100), a);
        assert!((cosine_step(a, 100, 100) - a * 0.1).abs() < 1e-12);
    }
}
