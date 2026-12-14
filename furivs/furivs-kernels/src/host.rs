//! Host-side data preparation, CPU affinity, and buffers for device transfers.

use furiosa_opt_std::prelude::*;
use furivs_core::metric::Metric;
use rayon::prelude::*;

mod affinity;

pub use affinity::{prep_pool, split_cores};

const HUGE: usize = 2 << 20;

/// A zeroed Vec with its fully owned, huge-page-aligned interior advised for THP.
/// Vec allocates and frees with the same Layout; the data pointer need not be huge-page aligned.
pub fn huge_buf(bytes: usize) -> Vec<u8> {
    if bytes == 0 { return Vec::new(); }
    let cap = bytes.checked_add(HUGE).expect("buffer capacity overflow");
    let mut buf = Vec::<u8>::with_capacity(cap);
    let start = buf.as_mut_ptr() as usize;
    let first = start.next_multiple_of(HUGE);
    let end = (start + buf.capacity()) / HUGE * HUGE;
    if end > first {
        // SAFETY: this range lies entirely inside the Vec allocation. Advice precedes first touch.
        unsafe { libc::madvise(first as *mut libc::c_void, end - first, libc::MADV_HUGEPAGE); }
    }
    buf.resize(cap, 0);
    buf.truncate(bytes);
    buf
}

/// An aligned byte view whose backing Vec retains its original allocation and deallocation Layout.
#[derive(Default)]
pub struct HugeBuf {
    storage: Vec<u8>,
    offset: usize,
    len: usize,
    capacity: usize,
}
impl HugeBuf {
    pub fn new(bytes: usize) -> Self {
        if bytes == 0 { return Self::default(); }
        let capacity = bytes.checked_next_multiple_of(HUGE).expect("buffer capacity overflow");
        let total = capacity.checked_add(HUGE).expect("buffer capacity overflow");
        let mut storage = Vec::<u8>::with_capacity(total);
        let start = storage.as_mut_ptr() as usize;
        let aligned = start.next_multiple_of(HUGE);
        let offset = aligned - start;
        // SAFETY: this entire aligned range lies within the exclusively owned allocation. No live
        // contents exist yet; discard previously resident allocator pages before the first THP fault.
        unsafe {
            libc::madvise(aligned as *mut libc::c_void, capacity, libc::MADV_HUGEPAGE);
            libc::madvise(aligned as *mut libc::c_void, capacity, libc::MADV_DONTNEED);
        }
        storage.resize(total, 0);
        Self { storage, offset, len: bytes, capacity }
    }
    pub fn capacity(&self) -> usize { self.capacity }
    pub fn set_len(&mut self, len: usize) {
        assert!(len <= self.capacity);
        self.len = len;
    }
}
impl std::ops::Deref for HugeBuf {
    type Target = [u8];
    fn deref(&self) -> &[u8] { &self.storage[self.offset..self.offset + self.len] }
}
impl std::ops::DerefMut for HugeBuf {
    fn deref_mut(&mut self) -> &mut [u8] { &mut self.storage[self.offset..self.offset + self.len] }
}

/// Padding rows score ~1e30, so they never win a group min.
pub const PAD_NORM: f32 = 1e30;

fn augment_row_into<T: Copy>(
    o: &mut [T],
    r: Option<&[f32]>,
    dim: usize,
    base: bool,
    metric: Metric,
    fill_zero: bool,
    encode: impl Fn(f32) -> T,
    round_f32: impl Fn(f32) -> (T, f32),
) {
    assert!(o.len() >= dim + 4, "augmented row len {} < dim + 4 ({})", o.len(), dim + 4);
    if fill_zero {
        o.fill(encode(0.0));
    }
    let Some(r) = r else {
        if base {
            o[dim] = encode(PAD_NORM);
        }
        return;
    };
    let l2 = metric == Metric::L2;
    if base {
        let n: f32 = if l2 { r.iter().map(|v| v * v).sum() } else { 0.0 };
        let (hi, hi_f32) = round_f32(n);
        o[..dim].iter_mut().zip(r).for_each(|(o, &v)| *o = encode(v));
        o[dim] = hi;
        o[dim + 1] = encode(n - hi_f32);
        o[dim + 2] = encode(1.0);
        o[dim + 3] = encode(1.0);
    } else {
        let scale = if l2 { -2.0 } else { -1.0 };
        let a: f32 = if l2 { r.iter().map(|v| v * v).sum() } else { 2.0 };
        let (hi, hi_f32) = round_f32(a);
        o[..dim].iter_mut().zip(r).for_each(|(o, &v)| *o = encode(scale * v));
        o[dim] = encode(1.0);
        o[dim + 1] = encode(1.0);
        o[dim + 2] = hi;
        o[dim + 3] = encode(a - hi_f32);
    }
}

/// The metric folded into the GEMM, so every score is "smaller is closer" and non-negative. L2: base rows
/// become `[x, hi(|x|^2), lo(|x|^2), 1, 1, 0..]` and queries `[-2q, 1, 1, hi(|q|^2), lo(|q|^2), 0..]`, so
/// `q'.x' = |q - x|^2`. Inner product: `[x, 0, 0, 1, 1, 0..]` and `[-q, 1, 1, 1, 1, 0..]`, so
/// `q'.x' = 2 - q.x` (>= 0 for unit vectors). Both are padded to `o.len()` (>= dim + 4); `None` is a
/// padding row, which scores ~[`PAD_NORM`] through the `1` in the query.
pub fn augment_row(o: &mut [bf16], r: Option<&[f32]>, dim: usize, base: bool, metric: Metric) {
    augment_row_into(o, r, dim, base, metric, true, bf16::from_f32, |v| {
        let hi = bf16::from_f32(v);
        (hi, f32::from(hi))
    });
}

/// [`augment_row`] over consecutive rows, padded to `n_pad` rows of `k`.
pub fn augment(rows: &[f32], dim: usize, n_pad: usize, k: usize, base: bool, metric: Metric) -> Vec<bf16> {
    let mut out = vec![bf16::from_f32(0.0); n_pad * k];
    out.par_chunks_mut(k).enumerate().for_each(|(i, o)| {
        augment_row_into(
            o,
            rows.get(i * dim..(i + 1) * dim),
            dim,
            base,
            metric,
            false,
            bf16::from_f32,
            |v| {
                let hi = bf16::from_f32(v);
                (hi, f32::from(hi))
            },
        );
    });
    out
}

/// [`augment_row`] written as bf16 bit patterns, straight into a staging buffer.
pub fn augment_row_bits(o: &mut [u16], r: Option<&[f32]>, dim: usize, base: bool, metric: Metric) {
    augment_row_into(
        o,
        r,
        dim,
        base,
        metric,
        true,
        |v| half::bf16::from_f32(v).to_bits(),
        |v| {
            let hi = half::bf16::from_f32(v);
            (hi.to_bits(), hi.to_f32())
        },
    );
}

/// PCA projection `x -> x P` onto the top `dp` principal axes (uncentered, so inner products stay
/// comparable: `q.x ~ (q P).(x P)` for the dominant directions).
pub struct Pca {
    /// `dim x dp`, row-major.
    p: Vec<f32>,
    pub dim: usize,
    pub dp: usize,
}

impl Pca {
    /// Axes from the covariance of an evenly strided sample of `sample` rows.
    pub fn fit(base: &furivs_core::dataset::Matrix<f32>, dp: usize, sample: usize) -> Self {
        use faer::{Mat, MatRef, Par, Side};
        let dim = base.dim;
        assert!(
            dim > 0 && base.n > 0 && sample > 0 && dp <= dim,
            "invalid PCA dimensions (n={}, dim={dim}, dp={dp}, sample={sample})",
            base.n
        );
        let step = (base.n / sample).max(1);
        let rows: Vec<usize> = (0..base.n).step_by(step).collect();
        let n = rows.len();
        let sum = rows
            .par_iter()
            .fold(
                || vec![0f64; dim],
                |mut acc, &r| {
                    acc.iter_mut()
                        .zip(base.row(r))
                        .for_each(|(m, &v)| *m += v as f64);
                    acc
                },
            )
            .reduce(
                || vec![0f64; dim],
                |mut a, b| {
                    a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                    a
                },
            );
        let mean: Vec<f32> = sum.iter().map(|m| (m / n as f64) as f32).collect();
        let mut s = vec![0f32; n * dim];
        s.par_chunks_mut(dim).zip(&rows).for_each(|(o, &r)| o.iter_mut().zip(base.row(r).iter().zip(&mean)).for_each(|(o, (&v, &m))| *o = v - m));
        let s = MatRef::from_row_major_slice(&s, n, dim);
        let mut cov = Mat::<f32>::zeros(dim, dim);
        faer::linalg::matmul::matmul(cov.as_mut(), faer::Accum::Replace, s.transpose(), s, 1.0 / n as f32, Par::rayon(0));
        let eig = cov.self_adjoint_eigen(Side::Lower).expect("covariance eigendecomposition");
        // Eigenvalues ascend: the last `dp` columns are the principal axes.
        let u = eig.U();
        let mut p = vec![0f32; dim * dp];
        for d in 0..dim {
            for k in 0..dp {
                p[d * dp + k] = u[(d, dim - 1 - k)];
            }
        }
        Self { p, dim, dp }
    }

    /// The `dim x dp` projection, row-major.
    pub fn axes(&self) -> &[f32] {
        &self.p
    }

    pub fn from_axes(p: Vec<f32>, dim: usize, dp: usize) -> Self {
        assert!(dim > 0 && dp <= dim && p.len() == dim * dp);
        Self { p, dim, dp }
    }

    /// Rows (`len / dim` of them) projected, row-major `n x dp`.
    pub fn project(&self, rows: &[f32]) -> Vec<f32> {
        use faer::{MatMut, MatRef, Par};
        assert!(
            self.dim > 0 && rows.len() % self.dim == 0,
            "rows of {} floats aren't rows of {}",
            rows.len(),
            self.dim
        );
        if rows.is_empty() {
            return Vec::new();
        }
        let n = rows.len() / self.dim;
        let mut out = vec![0f32; n * self.dp];
        let x = MatRef::from_row_major_slice(rows, n, self.dim);
        let p = MatRef::from_row_major_slice(&self.p, self.dim, self.dp);
        let o = MatMut::from_row_major_slice_mut(&mut out, n, self.dp);
        faer::linalg::matmul::matmul(o, faer::Accum::Replace, x, p, 1.0, Par::rayon(0));
        out
    }
}

/// Device spans of profiled launches (`FURIOSA_OPT_PROFILE=info`): the runtime reports each span of a
/// launch as a `span::npu` tracing span with its cycle window, per cluster.
pub mod profile {
    use std::sync::Mutex;
    use tracing::field::{Field, Visit};
    use tracing_subscriber::layer::{Context, SubscriberExt};

    #[derive(Clone, Debug, Default)]
    pub struct Span {
        pub name: String,
        pub cluster: u64,
        pub begin: u64,
        pub end: u64,
        /// The span's other fields, `name=value` separated by spaces.
        pub fields: String,
    }

    static SPANS: Mutex<Vec<Span>> = Mutex::new(Vec::new());

    struct Collect;

    impl Visit for Span {
        fn record_str(&mut self, f: &Field, v: &str) {
            if f.name() == "name" {
                self.name = v.to_owned();
            } else {
                self.fields += &format!("{}={v} ", f.name());
            }
        }
        fn record_u64(&mut self, f: &Field, v: u64) {
            match f.name() {
                "tid" => self.cluster = v,
                "begin_cycle" => self.begin = v,
                "end_cycle" => self.end = v,
                n => self.fields += &format!("{n}={v} "),
            }
        }
        fn record_i64(&mut self, f: &Field, v: i64) {
            self.record_u64(f, v as u64);
        }
        fn record_debug(&mut self, f: &Field, v: &dyn std::fmt::Debug) {
            if f.name() == "name" {
                self.name = format!("{v:?}").trim_matches('"').to_owned();
            } else {
                self.fields += &format!("{}={v:?} ", f.name());
            }
        }
    }

    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Collect {
        fn on_new_span(&self, attrs: &tracing::span::Attributes<'_>, _: &tracing::span::Id, _: Context<'_, S>) {
            if attrs.metadata().target() == "span::npu" {
                let mut s = Span::default();
                attrs.record(&mut s);
                SPANS.lock().unwrap_or_else(|e| e.into_inner()).push(s);
            }
        }
    }

    /// Installs the collector when `FURIOSA_OPT_PROFILE` is set; returns whether it did.
    pub fn init() -> bool {
        if std::env::var("FURIOSA_OPT_PROFILE").is_err() {
            return false;
        }
        tracing::subscriber::set_global_default(tracing_subscriber::registry().with(Collect)).is_ok()
    }

    /// The spans recorded since the last call.
    pub fn take() -> Vec<Span> {
        std::mem::take(&mut *SPANS.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// Cycles from the first span's start to the last span's end on the slowest cluster.
    pub fn makespan(spans: &[Span]) -> u64 {
        let mut by: std::collections::BTreeMap<u64, (u64, u64)> = Default::default();
        for s in spans {
            let e = by.entry(s.cluster).or_insert((u64::MAX, 0));
            *e = (e.0.min(s.begin), e.1.max(s.end));
        }
        by.values().map(|&(b, e)| e.saturating_sub(b)).max().unwrap_or(0)
    }

    /// Prints the `top` longest spans (summed by name) of `spans`, with the makespan.
    pub fn report(what: &str, spans: &[Span], top: usize) {
        if spans.is_empty() {
            return;
        }
        let mut by: std::collections::HashMap<&str, (u64, usize)> = Default::default();
        for s in spans.iter().filter(|s| s.cluster == spans[0].cluster) {
            let e = by.entry(&s.name).or_default();
            e.0 += s.end.saturating_sub(s.begin);
            e.1 += 1;
        }
        let mut v: Vec<_> = by.into_iter().collect();
        v.sort_by_key(|e| std::cmp::Reverse(e.1 .0));
        eprintln!("    {what}: makespan {} cycles, {} spans", makespan(spans), spans.len());
        for (n, (c, k)) in v.into_iter().take(top) {
            eprintln!("      {c:>10} cycles  x{k:<5} {n}");
        }
    }
}

/// Process CPU time in seconds (user and system).
pub fn cpu_seconds() -> f64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: getrusage initializes the supplied structure on success.
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } != 0 { return 0.0; }
    let usage = unsafe { usage.assume_init() };
    (usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) as f64
        + (usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) as f64 * 1e-6
}

/// Accumulated user/system CPU seconds grouped by thread name.
pub fn thread_cpu() -> std::collections::HashMap<String, f64> {
    let mut out = std::collections::HashMap::new();
    let ticks = unsafe { libc::sysconf(libc::_SC_CLK_TCK) } as f64;
    if ticks <= 0.0 { return out; }
    let Ok(tasks) = std::fs::read_dir("/proc/self/task") else { return out };
    for task in tasks.flatten() {
        let Ok(stat) = std::fs::read_to_string(task.path().join("stat")) else { continue };
        let (Some(start), Some(end)) = (stat.find('('), stat.rfind(')')) else { continue };
        let fields: Vec<_> = stat[end + 1..].split_whitespace().collect();
        if let (Some(user), Some(system)) = (fields.get(11).and_then(|s| s.parse::<u64>().ok()), fields.get(12).and_then(|s| s.parse::<u64>().ok())) {
            *out.entry(stat[start + 1..end].to_owned()).or_default() += (user + system) as f64 / ticks;
        }
    }
    out
}

/// Sample the RNGD board's hwmon power sensor during a benchmark.
pub mod power {
    use std::{path::PathBuf, sync::{Arc, atomic::{AtomicBool, Ordering}}, thread::JoinHandle, time::Instant};
    pub struct Sampler {
        stop: Arc<AtomicBool>,
        worker: Option<JoinHandle<Vec<(f64, f64)>>>,
    }
    pub fn start() -> Option<Sampler> {
        // Match the device opened by the runtime; other RNGDs can be busy with other jobs.
        let chip = std::fs::read_dir("/proc/self/fd").ok()?.flatten().find_map(|entry| {
            let path = std::fs::read_link(entry.path()).ok()?;
            let name = path.file_name()?.to_str()?;
            name.strip_prefix("npu").and_then(|s| s.strip_suffix("bar4")).and_then(|s| s.parse::<usize>().ok())
        })?;
        let paths = std::fs::read_dir("/sys/class/hwmon").ok()?;
        let sensor: PathBuf = paths.flatten().find_map(|entry| {
            let name = std::fs::read_to_string(entry.path().join("name")).ok()?;
            if name.trim() != format!("rngd{chip}") { return None; }
            let path = entry.path().join("power1_average");
            path.exists().then_some(path)
        })?;
        let stop = Arc::new(AtomicBool::new(false));
        let done = stop.clone();
        let worker = std::thread::spawn(move || {
            let start = Instant::now();
            let mut samples = Vec::new();
            while !done.load(Ordering::Relaxed) {
                if let Some(watts) = std::fs::read_to_string(&sensor).ok().and_then(|s| s.trim().parse::<f64>().ok()) {
                    samples.push((start.elapsed().as_secs_f64(), watts * 1e-6));
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            samples
        });
        Some(Sampler { stop, worker: Some(worker) })
    }
    impl Sampler {
        pub fn stop(mut self, warmup: f64) -> Option<f64> {
            self.stop.store(true, Ordering::Relaxed);
            let samples = self.worker.take()?.join().ok()?;
            let values: Vec<_> = samples.into_iter().filter(|(t, _)| *t >= warmup).map(|(_, w)| w).collect();
            (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
        }
    }
    impl Drop for Sampler {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(worker) = self.worker.take() {
                let _ = worker.join();
            }
        }
    }
}

#[cfg(test)]
mod buffer_tests {
    #[test]
    fn aligned_buffer_keeps_ownership_and_zeroed_capacity() {
        for len in [0, 3, super::HUGE + 17] {
            let mut buf = super::HugeBuf::new(len);
            assert_eq!(buf.len(), len);
            if len > 0 {
                assert_eq!(buf.as_ptr() as usize % super::HUGE, 0);
                buf.fill(7);
                buf.set_len(buf.capacity());
                assert!(buf[..len].iter().all(|&v| v == 7));
                assert!(buf[len..].iter().all(|&v| v == 0));
            }
        }
    }
    #[test]
    fn huge_buffer_handles_zero_and_normal_vec_lifecycle() {
        for len in [0, 3, super::HUGE + 17] {
            let mut buf = super::huge_buf(len);
            assert_eq!(buf.len(), len);
            assert!(buf.iter().all(|&v| v == 0));
            buf.resize(len + 128, 7);
            assert_eq!(&buf[len..], &[7; 128]);
            buf.shrink_to_fit();
        }
    }
}
