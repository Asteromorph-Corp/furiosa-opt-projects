//! IVF index on RNGD: selectable centroid training, quantized list scans with on-device top-k, coarse probe
//! on the device (on the host for tiny batches), exact f32 rerank on the host.
//!
//! [`Index`] selects tuned kernel shapes from the vector dimension and row count.
//! Shorter vectors are zero-padded on the device.
//!
//! ```ignore
//! let index = Index::build(&base, Metric::L2, &Params::default()).await?;
//! let hits = index.search(&queries, 10, 32).await?; // per query: ids and distances, nearest first
//! index.save("sift.ivf")?;
//! ```

pub(crate) mod device;
mod engine;
mod profiles;
mod shape;
use profiles::Profile;
mod positions;
mod server;
mod splitk;
pub(crate) mod tiled;
pub use server::Server;

use furivs_core::dataset::Matrix;
use furivs_core::metric::Metric;
use furivs_core::topk::Neighbor;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;

/// Coarse centroid trainer; search and index file formats are shared.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Clustering {
    #[default]
    KMeans,
    EMeans,
}

impl std::str::FromStr for Clustering {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "kmeans" => Ok(Self::KMeans),
            "emeans" => Ok(Self::EMeans),
            _ => Err(format!(
                "unknown clustering {value:?}; expected kmeans or emeans"
            )),
        }
    }
}

/// Build and search settings.
#[derive(Clone, Debug)]
pub struct Params {
    /// Number of coarse lists, independent of compiled device tile sizes.
    pub nlist: usize,
    pub clustering: Clustering,
    /// E-means passes over the training sample (independent of Lloyd `iters`).
    pub emeans_epochs: usize,
    /// Compute e-means sums/counts and EMA on RNGD. False selects the host reference.
    pub emeans_device: bool,
    /// E-means update batch size; 0 uses the paper's scaling law.
    pub emeans_batch: usize,
    /// k-means sample rows and Lloyd iterations.
    pub train: usize,
    pub iters: usize,
    pub seed: u64,
    /// Quantile of `|x - mean|` mapped to the edge of the code range (rarer outliers clip): 8-bit and 4-bit
    /// (`e2m1`) families.
    pub clip: f64,
    pub clip4: f64,
    /// Candidate rows reranked exactly per query (at least `k`).
    pub rerank: usize,
    /// Rerank on the device (families with a rerank kernel; pipelined searches): the host picks each query's
    /// candidates, RNGD computes their distances from a bf16 copy of the vectors. Off after an insert or delete
    /// until `compact` or a reload.
    pub device_rerank: bool,
    /// Rerank from a bf16 copy of the vectors (half the host memory traffic; distances to ~3 significant digits)
    /// instead of the f32 originals.
    pub rerank_bf16: bool,
    /// Queries per device batch; a search over more queries pipelines batches. 0: the family's largest.
    pub batch: usize,
    /// Spare rows per list, as a fraction of its length, for later inserts (each costs scan time like a
    /// filled row); applied at build and [`Index::compact`].
    pub reserve: f64,
    /// Batches probed this far ahead of the scan in a pipelined search; 0: by family (3 for `Sift`, `SiftHuge`, and
    /// `GistHuge`, whose routes otherwise finish after the scan reaches them, else 2).
    pub ahead: usize,
    /// Largest batch whose coarse probe runs on the host; 0: by dimension (16 up to 128 dimensions, else 4,
    /// where the host GEMM stops beating the device's probe and its transfers).
    pub host_coarse: usize,
    /// Automatically compact after [`Index::insert`] once at least this many compactable (in-range) vectors
    /// accumulate in the host overflow; 0 disables auto-compaction.
    pub auto_compact_overflow: usize,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            nlist: 4096,
            clustering: Clustering::KMeans,
            emeans_epochs: 3,
            emeans_device: true,
            emeans_batch: 0,
            train: 256 * 1024,
            iters: 10,
            seed: 42,
            clip: 0.999,
            clip4: 0.99,
            rerank: 20,
            device_rerank: false,
            rerank_bf16: false,
            batch: 0,
            reserve: 0.0,
            ahead: 0,
            host_coarse: 0,
            auto_compact_overflow: 0,
        }
    }
}

/// One batch of a streamed search: queries `range` of `rows` (row-major, original vectors), and where its
/// results go (called on a pool thread once the batch is reranked).
pub(crate) struct Job {
    pub rows: Arc<Vec<f32>>,
    pub range: std::ops::Range<usize>,
    pub k: usize,
    pub nprobe: usize,
    pub allow: Option<Filter>,
    pub done: Box<dyn FnOnce(Vec<Vec<Neighbor>>) + Send>,
}

/// The ids a filtered search may return: bit `id` of a bitset (ids past its end are excluded).
#[derive(Clone)]
pub struct Filter(pub Arc<Vec<u64>>);

impl Filter {
    /// Allows exactly `ids`.
    pub fn from_ids(ids: impl IntoIterator<Item = u32>) -> Self {
        let mut bits = Vec::new();
        for id in ids {
            let w = id as usize / 64;
            if bits.len() <= w {
                bits.resize(w + 1, 0u64);
            }
            bits[w] |= 1 << (id % 64);
        }
        Self(Arc::new(bits))
    }

    pub fn allows(&self, id: u32) -> bool {
        self.0
            .get(id as usize / 64)
            .is_some_and(|w| w >> (id % 64) & 1 == 1)
    }
}

pub(crate) enum Next {
    Job(Job),
    /// The stream is over; the pipeline drains.
    End,
}

/// Where a streamed search takes its batches: `wait` is true when the pipeline has nothing in flight.
pub(crate) trait Source {
    fn next(&mut self, wait: bool) -> impl std::future::Future<Output = Next>;
}

/// Where the time went, accumulated across searches until [`Index::take_stats`]. Times in seconds.
#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// Build: k-means, then everything.
    pub build: [f64; 2],
    /// Device batches searched and the scan units they ran.
    pub batches: usize,
    pub units: usize,
    /// Per batch: from its start (a pipelined batch: its probe) to its results.
    pub latency: Vec<f64>,
    /// Host jobs summed over batches: probe merge, routing, rerank.
    pub host: [f64; 3],
    /// Rerank core time summed over threads: candidate selection, exact distances.
    pub rerank_core: [f64; 2],
    /// List scan: uploads, kernels, readbacks.
    pub scan: [f64; 3],
    /// Device loop of pipelined searches: query uploads (scan table and coarse inputs), coarse probe, wait for
    /// routing, scan, wait for encoding.
    pub device: [f64; 5],
    /// Unpipelined searches: table upload, coarse input upload, coarse probe, probe + route, scan, rerank.
    pub call: [f64; 6],
}

impl Stats {
    /// Adds `o`'s times and counts (build times are kept).
    pub fn merge(&mut self, o: Stats) {
        self.batches += o.batches;
        self.units += o.units;
        self.latency.extend(o.latency);
        let pairs = self
            .host
            .iter_mut()
            .zip(o.host)
            .chain(self.rerank_core.iter_mut().zip(o.rerank_core));
        let pairs = pairs
            .chain(self.scan.iter_mut().zip(o.scan))
            .chain(self.device.iter_mut().zip(o.device));
        for (a, b) in pairs.chain(self.call.iter_mut().zip(o.call)) {
            *a += b;
        }
    }
}

/// Index file magic. Version 2 added the insert overflow; version 3 adds the logical list count.
const MAGIC: &[u8; 7] = b"FURIVS\0";
const VERSION: u8 = 3;

macro_rules! families {
    ($($variant:ident => $m:ident, $legacy:literal);* $(;)?) => {
        /// Kernel family of an [`Index`].
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Family {
            $($variant,)*
            SplitKF4,
        }

        impl Family {
            pub const ALL: &[Family] = &[$(Family::$variant,)* Family::SplitKF4];

            pub fn name(self) -> &'static str {
                match self {
                    $(Family::$variant => stringify!($m),)*
                    Family::SplitKF4 => "splitk_f4",
                }
            }

            pub fn from_name(name: &str) -> Option<Self> {
                match name {
                    $(stringify!($m) | $legacy => Some(Self::$variant),)*
                    "splitk_f4" | "splitk" => Some(Self::SplitKF4),
                    _ => None,
                }
            }

            fn file_name(self) -> &'static str {
                match self {
                    $(Self::$variant => $legacy,)*
                    Self::SplitKF4 => "splitk_f4",
                }
            }

            /// Largest vector dimension the family takes.
            pub fn max_dim(self) -> usize {
                match self {
                    $(Family::$variant => profiles::$m::Spec::MAX_DIM,)*
                    Family::SplitKF4 => usize::MAX,
                }
            }

            /// Largest device batch (queries per scan); batches of up to 64 run on smaller shapes.
            pub fn max_batch(self) -> usize {
                match self {
                    $(Family::$variant => profiles::$m::Spec::MAX_BATCH,)*
                    Family::SplitKF4 => splitk::MAX_BATCH,
                }
            }
        }

        /// An IVF index on one RNGD device.
        enum Inner {
            $($variant(Box<engine::Engine<profiles::$m::Spec>>),)*
            SplitK(Box<splitk::SplitKIndex>),
        }

        pub struct Index(Inner);

        impl Index {
            pub async fn build_with(family: Family, base: &Matrix<f32>, metric: Metric, params: &Params) -> eyre::Result<Self> {
                Ok(Self(match family {
                    $(Family::$variant => Inner::$variant(Box::new(engine::Engine::<profiles::$m::Spec>::build(base, metric, params).await?)),)*
                    Family::SplitKF4 => Inner::SplitK(Box::new(splitk::SplitKIndex::build(base, metric, params).await?)),
                }))
            }

            async fn load_body(family: Family, r: &mut IndexReader, params: &Params, version: u8) -> eyre::Result<Self> {
                Ok(Self(match family {
                    $(Family::$variant => Inner::$variant(Box::new(engine::Engine::<profiles::$m::Spec>::load(r, params, version).await?)),)*
                    Family::SplitKF4 => Inner::SplitK(Box::new(splitk::SplitKIndex::load(r, params, version).await?)),
                }))
            }

            fn save_body(&self, w: &mut impl Write) -> eyre::Result<()> {
                match &self.0 {
                    $(Inner::$variant(i) => i.save(w),)*
                    Inner::SplitK(i) => i.save(w),
                }
            }

            /// The `k` nearest of each query (`queries` is row-major, `dim` per row) among the lists of its
            /// `nprobe` nearest centroids, nearest first.
            pub async fn search(&mut self, queries: &[f32], k: usize, nprobe: usize) -> eyre::Result<Vec<Vec<Neighbor>>> {
                match &mut self.0 {
                    $(Inner::$variant(i) => i.search(queries, k, nprobe).await,)*
                    Inner::SplitK(i) => i.search(queries, k, nprobe).await,
                }
            }

            /// Searches only allowed IDs, adapting the probe count to selectivity.
            /// Small allowed sets and underfilled results use exact distances.
            pub async fn search_filtered(&mut self, queries: Arc<Vec<f32>>, k: usize, nprobe: usize, allow: Filter) -> eyre::Result<Vec<Vec<Neighbor>>> {
                match &mut self.0 {
                    $(Inner::$variant(i) => i.search_filtered(queries, k, nprobe, Some(allow)).await,)*
                    Inner::SplitK(i) => i.search_filtered(queries, k, nprobe, Some(allow)).await,
                }
            }

            /// [`Self::search`] without copying the queries for a pipelined search.
            pub async fn search_shared(&mut self, queries: Arc<Vec<f32>>, k: usize, nprobe: usize) -> eyre::Result<Vec<Vec<Neighbor>>> {
                match &mut self.0 {
                    $(Inner::$variant(i) => i.search_shared(queries, k, nprobe).await,)*
                    Inner::SplitK(i) => i.search_shared(queries, k, nprobe).await,
                }
            }

            pub fn family(&self) -> Family {
                match &self.0 {
                    $(Inner::$variant(_) => Family::$variant,)*
                    Inner::SplitK(_) => Family::SplitKF4,
                }
            }

            pub fn dim(&self) -> usize {
                match &self.0 {
                    $(Inner::$variant(i) => i.dim(),)*
                    Inner::SplitK(i) => i.dim(),
                }
            }

            /// Adds vectors (row-major) and returns their ids; see the family's `Index::insert`.
            pub async fn insert(&mut self, vectors: &[f32]) -> eyre::Result<Vec<u32>> {
                match &mut self.0 {
                    $(Inner::$variant(i) => i.insert(vectors).await,)*
                    Inner::SplitK(i) => i.insert(vectors).await,
                }
            }

            /// Removes vectors by id; returns how many were removed.
            pub async fn delete(&mut self, ids: &[u32]) -> eyre::Result<usize> {
                match &mut self.0 {
                    $(Inner::$variant(i) => i.delete(ids).await,)*
                    Inner::SplitK(i) => i.delete(ids).await,
                }
            }

            /// Reclaims deleted rows and moves the overflow into lists under the current centroids.
            /// Replaces storage only after all uploads and warm-up succeed.
            pub async fn compact(&mut self) -> eyre::Result<()> {
                match &mut self.0 {
                    $(Inner::$variant(i) => i.compact().await,)*
                    Inner::SplitK(i) => i.compact().await,
                }
            }

            /// Retrains on live vectors and commits a complete replacement, preserving external IDs.
            pub async fn rebuild(&mut self, params: &Params) -> eyre::Result<()> {
                match &mut self.0 {
                    $(Inner::$variant(i) => i.rebuild(params).await,)*
                    Inner::SplitK(i) => i.rebuild(params).await,
                }
            }

            pub fn params(&self) -> &Params {
                match &self.0 {
                    $(Inner::$variant(i) => i.params(),)*
                    Inner::SplitK(i) => i.params(),
                }
            }

            pub fn nlist(&self) -> usize { self.params().nlist }

            /// Block rows on the device that differ from the layout (a consistency check; reads every shard back).
            pub async fn verify_device(&mut self) -> eyre::Result<usize> {
                match &mut self.0 {
                    $(Inner::$variant(i) => i.verify_device().await,)*
                    Inner::SplitK(i) => i.verify_device().await,
                }
            }

            /// Inserted vectors searched on the host because their list had no free row.
            pub fn overflow_len(&self) -> usize {
                match &self.0 {
                    $(Inner::$variant(i) => i.overflow_len(),)*
                    Inner::SplitK(i) => i.overflow_len(),
                }
            }

            /// Live vectors indexed.
            pub fn len(&self) -> usize {
                match &self.0 {
                    $(Inner::$variant(i) => i.len(),)*
                    Inner::SplitK(i) => i.len(),
                }
            }

            pub fn is_empty(&self) -> bool {
                self.len() == 0
            }

            pub fn metric(&self) -> Metric {
                match &self.0 {
                    $(Inner::$variant(i) => i.metric(),)*
                    Inner::SplitK(i) => i.metric(),
                }
            }

            pub fn take_stats(&mut self) -> Stats {
                match &mut self.0 {
                    $(Inner::$variant(i) => i.take_stats(),)*
                    Inner::SplitK(i) => i.take_stats(),
                }
            }
        }
    };
}

families! {
    D128Q4096 => d128_q4096, "sift";
    D128Q8192 => d128_q8192, "sift_huge";
    D124Q4096Large => d124_q4096_large, "deep";
    D768Q1024 => d768_q1024, "cohere";
    D960Q1024 => d960_q1024, "gist";
    D960Q4096 => d960_q4096, "gist_big";
    D1536Q1024 => d1536_q1024, "openai";
    Pca384Q1024 => pca384_q1024, "openai_pca";
    D1536Q1024F4 => d1536_q1024_f4, "openai_q4";
    D1536Q4096 => d1536_q4096, "openai_big";
    D960Q1024F4 => d960_q1024_f4, "gist_q4";
    D960Q8192 => d960_q8192, "gist_huge";
    D3072Q1024Q4 => d3072_q1024_q4, "openai3072";
    D4096Q1024Q4 => d4096_q1024_q4, "embed4096";
}

impl Index {
    /// Builds on the family [`Family::pick`] chooses for `base`.
    pub async fn build(base: &Matrix<f32>, metric: Metric, params: &Params) -> eyre::Result<Self> {
        Self::build_with(Family::pick(base.dim, base.n)?, base, metric, params).await
    }

    /// Opens an index written by [`Index::save`] and uploads it to a device. `params` sets the
    /// search settings (build settings are ignored).
    pub async fn load(path: impl AsRef<Path>, params: &Params) -> eyre::Result<Self> {
        let mut r = IndexReader::new(std::fs::File::open(path)?)?;
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        let version = magic[7];
        eyre::ensure!(
            &magic[..7] == MAGIC && (1..=VERSION).contains(&version),
            "not a furivs index (or a newer format)"
        );
        let name = String::from_utf8(get_limit::<u8>(&mut r, 64)?)?;
        let family =
            Family::from_name(&name).ok_or_else(|| eyre::eyre!("unknown kernel family {name}"))?;
        Self::load_body(family, &mut r, params, version).await
    }

    pub fn save(&self, path: impl AsRef<Path>) -> eyre::Result<()> {
        atomic_write(path.as_ref(), |w| {
            w.write_all(MAGIC)?;
            w.write_all(&[VERSION])?;
            put(w, self.family().file_name().as_bytes())?;
            self.save_body(w)
        })
    }
}

#[allow(non_upper_case_globals)]
impl Family {
    pub const Sift: Self = Self::D128Q4096;
    pub const SiftHuge: Self = Self::D128Q8192;
    pub const Deep: Self = Self::D124Q4096Large;
    pub const Cohere: Self = Self::D768Q1024;
    pub const Gist: Self = Self::D960Q1024;
    pub const GistBig: Self = Self::D960Q4096;
    pub const Openai: Self = Self::D1536Q1024;
    pub const OpenaiPca: Self = Self::Pca384Q1024;
    pub const OpenaiQ4: Self = Self::D1536Q1024F4;
    pub const OpenaiBig: Self = Self::D1536Q4096;
    pub const GistQ4: Self = Self::D960Q1024F4;
    pub const GistHuge: Self = Self::D960Q8192;
    pub const Openai3072: Self = Self::D3072Q1024Q4;
    pub const Embed4096: Self = Self::D4096Q1024Q4;
    pub const SplitK: Self = Self::SplitKF4;
}

impl Family {
    /// Picks the default family for `n` vectors of `dim` dimensions, balancing throughput and recall.
    /// Uses Split-K above 4096 dimensions.
    pub fn pick(dim: usize, n: usize) -> eyre::Result<Self> {
        Ok(match dim {
            0 => eyre::bail!("empty vectors"),
            d if d <= Family::D124Q4096Large.max_dim() && n > 4 << 20 => Family::D124Q4096Large,
            d if d <= Family::D128Q4096.max_dim() => Family::D128Q4096,
            d if d <= Family::D768Q1024.max_dim() => Family::D768Q1024,
            d if d <= Family::D960Q8192.max_dim() => Family::D960Q8192,
            d if d <= Family::D1536Q1024F4.max_dim() => Family::D1536Q1024F4,
            d if d <= Family::D3072Q1024Q4.max_dim() => Family::D3072Q1024Q4,
            d if d <= Family::D4096Q1024Q4.max_dim() => Family::D4096Q1024Q4,
            _ => Family::SplitKF4,
        })
    }
}

/// Writes a length-prefixed little-endian array.
fn put<T: bytemuck::Pod>(w: &mut impl Write, v: &[T]) -> eyre::Result<()> {
    w.write_all(&(v.len() as u64).to_le_bytes())?;
    Ok(w.write_all(bytemuck::cast_slice(v))?)
}

/// Tracks bytes returned to the parser, including buffered reads.
struct IndexReader {
    inner: std::io::BufReader<std::fs::File>,
    remaining: u64,
}
impl IndexReader {
    fn new(file: std::fs::File) -> eyre::Result<Self> {
        let size = file.metadata()?.len();
        Ok(Self {
            inner: std::io::BufReader::with_capacity(1 << 22, file),
            remaining: size,
        })
    }
}
impl Read for IndexReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let limit = buf
            .len()
            .min(self.remaining.try_into().unwrap_or(usize::MAX));
        let n = self.inner.read(&mut buf[..limit])?;
        self.remaining -= n as u64;
        Ok(n)
    }
}
fn get<T: bytemuck::Pod>(r: &mut IndexReader) -> eyre::Result<Vec<T>> {
    get_limit(r, usize::MAX)
}
fn get_limit<T: bytemuck::Pod>(r: &mut IndexReader, limit: usize) -> eyre::Result<Vec<T>> {
    let mut n = [0u8; 8];
    r.read_exact(&mut n)?;
    let n = usize::try_from(u64::from_le_bytes(n))?;
    let bytes = n
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| eyre::eyre!("array length overflow"))?;
    eyre::ensure!(
        n <= limit && bytes as u64 <= r.remaining,
        "invalid index array length {n}"
    );
    // Grow in bounded chunks: a truncated or concurrently shortened file cannot force a
    // length-prefix-sized allocation. try_reserve propagates allocation errors.
    let mut out = Vec::new();
    let chunk = (65536 / std::mem::size_of::<T>()).max(1);
    while out.len() < n {
        let count = chunk.min(n - out.len());
        out.try_reserve(count)?;
        let start = out.len();
        out.resize(start + count, T::zeroed());
        r.read_exact(bytemuck::cast_slice_mut(&mut out[start..]))?;
    }
    Ok(out)
}
fn get_exact<T: bytemuck::Pod>(r: &mut IndexReader, len: usize) -> eyre::Result<Vec<T>> {
    let out = get_limit(r, len)?;
    eyre::ensure!(
        out.len() == len,
        "expected index array of {len} elements, got {}",
        out.len()
    );
    Ok(out)
}

/// The old bytes are retained until a batch commits. A failed write may have changed either buffer.
struct RowChange {
    row: usize,
    before: Vec<u8>,
    before_norm: i32,
    after: Vec<u8>,
    after_norm: i32,
}
fn apply_updates(
    changes: &[RowChange],
    mut write: impl FnMut(usize, &[u8], i32) -> eyre::Result<()>,
) -> Result<(), (eyre::Report, bool)> {
    for (i, change) in changes.iter().enumerate() {
        if let Err(error) = write(change.row, &change.after, change.after_norm) {
            let mut restored = true;
            for old in changes[..=i].iter().rev() {
                if write(old.row, &old.before, old.before_norm).is_err() {
                    restored = false;
                }
            }
            return Err((error, restored));
        }
    }
    Ok(())
}

/// Write beside the destination, then replace it only after successful serialization and flush.
fn atomic_write(
    path: &Path,
    write: impl FnOnce(&mut std::io::BufWriter<std::fs::File>) -> eyre::Result<()>,
) -> eyre::Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    struct Cleanup(Option<std::path::PathBuf>);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            if let Some(p) = &self.0 {
                let _ = std::fs::remove_file(p);
            }
        }
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let name = path
        .file_name()
        .ok_or_else(|| eyre::eyre!("index path needs a file name"))?;
    let (temp, file) = (0..32)
        .find_map(|_| {
            let mut tmp = std::ffi::OsString::from(".");
            tmp.push(name);
            tmp.push(format!(
                ".{}.{}.tmp",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let temp = parent.join(tmp);
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temp)
            {
                Ok(f) => Some(Ok((temp, f))),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => None,
                Err(e) => Some(Err(e)),
            }
        })
        .ok_or_else(|| eyre::eyre!("could not create index temporary file"))??;
    let mut cleanup = Cleanup(Some(temp));
    let mut w = std::io::BufWriter::with_capacity(1 << 22, file);
    write(&mut w)?;
    w.flush()?;
    w.get_ref().sync_all()?;
    std::fs::rename(cleanup.0.as_ref().unwrap(), path)?;
    cleanup.0 = None;
    Ok(())
}

#[cfg(test)]
mod safety_tests {
    use super::*;
    fn path() -> std::path::PathBuf {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        std::env::temp_dir().join(format!(
            "furivs-safety-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ))
    }
    #[test]
    fn failed_save_preserves_previous_file() -> eyre::Result<()> {
        let p = path();
        std::fs::write(&p, b"previous index")?;
        assert!(
            atomic_write(&p, |w| {
                w.write_all(b"partial replacement")?;
                eyre::bail!("injected write error")
            })
            .is_err()
        );
        assert_eq!(std::fs::read(&p)?, b"previous index");
        atomic_write(&p, |w| Ok(w.write_all(b"replacement")?))?;
        assert_eq!(std::fs::read(&p)?, b"replacement");
        std::fs::remove_file(p)?;
        Ok(())
    }
    #[test]
    fn corrupt_coarse_centroid_range_is_rejected_before_device_open() -> eyre::Result<()> {
        let p = path();
        let mut w = std::fs::File::create(&p)?;
        w.write_all(b"FURIVS\0\x02")?;
        put(&mut w, b"gist_huge")?;
        put(&mut w, &[0u32, 32, 0])?;
        put(&mut w, &[0f32; 32])?;
        put(&mut w, &[1f32])?;
        put(&mut w, &[0u32])?;
        put(&mut w, &vec![f32::MAX; 4096 * 32])?;
        put::<u32>(&mut w, &[])?;
        put(&mut w, &[0u32; 8192])?;
        put::<f32>(&mut w, &[])?;
        put::<u32>(&mut w, &[])?;
        put::<f32>(&mut w, &[])?;
        drop(w);
        let mut r = IndexReader::new(std::fs::File::open(&p)?)?;
        let mut magic = [0; 8];
        r.read_exact(&mut magic)?;
        assert_eq!(get::<u8>(&mut r)?, b"gist_huge");
        let rt = tokio::runtime::Builder::new_current_thread().build()?;
        // Exercise the affected family directly, avoiding codegen of every device family in this CPU test.
        let error = rt
            .block_on(engine::Engine::<profiles::d960_q8192::Spec>::load(
                &mut r,
                &Params::default(),
                magic[7],
            ))
            .err()
            .expect("corrupt centroids accepted");
        assert!(
            error.to_string().contains("quantization range"),
            "{error:?}"
        );
        std::fs::remove_file(p)?;
        Ok(())
    }
    #[test]
    fn untrusted_lengths_are_rejected_before_allocation() -> eyre::Result<()> {
        let p = path();
        for len in [u64::MAX, 1 << 50, 100] {
            std::fs::write(&p, len.to_le_bytes())?;
            assert!(get::<u32>(&mut IndexReader::new(std::fs::File::open(&p)?)?).is_err());
        }
        std::fs::write(&p, [0u8; 8])?;
        assert!(get_exact::<f32>(&mut IndexReader::new(std::fs::File::open(&p)?)?, 1).is_err());
        std::fs::remove_file(p)?;
        Ok(())
    }
    fn changes() -> Vec<RowChange> {
        (0..3)
            .map(|row| RowChange {
                row,
                before: vec![row as u8],
                before_norm: row as i32,
                after: vec![10 + row as u8],
                after_norm: 10 + row as i32,
            })
            .collect()
    }
    #[test]
    fn partially_written_batch_rolls_back_including_failing_row() {
        for fail in 0..3 {
            let mut bytes = [0u8, 1, 2];
            let mut norms = [0, 1, 2];
            let mut calls = 0;
            let result = apply_updates(&changes(), |row, code, norm| {
                bytes[row] = code[0]; // A failure between the code and norm copies.
                calls += 1;
                if calls == fail + 1 {
                    eyre::bail!("injected DMA failure");
                }
                norms[row] = norm;
                Ok(())
            });
            assert!(matches!(result, Err((_, true))));
            assert_eq!(bytes, [0, 1, 2]);
            assert_eq!(norms, [0, 1, 2]);
        }
    }
    #[test]
    fn rollback_failure_is_reported_and_other_rows_are_still_restored() {
        let mut bytes = [0u8, 1, 2];
        let mut calls = 0;
        let result = apply_updates(&changes(), |row, code, _| {
            calls += 1;
            if calls == 2 || calls == 3 {
                eyre::bail!("DMA unavailable");
            }
            bytes[row] = code[0];
            Ok(())
        });
        assert!(matches!(result, Err((_, false))));
        assert_eq!(bytes[0], 0);
    }
}

#[cfg(test)]
mod update_tests;
