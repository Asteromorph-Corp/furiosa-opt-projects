# furivs IVF API (`furivs_kernels::ivf`)

```rust
use furivs_core::metric::Metric;
use furivs_kernels::ivf::{Index, Params};

furivs_kernels::host::split_cores(2)?; // optional: 2 physical cores feed the device, rayon gets the rest
let mut index = Index::build(&base, Metric::L2, &Params::default()).await?; // base: Matrix<f32>
let hits = index.search(&queries, 10, 32).await?; // per query: Vec<Neighbor { id, dist }>, nearest first
index.save("sift.ivf")?;
let mut index = Index::load("sift.ivf", &Params::default()).await?;
```

- Independent indexes share the RNGD context while keeping their storage and statistics separate.
  `build` trains `Params::nlist` centroids (default 4096) with the selected trainer (Lloyd by default),
  encodes the base to 8-bit or 4-bit codes by family and uploads them; `load` skips training.
- `search` takes any number of row-major queries. It picks the path by count:
  - <= 4 queries (<= 16 up to 128 dimensions): coarse probe on the host (a GEMM from 8 queries), small kernel
    shapes (SIFT batch 1: 0.27 ms)
  - <= 64: one device batch on the small shapes; <= 256: pipelined batches of 64
  - up to the family's batch (`Params::batch`, default the largest): one batch on the big shapes
  - more: pipelined batches (`Engine::stream()` overlaps probe of batch b+2, b+3 for `d128_q4096` and `d960_q8192`,
    and scan of batch b on the device while the host routes and reranks; within a scan, launch i+1 is staged and
    submitted before launch i is read back). Arbitrary `nlist != 4096`, `nprobe > max_nprobe`, and `dim > 1564`
    are pipelined through double-buffered `TiledCoarse`.
- `dist` is the exact f32 distance: squared L2, negated inner product, or cosine distance (`1 - cos`, Python `metric="cosine"`).
- `Params::device_rerank` (SIFT and GIST-huge shapes, pipelined searches): candidate distances on the RNGD from
  bf16 rows, using an 8x smaller diagonal output tensor `[T, UT, C, L]` (SIFT1M `DEVICE_RERANK=1`: 762k QPS at R@10 0.9202).
  It frees ~2 host cores; off by default.
- `Params`: k-means sample and iterations, clip quantile, rerank candidates per query (default 20), bf16 rerank
  (`rerank_bf16`: half the host memory traffic, approximate distances; GIST +7% QPS at R@10 0.900 vs 0.902), batch
  size, probe lookahead (0: by profile), host-probe cutoff.
- `take_stats` returns per-phase times (host jobs, scan uploads/kernels/readbacks, device loop) and per-batch
  latencies since the last call.

Rust callers can select a tuned profile with `Index::build_with`. Python accepts the same profile
names in `family=`, and accepts the original names when opening indexes or building an index.

`furivs_kernels::flat::FlatIndex` builds from a row-major `Matrix<f32>` and a metric. It uses the
BF16 group scans over tiles of up to 1,015,808 vectors and uses the 32,768-row scan for small bases
or tails. It selects groups across all tiles before computing exact FP32 distances within those groups.
For wider vectors, FlatIndex uses the full-score kernels, accumulates feature-tile scores on
the host, and reranks at least 20 candidates (up to the base size). In both paths, the packed
base tiles must fit in device memory.

## Interchangeable centroid training

Lloyd k-means remains the default. Select e-means when building an index:

```rust
use furivs_kernels::ivf::{Clustering, Params};
let params = Params {
    clustering: Clustering::EMeans,
    emeans_epochs: 3,
    emeans_batch: 0, // automatic batch size from the paper
    ..Params::default()
};
let index = Index::build(&base, Metric::L2, &params).await?;
```

```python
index = furivs.Index.build(base, nlist=8192, clustering="emeans", epochs=3, train_batch=0)
server = furivs.Server.build(base, clustering="emeans", epochs=3)
# Switch back: clustering="kmeans", epochs=10
```

For `ivf_bench`, set `CLUSTERING=emeans EMEANS_EPOCHS=3 EMEANS_BATCH=0`.
`TRAIN` and the seed select the same training sample and initial centroids for both trainers;
`ITERS` controls Lloyd only. E-means defaults to three epochs independently of `ITERS`.
Unknown `CLUSTERING` values fail explicitly rather than silently selecting a trainer.

The implementation follows [e-means Algorithm 1, Table 2, and Appendix H](https://arxiv.org/html/2611.09501v1):
mini-batch EMA counts/sums, cosine step annealing, weighted donor splitting every five updates,
and last-epoch-mean finalization. Each epoch is freshly shuffled and includes the final partial batch.
Empty final clusters retain their EMA centroid. Batch size is capped to the training sample;
for tiny samples with more dead clusters than live donors, revival stops when donors run out.
Inner-product indexes use a spherical adaptation (normalized centroid directions); the paper's
Euclidean MSE and speed claims do not establish performance for this adaptation.
Slow-EMA finalization and approximate centroid assignment are not implemented.

By default e-means uses dedicated RNGD kernels for top-1 assignment, original-f32 vector
sums/counts, EMA, last-epoch means and donor splitting. The numerical state stays in HBM;
the host supplies integer routing, donor decisions and operand preparation. A logical update
uses two compute launches per piece at the default 4096 lists, plus periodic revival and finalization.
Other list counts use tiled NPU assignment and FP32 updates. Rust
`Params::emeans_device = false` / benchmark `EMEANS_DEVICE=0` selects the earlier host-EMA
reference. See [device execution and launch accounting](emeans_rngd.md).
The trained centroids use the existing index format; loading and searching require no trainer selection.

## Filtered search

`index.search_filtered(queries, k, nprobe, Filter::from_ids(allowed))` (and `server.search_filtered(queries, k, nprobe, filter)` in Rust; Python `index.search(q, allow=...)` and `server.search(q, k=10, nprobe=32, allow=...)` accepting a `furivs.Filter` or a 1-D bool NumPy mask)
returns only allowed IDs. The index adjusts the probe count to filter selectivity. Small allowed sets use exact
FP32 distances; underfilled approximate results are completed with an exact search of the allowed vectors.
The device path masks excluded rows in cached norm tables before candidate selection. On `Server`, consecutive
queued requests sharing the same `nprobe` and `Filter` are batched together.

## Updates

```rust
let ids = index.insert(&new_vectors).await?; // ids continue from the last one issued
index.delete(&[ids[0], 42]).await?;
index.compact().await?;             // retain the index if replacement preparation fails
```

- An insert takes a free padding row of its nearest list and is written into device memory in place through SDK PCIe transfers,
  so it is searchable at once. When the list has no free row the vector goes to a
  host overflow that every search scans exactly; `Params::reserve` (fraction of each list) leaves spare rows at
  build time, and `compact()` folds the overflow into the lists (SIFT1M 0.3 s, GIST1M 3.5 s; no k-means).
- A delete turns the row into padding on the device: it is never returned and its row is free for inserts.
- Insert/delete batches validate first, retain previous device bytes, then commit host metadata after all
  writes succeed. On a device write error, the index attempts to restore every row it wrote,
  including the row whose write may have been partial.
  If the device also rejects rollback, searches and further updates return an error; host data can still
  be saved and reloaded, or `compact()` can rebuild device storage.
- Rust `compact()` and Python `compact()` retain the previous index until replacement uploads
  and warm-up succeed. Both layouts coexist during preparation, so compaction needs additional HBM
  headroom. Rust `compact(&mut self)` returns `Result<()>` and keeps ownership with the caller on failure.
- `index.rebuild(&params).await?` retrains on live vectors with the selected trainer and list count. It preserves
  external IDs and the next issued ID, and commits only after replacement uploads and warm-up succeed.
  Python: `index.rebuild(clustering="emeans", epochs=3, nlist=8192)`. `index.nlist` returns the stored list count.
- A logical list can span multiple device shards; routing splits it at reserved padding blocks.
- `verify_device()` reads the device shards back and counts rows that differ from the host layout (0 expected).

## Serving

```rust
let server = Server::start(|| async { Index::load("sift.ivf", &Params::default()).await }, 0)?;
let s = server.clone(); // one handle per client task
let hits = s.search(query, 10, 32).await?;
let filtered = s.search_filtered(query, 10, 32, filter).await?;
s.insert(vectors).await?; s.delete(ids).await?;
s.rebuild(None).await?; // current training settings; Some(params) replaces them
```

`Server` runs the index on its own device thread and batches whatever searches are pending when the device is
free (same `nprobe` and `Filter`; up to the family's batch), with a short window that lets the clients of the previous batch
requeue. Updates apply in arrival order; a search queued after an update sees it. Closed-loop clients with one
query each (SIFT1M, R@10 0.92): 1 client 0.30 ms p50; 16 clients 23.5k QPS; 64 clients 40.3k QPS at 1.57 ms p50.

## Python

```python
import furivs, numpy as np
furivs.init()                                    # optional: 2 cores drive the device, the rest search
with furivs.Index.build(base, metric="l2") as index:  # float32 or float16 [n, dim]; l2/ip/cosine ("cos")
    ids, dists = index.search(queries, k=10, nprobe=32)  # uint32 / float32 [nq, k]
    new_ids = index.insert(vectors); index.delete(new_ids[:5]); index.compact()
    stats = index.stats()
    index.save("sift.ivf")

with furivs.Index.load("sift.ivf") as index:     # cosine=True optional on load
    pass

with furivs.FlatIndex.build(base, metric="l2") as flat:  # exact brute-force search on RNGD
    exact_ids, exact_dists = flat.search(queries, k=10)
    flat_stats = flat.stats()                    # plus flat.dim, len(flat), flat.close()
```

- **Metrics & dtypes**: `Index.build`, `Server.build`, and `FlatIndex.build` accept 2-D `np.float32` (zero-overhead fast path)
  and `np.float16` NumPy arrays, with `metric="l2"`, `"ip"`, or `"cosine"` (`"cos"`). Cosine mode automatically
  L2-normalizes inputs and returns cosine distance `1 - cos`; pass `cosine=True` on `Index.load` / `Server.load`
  when reopening a saved cosine index.
- **Exact search (`furivs.FlatIndex`)**: exposes `FlatIndex.build(base, metric="l2")`, `.search(queries, k=10)`,
  `.stats()`, `.dim`, `len()`, `.close()`, and `with` context-manager support.
- **Telemetry, lifecycle & GIL**: `Index.stats()`, `Server.stats()`, and `FlatIndex.stats()` return timing/latency
  dicts (for IVF: `"build_s"`, `"device_s"`, `"host_s"`, `"scan_sub_s"`, `"call_s"`, `"rerank_core_s"`, `"batches"`,
  `"units"`, `"latency_ms"`). `Index`, `Server`, and `FlatIndex` all support `with` context managers and `.close()`. All blocking
  device and IO calls release the Python GIL (`py.detach`).
- **Serving**: concurrent Python callers share device batches through `furivs.Server`:
  `srv = furivs.Server.load("sift.ivf")`, then `srv.search(q, k=10, nprobe=32, allow=None)` (accepting
  `furivs.Filter` or a 1-D bool NumPy mask) and `srv.rebuild(clustering=None, epochs=None, nlist=None)` from any number of threads
  (`benchmarks/server.py`: SIFT 1 thread 0.28 ms, 16 threads 16k QPS, 128 threads 23k QPS; above ~16 threads
  Python's own scheduling caps it, so batch queries per call where possible).

Build and package with `scripts/build_wheel.sh`. The wheel uses abi3 for Python 3.9 or later.
See [the release procedure](releasing.md) for installation and verification. Multiple `Index` and `Server` objects can remain open on the shared device. `furivs-py/tests/test_index_lifecycle.py <dir with furivs.abi3.so>` checks search, updates and a save/load round trip using generated vectors.
`benchmarks/index.py` measures SIFT1M search performance.

## Kernel families

Kernel shapes are compiled per family; `Index::build` picks one from the dimension and size (`Family::pick`,
auto-selecting across `<= 128`, `129..=768`, `769..=960`, `961..=1536`, `1537..=3072`, `3073..=4096`), and
`Index::build_with` takes one explicitly. Shorter vectors are zero-padded to the family's dimension.

| Canonical profile (`family=`) | Rust `Family` variant (alias) | Dimensions | Max batch | Notes |
| --- | --- | ---: | ---: | --- |
| `d128_q4096` (`sift`) | `D128Q4096` (`Sift`) | <= 128 | 4096 | default for <= 128 dims, up to 4M vectors |
| `d128_q8192` (`sift_huge`) | `D128Q8192` (`SiftHuge`) | <= 128 | 8192 | 8-bit `i8`, `S=64`; 8192-query batches for high-QPS steady-state SIFT |
| `d124_q4096_large` (`deep`) | `D124Q4096Large` (`Deep`) | <= 124 | 4096 | default for <= 124 dims beyond 4M vectors |
| `d768_q1024` (`cohere`) | `D768Q1024` (`Cohere`) | <= 768 | 1024 | default for 129-768 dims; 8-bit `i8`, `S=32` |
| `d960_q1024` (`gist`) | `D960Q1024` (`Gist`) | <= 960 | 1024 | |
| `d960_q4096` (`gist_big`) | `D960Q4096` (`GistBig`) | <= 960 | 4096 | 8-bit coarse probe |
| `d960_q8192` (`gist_huge`) | `D960Q8192` (`GistHuge`) | <= 960 | 8192 | default for 769-960 dims: 8192-query batches fill the units |
| `d1536_q1024` (`openai`) | `D1536Q1024` (`Openai`) | <= 1536 | 1024 | 8-bit codes |
| `pca384_q1024` (`openai_pca`) | `Pca384Q1024` (`OpenaiPca`) | any | 1024 | PCA to 384 dims on the device, exact rerank on the originals; no small shapes |
| `d1536_q4096` (`openai_big`) | `D1536Q4096` (`OpenaiBig`) | <= 1536 | 4096 | 4096-query batches and the 8-bit coarse probe |
| `d1536_q1024_f4` (`openai_q4`) | `D1536Q1024F4` (`OpenaiQ4`) | <= 1536 | 1024 | default for 961-1536 dims: 4-bit (`e2m1`) base codes, f8 queries |
| `d960_q1024_f4` (`gist_q4`) | `D960Q1024F4` (`GistQ4`) | <= 960 | 1024 | 4-bit codes for 960 dims: faster small batches (batch 1 0.51 vs 0.65 ms) |
| `d3072_q1024_q4` (`openai3072`) | `D3072Q1024Q4` (`Openai3072`) | <= 3072 | 1024 | default for 1537-3072 dims; 4-bit (`e2m1`), `S=8` |
| `d4096_q1024_q4` (`embed4096`) | `D4096Q1024Q4` (`Embed4096`) | <= 4096 | 1024 | default for 3073-4096 dims; 4-bit (`e2m1`), `S=8` |

Each family except `OpenaiPca` has small shapes (64 queries per batch) that scan the same device tensors.

## Architecture & concurrency safety

- **Generic modules**: eliminated 24 `include!` macro expansions (`shape.rs`, `emeans_host.rs`, and `emeans_tiled.rs`
  are now standard generic modules) and unified `distance.rs` coarse probes via `CoarseCodec`.
- **Concurrency & cancellation safety**: in-flight `PendingScan` operations are drained on error, rayon workers
  in `Engine::stream()` and `TiledCoarse` are panic-safe, and `TiledCoarse` buffer reallocation is cancellation-safe.

## Index file

Little-endian, length-prefixed arrays after the magic `FURIVS\0`, a format version byte (3)
and the family name: metric, dimension, issued-ID count and logical list count; quantizer mean and scale;
PCA axes (if any); centroids; the list layout (row IDs, block ranges)
and the f32 vectors in list order (used by the exact rerank); the insert overflow (ids, vectors). Device codes are
re-encoded on load.

## Index files and input validation

Zero and constant vectors are supported by both trainers and by 8-bit/4-bit quantization.
Zero-variance training directly repeats the exact centroid (normalized for inner product). Nonfinite
vectors and vectors outside the selected quantization range return errors before device updates.

`save()` writes and flushes a temporary file beside the destination, then atomically renames it.
A serialization or flush failure preserves the existing file. `load()` validates length prefixes against
remaining file bytes before growing arrays, checks dimensions, scale, projection, list/shard ranges,
unique in-range IDs and finite data before opening the device. Truncated arrays and trailing bytes
return errors. Version 3 records the logical list count; versions 1 and 2 remain supported with 4096 lists.
ID positions use sparse pages, so deleted-ID gaps consume no position storage and save/load preserves the ID history.
