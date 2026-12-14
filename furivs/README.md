# furivs: vector search on FuriosaAI RNGD

IVF approximate nearest-neighbor search on one RNGD NPU (`furiosa-opt` 0.10.0), in the style of RaBitQ-Library and
compared against cuVS. At LLM embedding sizes (960D–1536D), it reaches **2.5–3.8×** the QPS of cuVS `ivf_flat(int8)`
on an RTX PRO 6000 Blackwell at **7.9–12×** the QPS per board watt ([Performance](#performance)).

- **NPU:** distance assignment, coarse probing, and list scans (8-bit codes, or 4-bit `e2m1` for 1536D–4096D) with
  on-device top-k. Arbitrary `nlist`, `nprobe > max_nprobe`, and `dim > 1564` pipeline through double-buffered `TiledCoarse`.
- **Host:** query routing, exact FP32 reranking of top candidates, and Lloyd k-means training by default (or
  [e-means](docs/api.md#interchangeable-centroid-training) on the NPU).
- **Rust:** `furivs_kernels::ivf` (`Index`, `Server`, `Params`, `Filter`) and `furivs_kernels::flat::FlatIndex`; host
  primitives and a CPU reference search in `furivs-core`.
- **Python:** `furivs` package (`Index`, `Server`, `FlatIndex`, `Filter`) with `float32`/`float16` inputs and
  `l2`/`ip`/`cosine` metrics.

## Requirements

- A host with an RNGD card ([developer docs](https://developer.furiosa.ai)).
- [`cargo-furiosa-opt`](https://github.com/furiosa-ai/furiosa-opt) 0.10.0 and the nightly toolchain in `rust-toolchain.toml`.
- Python 3.9 or later with NumPy for the `furivs` package.

## Python

Build a Linux x86-64 wheel for the RNGD host with `scripts/build_wheel.sh` ([release procedure](docs/releasing.md)).

```python
import furivs, numpy as np

furivs.init()                                         # 2 cores drive the device, the rest search
with furivs.Index.build(base, metric="cosine") as index:  # float32 or float16 [n, dim]; l2/ip/cosine
    ids, dists = index.search(queries, k=10, nprobe=32)

    index.insert(more)
    index.delete(ids_to_drop)
    index.compact()
    ids, _ = index.search(queries, 10, 64, allow=furivs.Filter(mask))
    stats = index.stats()
    index.save("x.ivf")

with furivs.Server.load("x.ivf", cosine=True) as srv: # thread-safe; batches concurrent callers (incl. allow=)
    ids, dists = srv.search(queries, k=10, nprobe=32, allow=mask)

with furivs.FlatIndex.build(base, metric="l2") as flat:   # exact brute-force search on RNGD
    exact_ids, exact_dists = flat.search(queries, k=10)
```

Centroid training defaults to `clustering="kmeans"` (Lloyd). Pass `clustering="emeans"` (or set `Params::clustering` in Rust) to train with [e-means](https://arxiv.org/html/2611.09501v1):

```python
index = furivs.Index.build(base, clustering="emeans", epochs=3)
```

See the [API docs](docs/api.md#interchangeable-centroid-training) for training options.

Set `nlist=` at build time. Multiple indexes can remain open on one RNGD.
`index.rebuild()` retrains on live vectors while preserving their IDs; pass `nlist=` or `clustering=` to change training settings.

## Performance

End-to-end measurements at Recall@10 ≥ 0.90 on the same datasets and IVF layout (`nlist = 4096`): `furivs` on 1× RNGD
(**180 W TDP**) vs. cuVS 26.10.0 `ivf_flat` on 1× NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, **600 W TDP**).
RNGD figures in this README and `docs/` reflect the research kernels in this repository, not FuriosaAI's official
software stack.

| | GIST1M (960D) | OpenAI-1536 (1536D) |
| --- | ---: | ---: |
| **RNGD `furivs` QPS** (`i8`/`e2m1` + exact f32 rerank) | **299k–301k** | **198k** |
| **RTX PRO 6000 cuVS `ivf_flat(int8)`** (same 1 B/dim) | 79k (317 W, R@10 0.889) | 81k (290 W, R@10 0.896) |
| **RTX PRO 6000 cuVS `ivf_flat(f32)`** | 21k (323 W, R@10 0.871) | 22k (251 W) |
| **RNGD board power** (measured) | ~98 W | ~90–95 W |
| **Board QPS/W**: RNGD vs RTX PRO 6000 `int8` | **3.1k** vs 0.25k (**12×**) | **2.2k** vs 0.28k (**7.9×**) |
| **Single query, p50** (RNGD) | 0.65 ms | 0.50 ms |

- **960D-1536D (LLM embedding sizes)**: at the same 1 B/dim `int8` precision, RNGD reaches **2.5×-3.8×** the QPS of `ivf_flat(int8)` with higher Recall@10. Board QPS/W excludes the host CPU threads `furivs` uses for routing and reranking (~45–50 W).
- At Recall@10 ≥ 0.90, RNGD also serves SIFT1M (128D) at 795k–857k QPS (12.6k–13.6k board QPS/W) and DEEP10M (96D) at 401k–425k QPS (~5.2k board QPS/W).
- Full RNGD measurements with dates and SDK versions (including 768D/3072D/4096D profiles and `TiledCoarse` pipelining) are in [docs/rngd_results.md](docs/rngd_results.md); CPU/GPU baselines are in [docs/baselines.md](docs/baselines.md).

## Build and test

Kernels build with `cargo furiosa-opt` (nightly toolchain in `rust-toolchain.toml`). The helper scripts below compile on a build host and run on an RNGD host over SSH. On a single RNGD host, run the `cargo furiosa-opt` commands directly ([docs/testing.md](docs/testing.md)).

Install the matching compiler on the build host first (0.9.0 kernel images cannot be reused with 0.10.0):

```bash
cargo binstall --no-confirm --version 0.10.0 --root ~/.local/share/furivs/furiosa-opt-0.10.0 cargo-furiosa-opt
```

Build and run (requires `FURIVS_BUILD` and `FURIVS_EVAL`):

```bash
export FURIVS_BUILD=<user>@<build-host>
export FURIVS_EVAL=<eval-host>
scripts/build.sh 'cargo furiosa-opt build --locked --release --bin ivf_bench'
scripts/run.sh target/opt-0.10.0/release/ivf_bench /path/to/sift sift 32 4096
scripts/build_wheel.sh
scripts/build.sh 'cargo test --locked -p furivs-kernels --lib'
```

Environment variables for the helper scripts:
- `FURIVS_BUILD` (required): build host (`<user>@<build-host>`)
- `FURIVS_EVAL` (required): RNGD eval host (`<eval-host>`)
- `CARGO_TARGET_DIR`: defaults to `target/opt-0.10.0`

### Benchmarks (`ivf_bench`)

```text
ivf_bench <texmex-dir> <name> [nprobe,...] [batch]
flat_bench <texmex-dir> <name> [k] [l2|ip]
```

Environment switches:

| Variable | Effect |
| --- | --- |
| `METRIC=ip` | Use inner product. The default is squared L2. |
| `PROFILE=d960_q8192` | Override shape selection. The default uses the vector dimension and row count. |
| `SCENARIOS=1` | Sweep batch sizes |
| `CONCURRENCY=1,4,..` | Concurrent clients through `Server` |
| `UPDATES=1` | Insert / delete / compact / save-load round trip (device contents verified) |
| `FILTER=1` | Filtered recall vs exact filtered ground truth |
| `POWER=1` | Sustained QPS with board power and host load |
| `CLUSTERING=emeans` | Train centroids with e-means instead of Lloyd k-means |
| `SAVE=` / `LOAD=` | Save or load index files |
| `REPEAT=n` | Repeat runs for steady state |

Python tests are in `furivs-py/tests/`; local measurement scripts are in `benchmarks/` and `scripts/rngd_results.sh`.

## Documentation

- [Architecture](docs/architecture.md) (3-crate layout, Trait+Generic kernel/host pattern, search pipeline, formal verification boundaries)
- [API reference](docs/api.md) (profiles up to 4096D, Python/Rust APIs, architecture and concurrency safety)
- [RNGD results](docs/rngd_results.md) and [CPU/GPU baselines](docs/baselines.md)
- [e-means RNGD execution details](docs/emeans_rngd.md)
- [Testing](docs/testing.md) and [release procedure](docs/releasing.md)

## License

[MIT](LICENSE) © 2026 Asteromorph Inc. The `furiosa-opt` crates (Apache-2.0) are not included.
