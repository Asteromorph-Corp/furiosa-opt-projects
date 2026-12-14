# `furivs` Architecture

`furivs` is organized as a three-crate Rust workspace separating pure CPU math, RNGD NPU kernels + runtime orchestration, and Python bindings.

```mermaid
flowchart TB
    Py["furivs-py (PyO3 + NumPy)<br/>Index, Server, FlatIndex, Filter"]
    Core["furivs-core (Pure Rust CPU)<br/>metric, topk, dataset, flat, precision, emeans"]
    subgraph Kernels["furivs-kernels (RNGD NPU + Host Runtime)"]
        Host["host / affinity / transfer<br/>HugeBuf, augment, PCA, core pinning, power"]
        Flat["flat.rs<br/>FlatIndex (exact brute-force)"]
        IVF["ivf/<br/>Index, Server, Engine, Shape Engine&lt;S&gt;, TiledCoarse, Profiles"]
        Dev["kernel/<br/>ivf_topk, distance, rerank, emeans, ops"]
    end
    Py --> Core
    Py --> Kernels
    IVF --> Dev
    IVF --> Host
    Flat --> Dev
    Flat --> Host
    Kernels --> Core
```

---

## 1. Crate Responsibilities

| Crate | Scope | Platform |
|---|---|---|
| **`furivs-core`** | Pure CPU primitives (`metric`, `topk`, `dataset`, `flat`, `precision`, `emeans`) and offline reference binaries (`furivs-bench`, `groundtruth`, `precision_study`). Zero SDK/OS dependencies. | macOS / Linux |
| **`furivs-kernels`** | `furiosa-opt 0.10.0` RNGD NPU kernels (`src/kernel/`), host runtime utilities (`src/host.rs`, `src/transfer.rs`), exact brute-force index (`src/flat.rs`), and the IVF index/server (`src/ivf/`). | Linux + RNGD |
| **`furivs-py`** | PyO3 `abi3` Python extension (`furivs` wheel) exposing `Index`, `Server`, `FlatIndex`, `Filter`, and `init()` with GIL release (`py.detach`) on all blocking operations. | Linux + RNGD |

---

## 2. Consistent Trait + Generic Kernel/Host Pattern

Across the codebase, NPU kernel shapes and host orchestrators follow one uniform pattern: **traits + generics for all logic, and thin macros only where `furiosa-opt` requires concrete `axes!` / `#[device(chip = 1)]` entry points.** (Zero `include!` expansions remain.)

| Subsystem | Trait / Generic Core | Thin Device Registration |
|---|---|---|
| **IVF List Scan** ([ivf_topk.rs](../furivs-kernels/src/kernel/ivf_topk.rs)) | `Codec` (`Int8`, `E2M1`), `RankPass` (`AllRows`, `Grouped`), `ScanProfile`, single generic `#[device] fn scan<P, L>` | `type Profile<..., ID>` aliases + compile-time unique SDK ID assertion (`1..=23`) |
| **Coarse Probe** ([distance.rs](../furivs-kernels/src/kernel/distance.rs)) | `CoarseCodec` (`CoarseBf16`, `CoarseI8<SHIFT>`), unified `probe<C>` & `probe_tile<C>` | `coarse_topk_kernel!`, `coarse_q8_kernel!`, `coarse_kernel!` (auto-deriving slice/tile sizes) |
| **Device Rerank** ([rerank.rs](../furivs-kernels/src/kernel/rerank.rs)) | `rerank_tile<I, K, N, C, T, TJ>` (8x diagonal `[T, UT, C, L]` fused output) | `rerank_d128`, `rerank_d960` |
| **E-means Training** ([emeans.rs](../furivs-kernels/src/kernel/emeans.rs)) | `TrainingShape` trait + generic submodules `mod host` (`emeans_host.rs`) & `mod tiled` (`emeans_tiled.rs`) | `training!` macro (`axes![S = ...]` + 5 `#[device]` entry wrappers) |
| **IVF Runtime Shapes** ([shape.rs](../furivs-kernels/src/ivf/shape.rs), [profiles.rs](../furivs-kernels/src/ivf/profiles.rs)) | `ShapeSpec`, `CoarseKernel`, `Coarse8Kernel` (`NoCoarse8`), `RerankKernel` (`NoRerank`), single generic `Engine<S: ShapeSpec>` | `profile!` declarative table mapping 14 profiles (124D to 4096D) |

---

## 3. IVF Search & Update Dataflow

```mermaid
flowchart LR
    Q["Queries (f32 / f16)"] --> Enc["Stage 1: Encode (Rayon)<br/>i8 / f8 table (+ optional PCA)"]
    Enc --> Coarse["Stage 2: Coarse Probe (NPU / Host)<br/>Coarse8 or BF16 or TiledCoarse"]
    Coarse --> Route["Route (Rayon)<br/>CSR segments + 8-bucket counting sort"]
    Route --> Scan["Stage 3: List Scan (NPU)<br/>Double-buffered PendingScan"]
    Scan --> Rerank["Stage 4: Candidate Merge + Rerank<br/>Host FP32/BF16 (with prefetch) or NPU Rerank"]
    Rerank --> Out["Top-K Neighbor { id, dist }"]
```

- **Batch routing (`Engine::batch` / `Engine::use_once`)**:
  - Small batches (`<= 64`, or `<= 256` split into 64-query chunks) use small kernel shapes + `HostCoarse` for tiny batches (`<= 4` or `<= 16` at 128D).
  - Multi-batch queries (`nq > batch`) run the 4-stage `Engine::stream()` pipeline for **all** `nlist`, `nprobe`, and dimensions up to 4096D (automatically switching Stage 2 to double-buffered `TiledCoarse` when `nlist != 4096`, `nprobe > max_nprobe`, or `dim > COARSE_DIM`).
- **Concurrent serving (`ivf/server.rs`)**:
  - Dedicated `"furivs-device"` thread owns the `Index` and dynamically coalesces concurrent `Search` (and `SearchFiltered` sharing the same `nprobe` and `Filter`) requests behind mutation barriers (`Insert` / `Delete` / `Rebuild`), validating all requests upfront before enqueueing.
- **Updates & Fail-Closed Recovery (`ivf/mod.rs`, `ivf/engine.rs`)**:
  - In-place `insert` / `delete` stage unique `RowChange` journals, roll back on partial DMA failure, and poison the index fail-closed if rollback fails. `compact()` and `rebuild()` build replacement shards before committing.

---

## 4. Module Map & Formal Verification Boundaries

`verification/` is a local formal-verification suite (gitignored) and is not required for building or using `furivs`.

Several files contain items extracted directly by `verification/system/prepare.py` and `verification/updates/verify.py` (which run exhaustive Rust state-machine histories, Kani proofs, Miri checks, and TLC TLA+ models):

| File | Role | Formal Verification Hooks |
|---|---|---|
| `furivs-kernels/src/ivf/mod.rs` | Public `Index`, `Family`, `Filter`, binary I/O (`IndexReader`, `atomic_write`), `RowChange`/`apply_updates` | `Filter`, I/O helpers, `RowChange`, `apply_updates` |
| `furivs-kernels/src/ivf/engine.rs` | `Quant`, `Layout`/`Overflow`, `HostCoarse`, training, persistence, CRUD, search dispatch | `healthy`, `check`, `update_rows`, `insert`, `delete`, `compact`, `filter_norms`, `save`, `load`, `Quant::base`, `f8e4m3_bits`, `layout_lists` |
| `furivs-kernels/src/ivf/shape.rs` | `ShapeSpec` traits, `Engine<S>` (`search_once`, `stream`, `scan`, `dr_launch`), `route`, `probe`, `candidates`, `rerank` | `Units`, `route`, `candidates`, `keyq` |
| `furivs-kernels/src/ivf/server.rs` | Dynamic batching `Server` (`Search`, `SearchFiltered`, `Insert`, `Delete`, `Rebuild`) | Entire file (`verify-furivs-system`) |
| `furivs-kernels/src/ivf/positions.rs` | Paged sparse ID -> row position map | Entire file (`lifecycle`) |
| `furivs-kernels/src/host.rs` | `HugeBuf` / `huge_buf`, BF16 `augment`, `Pca`, `profile`, `power::Sampler` | `huge_buf`, `HugeBuf` (Kani + Miri) |

### Known Structural Tradeoffs (Intentional for Now)
- `ivf/shape.rs` (~2,000 LoC) and `ivf/engine.rs` (~1,440 LoC) remain consolidated largely to keep the formal verification extraction anchors stable; splitting them into finer submodules (`ivf/quant.rs`, `ivf/layout.rs`, `ivf/route.rs`) is straightforward once `prepare.py` / `verify.py` paths are updated in lockstep.
- `kernel/emeans_host.rs` and `kernel/emeans_tiled.rs` live under `src/kernel/` next to `emeans.rs` rather than under `src/ivf/` because they are internal submodules of `kernel::emeans`.
