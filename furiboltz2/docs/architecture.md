# Architecture

## Workspace layout

The host crate sits at the root. The kernel crates are under `crates/`.

| Crate | Path | Contents |
|---|---|---|
| `furiboltz2` | `src/` | The `furiboltz` binary (`src/bin/furiboltz.rs`), the `Model` API (`src/api`), and the host code. `src/model` has one module per block: `trunk/`, `msa/`, `template.rs`, `diffusion/`, `guidance/`, `confidence/`, `affinity/`, `input_embedding.rs`, and `pipeline/`, which runs them in order. `src/host` has the Pairformer stacks (`pairformer/`) and the buffer helpers (`values.rs`) that several blocks share. |
| `fb-core` | `crates/fb-core` | Host types that every block shares: prediction options, the feature bundle reader, packed-weight loading (`model/runtime.rs`), and the digest and JSON helpers. No device code. |
| `fb-prim` | `crates/fb-prim` | The module layer that every kernel crate builds on. `nn/ops` holds the leaf operations (LayerNorm, linear projections, SwiGLU, attention, gating, the outer product and others). `nn` holds the compositions built from them, such as `Transition`, `TriangleMultiplication`, `TriangleAttention`, `AttentionPairBias` and the row walks, and the layout tables they take. `shape.rs` holds the bucket axes of the tensors that pass between blocks. `nn/mod.rs` explains how the parts fit together. |
| `fb-k-trunk` | `crates/fb-k-trunk` | Kernels of the Pairformer layer (`pairformer/`), the transitions, and the trunk's embedding projections, recycling, distogram and contact conditioning. |
| `fb-k-msa` | `crates/fb-k-msa` | Kernels of the MSA module, one module for each token count and MSA depth. |
| `fb-k-template` | `crates/fb-k-template` | Kernels of the template module, for 256 and 512 tokens. |
| `fb-k-diffusion` | `crates/fb-k-diffusion` | Kernels of the diffusion conditioning, the sampler and the token transformer. |
| `fb-k-atom` | `crates/fb-k-atom` | Kernels of the atom encoder and decoder, the atom conditioning, the rigid alignment, and the atom part of the input embedder. |
| `fb-k-confidence` | `crates/fb-k-confidence` | Kernels of the confidence module and of the sample selection. |
| `fb-k-affinity` | `crates/fb-k-affinity` | Kernels of the affinity module. |
| `fb-k-potentials` | `crates/fb-k-potentials` | Kernels of the sampler's guidance (contact and template) and of the physical potentials (`--use_potentials`). |

Each input of up to 512 tokens is padded to a token bucket of 128, 256 or 512 tokens, and each kernel is compiled for one bucket. Larger inputs run through a 256-token tiled predictor (`src/model/pipeline/tiled.rs`). A kernel family therefore has one generic body and a one-line `#[device]` entry for each bucket. What differs between buckets is a layout table on the kernel side and a `Bucket` trait on the host side, such as `src/model/trunk/bucket.rs`. Each entry names its bucket, since the type parameters of a `#[device]` entry in furiosa-opt 0.10.0 are axes.

## Scripts

- `scripts/reference/` and `scripts/writer/`: Python bridges that the binary runs. They call upstream Boltz for
  featurization and output writing. `scripts/reference/s2_pack_weights.py` packs the checkpoints
  ([running.md](running.md#packed-weights)), and `scripts/reference/generate.py` exports CPU reference fixtures.
- `scripts/lint.sh`: clippy in every build configuration, then the device type check, all with `--locked`.
- `scripts/gather-hazards.sh`: compiles every kernel of a build with its schedule and fails on a gather that reads a
  table its own launch wrote (a furiosa-opt 0.10.0 hazard).
- `scripts/kernel-images.py`: compares the kernel images of two builds, by name or by content.

Unit tests sit next to the code they test, such as the CLI tests in `src/bin/furiboltz.rs` and the draw-tape tests in
`crates/fb-core/src/api/draw_tape.rs`.

## How a prediction flows through the code

1. `src/bin/furiboltz.rs` parses `furiboltz predict` into `PredictOptions`. It loads a `Model` (`src/api/mod.rs`) and calls `Model::predict_file`.
2. `predict_file` runs `scripts/reference/features.py` with upstream Boltz. That script writes a feature bundle, which `FeatureBundle` in `crates/fb-core/src/model/features.rs` reads.
3. `Model::predict` picks the token bucket for the bundle. When the loaded device backend does not fit the bundle, it loads one that does through `pipeline::load` (`src/model/pipeline/mod.rs`): a `Predictor` for that bucket loads the checkpoints' weights to the NPU (`checkpoint.rs`, with each bucket's initializers in `bucket.rs`) and builds `Boltz2`, the trunk and confidence module of each checkpoint.
4. `Boltz2::forward` runs one pass. Each step keeps its output in NPU memory for the next one.
	1. Input embedding: `src/model/input_embedding.rs`.
	2. Trunk: `src/model/trunk/`. It runs the template module (`trunk/template.rs`, `template.rs`), the MSA module (`trunk/msa.rs`, `msa/`) and the Pairformer layers (`src/host/pairformer/`) for every recycling step.
	3. Diffusion conditioning: `condition_pair_on` in `src/model/trunk/pipeline.rs`, then `prepare` in `src/model/diffusion/stage.rs`.
	4. Sampler: `sample` in `src/model/diffusion/stage.rs` runs the denoiser for every diffusion step, with contact, template or physical guidance (`src/model/guidance/`) when the target asks.
	5. Confidence: `src/model/confidence/stage.rs`.
	6. Readback: `src/model/pipeline/readback.rs` copies the results to the host. `metadata.rs` holds the run's fields of `raw/prediction.json`.
5. If the input asks for affinity, `scripts/reference/affinity_features.py` builds the affinity features (`src/model/pipeline/affinity_features.rs`). The affinity pass then runs the same steps with the affinity checkpoint, and then the affinity module (`src/model/affinity/stage256.rs`) on the best sample.
6. `Model::write_prediction` runs `scripts/writer/bridge.py`, which calls upstream's writer. The files go to a staging directory, which moves into `--out_dir` when it is complete.

Every step launches kernels from the `fb-k-*` crates. `src/lib.rs` imports each kernel module under the path that the host files use.
