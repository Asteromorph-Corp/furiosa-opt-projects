# furiboltz2

furiboltz2 runs [Boltz-2](https://github.com/jwohlwend/boltz) inference on one FuriosaAI RNGD NPU. Boltz-2 predicts
the structure of proteins and their complexes with ligands and nucleic acids, along with ligand binding affinity.
`furiboltz predict` reads upstream `boltz predict` 2.2.1 input files, accepts most of its flags, and writes the same
output files. Compared with upstream on an RTX PRO 6000 Blackwell, it uses **2.0–5.0×** less energy per prediction and
runs faster up to 256 tokens ([Benchmarks](#benchmarks)).

The entire neural network runs on the NPU as Rust kernels built with furiosa-opt 0.10.0. The host runs upstream Python
code to featurize YAML or FASTA inputs and write outputs. There is no CPU fallback: unsupported inputs fail with a
`NotYetOnDevice` error.

## Requirements

- An RNGD host with its driver and runtime.
- Rust `nightly-2026-05-01` and `cargo-furiosa-opt` 0.10.0.
- Python 3.12 with upstream `boltz` 2.2.1 ([pinned packages](docs/python-requirements.txt)).
- The Boltz-2 checkpoints, packed for the device ([instructions](docs/running.md#packed-weights)).

## Quick start

```sh
export RUSTFLAGS="$(cat scripts/rustflags.txt)"
cargo +nightly-2026-05-01 furiosa-opt build --release --bin furiboltz

export FURIBOLTZ_ROOT=$PWD FURIBOLTZ_PYTHON=/abs/venv/bin/python BOLTZ_CACHE=/abs/boltz-cache
target/release/furiboltz predict /abs/input.yaml --out_dir /abs/out
```

## Benchmarks

One RNGD (**180 W TDP**) vs. one RTX PRO 6000 Blackwell (**600 W TDP**) running upstream Boltz-2 2.2.1 (faster of runs
with and without cuEquivariance kernels). Energy per prediction is average power × time.

| Target (tokens / MSA depth / samples) | RNGD (s) | GPU (s) | Energy, RNGD vs GPU (J) | Energy saving |
|---|---:|---:|---:|---:|
| ladder128 (128 / 1 / 1) | 3.04 | 5.71 | 176 vs 880 | 5.00× |
| ubiquitin_msa (76 / 8,192 / 1) | 3.55 | 5.73 | 241 vs 825 | 3.42× |
| ladder256 (256 / 1 / 1) | 4.21 | 5.49 | 293 vs 1,349 | 4.61× |
| prot512 (512 / 35 / 1) | 11.43 | 8.13 | 904 vs 2,452 | 2.71× |
| fkbp_sb3_affinity (140 / 34 / 1) | 14.25 | 11.95 | 1,057 vs 2,455 | 2.32× |
| fkbp_sb3_affinity (140 / 34 / 5) | 19.22 | 14.72 | 1,534 vs 3,096 | 2.02× |

- RNGD is 1.30–1.88× faster up to 256 tokens. At 512 tokens and on affinity inputs, the GPU is 1.19–1.41× faster.
- RNGD uses 2.0–5.0× less energy per prediction on every target.
- Structures match upstream on the GPU: Cα RMSD is 0.57–1.88 Å on ladder256, prot512, ubiquitin_msa, and
  fkbp_sb3_affinity (5 samples), with similar pTM and pLDDT.

These figures reflect the research code in this repository, not FuriosaAI's official software stack.

## Documentation

- [Building](docs/build.md): toolchain, build command, and checks.
- [Running](docs/running.md): environment, packed weights, options, and limits.
- [Architecture](docs/architecture.md): workspace layout and prediction flow.

## License

[MIT](LICENSE) © 2026 Asteromorph Inc. [Boltz](https://github.com/jwohlwend/boltz) (MIT), the Boltz-2 checkpoints, and the `furiosa-opt` crates (Apache-2.0) are not included.
