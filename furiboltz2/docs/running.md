# Running

`furiboltz predict` reads the input files of upstream `boltz predict` 2.2.1 and writes the same output files.
Use absolute paths throughout.

## Environment

| Variable | Default | Contents |
|---|---|---|
| `FURIBOLTZ_ROOT` | the source directory the binary was built from | this directory; the binary runs the Python scripts in `scripts/reference/` and `scripts/writer/` |
| `FURIBOLTZ_PYTHON` | `python3` | Python with upstream Boltz 2.2.1 |
| `BOLTZ_CACHE` (or `--cache`) | `.boltz` | `mols/`, the offline CCD molecule cache |
| `FURIBOLTZ_S2_PACKED` | `$BOLTZ_CACHE/s2-packed` | the packed weights, one directory per checkpoint |
| `FURIBOLTZ_CPU_THREADS` | `8` | torch threads for featurization, 1 to 8 |
| `FURIBOLTZ_AFFINITY_HOST` | unset | `resident` keeps one Python helper alive for affinity featurization and output writing |

### Python

Create a Python 3.12 environment from [`python-requirements.txt`](python-requirements.txt):

```sh
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
pip install --no-deps -r docs/python-requirements.txt
pip install --no-deps -e <boltz source at b1ebfc46ecf57f5414e0d1a6f9027bbb122c53bc>
```

The binary checks this upstream revision in the packed weights.

### Molecule cache

Extract upstream's `mols.tar` (https://huggingface.co/boltz-community/boltz-2/resolve/main/mols.tar) into
`$BOLTZ_CACHE/mols/`. Featurization runs offline, so `--use_msa_server` is refused; give local `.a3m` files instead.

### Packed weights

The binary reads each checkpoint from `$FURIBOLTZ_S2_PACKED/<checkpoint SHA-256>/`:

| Checkpoint | SHA-256 |
|---|---|
| structure (`boltz2_conf.ckpt`) | `090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1` |
| affinity (`boltz2_aff.ckpt`) | `dcc5cd3722b1c9eaa34267e4ae32f55cbbf1963f4c19319381ccfa30fdd2ca9e` |

Download the upstream checkpoints (`BOLTZ2_URL_WITH_FALLBACK` and `BOLTZ2_AFFINITY_URL_WITH_FALLBACK` in
`boltz/main.py`) and write a manifest such as `manifest.json`:

```json
{
  "source_revision": "b1ebfc46ecf57f5414e0d1a6f9027bbb122c53bc",
  "checkpoints": {
    "conf": {"path": "/abs/boltz2_conf.ckpt", "sha256": "090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1"},
    "aff": {"path": "/abs/boltz2_aff.ckpt", "sha256": "dcc5cd3722b1c9eaa34267e4ae32f55cbbf1963f4c19319381ccfa30fdd2ca9e"}
  }
}
```

Then pack both checkpoints. Each one is written to `<out>/<checkpoint SHA-256>/`:

```sh
P="${FURIBOLTZ_S2_PACKED:-${BOLTZ_CACHE:-.boltz}/s2-packed}"
"$FURIBOLTZ_PYTHON" scripts/reference/s2_pack_weights.py --manifest manifest.json --checkpoint-kind conf --out "$P"
"$FURIBOLTZ_PYTHON" scripts/reference/s2_pack_weights.py --manifest manifest.json --checkpoint-kind aff --out "$P"
```

The packer checks the checkpoint hash. At load, the binary checks the manifest, the upstream revision and every shard.
`--checkpoint DIR` and `--affinity_checkpoint DIR` replace the per-checkpoint directories.

## Example

```yaml
version: 1
sequences:
- protein:
    id: A
    sequence: NLYIQWLKDGGPSSGRPPPS
    msa: empty
```

```sh
furiboltz predict /abs/trpcage.yaml --out_dir /abs/out --seed 0
```

Each run writes `OUT/boltz_results_<input stem>/` with the upstream files (`predictions/<stem>/<stem>_model_0.cif`,
confidence and pLDDT files, and affinity files for affinity inputs) plus `run.json`. Check `"device_execution": true`
in `run.json`.

## Options

Run `furiboltz predict --help` for the full list. The upstream options keep their defaults: `--recycling_steps` 3,
`--sampling_steps` 200, `--diffusion_samples` 1, `--sampling_steps_affinity` 200, `--diffusion_samples_affinity` 5,
`--max_msa_seqs` 8192, `--output_format mmcif`. Also accepted: `--use_potentials`, `--affinity_mw_correction`,
`--write_full_pae`, `--write_full_pde`, `--step_scale`, `--method` and `--override`.

- `--precision fast|faithful` (default `fast`) selects the denoiser precision.
- `--devices` must be 1 and `--model` must be `boltz2`.
- `--accelerator cpu`, `--reference-capture`, `--profile validation` and `--draw-tape` are reference and validation
  paths, not device runs.

## Limits

- Up to 2,048 tokens. Inputs of up to 512 tokens use the static buckets; larger ones use the 256-token tiled predictor.
- Up to 16,384 atoms with the static buckets, and 65,536 with the tiled predictor.
- MSA depth up to 8,192. A deeper MSA is refused, not truncated.

An input outside what the device code supports fails with an explicit error such as `NotYetOnDevice`. There is no
CPU fallback.
