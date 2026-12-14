# Testing

Rust unit tests live beside the implementation. The IVF fault-recovery test lives in
`furivs-kernels/src/ivf/update_tests.rs`. Hardware tests are ignored by default and run serially on RNGD.
Python API checks live in `furivs-py/tests/`. They are executable scripts and take the unpacked wheel
directory as their first argument. Benchmarks live in `benchmarks/` or the crate's `src/bin/`.

Run CPU tests:

```sh
cargo test --locked -p furivs-core       # 17 unit tests
cargo test --locked -p furivs-kernels --lib
```

On a development host with RNGD, run the kernel and recovery checks:

```sh
cargo furiosa-opt test --locked --release -p furivs-kernels --lib -- --ignored --test-threads 1
cargo furiosa-opt test --locked --release -p furivs-kernels --test lifecycle -- --ignored --test-threads 1
```

For the separate build/evaluation hosts, pass `--no-run` on the build host, then copy the test
executable printed by Cargo with `scripts/run.sh`, passing `--ignored --test-threads 1` after its path.

Run the Python boundary and lifecycle checks with the current wheel:

```sh
python3 furivs-py/tests/test_server_validation.py /tmp/furivs-release
python3 furivs-py/tests/test_index_lifecycle.py /tmp/furivs-release
python3 furivs-py/tests/test_index_features.py /tmp/furivs-release
python3 furivs-py/tests/test_release_safety.py /tmp/furivs-release
```

The remaining Python checks cover clustering, routing and batched DMA. `scripts/compare_releases.py`
records and compares wheel behavior for a refactor. Local formal models and check programs live in
`verification/`, which Git ignores.

## Benchmark harnesses

- **`benchmarks/vdb_bench.py`**: VectorDBBench-style harness for `furivs` on RNGD supporting real
  (`.fvecs`/`.ivecs`/`.npy`) and synthetic workloads (`--dtype float16|float32`, `--metric l2|cosine|ip`,
  exact GT via `furivs.FlatIndex`, and optional RNGD hwmon power telemetry). Modes: `offline`,
  `concurrency`, `filtered`, `streaming`, or `all`.

  ```sh
  python3 benchmarks/vdb_bench.py --mode all --dataset-dir /path/to/sift --nlist 4096 --nprobes 16,32,64
  python3 benchmarks/vdb_bench.py --mode offline --n 10000 --nq 1000 --dim 3072 --metric cosine --dtype float16 --nlist 64 --nprobes 16
  ```

- **`benchmarks/cuvs_bench.py`**: GPU baseline harness for RAPIDS cuVS (`ivf_flat`, `ivf_pq`) on the same
  TEXMEX or synthetic datasets, measuring end-to-end (H2D + search + D2H) and GPU-only QPS, batch-size
  `--scenarios`, and live `nvidia-smi` `--power`.

  ```sh
  python3 benchmarks/cuvs_bench.py --dataset-dir /path/to/sift --index ivf_flat --nlist 4096 --nprobes 32 --batch 4096 --repeat 10 --scenarios --power --gpu 0
  ```

- **`benchmarks/ann_benchmarks_adapter.py`**: ANN-Benchmarks-compatible `FurivsIVF` and `FurivsFlat`
  adapter classes mapping `euclidean` -> `l2`, `angular` -> `cosine`, and `dot` -> `ip` (native `furivs`
  metric names are also accepted), usable standalone or inside `ann-benchmarks`.
