# Prepare a release

This procedure produces a Linux x86-64 wheel for CPython 3.9 or later. The runtime host needs NumPy,
an accessible RNGD device, and the matching device firmware. Crates are not published to crates.io;
distribution is via prebuilt Python wheels.

## Build the wheel

The client needs Bash, Python 3, rsync, and SSH. Packaging runs on the Linux build host.

Install the compiler version in [the build instructions](../README.md#build-and-test) on the build host.
From this checkout, set `FURIVS_BUILD` and run the build and packaging command.

```bash
export FURIVS_BUILD=<user>@<build-host>
scripts/build_wheel.sh
```

The script requires `FURIVS_BUILD` (`<user>@<build-host>`). It builds with SDK 0.10.0 into
`target/opt-0.10.0` and copies the current version's wheel to `dist`. Set `CARGO_TARGET_DIR` to choose
another dedicated build-output directory on the build host. The source sync preserves that directory.
Use a separate directory for each SDK version.

If you already built the production extension, package it on the Linux build host without recompiling
its device images.

```bash
python3 scripts/package_wheel.py
```

The helper reads the workspace version, strips debug symbols from a temporary copy of the extension,
and replaces the current wheel after packaging succeeds. It includes the README in package metadata
and writes checksums for every wheel entry. It leaves the source extension unchanged.

Failure hooks are compiled only into the Rust unit-test binary.

## Verify on RNGD

Copy the wheel and the check scripts to the RNGD evaluation host (configured via `FURIVS_EVAL` for
`scripts/run.sh`), preserving the paths below. Extract the wheel and run the checks from the copied checkout.
Replace the filename if the workspace version has changed.

```bash
python3 -m zipfile -e furivs-0.1.0-cp39-abi3-linux_x86_64.whl /tmp/furivs-release
python3 furivs-py/tests/test_index_features.py /tmp/furivs-release
python3 furivs-py/tests/test_index_lifecycle.py /tmp/furivs-release
python3 furivs-py/tests/test_server_validation.py /tmp/furivs-release
python3 furivs-py/tests/test_release_safety.py /tmp/furivs-release
python3 furivs-py/tests/test_emeans.py /tmp/furivs-release
python3 furivs-py/tests/test_emeans_routes.py /tmp/furivs-release
python3 furivs-py/tests/test_emeans_dma.py /tmp/furivs-release
```

All seven scripts must exit successfully. They cover index features (metrics, dtypes, `FlatIndex`,
filtered search), lifecycle/updates, server input validation, zero and constant vectors, malformed
index files, rejected inserts, both centroid trainers, save and reload, routing, and batched DMA.
Keep the output with the wheel's SHA-256 digest.

For a behavior-preserving cleanup, extract the previous wheel into a separate directory. Record its
public behavior, then compare the new wheel against that record.

```bash
python3 scripts/compare_releases.py /tmp/furivs-previous --record baseline.json
python3 scripts/compare_releases.py /tmp/furivs-release --compare baseline.json
```

The comparison covers query IDs, distance bits, vector counts, inserted IDs, overflow, and saved
index bytes across build, insert, delete, compaction, and reload.

For update failure recovery, build the Rust unit-test binary on the build host and run the recovery test on RNGD.

```bash
export FURIVS_BUILD=<user>@<build-host>
export FURIVS_EVAL=<eval-host>
scripts/build.sh 'cargo furiosa-opt test --locked --release -p furivs-kernels --lib --no-run'
# Pass the executable printed by Cargo to scripts/run.sh, followed by:
# update_recovery --ignored --test-threads 1
```

## Install the wheel

On the RNGD host, install the verified wheel from its local path.

```bash
python3 -m pip install --force-reinstall ./furivs-0.1.0-cp39-abi3-linux_x86_64.whl
```

Retain the previous wheel and index files when replacing an installation. Compaction retains the old
storage until replacement uploads and warm-up succeed, so it needs extra HBM during preparation.
See [the API reference](api.md) for index-file limits and recovery after a failed device update.
