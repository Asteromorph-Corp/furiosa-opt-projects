#!/usr/bin/env bash
# Usage: scripts/lint.sh [-- CLIPPY_ARGS]
# Clippy without and with `backend="npu"`, then the device type check.
set -euo pipefail
cd "$(dirname "$0")/.."
flags="$(cat scripts/rustflags.txt)"
args=(--locked --workspace --lib --bins --tests)
target="${CARGO_TARGET_DIR:-target}"
RUSTFLAGS="$flags" CARGO_TARGET_DIR="$target/lint" cargo +nightly-2026-05-01 clippy "${args[@]}" "$@"
RUSTFLAGS="$flags --cfg backend=\"npu\"" CARGO_TARGET_DIR="$target/lint-npu" cargo +nightly-2026-05-01 clippy "${args[@]}" "$@"
RUSTFLAGS="$flags" CARGO_TARGET_DIR="$target" cargo +nightly-2026-05-01 furiosa-opt check "${args[@]}"
