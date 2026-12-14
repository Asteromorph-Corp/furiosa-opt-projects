#!/usr/bin/env bash
# Build and package the Python extension on $FURIVS_BUILD, then copy the current wheel.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BUILD=${FURIVS_BUILD:?Set FURIVS_BUILD=user@build-host}
WHEEL=$(python3 "$ROOT/scripts/package_wheel.py" --print-name)
"$ROOT/scripts/build.sh" 'cargo furiosa-opt build --locked --release -p furivs-py && python3 scripts/package_wheel.py'
mkdir -p "$ROOT/dist"
scp -q "$BUILD:furivs/dist/$WHEEL" "$ROOT/dist/$WHEEL"
ls -lh "$ROOT/dist/$WHEEL"
