#!/usr/bin/env bash
# Copy a built binary (path relative to ~/furivs on the build server) to the RNGD eval server and run it.
# Usage: scripts/run.sh <target/opt-0.10.0/release/...binary> [args...]
set -euo pipefail
BUILD=${FURIVS_BUILD:?Set FURIVS_BUILD=user@build-host}
EVAL=${FURIVS_EVAL:?Set FURIVS_EVAL=user@rngd-host}
RUN_DIR=${FURIVS_RUN_DIR:-'~/furivs-run'}
if [ $# -eq 0 ]; then
    echo "Usage: $0 <built-binary> [args...]" >&2
    exit 2
fi
BIN=$1; shift
NAME=$(basename "$BIN")
ENVS=${RUN_ENV:-}
printf -v COMMAND '%q ' "./$NAME" "$@"
STAGE=$(mktemp -d)
trap 'rm -rf "$STAGE"' EXIT
scp -q "$BUILD:furivs/$BIN" "$STAGE/$NAME"
ssh -o BatchMode=yes "$EVAL" "mkdir -p $RUN_DIR"
scp -q "$STAGE/$NAME" "$EVAL:$RUN_DIR/$NAME"
ssh -o BatchMode=yes "$EVAL" "cd $RUN_DIR && $ENVS $COMMAND"
