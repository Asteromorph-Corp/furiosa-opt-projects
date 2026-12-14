#!/usr/bin/env bash
# Sync the workspace to the build server and run a command there (never builds on the eval server).
# Usage: scripts/build.sh [shell-command] or scripts/build.sh executable [args...]   (runs in ~/furivs on $FURIVS_BUILD)
set -euo pipefail
BUILD=${FURIVS_BUILD:?Set FURIVS_BUILD=user@build-host}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TARGET_DIR=${CARGO_TARGET_DIR:-target/opt-0.10.0}
REMOTE_ROOT=
if [[ "$TARGET_DIR" == /* ]]; then
    REMOTE_ROOT=$(ssh -o BatchMode=yes "$BUILD" 'printf "%s/furivs" "$HOME"')
fi
TARGET_EXCLUDE=$(python3 -c '
import posixpath, sys
target, root = sys.argv[1:]
target = posixpath.relpath(target, root) if root else posixpath.normpath(target)
if target == ".":
    sys.exit("CARGO_TARGET_DIR must not be the source checkout itself")
if target != ".." and not target.startswith("../"):
    print("/" + target.translate(str.maketrans({"\\": "\\\\", "*": "\\*", "?": "\\?", "[": "\\["})))
' "$TARGET_DIR" "$REMOTE_ROOT")
EXCLUDES=(--exclude target --exclude .tmp --exclude .git --exclude .audit --exclude dist --exclude __pycache__)
if [ -n "$TARGET_EXCLUDE" ]; then EXCLUDES+=(--exclude "$TARGET_EXCLUDE"); fi
rsync -az --delete "${EXCLUDES[@]}" "$ROOT/" "$BUILD:furivs/"
[ $# -eq 0 ] && exit 0
if [ $# -eq 1 ]; then
    COMMAND=$1
else
    printf -v COMMAND '%q ' "$@"
fi
printf -v TARGET '%q' "$TARGET_DIR"
ssh -o BatchMode=yes "$BUILD" "set -o pipefail; source ~/.cargo/env && export PATH=\"\$HOME/.local/share/furivs/furiosa-opt-0.10.0/bin:\$PATH\" && export CARGO_TARGET_DIR=$TARGET && cd ~/furivs && $COMMAND"
