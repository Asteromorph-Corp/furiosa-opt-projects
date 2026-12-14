#!/usr/bin/env bash
# Usage: scripts/gather-hazards.sh KERNEL_DIR [LANES]
# Fail on a kernel whose gather reads a table its own launch wrote.
# KERNEL_DIR: a build's $CARGO_TARGET_DIR/furiosa-opt/kernel/furiboltz2.
set -euo pipefail
cd "$(dirname "$0")/.."
kernels=$1 lanes=${2:-3}
out="${CARGO_TARGET_DIR:-target}/gather-hazards"
mkdir -p "$out/schedules"
export RUSTFLAGS="$(cat scripts/rustflags.txt)"
lane() {
	local name crate
	while IFS= read -r name; do
		crate=${name%%::*}
		touch "crates/${crate//_/-}/src/lib.rs" # a crate cargo finds fresh lowers no kernel
		CARGO_TARGET_DIR="$out/lane$1" FURIOSA_OPT_OUT_DIR="$out/lane$1/kernels" cargo +nightly-2026-05-01 furiosa-opt \
			compile -p "${crate//_/-}" --exact "${name#*::}" --dump-schedule "$out/schedules/$name.schedule.json" \
			> "$out/schedules/$name.log" 2>&1 || { echo "compile failed: $name ($out/schedules/$name.log)" >&2; return 1; }
	done
}
ls "$kernels" | sed 's/\.bin$//' | sort > "$out/kernels.txt"
pids=()
for i in $(seq 0 $((lanes - 1))); do
	awk -v n="$lanes" -v i="$i" 'NR % n == i' "$out/kernels.txt" | lane "$i" &
	pids+=($!)
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
((failed == 0))
python3 scripts/gather-hazards.py "$out"/schedules/*.schedule.json
