#!/usr/bin/env python3
"""Quick end-to-end smoke benchmark for furivs.Index (batch search, filter, lifecycle)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

_BENCH_DIR = str(Path(__file__).resolve().parent)
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

from texmex import read_vecs, recall  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure furivs.Index search, filter, insert/delete/compact, and save/load.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset-dir", required=True, help="TEXMEX dataset directory (e.g. sift).")
    parser.add_argument("--index-path", required=True, help="Pre-built .ivf index path.")
    parser.add_argument("--nprobe", type=int, default=32, help="Number of inverted lists to probe.")
    parser.add_argument("--furivs-path", default=None, help="Optional directory containing the furivs extension.")
    args = parser.parse_args(argv)

    if args.furivs_path:
        sys.path.insert(0, args.furivs_path)

    import furivs

    print("cores for rayon:", furivs.init())

    ds_dir = Path(args.dataset_dir)
    name = ds_dir.name
    base = read_vecs(str(ds_dir / f"{name}_base.fvecs"), "<f4")
    q = read_vecs(str(ds_dir / f"{name}_query.fvecs"), "<f4")
    gt = read_vecs(str(ds_dir / f"{name}_groundtruth.ivecs"), "<i4")

    t0 = time.perf_counter()
    with furivs.Index.load(args.index_path) as idx:
        print(
            f"load {time.perf_counter() - t0:.2f} s, family {idx.family}, "
            f"len {len(idx)}, dim {idx.dim}"
        )

        for b in [1, 16, 64, 1000, 10000]:
            if b > len(q):
                continue
            ts = []
            last_r = 0
            ids = np.empty((0, 10), dtype=np.uint32)
            stop = min(1000, 20 * b) if b < 1000 else b
            for r in range(0, min(stop, len(q) - b + 1), b):
                t = time.perf_counter()
                ids, _ = idx.search(q[r : r + b], k=10, nprobe=args.nprobe)
                ts.append(time.perf_counter() - t)
                last_r = r
            print(
                f"batch {b}: p50 {np.median(ts) * 1e3:.2f} ms over {len(ts)} calls, "
                f"R@10 {recall(ids, gt[last_r : last_r + b]):.4f}, {ids.dtype} {ids.shape}"
            )

        q_10x = np.repeat(q, 10, axis=0)
        t = time.perf_counter()
        idx.search(q_10x, k=10, nprobe=args.nprobe)
        dt = time.perf_counter() - t
        print(f"{len(q_10x):,} queries: {len(q_10x) / dt:.0f} QPS")

        mask = np.zeros(len(base), dtype=bool)
        mask[::10] = True
        flt = furivs.Filter(mask)
        n_flt = min(1000, len(q))
        for _ in range(2):
            t = time.perf_counter()
            ids, _ = idx.search(q[:n_flt], 10, max(args.nprobe, 64), allow=flt)
            dt = time.perf_counter() - t
        print(
            f"filter 10%: {dt * 1e3:.1f} ms for {n_flt} (cached tables), "
            f"disallowed returned: {(~mask[ids]).sum()}"
        )

    n_init = int(len(base) * 0.9)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="furivs_index_bench_") as tmp_dir:
        tmp_path = str(Path(tmp_dir) / "py.ivf")
        with furivs.Index.build(base[:n_init], metric="l2") as small:
            print(f"build {n_init:,}: {time.perf_counter() - t0:.1f} s")
            new = small.insert(base[n_init:])
            print("inserted", len(new), "first id", new[0], "overflow", small.overflow)
            ids, _ = small.search(q, 10, args.nprobe)
            print(f"after insert R@10 {recall(ids, gt):.4f}")
            print("deleted", small.delete(gt[:, 0].astype(np.uint32)))
            ids, _ = small.search(q, 10, args.nprobe)
            print("deleted ids returned:", np.isin(ids, gt[:, 0]).sum())
            small.compact()
            print("compacted, overflow", small.overflow, "len", len(small))
            ids1, _ = small.search(q, 10, args.nprobe)
            small.save(tmp_path)

        with furivs.Index.load(tmp_path) as again:
            ids2, _ = again.search(q, 10, args.nprobe)
            print("reload identical:", np.array_equal(ids1, ids2))
            try:
                again.search(q[:, : q.shape[1] // 2], 10, args.nprobe)
            except Exception as exc:
                print("bad dim ->", type(exc).__name__, exc)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
