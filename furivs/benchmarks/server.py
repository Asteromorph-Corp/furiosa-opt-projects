#!/usr/bin/env python3
"""Concurrent Python client benchmark against furivs.Server (1 query per request)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import threading
import time

import numpy as np

_BENCH_DIR = str(Path(__file__).resolve().parent)
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

from texmex import read_vecs, recall  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure concurrent single-query throughput and latency on furivs.Server.",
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

    furivs.init()

    ds_dir = Path(args.dataset_dir)
    name = ds_dir.name
    q = read_vecs(str(ds_dir / f"{name}_query.fvecs"), "<f4")
    gt = read_vecs(str(ds_dir / f"{name}_groundtruth.ivecs"), "<i4")

    with furivs.Server.load(args.index_path) as srv:
        for num_threads in [1, 4, 16, 64, 128]:
            n = min(len(q), 1000 if num_threads < 16 else 10000)
            found: list[np.ndarray | None] = [None] * n
            lat: list[float] = []
            nxt = [0]
            lock = threading.Lock()

            def client() -> None:
                while True:
                    with lock:
                        i = nxt[0]
                        nxt[0] += 1
                    if i >= n:
                        return
                    t0 = time.perf_counter()
                    ids, _ = srv.search(q[i : i + 1], 10, args.nprobe)
                    dt = time.perf_counter() - t0
                    found[i] = ids[0]
                    with lock:
                        lat.append(dt)

            t_start = time.perf_counter()
            workers = [threading.Thread(target=client) for _ in range(num_threads)]
            for w in workers:
                w.start()
            for w in workers:
                w.join()
            wall = time.perf_counter() - t_start

            rec = recall(found, gt[:n])
            lat_sorted = np.sort(lat)
            p50_ms = lat_sorted[len(lat_sorted) // 2] * 1e3
            p95_ms = lat_sorted[int(len(lat_sorted) * 0.95)] * 1e3
            print(
                f"{num_threads:4d} threads: R@10 {rec:.4f}, {n / wall:7.0f} QPS, "
                f"p50 {p50_ms:.2f} ms, p95 {p95_ms:.2f} ms"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
