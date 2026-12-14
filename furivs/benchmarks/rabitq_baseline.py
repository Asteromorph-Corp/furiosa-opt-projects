"""RaBitQ-Library baselines on a CPU host.

Usage: python rabitq_baseline.py <texmex-dir> <name> <l2|ip> <out.jsonl> <ivf|hnsw|symqg> [threads] [nlist]

Build settings follow RaBitQ-Library's benchmark: IVF RaBitQKMeans 10 iters seed 42;
HNSW M=16 efC=200 over 16 clusters; SymphonyQG degree 32 efC=200 (pipnn init).
The search sweep (nprobe / ef) finds the operating point (smallest setting with
Recall@10 >= 0.90); the batch-size and concurrency scenarios are measured there.
"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np

_BENCH_DIR = str(Path(__file__).resolve().parent)
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

from rabitq_adapter import build_index, kmeans  # noqa: E402
from texmex import read_vecs, recall  # noqa: E402

K = 10
TARGET = 0.90
BATCHES = [1, 16, 128, 1024]
CONCURRENCY = [1, 4, 16, 64, 128]
SWEEP = {
    "ivf": ("nprobe", [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]),
    "hnsw": ("ef", [16, 32, 64, 128, 256, 512, 1024]),
    "symqg": ("ef", [16, 32, 64, 128, 256, 512, 1024]),
}
# Storage variants: IVF/HNSW total bits (32 = raw rerank), SymphonyQG quantization bits (0 = raw).
VARIANTS = {"ivf": [5, 9, 32], "hnsw": [5, 9], "symqg": [0, 4, 8]}


def main():
    d, name, metric, out, method = sys.argv[1:6]
    threads = int(sys.argv[6]) if len(sys.argv) > 6 else 16
    nlist = int(sys.argv[7]) if len(sys.argv) > 7 else 4096
    base = read_vecs(f"{d}/{name}_base.fvecs", "<f4")
    queries = read_vecs(f"{d}/{name}_query.fvecs", "<f4")
    gt = read_vecs(f"{d}/{name}_groundtruth.ivecs", "<i4")
    param, grid = SWEEP[method]
    with open(out, "a", encoding="utf-8") as log:
        def emit(**rec):
            rec.update(dataset=name, method=method, threads=threads)
            if method == "ivf":
                rec["nlist"] = nlist
            line = json.dumps(rec)
            print(line, flush=True)
            log.write(line + "\n")

        km, train_s = None, 0.0
        if method in ("ivf", "hnsw"):
            t = time.perf_counter()
            km = kmeans(base, nlist if method == "ivf" else 16, metric, threads)
            train_s = time.perf_counter() - t

        for bits in VARIANTS[method]:
            t = time.perf_counter()
            index = build_index(base, method, bits, metric, threads, km)
            emit(kind="build", bits=bits, train_s=train_s, construct_s=time.perf_counter() - t)

            def search(q, value, nt):
                return index.search(q, K, value, num_threads=nt)

            search(queries[:100], grid[len(grid) // 2], threads)  # warmup
            op = None
            for value in grid:
                t = time.perf_counter()
                ids, _ = search(queries, value, threads)
                s = time.perf_counter() - t
                r = recall(ids, gt)
                emit(kind="sweep", bits=bits, **{param: value}, recall=r, qps=len(queries) / s)
                if op is None and r >= TARGET:
                    op = value
            if op is None:
                continue

            for b in [b for b in BATCHES if b <= len(queries)]:
                lat = []
                for i in range(0, len(queries) - b + 1, b):
                    t = time.perf_counter()
                    search(queries[i : i + b], op, threads)
                    lat.append(time.perf_counter() - t)
                emit(
                    kind="batch",
                    bits=bits,
                    **{param: op},
                    batch=b,
                    qps=len(lat) * b / sum(lat),
                    p50_ms=1e3 * float(np.percentile(lat, 50)),
                    p95_ms=1e3 * float(np.percentile(lat, 95)),
                )

            def one(i):
                t = time.perf_counter()
                search(queries[i : i + 1], op, 1)
                return time.perf_counter() - t

            for c in CONCURRENCY:
                with ThreadPoolExecutor(c) as pool:
                    t = time.perf_counter()
                    lat = list(pool.map(one, range(len(queries))))
                    s = time.perf_counter() - t
                emit(
                    kind="concurrency",
                    bits=bits,
                    **{param: op},
                    concurrency=c,
                    qps=len(queries) / s,
                    p50_ms=1e3 * float(np.percentile(lat, 50)),
                    p95_ms=1e3 * float(np.percentile(lat, 95)),
                )


if __name__ == "__main__":
    main()
