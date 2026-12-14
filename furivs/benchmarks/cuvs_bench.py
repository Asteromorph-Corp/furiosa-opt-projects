#!/usr/bin/env python3
"""cuVS GPU benchmark harness for fair apples-to-apples comparison against furivs (RNGD).

Supports the exact same TEXMEX .fvecs/.ivecs datasets (sift, gist, deep10m, dbpedia)
via benchmarks/texmex.py as well as reproducible synthetic (n, nq, dim, metric) workloads,
benchmarking cuvs.neighbors.ivf_flat and cuvs.neighbors.ivf_pq.

Measurement protocol (matching furivs):
  - Build time: wall time from host NumPy base array -> GPU upload -> cuVS build -> stream sync.
  - Warmup: one untimed end-to-end pass before timed measurements (excluded from timing).
  - End-to-end (E2E) search: host->device query transfer (cp.asarray), cuVS search,
    stream.synchronize(), and device->host result readback (cp.asnumpy) in the timed loop.
  - GPU-only search: queries pre-resident on GPU, cuVS search + stream.synchronize(),
    reported separately and clearly labeled.
  - QPS: median across --passes timed passes; p50/p95 batch latency across all timed batches.
  - Power (--power): background nvidia-smi power.draw polling every 100 ms during E2E passes,
    reporting Avg Power (W), QPS/W, and QPS/kW.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np

# Allow running from repo root or from inside benchmarks/.
_BENCH_DIR = str(Path(__file__).resolve().parent)
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

from common import (  # noqa: E402
    BackgroundPowerSampler,
    JsonlWriter,
    attach_power_metrics,
    format_md_table,
    load_dataset,
    parse_int_list,
    summarize_latencies,
)
from texmex import recall  # noqa: E402

_METRIC_TO_CUVS = {
    "l2": "sqeuclidean",
    "ip": "inner_product",
    "cosine": "cosine",
}

_DEFAULT_SCENARIO_BATCHES = "1,16,64,128,1024,full"


def _parse_scenario_batches(spec: str) -> list[int | str]:
    out: list[int | str] = []
    for raw in spec.split(","):
        tok = raw.strip().lower()
        if not tok:
            continue
        if tok == "full":
            out.append("full")
        else:
            val = int(tok)
            if val <= 0:
                raise ValueError(f"scenario batch size must be positive, got {val}")
            out.append(val)
    if not out:
        raise ValueError(f"expected non-empty scenario batch list, got {spec!r}")
    return out


def compute_exact_gt_gpu(
    cp: Any,
    base: np.ndarray,
    queries: np.ndarray,
    k: int,
    metric: str,
    base_chunk: int = 65_536,
    query_chunk: int = 256,
) -> np.ndarray:
    """Computes exact top-k ground truth in float32 on GPU in bounded memory chunks."""
    n = len(base)
    nq = len(queries)
    k_eff = min(k, n)
    gt = np.empty((nq, k_eff), dtype=np.int32)

    q_f32 = queries.astype(np.float32, copy=False)
    if metric == "cosine":
        qn = np.linalg.norm(q_f32, axis=1, keepdims=True)
        q_f32 = q_f32 / np.where(qn > 0, qn, 1.0)

    for q0 in range(0, nq, query_chunk):
        q1 = min(nq, q0 + query_chunk)
        qb = cp.asarray(q_f32[q0:q1])
        m = q1 - q0

        best_scores = cp.full((m, k_eff), cp.inf if metric == "l2" else -cp.inf, dtype=cp.float32)
        best_ids = cp.full((m, k_eff), -1, dtype=cp.int32)

        for b0 in range(0, n, base_chunk):
            b1 = min(n, b0 + base_chunk)
            xb = cp.asarray(base[b0:b1], dtype=cp.float32)
            if metric == "cosine":
                xn = cp.linalg.norm(xb, axis=1, keepdims=True)
                xb = xb / cp.where(xn > 0, xn, 1.0)
                scores = qb @ xb.T
            elif metric == "ip":
                scores = qb @ xb.T
            else:
                # Squared L2 (omits ||q||^2 which is constant per query).
                x_norm2 = cp.sum(xb * xb, axis=1, keepdims=True).T
                scores = x_norm2 - 2.0 * (qb @ xb.T)

            chunk_k = min(k_eff, b1 - b0)
            if metric == "l2":
                local_idx = cp.argpartition(scores, chunk_k - 1, axis=1)[:, :chunk_k]
            else:
                local_idx = cp.argpartition(-scores, chunk_k - 1, axis=1)[:, :chunk_k]

            rows = cp.arange(m)[:, None]
            cand_scores = scores[rows, local_idx]
            cand_ids = (local_idx + b0).astype(cp.int32)

            merged_scores = cp.concatenate([best_scores, cand_scores], axis=1)
            merged_ids = cp.concatenate([best_ids, cand_ids], axis=1)

            if metric == "l2":
                top_pos = cp.argpartition(merged_scores, k_eff - 1, axis=1)[:, :k_eff]
            else:
                top_pos = cp.argpartition(-merged_scores, k_eff - 1, axis=1)[:, :k_eff]

            best_scores = merged_scores[rows, top_pos]
            best_ids = merged_ids[rows, top_pos]

        rows = cp.arange(m)[:, None]
        order = cp.argsort(best_scores if metric == "l2" else -best_scores, axis=1)
        gt[q0:q1] = cp.asnumpy(best_ids[rows, order])

    cp.get_default_memory_pool().free_all_blocks()
    return gt


def query_gpu_name(gpu_idx: int) -> str:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", str(gpu_idx)],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().splitlines()[0].strip()
    except OSError:
        pass
    return f"GPU {gpu_idx}"


class NvidiaPowerMonitor(BackgroundPowerSampler):
    """Background sampler for NVIDIA GPU power.draw (Watts) via nvidia-smi every 100 ms."""

    def __init__(self, gpu_idx: int, enabled: bool = True, interval_s: float = 0.1) -> None:
        self._cmd = [
            "nvidia-smi",
            "--query-gpu=power.draw",
            "--format=csv,noheader,nounits",
            "-i",
            str(gpu_idx),
        ]
        super().__init__(
            self._read_nvidia_watts,
            enabled=enabled,
            interval_s=interval_s,
            join_timeout_s=3.0,
        )

    def _read_nvidia_watts(self) -> float | None:
        try:
            res = subprocess.run(
                self._cmd,
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
            if res.returncode != 0:
                return None
            txt = res.stdout.strip().splitlines()[0].strip()
            val = float(txt)
            return val if val > 0.0 else None
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            return None


def _build_cuvs_index(
    cp: Any,
    mod: Any,
    index_type: str,
    base: np.ndarray,
    nlist: int,
    cuvs_metric: str,
    args: argparse.Namespace,
) -> tuple[Any, float]:
    """Builds a cuVS IVF-Flat or IVF-PQ index, timing host->GPU upload + build + sync."""
    if index_type == "ivf_flat":
        index_params = mod.IndexParams(
            n_lists=nlist,
            metric=cuvs_metric,
            kmeans_n_iters=args.kmeans_iters,
        )
    else:
        pq_kwargs: dict[str, Any] = {
            "n_lists": nlist,
            "metric": cuvs_metric,
            "pq_bits": args.pq_bits,
            "kmeans_n_iters": args.kmeans_iters,
        }
        if args.pq_dim > 0:
            pq_kwargs["pq_dim"] = args.pq_dim
        index_params = mod.IndexParams(**pq_kwargs)

    stream = cp.cuda.get_current_stream()
    stream.synchronize()
    t0 = time.perf_counter()
    base_gpu = cp.asarray(base)
    index = mod.build(index_params, base_gpu)
    stream.synchronize()
    build_s = time.perf_counter() - t0

    # cuVS copies data into its internal inverted lists; release staging buffer.
    del base_gpu
    cp.get_default_memory_pool().free_all_blocks()
    return index, build_s


def _bench_search_e2e_and_gpu(
    cp: Any,
    mod: Any,
    index: Any,
    queries_host: np.ndarray,
    k: int,
    nprobe: int,
    batch_size: int,
    passes: int,
    pmon: NvidiaPowerMonitor,
    run_gpu_only: bool = True,
) -> dict[str, Any]:
    """Runs timed E2E (H2D + search + sync + D2H) and optional GPU-only search loops."""
    nq = len(queries_host)
    bs = min(nq, max(1, batch_size))
    search_params = mod.SearchParams(n_probes=nprobe)
    stream = cp.cuda.get_current_stream()

    e2e_pass_qps: list[float] = []
    e2e_batch_lat_ms: list[float] = []
    last_ids = np.empty((nq, k), dtype=np.int64)

    stream.synchronize()
    pmon.start()
    for _ in range(passes):
        t_pass0 = time.perf_counter()
        for start in range(0, nq, bs):
            end = min(nq, start + bs)
            q_batch = queries_host[start:end]
            tb0 = time.perf_counter()
            q_gpu = cp.asarray(q_batch)
            _distances, neighbors = mod.search(search_params, index, q_gpu, k)
            stream.synchronize()
            ids_host = cp.asnumpy(cp.asarray(neighbors))
            e2e_batch_lat_ms.append((time.perf_counter() - tb0) * 1e3)
            last_ids[start:end] = ids_host
        t_pass = time.perf_counter() - t_pass0
        e2e_pass_qps.append(nq / t_pass)
    avg_power_w = pmon.stop()

    qps_e2e = float(np.median(e2e_pass_qps))
    e2e_lat = summarize_latencies(e2e_batch_lat_ms, (50.0, 95.0))

    out: dict[str, Any] = {
        "last_ids": last_ids,
        "qps_e2e": qps_e2e,
        "p50_ms": e2e_lat["p50_ms"],
        "p95_ms": e2e_lat["p95_ms"],
        "avg_power_w": avg_power_w,
    }

    if run_gpu_only:
        queries_gpu = cp.asarray(queries_host)
        stream.synchronize()
        gpu_pass_qps: list[float] = []
        gpu_batch_lat_ms: list[float] = []
        for _ in range(passes):
            t_pass0 = time.perf_counter()
            for start in range(0, nq, bs):
                end = min(nq, start + bs)
                tb0 = time.perf_counter()
                _distances, _neighbors = mod.search(search_params, index, queries_gpu[start:end], k)
                stream.synchronize()
                gpu_batch_lat_ms.append((time.perf_counter() - tb0) * 1e3)
            t_pass = time.perf_counter() - t_pass0
            gpu_pass_qps.append(nq / t_pass)
        del queries_gpu
        gpu_lat = summarize_latencies(gpu_batch_lat_ms, (50.0, 95.0))
        out["qps_gpu_only"] = float(np.median(gpu_pass_qps))
        out["gpu_p50_ms"] = gpu_lat["p50_ms"]
        out["gpu_p95_ms"] = gpu_lat["p95_ms"]

    return out


def _print_cuvs_table(
    title: str,
    first_col_header: str,
    first_col_key: str,
    rows: list[dict[str, Any]],
    k: int,
    run_gpu_only: bool,
) -> None:
    has_power = any("avg_power_w" in r for r in rows)
    print(f"\n### {title}\n")
    headers = [first_col_header, f"Recall@{k}", "E2E QPS (med)"]
    if run_gpu_only:
        headers.append("GPU-only QPS")
    headers.extend(["E2E p50 (ms)", "E2E p95 (ms)"])
    if has_power:
        headers.extend(["Avg Power (W)", "QPS/W", "QPS/kW"])

    table_rows: list[list[str]] = []
    for r in rows:
        trow = [str(r[first_col_key]), f"{r['recall']:.4f}", f"{r['qps_e2e']:,.1f}"]
        if run_gpu_only:
            trow.append(f"{r['qps_gpu_only']:,.1f}")
        trow.extend([f"{r['p50_ms']:.2f}", f"{r['p95_ms']:.2f}"])
        if has_power:
            if "avg_power_w" in r:
                trow.extend(
                    [
                        f"{r['avg_power_w']:.1f}",
                        f"{r['qps_per_w']:.2f}",
                        f"{r['qps_per_kw']:,.0f}",
                    ]
                )
            else:
                trow.extend(["-", "-", "-"])
        table_rows.append(trow)
    print(format_md_table(headers, table_rows))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="cuVS GPU benchmark (IVF-Flat / IVF-PQ) for apples-to-apples comparison with furivs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    ds_grp = p.add_argument_group("dataset")
    ds_grp.add_argument(
        "--dataset-dir",
        default=None,
        help="TEXMEX directory with <name>_{base,query,groundtruth}.{f,i}vecs (e.g. sift, gist, deep10m, dbpedia).",
    )
    ds_grp.add_argument(
        "--dataset-name",
        default=None,
        help="Override dataset file prefix if different from --dataset-dir basename.",
    )
    ds_grp.add_argument("--base", default=None, help="Path to base vectors (.fvecs or .npy).")
    ds_grp.add_argument("--queries", default=None, help="Path to query vectors (.fvecs or .npy).")
    ds_grp.add_argument("--gt", default=None, help="Path to ground truth IDs (.ivecs or .npy).")
    ds_grp.add_argument("--n", type=int, default=100_000, help="Synthetic base vector count.")
    ds_grp.add_argument("--nq", type=int, default=1_000, help="Synthetic query vector count.")
    ds_grp.add_argument("--dim", type=int, default=128, help="Synthetic vector dimension.")
    ds_grp.add_argument("--metric", choices=["l2", "ip", "cosine"], default="l2", help="Distance metric.")
    ds_grp.add_argument(
        "--dtype",
        choices=["float32", "float16", "int8"],
        default="float32",
        help="Input vector dtype (int8 uses global 99.9th-percentile quantization, centered for l2).",
    )
    ds_grp.add_argument("--seed", type=int, default=42, help="RNG seed for synthetic datasets.")

    idx_grp = p.add_argument_group("index")
    idx_grp.add_argument(
        "--index",
        choices=["ivf_flat", "ivf_pq"],
        default="ivf_flat",
        help="cuVS IVF index algorithm.",
    )
    idx_grp.add_argument("--nlist", type=int, default=4096, help="Number of IVF inverted lists (n_lists).")
    idx_grp.add_argument("--kmeans-iters", type=int, default=20, help="K-means iterations during index build.")
    idx_grp.add_argument("--pq-bits", type=int, default=8, help="IVF-PQ bits per sub-quantizer (ivf_pq only).")
    idx_grp.add_argument(
        "--pq-dim",
        type=int,
        default=0,
        help="IVF-PQ sub-quantizer count (0 = cuVS default, ivf_pq only).",
    )

    sw_grp = p.add_argument_group("benchmark")
    sw_grp.add_argument("--nprobes", default="16,32,48,72", help="Comma-separated nprobe sweep values.")
    sw_grp.add_argument(
        "--batch",
        "--batch-size",
        dest="batch",
        type=int,
        default=4096,
        help="Query batch size for the nprobe sweep.",
    )
    sw_grp.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Repeat query set N times with no dedup (e.g. --repeat 10 for steady-state matching furivs REPEAT=10).",
    )
    sw_grp.add_argument("--passes", type=int, default=3, help="Number of timed passes (median QPS reported).")
    sw_grp.add_argument("--k", type=int, default=10, help="Top-k neighbors to retrieve and evaluate Recall@k.")
    sw_grp.add_argument(
        "--target-recall",
        type=float,
        default=0.90,
        help="Target Recall@k operating point used to select nprobe for --scenarios.",
    )
    sw_grp.add_argument(
        "--scenarios",
        action="store_true",
        help="Run batch-size scenarios (1, 16, 64, 128, 1024, full) at the operating-point nprobe.",
    )
    sw_grp.add_argument(
        "--scenario-batches",
        default=_DEFAULT_SCENARIO_BATCHES,
        help="Comma-separated batch sizes for --scenarios ('full' = entire effective query set).",
    )
    sw_grp.add_argument(
        "--scenario-nprobe",
        type=int,
        default=None,
        help="Explicit nprobe for --scenarios (default: smallest swept nprobe with Recall@k >= --target-recall).",
    )
    sw_grp.add_argument(
        "--no-gpu-only",
        action="store_true",
        help="Skip the separate GPU-only (pre-resident queries) timing pass.",
    )
    sw_grp.add_argument(
        "--power",
        action="store_true",
        help="Sample GPU power every 100 ms via nvidia-smi during E2E search passes.",
    )
    sw_grp.add_argument("--gpu", type=int, default=0, help="CUDA GPU index to run on and monitor.")
    sw_grp.add_argument("--json-out", default=None, help="Optional path to append JSONL benchmark records.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.repeat < 1:
        raise ValueError(f"--repeat must be >= 1, got {args.repeat}")
    if args.passes < 1:
        raise ValueError(f"--passes must be >= 1, got {args.passes}")

    try:
        import cupy as cp
        from cuvs.neighbors import ivf_flat, ivf_pq
    except ImportError as exc:
        print(
            f"ERROR: failed to import cupy / cuvs ({exc}).\n"
            "Install RAPIDS cuVS and CuPy for your CUDA version, e.g.:\n"
            "  pip install cuvs-cu12 cupy-cuda12x",
            file=sys.stderr,
        )
        return 1

    cp.cuda.Device(args.gpu).use()
    gpu_name = query_gpu_name(args.gpu)

    ds = load_dataset(args, force_float32=True)
    n, dim = ds.base.shape
    nq_raw = len(ds.queries)
    queries_eff = (
        np.ascontiguousarray(np.tile(ds.queries, (args.repeat, 1)))
        if args.repeat > 1
        else np.ascontiguousarray(ds.queries)
    )
    nq_eff = len(queries_eff)

    nlist = min(args.nlist, n)
    if nlist != args.nlist:
        print(f"[warn] Clamped nlist from {args.nlist} to n={n}")

    cuvs_metric = _METRIC_TO_CUVS[ds.metric]
    mod = ivf_flat if args.index == "ivf_flat" else ivf_pq

    print(
        f"cuVS bench | gpu={args.gpu} ({gpu_name}) | index={args.index} nlist={nlist} | "
        f"dataset={ds.name} n={n:,} nq={nq_raw:,} (repeat={args.repeat}, eff={nq_eff:,}) "
        f"dim={dim} metric={ds.metric} ({cuvs_metric}) dtype={ds.dtype} k={args.k}"
    )

    gt = ds.gt
    if gt is None:
        t0 = time.perf_counter()
        gt = compute_exact_gt_gpu(cp, ds.base, ds.queries, args.k, ds.metric)
        print(f"[gt] Computed exact GPU ground truth in {time.perf_counter() - t0:.2f}s")
    elif gt.shape[1] < args.k:
        raise ValueError(f"ground truth has {gt.shape[1]} neighbors, fewer than --k {args.k}")

    # Build index (timed from host NumPy array -> GPU upload -> build -> sync).
    index, build_s = _build_cuvs_index(cp, mod, args.index, ds.base, nlist, cuvs_metric, args)
    print(f"[build] {args.index} (nlist={nlist}) built in {build_s:.3f}s ({n / build_s:,.0f} vec/s)")

    nprobes = sorted({min(p, nlist) for p in parse_int_list(args.nprobes) if p > 0})
    batch_size = min(nq_eff, max(1, args.batch))
    run_gpu_only = not args.no_gpu_only

    # Warmup: one untimed end-to-end pass over min(nq_eff, max(100, batch_size)).
    warm_n = min(nq_eff, max(100, batch_size))
    warm_params = mod.SearchParams(n_probes=nprobes[0])
    stream = cp.cuda.get_current_stream()
    q_warm = cp.asarray(queries_eff[:warm_n])
    _d, warm_nb = mod.search(warm_params, index, q_warm, args.k)
    stream.synchronize()
    _ = cp.asnumpy(cp.asarray(warm_nb))
    del q_warm, warm_nb

    pmon = NvidiaPowerMonitor(args.gpu, enabled=args.power, interval_s=0.1)
    writer = JsonlWriter(args.json_out)
    meta: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "engine": "cuvs",
        "gpu_idx": args.gpu,
        "gpu_name": gpu_name,
        "index": args.index,
        "nlist": int(nlist),
        "dataset": ds.name,
        "n": int(n),
        "nq": int(nq_raw),
        "repeat": int(args.repeat),
        "nq_eff": int(nq_eff),
        "dim": int(dim),
        "metric": ds.metric,
        "cuvs_metric": cuvs_metric,
        "dtype": ds.dtype,
        "k": int(args.k),
        "build_s": round(build_s, 4),
    }
    if args.index == "ivf_pq":
        meta["pq_bits"] = int(args.pq_bits)
        if args.pq_dim > 0:
            meta["pq_dim"] = int(args.pq_dim)

    sweep_rows: list[dict[str, Any]] = []
    for nprobe in nprobes:
        res = _bench_search_e2e_and_gpu(
            cp=cp,
            mod=mod,
            index=index,
            queries_host=queries_eff,
            k=args.k,
            nprobe=nprobe,
            batch_size=batch_size,
            passes=args.passes,
            pmon=pmon,
            run_gpu_only=run_gpu_only,
        )
        # Evaluate Recall@k on the canonical (unrepeated) query set against GT.
        rec = recall(res["last_ids"][:nq_raw], gt, k=args.k)

        row: dict[str, Any] = {
            **meta,
            "mode": "sweep",
            "nprobe": int(nprobe),
            "batch_size": int(batch_size),
            "passes": int(args.passes),
            "recall": round(rec, 6),
            "qps_e2e": round(res["qps_e2e"], 2),
            "p50_ms": round(res["p50_ms"], 3),
            "p95_ms": round(res["p95_ms"], 3),
        }
        if run_gpu_only:
            row["qps_gpu_only"] = round(res["qps_gpu_only"], 2)
            row["gpu_p50_ms"] = round(res["gpu_p50_ms"], 3)
            row["gpu_p95_ms"] = round(res["gpu_p95_ms"], 3)
        attach_power_metrics(row, res["qps_e2e"], res["avg_power_w"])

        sweep_rows.append(row)
        writer.write(row)

    _print_cuvs_table(
        title=(
            f"cuVS {args.index} Sweep (Build: {build_s:.2f}s, nlist={nlist}, "
            f"batch={batch_size}, repeat={args.repeat}, passes={args.passes})"
        ),
        first_col_header="nprobe",
        first_col_key="nprobe",
        rows=sweep_rows,
        k=args.k,
        run_gpu_only=run_gpu_only,
    )

    if args.scenarios:
        if args.scenario_nprobe is not None:
            op_nprobe = min(args.scenario_nprobe, nlist)
            op_note = "explicit"
        else:
            passing = [r for r in sweep_rows if r["recall"] >= args.target_recall]
            if passing:
                op_nprobe = passing[0]["nprobe"]
                op_note = f"min nprobe >= {args.target_recall:.2f} recall"
            else:
                op_nprobe = sweep_rows[-1]["nprobe"]
                op_note = f"highest swept (target {args.target_recall:.2f} not reached)"

        raw_specs = _parse_scenario_batches(args.scenario_batches)
        resolved_batches: list[tuple[str, int]] = []
        seen_bs: set[int] = set()
        for spec in raw_specs:
            if spec == "full":
                resolved_batches.append((f"full ({nq_eff})", nq_eff))
                seen_bs.add(nq_eff)
            else:
                bs_val = int(spec)
                if bs_val <= nq_eff and bs_val not in seen_bs:
                    resolved_batches.append((str(bs_val), bs_val))
                    seen_bs.add(bs_val)

        scen_rows: list[dict[str, Any]] = []
        for label, bs_val in resolved_batches:
            res = _bench_search_e2e_and_gpu(
                cp=cp,
                mod=mod,
                index=index,
                queries_host=queries_eff,
                k=args.k,
                nprobe=op_nprobe,
                batch_size=bs_val,
                passes=args.passes,
                pmon=pmon,
                run_gpu_only=run_gpu_only,
            )
            rec = recall(res["last_ids"][:nq_raw], gt, k=args.k)
            row = {
                **meta,
                "mode": "scenario",
                "scenario_label": label,
                "nprobe": int(op_nprobe),
                "batch_size": int(bs_val),
                "passes": int(args.passes),
                "recall": round(rec, 6),
                "qps_e2e": round(res["qps_e2e"], 2),
                "p50_ms": round(res["p50_ms"], 3),
                "p95_ms": round(res["p95_ms"], 3),
            }
            if run_gpu_only:
                row["qps_gpu_only"] = round(res["qps_gpu_only"], 2)
                row["gpu_p50_ms"] = round(res["gpu_p50_ms"], 3)
                row["gpu_p95_ms"] = round(res["gpu_p95_ms"], 3)
            attach_power_metrics(row, res["qps_e2e"], res["avg_power_w"])

            scen_rows.append(row)
            writer.write(row)

        _print_cuvs_table(
            title=f"Batch Scenarios (nprobe={op_nprobe}, {op_note}, passes={args.passes})",
            first_col_header="Batch",
            first_col_key="scenario_label",
            rows=scen_rows,
            k=args.k,
            run_gpu_only=run_gpu_only,
        )

    if args.json_out:
        print(f"\nWrote JSONL report to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
