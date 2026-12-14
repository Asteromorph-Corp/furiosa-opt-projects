#!/usr/bin/env python3
"""VectorDBBench-style benchmark harness for furivs on Furiosa RNGD.

Supports real datasets (.fvecs/.ivecs or .npy) and reproducible synthetic
workloads across arbitrary (n, dim, metric, dtype), with exact ground truth
computed via furivs.FlatIndex.

Modes:
  - offline:     nprobe sweep measuring Recall@k, QPS (median of passes), p50/p95 batch latency, build time.
  - concurrency: closed-loop concurrent serving sweep on furivs.Server with optional RNGD hwmon power
                 telemetry (Avg Power W, QPS/W, QPS/kW, 15 kW rack-equivalent QPS) and p95 latency SLO check.
  - filtered:    selectivity sweep (e.g., 1%, 10%, 50%) via furivs.Server + furivs.Filter vs exact filtered GT.
  - streaming:   build 90% -> insert 10% -> delete 1% -> compact -> search, verifying recall and 0 deleted IDs.
  - all:         runs offline, concurrency, filtered, and streaming in sequence.
"""

from __future__ import annotations

import argparse
import glob
import itertools
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any

import numpy as np

# Allow running from repo root or from inside benchmarks/.
_BENCH_DIR = str(Path(__file__).resolve().parent)
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

from common import (  # noqa: E402
    BackgroundPowerSampler,
    Dataset,
    JsonlWriter,
    attach_power_metrics,
    format_md_table,
    load_dataset,
    parse_float_list,
    parse_int_list,
    summarize_latencies,
)
from texmex import recall  # noqa: E402

_SENTINEL_ID = np.uint32(0xFFFFFFFF)
_FURIOSA_PCI_VENDOR = "0x1ed2"


def _flat_search_batched(flat: Any, queries: np.ndarray, k: int, batch_size: int = 1000) -> np.ndarray:
    nq = len(queries)
    out = np.empty((nq, k), dtype=np.uint32)
    for start in range(0, nq, batch_size):
        end = min(nq, start + batch_size)
        ids, _ = flat.search(queries[start:end], k=k)
        out[start:end] = ids
    return out


def compute_exact_gt(
    furivs: Any,
    base: np.ndarray,
    queries: np.ndarray,
    k: int,
    metric: str,
    allowed_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Computes exact top-k ground truth using furivs.FlatIndex (closes device handle before returning)."""
    if allowed_ids is not None:
        subset = np.ascontiguousarray(base[allowed_ids])
        k_eff = min(k, len(allowed_ids))
        with furivs.FlatIndex.build(subset, metric=metric) as flat:
            local_ids = _flat_search_batched(flat, queries, k_eff)
        return allowed_ids[local_ids]

    k_eff = min(k, len(base))
    with furivs.FlatIndex.build(base, metric=metric) as flat:
        return _flat_search_batched(flat, queries, k_eff)


def discover_hwmon_power_sensors(explicit_path: str | None = None) -> list[tuple[str, str]]:
    """Discovers RNGD hwmon power1_average sensors. Returns list of (path, label)."""
    if explicit_path:
        sensors: list[tuple[str, str]] = []
        for raw in explicit_path.split(","):
            p = raw.strip()
            if p and os.path.isfile(p):
                label = Path(p).parent.name
                name_file = Path(p).parent / "name"
                if name_file.is_file():
                    try:
                        label = f"{label}:{name_file.read_text().strip()}"
                    except OSError:
                        pass
                sensors.append((p, label))
        return sensors

    candidates = sorted(glob.glob("/sys/class/hwmon/hwmon*/power1_average"))
    rngd_matches: list[tuple[str, str]] = []
    fallback: list[tuple[str, str]] = []

    for path in candidates:
        hwmon_dir = Path(path).parent
        name = ""
        try:
            name_file = hwmon_dir / "name"
            if name_file.is_file():
                name = name_file.read_text().strip()
        except OSError:
            pass

        vendor = ""
        try:
            vendor_file = hwmon_dir / "device" / "vendor"
            if vendor_file.is_file():
                vendor = vendor_file.read_text().strip().lower()
        except OSError:
            pass

        try:
            val = int(Path(path).read_text().strip())
            if val <= 0:
                continue
        except (OSError, ValueError):
            continue

        label = f"{hwmon_dir.name}:{name}" if name else hwmon_dir.name
        lower_name = name.lower()
        if "rngd" in lower_name or "furiosa" in lower_name or vendor == _FURIOSA_PCI_VENDOR:
            rngd_matches.append((path, label))
        else:
            fallback.append((path, label))

    return rngd_matches if rngd_matches else fallback


class PowerMonitor(BackgroundPowerSampler):
    """Background sampler for Linux hwmon power1_average (microwatts -> Watts)."""

    def __init__(self, sensors: list[tuple[str, str]], interval_s: float = 0.05) -> None:
        self._sensors = sensors
        super().__init__(
            self._read_hwmon_watts,
            enabled=bool(sensors),
            interval_s=interval_s,
            join_timeout_s=2.0,
        )

    def _read_hwmon_watts(self) -> float | None:
        total_uw = 0
        count = 0
        for path, _ in self._sensors:
            try:
                val = int(Path(path).read_text().strip())
                if val > 0:
                    total_uw += val
                    count += 1
            except (OSError, ValueError):
                continue
        return (total_uw / 1e6) if count > 0 else None


def _build_or_load_index(
    furivs: Any,
    ds: Dataset,
    args: argparse.Namespace,
    index_path: str | None,
) -> tuple[Any, float, bool]:
    cosine = ds.metric == "cosine"
    if index_path and os.path.exists(index_path):
        t0 = time.perf_counter()
        idx = furivs.Index.load(index_path, cosine=cosine)
        return idx, time.perf_counter() - t0, True

    t0 = time.perf_counter()
    idx = furivs.Index.build(
        ds.base,
        metric=ds.metric,
        family=args.family,
        reserve=args.reserve,
        clustering=args.clustering,
        epochs=args.epochs,
        train_batch=args.train_batch,
        nlist=args.nlist,
    )
    dt = time.perf_counter() - t0
    return idx, dt, False


def run_offline(
    furivs: Any,
    ds: Dataset,
    gt: np.ndarray,
    args: argparse.Namespace,
    index_path: str | None,
    save_path: str | None,
    writer: JsonlWriter,
    meta: dict[str, Any],
) -> tuple[list[dict[str, Any]], int]:
    idx, build_s, loaded = _build_or_load_index(furivs, ds, args, index_path)
    results: list[dict[str, Any]] = []
    try:
        nlist = idx.nlist
        family = idx.family
        if save_path and not loaded:
            idx.save(save_path)

        nprobes = sorted({min(p, nlist) for p in parse_int_list(args.nprobes) if p > 0})
        nq = len(ds.queries)
        batch_size = min(nq, max(1, args.batch_size))
        passes = max(1, args.passes)

        # Warmup once.
        idx.search(ds.queries[: min(nq, batch_size)], k=args.k, nprobe=nprobes[0])

        for nprobe in nprobes:
            pass_qps: list[float] = []
            batch_lat_ms: list[float] = []
            last_ids = np.empty((nq, args.k), dtype=np.uint32)

            for _ in range(passes):
                t_pass0 = time.perf_counter()
                for start in range(0, nq, batch_size):
                    end = min(nq, start + batch_size)
                    tb0 = time.perf_counter()
                    ids, _ = idx.search(ds.queries[start:end], k=args.k, nprobe=nprobe)
                    batch_lat_ms.append((time.perf_counter() - tb0) * 1e3)
                    last_ids[start:end] = ids
                t_pass = time.perf_counter() - t_pass0
                pass_qps.append(nq / t_pass)

            rec = recall(last_ids, gt, k=args.k)
            qps_med = float(np.median(pass_qps))
            lat_stats = summarize_latencies(batch_lat_ms, (50.0, 95.0))

            row = {
                **meta,
                "mode": "offline",
                "family": family,
                "nlist": nlist,
                "build_s": round(build_s, 4),
                "loaded_from_disk": loaded,
                "nprobe": nprobe,
                "batch_size": batch_size,
                "passes": passes,
                "recall": round(rec, 6),
                "qps": round(qps_med, 2),
                "p50_ms": round(lat_stats["p50_ms"], 3),
                "p95_ms": round(lat_stats["p95_ms"], 3),
            }
            results.append(row)
            writer.write(row)
    finally:
        idx.close()

    action = "Load" if loaded else "Build"
    print(f"\n### Offline Sweep ({action}: {build_s:.2f}s, nlist={nlist}, batch={batch_size}, passes={passes})\n")
    headers = ["nprobe", f"Recall@{args.k}", "QPS (med)", "p50 (ms)", "p95 (ms)"]
    table_rows = [
        [
            str(r["nprobe"]),
            f"{r['recall']:.4f}",
            f"{r['qps']:,.1f}",
            f"{r['p50_ms']:.2f}",
            f"{r['p95_ms']:.2f}",
        ]
        for r in results
    ]
    print(format_md_table(headers, table_rows))
    return results, nlist


def _open_server(
    furivs: Any,
    ds: Dataset,
    args: argparse.Namespace,
    index_path: str | None,
) -> tuple[Any, float]:
    cosine = ds.metric == "cosine"
    t0 = time.perf_counter()
    if index_path and os.path.exists(index_path):
        srv = furivs.Server.load(index_path, cosine=cosine)
    else:
        srv = furivs.Server.build(
            ds.base,
            metric=ds.metric,
            family=args.family,
            reserve=args.reserve,
            clustering=args.clustering,
            epochs=args.epochs,
            train_batch=args.train_batch,
            nlist=args.nlist,
        )
    return srv, time.perf_counter() - t0


def run_concurrency(
    furivs: Any,
    srv: Any,
    ds: Dataset,
    gt: np.ndarray,
    args: argparse.Namespace,
    sensors: list[tuple[str, str]],
    writer: JsonlWriter,
    meta: dict[str, Any],
) -> list[dict[str, Any]]:
    clients_list = parse_int_list(args.clients)
    nq = len(ds.queries)
    nprobe = args.nprobe
    k = args.k
    min_duration_s = args.concurrency_seconds
    base_queries = args.concurrency_queries

    # Warmup.
    srv.search(ds.queries[: min(nq, 16)], k=k, nprobe=nprobe)

    if sensors:
        sensor_desc = ", ".join(f"{lbl} ({p})" for p, lbl in sensors)
        print(f"\n[power] Using hwmon sensor(s): {sensor_desc}")
    else:
        print("\n[power] No hwmon power1_average sensor detected; power efficiency columns omitted.")

    results: list[dict[str, Any]] = []
    for num_clients in clients_list:
        target_queries = max(base_queries, num_clients * 16)
        counter = itertools.count()
        barrier = threading.Barrier(num_clients + 1)
        per_thread_lat: list[list[float]] = [[] for _ in range(num_clients)]
        recorded_ids: list[np.ndarray | None] = [None] * nq
        deadline = [0.0]

        def worker(tid: int) -> None:
            lats = per_thread_lat[tid]
            barrier.wait()
            while True:
                idx_num = next(counter)
                if idx_num >= target_queries and time.perf_counter() >= deadline[0]:
                    return
                qi = idx_num % nq
                t0 = time.perf_counter()
                ids, _ = srv.search(ds.queries[qi : qi + 1], k=k, nprobe=nprobe)
                lats.append((time.perf_counter() - t0) * 1e3)
                if idx_num < nq:
                    recorded_ids[idx_num] = ids[0]

        threads = [threading.Thread(target=worker, args=(tid,)) for tid in range(num_clients)]
        for t in threads:
            t.start()

        pmon = PowerMonitor(sensors)
        t_start = time.perf_counter()
        deadline[0] = t_start + min_duration_s
        pmon.start()
        barrier.wait()

        for t in threads:
            t.join()
        wall = time.perf_counter() - t_start
        avg_power_w = pmon.stop()

        all_lats = np.concatenate([np.asarray(x, dtype=np.float64) for x in per_thread_lat if x])
        total_done = len(all_lats)
        qps = total_done / wall
        lat_stats = summarize_latencies(all_lats, (50.0, 95.0, 99.0))

        eval_pairs = [(recorded_ids[i], gt[i]) for i in range(nq) if recorded_ids[i] is not None]
        rec = recall([p[0] for p in eval_pairs], [p[1] for p in eval_pairs], k=k) if eval_pairs else 0.0

        row: dict[str, Any] = {
            **meta,
            "mode": "concurrency",
            "clients": num_clients,
            "nprobe": nprobe,
            "queries_completed": total_done,
            "wall_s": round(wall, 4),
            "recall": round(rec, 6),
            "qps": round(qps, 2),
            "p50_ms": round(lat_stats["p50_ms"], 3),
            "p95_ms": round(lat_stats["p95_ms"], 3),
            "p99_ms": round(lat_stats["p99_ms"], 3),
        }

        attach_power_metrics(row, qps, avg_power_w)

        if args.slo_ms is not None:
            row["slo_ms"] = args.slo_ms
            row["slo_pass"] = lat_stats["p95_ms"] <= args.slo_ms

        results.append(row)
        writer.write(row)

    has_power = any("avg_power_w" in r for r in results)
    has_slo = args.slo_ms is not None

    print(f"\n### Concurrency Serving Sweep (nprobe={nprobe})\n")
    headers = ["Clients", f"Recall@{k}", "QPS", "p50 (ms)", "p95 (ms)", "p99 (ms)"]
    if has_power:
        headers.extend(["Avg Power (W)", "QPS/W", "QPS/kW", "15kW Rack QPS"])
    if has_slo:
        headers.append(f"SLO (<={args.slo_ms:g}ms)")

    table_rows: list[list[str]] = []
    for r in results:
        trow = [
            str(r["clients"]),
            f"{r['recall']:.4f}",
            f"{r['qps']:,.1f}",
            f"{r['p50_ms']:.2f}",
            f"{r['p95_ms']:.2f}",
            f"{r['p99_ms']:.2f}",
        ]
        if has_power:
            if "avg_power_w" in r:
                trow.extend(
                    [
                        f"{r['avg_power_w']:.1f}",
                        f"{r['qps_per_w']:.2f}",
                        f"{r['qps_per_kw']:,.0f}",
                        f"{r['rack_15kw_qps']:,.0f}",
                    ]
                )
            else:
                trow.extend(["-", "-", "-", "-"])
        if has_slo:
            trow.append("PASS" if r.get("slo_pass") else "FAIL")
        table_rows.append(trow)

    print(format_md_table(headers, table_rows))

    if has_slo:
        passing = [r for r in results if r.get("slo_pass")]
        if passing:
            best = max(passing, key=lambda r: r["qps"])
            msg = (
                f"\nPeak SLO-compliant QPS (p95 <= {args.slo_ms:g} ms): "
                f"**{best['qps']:,.1f} QPS** at {best['clients']} clients "
                f"(p95={best['p95_ms']:.2f} ms, R@{k}={best['recall']:.4f})"
            )
            if "rack_15kw_qps" in best:
                msg += (
                    f" | {best['avg_power_w']:.1f} W, {best['qps_per_w']:.2f} QPS/W, "
                    f"{best['rack_15kw_qps']:,.0f} QPS / 15 kW rack"
                )
            print(msg)
        else:
            print(f"\nNo concurrency level met the p95 <= {args.slo_ms:g} ms SLO.")

    return results


def _prepare_filtered_masks(
    n: int,
    k: int,
    selectivities: list[float],
    seed: int,
) -> list[tuple[float, np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed + 1009)
    specs: list[tuple[float, np.ndarray, np.ndarray]] = []
    for sel in selectivities:
        count = max(k, min(n, int(round(n * sel))))
        allowed_ids = np.sort(rng.choice(n, size=count, replace=False)).astype(np.uint32)
        mask = np.zeros(n, dtype=bool)
        mask[allowed_ids] = True
        specs.append((sel, mask, allowed_ids))
    return specs


def run_filtered(
    furivs: Any,
    srv: Any,
    ds: Dataset,
    filtered_specs: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]],
    args: argparse.Namespace,
    writer: JsonlWriter,
    meta: dict[str, Any],
) -> list[dict[str, Any]]:
    nq = len(ds.queries)
    k = args.k
    nprobe = args.nprobe
    batch_size = min(nq, max(1, args.batch_size))
    passes = max(1, args.passes)

    results: list[dict[str, Any]] = []
    for sel, mask, _allowed_ids, gt_f in filtered_specs:
        flt = furivs.Filter(mask)
        # Warmup once so device filter tables are cached.
        srv.search(ds.queries[: min(nq, batch_size)], k=k, nprobe=nprobe, allow=flt)

        pass_qps: list[float] = []
        batch_lat_ms: list[float] = []
        last_ids = np.empty((nq, k), dtype=np.uint32)

        for _ in range(passes):
            t0 = time.perf_counter()
            for start in range(0, nq, batch_size):
                end = min(nq, start + batch_size)
                tb0 = time.perf_counter()
                ids, _ = srv.search(ds.queries[start:end], k=k, nprobe=nprobe, allow=flt)
                batch_lat_ms.append((time.perf_counter() - tb0) * 1e3)
                last_ids[start:end] = ids
            pass_qps.append(nq / (time.perf_counter() - t0))

        valid = last_ids != _SENTINEL_ID
        disallowed = int((~mask[last_ids[valid]]).sum())
        rec = recall(last_ids, gt_f, k=k)
        qps_med = float(np.median(pass_qps))
        lat_stats = summarize_latencies(batch_lat_ms, (50.0, 95.0))

        row = {
            **meta,
            "mode": "filtered",
            "selectivity": sel,
            "nprobe": nprobe,
            "batch_size": batch_size,
            "recall": round(rec, 6),
            "disallowed_returned": disallowed,
            "qps": round(qps_med, 2),
            "p50_ms": round(lat_stats["p50_ms"], 3),
            "p95_ms": round(lat_stats["p95_ms"], 3),
        }
        results.append(row)
        writer.write(row)

    print(f"\n### Filtered Search Sweep (nprobe={nprobe}, batch={batch_size})\n")
    headers = ["Selectivity", f"Recall@{k}", "Disallowed", "QPS (med)", "p50 (ms)", "p95 (ms)"]
    table_rows = [
        [
            f"{r['selectivity'] * 100:.1f}%",
            f"{r['recall']:.4f}",
            str(r["disallowed_returned"]),
            f"{r['qps']:,.1f}",
            f"{r['p50_ms']:.2f}",
            f"{r['p95_ms']:.2f}",
        ]
        for r in results
    ]
    print(format_md_table(headers, table_rows))
    return results


def run_streaming(
    furivs: Any,
    ds: Dataset,
    gt_full: np.ndarray,
    gt_post_del: np.ndarray,
    delete_ids: np.ndarray,
    args: argparse.Namespace,
    writer: JsonlWriter,
    meta: dict[str, Any],
) -> dict[str, Any]:
    n = len(ds.base)
    n_init = int(n * 0.9)
    n_insert = n - n_init
    k = args.k
    nprobe = args.nprobe
    nq = len(ds.queries)

    reserve = args.reserve if args.reserve > 0.0 else 0.15

    t0 = time.perf_counter()
    idx = furivs.Index.build(
        ds.base[:n_init],
        metric=ds.metric,
        family=args.family,
        reserve=reserve,
        clustering=args.clustering,
        epochs=args.epochs,
        train_batch=args.train_batch,
        nlist=args.nlist,
    )
    build_s = time.perf_counter() - t0

    try:
        t0 = time.perf_counter()
        inserted_ids = idx.insert(ds.base[n_init:])
        insert_s = time.perf_counter() - t0
        insert_vps = n_insert / insert_s if insert_s > 0 else 0.0
        overflow_after_insert = idx.overflow

        t0 = time.perf_counter()
        ids_post_ins, _ = idx.search(ds.queries, k=k, nprobe=nprobe)
        qps_post_ins = nq / (time.perf_counter() - t0)
        rec_post_ins = recall(ids_post_ins, gt_full, k=k)

        t0 = time.perf_counter()
        deleted_count = idx.delete(delete_ids)
        delete_s = time.perf_counter() - t0
        delete_vps = len(delete_ids) / delete_s if delete_s > 0 else 0.0

        ids_post_del, _ = idx.search(ds.queries, k=k, nprobe=nprobe)
        del_returned_pre_compact = int(np.isin(ids_post_del, delete_ids).sum())
        rec_post_del = recall(ids_post_del, gt_post_del, k=k)

        t0 = time.perf_counter()
        idx.compact()
        compact_s = time.perf_counter() - t0
        overflow_after_compact = idx.overflow
        len_after_compact = len(idx)

        t0 = time.perf_counter()
        ids_post_cmp, _ = idx.search(ds.queries, k=k, nprobe=nprobe)
        qps_post_cmp = nq / (time.perf_counter() - t0)
        del_returned_post_compact = int(np.isin(ids_post_cmp, delete_ids).sum())
        rec_post_cmp = recall(ids_post_cmp, gt_post_del, k=k)
    finally:
        idx.close()

    row = {
        **meta,
        "mode": "streaming",
        "n_init": n_init,
        "n_inserted": int(len(inserted_ids)),
        "n_deleted": int(deleted_count),
        "len_after_compact": int(len_after_compact),
        "build_s": round(build_s, 4),
        "insert_s": round(insert_s, 4),
        "insert_vps": round(insert_vps, 1),
        "overflow_after_insert": int(overflow_after_insert),
        "recall_post_insert": round(rec_post_ins, 6),
        "qps_post_insert": round(qps_post_ins, 2),
        "delete_s": round(delete_s, 4),
        "delete_vps": round(delete_vps, 1),
        "deleted_returned_pre_compact": del_returned_pre_compact,
        "recall_post_delete": round(rec_post_del, 6),
        "compact_s": round(compact_s, 4),
        "overflow_after_compact": int(overflow_after_compact),
        "deleted_returned_post_compact": del_returned_post_compact,
        "recall_post_compact": round(rec_post_cmp, 6),
        "qps_post_compact": round(qps_post_cmp, 2),
    }
    writer.write(row)

    print(f"\n### Streaming Lifecycle (90% build -> 10% insert -> 1% delete -> compact, nprobe={nprobe})\n")
    headers = ["Phase", "Time (s)", "Throughput", f"Recall@{k}", "Deleted IDs Returned", "Notes"]
    table_rows = [
        ["Build 90%", f"{build_s:.2f}", f"{n_init / build_s:,.0f} vec/s", "-", "-", f"n={n_init:,}"],
        [
            "Insert 10%",
            f"{insert_s:.3f}",
            f"{insert_vps:,.0f} vec/s",
            f"{rec_post_ins:.4f}",
            "-",
            f"overflow={overflow_after_insert}, QPS={qps_post_ins:,.1f}",
        ],
        [
            "Delete 1%",
            f"{delete_s:.4f}",
            f"{delete_vps:,.0f} id/s",
            f"{rec_post_del:.4f}",
            str(del_returned_pre_compact),
            f"deleted={deleted_count:,}",
        ],
        [
            "Compact + Search",
            f"{compact_s:.3f}",
            f"{qps_post_cmp:,.1f} QPS",
            f"{rec_post_cmp:.4f}",
            str(del_returned_post_compact),
            f"overflow={overflow_after_compact}, len={len_after_compact:,}",
        ],
    ]
    print(format_md_table(headers, table_rows))
    return row


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="VectorDBBench-style benchmark suite for furivs on Furiosa RNGD.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--mode",
        choices=["all", "offline", "concurrency", "filtered", "streaming"],
        default="all",
        help="Benchmark mode(s) to execute.",
    )

    ds_grp = p.add_argument_group("dataset")
    ds_grp.add_argument("--dataset-dir", default=None, help="Directory with <name>_{base,query,groundtruth}.{f,i}vecs.")
    ds_grp.add_argument("--base", default=None, help="Path to base vectors (.fvecs or .npy).")
    ds_grp.add_argument("--queries", default=None, help="Path to query vectors (.fvecs or .npy).")
    ds_grp.add_argument("--gt", default=None, help="Path to exact ground truth IDs (.ivecs or .npy).")
    ds_grp.add_argument("--n", type=int, default=100_000, help="Synthetic dataset base vector count.")
    ds_grp.add_argument("--nq", type=int, default=1_000, help="Synthetic dataset query count.")
    ds_grp.add_argument("--dim", type=int, default=768, help="Synthetic vector dimension (e.g. 768, 1536, 3072, 4096).")
    ds_grp.add_argument("--metric", choices=["l2", "cosine", "ip"], default="cosine", help="Distance metric.")
    ds_grp.add_argument("--dtype", choices=["float32", "float16"], default="float32", help="Input vector dtype.")
    ds_grp.add_argument("--seed", type=int, default=42, help="RNG seed for synthetic data, masks, and deletes.")

    idx_grp = p.add_argument_group("index")
    idx_grp.add_argument("--index-path", default=None, help="Optional pre-built .ivf index path to load.")
    idx_grp.add_argument("--save-index", default=None, help="Optional path to save the built .ivf index.")
    idx_grp.add_argument("--nlist", type=int, default=4096, help="Number of IVF inverted lists.")
    idx_grp.add_argument("--family", default=None, help="Optional kernel family name (default: auto).")
    idx_grp.add_argument("--clustering", choices=["kmeans", "emeans"], default="kmeans", help="IVF clustering algorithm.")
    idx_grp.add_argument("--epochs", type=int, default=None, help="Optional clustering iterations/epochs.")
    idx_grp.add_argument("--train-batch", type=int, default=0, help="Optional emeans training batch size (0=auto).")
    idx_grp.add_argument("--reserve", type=float, default=0.0, help="Extra list capacity fraction for inserts.")
    idx_grp.add_argument("--device-cores", type=int, default=2, help="Physical cores pinned to RNGD device thread.")

    sw_grp = p.add_argument_group("benchmark")
    sw_grp.add_argument("--k", type=int, default=10, help="Top-k neighbors to retrieve and evaluate Recall@k.")
    sw_grp.add_argument("--nprobe", type=int, default=32, help="Default nprobe for concurrency, filtered, and streaming.")
    sw_grp.add_argument("--nprobes", default="1,4,8,16,32,64,128", help="Comma-separated nprobe sweep for offline mode.")
    sw_grp.add_argument("--batch-size", type=int, default=256, help="Query batch size for offline and filtered modes.")
    sw_grp.add_argument("--passes", type=int, default=3, help="Number of timed passes (median QPS reported).")
    sw_grp.add_argument("--clients", default="1,4,16,64,128,256", help="Comma-separated client counts for concurrency mode.")
    sw_grp.add_argument("--concurrency-queries", type=int, default=2000, help="Minimum queries per concurrency level.")
    sw_grp.add_argument("--concurrency-seconds", type=float, default=2.0, help="Minimum wall seconds per concurrency level.")
    sw_grp.add_argument("--slo-ms", type=float, default=None, help="Optional p95 latency SLO threshold in ms.")
    sw_grp.add_argument("--selectivities", default="0.01,0.10,0.50", help="Comma-separated filter selectivities.")
    sw_grp.add_argument("--hwmon-path", default=None, help="Explicit hwmon power1_average path(s), comma-separated.")
    sw_grp.add_argument("--json-out", default=None, help="Optional path to append JSONL benchmark records.")
    sw_grp.add_argument("--furivs-path", default=None, help="Optional directory containing the furivs Python extension.")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.furivs_path:
        sys.path.insert(0, args.furivs_path)

    import furivs

    rayon_cores = furivs.init(args.device_cores)
    ds = load_dataset(args)
    n, dim = ds.base.shape
    nq = len(ds.queries)

    print(
        f"furivs vdb_bench | dataset={ds.name} n={n:,} nq={nq:,} dim={dim} "
        f"metric={ds.metric} dtype={ds.dtype} k={args.k} rayon_cores={rayon_cores}"
    )

    modes = (
        ["offline", "concurrency", "filtered", "streaming"]
        if args.mode == "all"
        else [args.mode]
    )

    # Compute all required exact ground truths upfront via furivs.FlatIndex before
    # opening any IVF Index/Server so only one RNGD device handle is active at a time.
    gt = ds.gt
    if gt is None:
        t0 = time.perf_counter()
        gt = compute_exact_gt(furivs, ds.base, ds.queries, args.k, ds.metric)
        print(f"[gt] Computed exact unfiltered ground truth via FlatIndex in {time.perf_counter() - t0:.2f}s")
    elif gt.shape[1] < args.k:
        raise ValueError(f"ground truth has {gt.shape[1]} neighbors, fewer than --k {args.k}")

    filtered_specs_with_gt: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []
    if "filtered" in modes:
        selectivities = parse_float_list(args.selectivities)
        t0 = time.perf_counter()
        for sel, mask, allowed_ids in _prepare_filtered_masks(n, args.k, selectivities, args.seed):
            gt_f = compute_exact_gt(furivs, ds.base, ds.queries, args.k, ds.metric, allowed_ids=allowed_ids)
            filtered_specs_with_gt.append((sel, mask, allowed_ids, gt_f))
        print(f"[gt] Computed exact filtered ground truth for {len(selectivities)} selectivities in {time.perf_counter() - t0:.2f}s")

    delete_ids = np.empty(0, dtype=np.uint32)
    gt_post_del = gt
    if "streaming" in modes:
        rng = np.random.default_rng(args.seed + 2027)
        n_del = max(1, int(round(n * 0.01)))
        delete_ids = np.sort(rng.choice(n, size=n_del, replace=False)).astype(np.uint32)
        live_mask = np.ones(n, dtype=bool)
        live_mask[delete_ids] = False
        live_ids = np.flatnonzero(live_mask).astype(np.uint32)
        t0 = time.perf_counter()
        gt_post_del = compute_exact_gt(furivs, ds.base, ds.queries, args.k, ds.metric, allowed_ids=live_ids)
        print(f"[gt] Computed exact post-delete (99%) ground truth in {time.perf_counter() - t0:.2f}s")

    writer = JsonlWriter(args.json_out)
    meta = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": ds.name,
        "n": int(n),
        "nq": int(nq),
        "dim": int(dim),
        "metric": ds.metric,
        "dtype": ds.dtype,
        "k": int(args.k),
    }

    # Share a built index between offline and concurrency/filtered via a temp file when running multiple modes.
    need_server = "concurrency" in modes or "filtered" in modes
    tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    shared_index_path = args.index_path
    save_index_path = args.save_index

    try:
        if "offline" in modes:
            if save_index_path is None and shared_index_path is None and need_server:
                tmp_dir = tempfile.TemporaryDirectory(prefix="furivs_vdb_bench_")
                save_index_path = os.path.join(tmp_dir.name, "index.ivf")
            run_offline(furivs, ds, gt, args, shared_index_path, save_index_path, writer, meta)
            if save_index_path and os.path.exists(save_index_path):
                shared_index_path = save_index_path

        if need_server:
            srv, open_s = _open_server(furivs, ds, args, shared_index_path)
            print(f"\n[server] Ready in {open_s:.2f}s")
            try:
                if "concurrency" in modes:
                    sensors = discover_hwmon_power_sensors(args.hwmon_path)
                    run_concurrency(furivs, srv, ds, gt, args, sensors, writer, meta)
                if "filtered" in modes:
                    run_filtered(furivs, srv, ds, filtered_specs_with_gt, args, writer, meta)
            finally:
                srv.close()

        if "streaming" in modes:
            run_streaming(furivs, ds, gt, gt_post_del, delete_ids, args, writer, meta)
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()

    if args.json_out:
        print(f"\nWrote JSONL report to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
