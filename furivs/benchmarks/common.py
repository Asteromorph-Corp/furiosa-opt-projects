"""Shared utilities for furivs benchmark harnesses.

Provides dataset loading (TEXMEX .fvecs/.ivecs directories, explicit .fvecs/.ivecs/.npy
files, and reproducible chunked synthetic generation), Markdown table formatting,
JSONL output writing, latency percentile summaries, CLI parsing helpers, and
background power telemetry sampling.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import threading
from typing import Any

import numpy as np

from texmex import read_vecs


@dataclass
class Dataset:
    name: str
    base: np.ndarray
    queries: np.ndarray
    gt: np.ndarray | None
    metric: str
    dtype: str


def parse_int_list(spec: str) -> list[int]:
    vals = [int(x.strip()) for x in spec.split(",") if x.strip()]
    if not vals:
        raise ValueError(f"expected non-empty comma-separated int list, got {spec!r}")
    return vals


def parse_float_list(spec: str) -> list[float]:
    vals = [float(x.strip()) for x in spec.split(",") if x.strip()]
    if not vals:
        raise ValueError(f"expected non-empty comma-separated float list, got {spec!r}")
    return vals


def load_array(path: str, vec_dtype: str = "<f4") -> np.ndarray:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".npy":
        return np.load(p)
    if suffix == ".fvecs":
        return read_vecs(str(p), "<f4")
    if suffix == ".ivecs":
        return read_vecs(str(p), "<i4")
    return read_vecs(str(p), vec_dtype)


def _quantize_int8_chunks(
    arr: np.ndarray,
    center: np.ndarray | None,
    scale: float,
) -> np.ndarray:
    n, dim = arr.shape
    out = np.empty((n, dim), dtype=np.int8)
    chunk = max(1, min(n, (64 * 1024 * 1024) // max(1, dim * 4)))
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        block = arr[start:end].astype(np.float32, copy=False)
        scaled = (block - center) * scale if center is not None else block * scale
        np.rint(scaled, out=scaled)
        np.clip(scaled, -127.0, 127.0, out=scaled)
        out[start:end] = scaled.astype(np.int8)
    return out


def quantize_int8(
    base: np.ndarray,
    queries: np.ndarray,
    metric: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize base and queries to int8 using a global 99.9th-percentile scale.

    For L2, vectors are centered by the base mean (translation-invariant) to use
    the full symmetric [-127, 127] range. For IP and cosine, vectors remain
    uncentered so inner-product and cosine ordering is preserved.
    """
    n, dim = base.shape
    if metric == "l2":
        total = np.zeros(dim, dtype=np.float64)
        chunk = max(1, min(n, (64 * 1024 * 1024) // max(1, dim * 4)))
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            total += base[start:end].sum(axis=0, dtype=np.float64)
        center: np.ndarray | None = (total / max(1, n)).astype(np.float32)
    else:
        center = None

    step = max(1, n // 65_536)
    sample = base[::step].astype(np.float32, copy=False)
    abs_sample = np.abs(sample - center) if center is not None else np.abs(sample)
    p999 = float(np.percentile(abs_sample, 99.9)) if abs_sample.size > 0 else 0.0
    scale = 127.0 / p999 if p999 > 0.0 else 1.0

    return (
        _quantize_int8_chunks(base, center, scale),
        _quantize_int8_chunks(queries, center, scale),
    )


def cast_vectors(
    base: np.ndarray,
    queries: np.ndarray,
    dtype_name: str,
    metric: str,
    *,
    force_float32: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    if dtype_name == "float16":
        return (
            np.ascontiguousarray(base, dtype=np.float16),
            np.ascontiguousarray(queries, dtype=np.float16),
        )
    if dtype_name == "int8":
        return quantize_int8(base, queries, metric)
    if force_float32:
        return (
            np.ascontiguousarray(base, dtype=np.float32),
            np.ascontiguousarray(queries, dtype=np.float32),
        )
    return base, queries


def generate_synthetic(
    n: int,
    nq: int,
    dim: int,
    metric: str,
    dtype_name: str,
    seed: int,
) -> Dataset:
    rng = np.random.default_rng(seed)
    np_dtype = np.float16 if dtype_name == "float16" else np.float32

    # Generate in chunks so peak temporary float32 memory stays bounded for large (n, dim).
    base = np.empty((n, dim), dtype=np_dtype)
    chunk = max(1, min(n, (64 * 1024 * 1024) // max(1, dim * 4)))
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        block = rng.standard_normal((end - start, dim), dtype=np.float32)
        if metric == "cosine":
            norms = np.linalg.norm(block, axis=1, keepdims=True)
            norms = np.where(norms > 0, norms, 1.0)
            block /= norms
        base[start:end] = block.astype(np_dtype, copy=False)

    queries = rng.standard_normal((nq, dim), dtype=np.float32)
    if metric == "cosine":
        norms = np.linalg.norm(queries, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        queries /= norms
    queries = queries.astype(np_dtype, copy=False)

    if dtype_name == "int8":
        base, queries = quantize_int8(base, queries, metric)

    name = f"synthetic_n{n}_d{dim}_{metric}_{dtype_name}"
    return Dataset(name=name, base=base, queries=queries, gt=None, metric=metric, dtype=dtype_name)


def load_dataset(args: argparse.Namespace, *, force_float32: bool = False) -> Dataset:
    dataset_name_override = getattr(args, "dataset_name", None)

    if args.dataset_dir:
        d = Path(args.dataset_dir)
        ds_name = dataset_name_override or d.name
        base_path = d / f"{ds_name}_base.fvecs"
        query_path = d / f"{ds_name}_query.fvecs"
        gt_path = d / f"{ds_name}_groundtruth.ivecs"
        base = load_array(str(base_path), "<f4")
        queries = load_array(str(query_path), "<f4")
        gt = load_array(str(gt_path), "<i4") if gt_path.exists() else None
        base, queries = cast_vectors(
            base, queries, args.dtype, args.metric, force_float32=force_float32
        )
        return Dataset(
            name=ds_name,
            base=base,
            queries=queries,
            gt=gt,
            metric=args.metric,
            dtype=str(base.dtype),
        )

    if args.base and args.queries:
        base = load_array(args.base, "<f4")
        queries = load_array(args.queries, "<f4")
        gt = load_array(args.gt, "<i4") if args.gt else None
        base, queries = cast_vectors(
            base, queries, args.dtype, args.metric, force_float32=force_float32
        )
        ds_name = dataset_name_override or Path(args.base).stem
        return Dataset(
            name=ds_name,
            base=base,
            queries=queries,
            gt=gt,
            metric=args.metric,
            dtype=str(base.dtype),
        )

    if args.base or args.queries:
        raise ValueError("both --base and --queries must be specified together")

    return generate_synthetic(
        n=args.n,
        nq=args.nq,
        dim=args.dim,
        metric=args.metric,
        dtype_name=args.dtype,
        seed=args.seed,
    )


def format_md_table(headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    header_line = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    sep_line = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    body_lines = [
        "| " + " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)) + " |"
        for row in rows
    ]
    return "\n".join([header_line, sep_line, *body_lines])


def write_jsonl(path: str | None, record: dict[str, Any]) -> None:
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


class JsonlWriter:
    """Append-only JSONL writer for benchmark records."""

    def __init__(self, path: str | None) -> None:
        self._path = path
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict[str, Any]) -> None:
        write_jsonl(self._path, record)


def percentile(values: Sequence[float] | np.ndarray, q: float) -> float:
    return float(np.percentile(values, q))


def summarize_latencies(
    latencies_ms: Sequence[float] | np.ndarray,
    percentiles: tuple[float, ...] = (50.0, 95.0),
) -> dict[str, float]:
    vals = np.percentile(latencies_ms, percentiles)
    out: dict[str, float] = {}
    for p, v in zip(percentiles, vals):
        key = f"p{int(p)}_ms" if float(p).is_integer() else f"p{p:g}_ms"
        out[key] = float(v)
    return out


def attach_power_metrics(row: dict[str, Any], qps: float, avg_power_w: float | None) -> None:
    if avg_power_w is not None and avg_power_w > 0.0:
        qps_per_w = qps / avg_power_w
        qps_per_kw = qps_per_w * 1000.0
        row["avg_power_w"] = round(avg_power_w, 2)
        row["qps_per_w"] = round(qps_per_w, 3)
        row["qps_per_kw"] = round(qps_per_kw, 1)
        row["rack_15kw_qps"] = round(qps_per_kw * 15.0, 1)


class BackgroundPowerSampler:
    """Background polling thread for device power telemetry (Watts)."""

    def __init__(
        self,
        read_watts: Callable[[], float | None],
        *,
        enabled: bool = True,
        interval_s: float = 0.1,
        join_timeout_s: float = 2.0,
    ) -> None:
        self._read_watts = read_watts
        self._enabled = enabled
        self._interval_s = interval_s
        self._join_timeout_s = join_timeout_s
        self._samples_w: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def active(self) -> bool:
        return self._enabled

    def _loop(self) -> None:
        while not self._stop.is_set():
            w = self._read_watts()
            if w is not None:
                self._samples_w.append(w)
            self._stop.wait(self._interval_s)

    def start(self) -> None:
        if not self._enabled:
            return
        self._samples_w.clear()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> float | None:
        if self._thread is None:
            return None
        self._stop.set()
        self._thread.join(timeout=self._join_timeout_s)
        self._thread = None
        if not self._samples_w:
            return self._read_watts()
        return float(np.mean(self._samples_w))
