"""ANN-Benchmarks-compatible adapter classes for furivs (FurivsIVF and FurivsFlat).

Supports ANN-Benchmarks metric names:
  - "euclidean" -> "l2"
  - "angular"   -> "cosine"
  - "dot"       -> "ip"
(Native furivs names "l2", "cosine", and "ip" are also accepted.)

Can be used standalone or dropped into an ann-benchmarks algorithm module.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    from ann_benchmarks.algorithms.base.module import BaseANN
except ImportError:

    class BaseANN:  # type: ignore[no-redef]
        """Minimal fallback BaseANN when ann_benchmarks is not installed."""

        def done(self) -> None:
            pass

        def get_memory_usage(self) -> float | None:
            return None


_METRIC_MAP = {
    "euclidean": "l2",
    "l2": "l2",
    "angular": "cosine",
    "cosine": "cosine",
    "dot": "ip",
    "ip": "ip",
}

_SENTINEL_ID = np.uint32(0xFFFFFFFF)
_FURIVS_INITIALIZED = False


def _map_metric(metric: str) -> str:
    mapped = _METRIC_MAP.get(metric.lower())
    if mapped is None:
        raise ValueError(
            f"unsupported metric {metric!r}; expected one of 'euclidean', 'angular', 'dot' "
            f"(or 'l2', 'cosine', 'ip')"
        )
    return mapped


def _ensure_init(furivs: Any, device_cores: int | None) -> None:
    global _FURIVS_INITIALIZED
    if not _FURIVS_INITIALIZED and device_cores is not None:
        furivs.init(device_cores)
        _FURIVS_INITIALIZED = True


def _as_2d_vectors(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"expected 2-D array of vectors, got shape {arr.shape}")
    if arr.dtype == np.float16:
        return np.ascontiguousarray(arr, dtype=np.float16)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _strip_sentinels_1d(row: np.ndarray) -> np.ndarray:
    if _SENTINEL_ID in row:
        return row[row != _SENTINEL_ID]
    return row


def _strip_sentinels_2d(ids: np.ndarray) -> list[np.ndarray] | np.ndarray:
    if np.any(ids == _SENTINEL_ID):
        return [row[row != _SENTINEL_ID] for row in ids]
    return ids


class FurivsIVF(BaseANN):
    """ANN-Benchmarks adapter for furivs.Index (IVF on Furiosa RNGD)."""

    def __init__(
        self,
        metric: str,
        nlist: int = 4096,
        clustering: str = "kmeans",
        epochs: int | None = None,
        family: str | None = None,
        reserve: float = 0.0,
        train_batch: int = 0,
        device_cores: int | None = 2,
    ) -> None:
        self._metric = _map_metric(metric)
        self._nlist = int(nlist)
        self._clustering = clustering
        self._epochs = epochs
        self._family = family
        self._reserve = float(reserve)
        self._train_batch = int(train_batch)
        self._device_cores = device_cores
        self._nprobe = 32
        self._index: Any = None
        self._batch_results: np.ndarray | None = None
        self._update_name()

    def _update_name(self) -> None:
        self.name = (
            f"FurivsIVF(metric={self._metric}, nlist={self._nlist}, "
            f"clustering={self._clustering}, nprobe={self._nprobe})"
        )

    def fit(self, X: np.ndarray) -> None:
        import furivs

        _ensure_init(furivs, self._device_cores)
        self.done()
        base = _as_2d_vectors(X)
        self._index = furivs.Index.build(
            base,
            metric=self._metric,
            family=self._family,
            reserve=self._reserve,
            clustering=self._clustering,
            epochs=self._epochs,
            train_batch=self._train_batch,
            nlist=self._nlist,
        )

    def set_query_arguments(self, nprobe: int) -> None:
        self._nprobe = int(nprobe)
        self._update_name()

    def query(self, v: np.ndarray, n: int) -> np.ndarray:
        if self._index is None:
            raise RuntimeError("FurivsIVF.fit() must be called before query()")
        q = _as_2d_vectors(v)
        ids, _ = self._index.search(q, k=int(n), nprobe=self._nprobe)
        return _strip_sentinels_1d(ids[0])

    def batch_query(self, X: np.ndarray, n: int) -> None:
        if self._index is None:
            raise RuntimeError("FurivsIVF.fit() must be called before batch_query()")
        q = _as_2d_vectors(X)
        ids, _ = self._index.search(q, k=int(n), nprobe=self._nprobe)
        self._batch_results = ids

    def get_batch_results(self) -> list[np.ndarray] | np.ndarray:
        if self._batch_results is None:
            raise RuntimeError("batch_query() must be called before get_batch_results()")
        return _strip_sentinels_2d(self._batch_results)

    def done(self) -> None:
        if self._index is not None:
            self._index.close()
            self._index = None
        self._batch_results = None

    def __str__(self) -> str:
        return self.name


class FurivsFlat(BaseANN):
    """ANN-Benchmarks adapter for furivs.FlatIndex (exact FP32 rerank on Furiosa RNGD)."""

    def __init__(self, metric: str, device_cores: int | None = 2) -> None:
        self._metric = _map_metric(metric)
        self._device_cores = device_cores
        self._index: Any = None
        self._batch_results: np.ndarray | None = None
        self.name = f"FurivsFlat(metric={self._metric})"

    def fit(self, X: np.ndarray) -> None:
        import furivs

        _ensure_init(furivs, self._device_cores)
        self.done()
        base = _as_2d_vectors(X)
        self._index = furivs.FlatIndex.build(base, metric=self._metric)

    def set_query_arguments(self, nprobe: int | None = None) -> None:
        # Flat search has no nprobe parameter; kept for ANN-Benchmarks interface compatibility.
        _ = nprobe

    def query(self, v: np.ndarray, n: int) -> np.ndarray:
        if self._index is None:
            raise RuntimeError("FurivsFlat.fit() must be called before query()")
        q = _as_2d_vectors(v)
        ids, _ = self._index.search(q, k=int(n))
        return _strip_sentinels_1d(ids[0])

    def batch_query(self, X: np.ndarray, n: int) -> None:
        if self._index is None:
            raise RuntimeError("FurivsFlat.fit() must be called before batch_query()")
        q = _as_2d_vectors(X)
        ids, _ = self._index.search(q, k=int(n))
        self._batch_results = ids

    def get_batch_results(self) -> list[np.ndarray] | np.ndarray:
        if self._batch_results is None:
            raise RuntimeError("batch_query() must be called before get_batch_results()")
        return _strip_sentinels_2d(self._batch_results)

    def done(self) -> None:
        if self._index is not None:
            self._index.close()
            self._index = None
        self._batch_results = None

    def __str__(self) -> str:
        return self.name
