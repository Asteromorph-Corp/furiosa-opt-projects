#!/usr/bin/env python3
"""Exercise shared-device indexes, configurable lists, ID-preserving rebuild and filters."""
import concurrent.futures
import gc
from pathlib import Path
import struct
import sys
import tempfile

import numpy as np

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else ".")
import furivs

rng = np.random.default_rng(20261118)
base = rng.uniform(-0.5, 0.5, (96, 4)).astype(np.float32)
queries = base[:5].copy()


def exact(index, vectors, ids, query, allow=None):
    mask = np.zeros(int(ids.max()) + 1, bool)
    mask[ids] = True
    if allow is not None:
        mask &= allow
    got, distances = index.search(query, k=5, nprobe=1, allow=mask)
    live = vectors[mask[ids]]
    live_ids = ids[mask[ids]]
    reference = ((query[:, None] - live[None]) ** 2).sum(axis=2)
    order = np.argsort(reference, axis=1)[:, :5]
    assert np.all(mask[got])
    assert all(len(set(row.tolist())) == len(row) for row in got)
    by_id = {int(i): v for i, v in zip(live_ids, live)}
    actual = np.array([[(q - by_id[int(i)]) @ (q - by_id[int(i)]) for i in row] for q, row in zip(query, got)])
    np.testing.assert_allclose(distances, actual, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(distances, np.take_along_axis(reference, order, axis=1), rtol=2e-5, atol=2e-6)


with tempfile.TemporaryDirectory(prefix="furivs-features-") as directory:
    directory = Path(directory)
    # Both indexes stay live, including loading a third index on the same context.
    first = furivs.Index.build(base, nlist=3, epochs=1, reserve=0.5)
    try:
        second = furivs.Index.build(base + 4, nlist=1, epochs=1)
        try:
            assert first.nlist == 3 and second.nlist == 1
            assert first.search(queries)[0].shape == (5, 10)
            assert second.search(queries + 4)[0].shape == (5, 10)
            first.save(str(directory / "first.ivf"))
            loaded = furivs.Index.load(str(directory / "first.ivf"))
            try:
                exact(first, base, np.arange(96), queries)
                exact(loaded, base, np.arange(96), queries)
                exact(second, base + 4, np.arange(96), queries + 4)
            finally:
                loaded.close()
        finally:
            second.close()
        print("PASS multiple simultaneously live indexes, independent storage and reload", flush=True)

        gone = np.arange(0, 96, 3, dtype=np.uint32)
        first.delete(gone)
        added = first.insert(base[:7])
        np.testing.assert_array_equal(added, np.arange(96, 103))
        kept = np.setdiff1d(np.arange(96), gone)
        ids = np.concatenate([kept, added])
        vectors = np.concatenate([base[kept], base[:7]])
        # Exclude all the query's nearest original rows; probe=1 still produces exact allowed results.
        mask = np.arange(103) % 4 == 1
        exact(first, vectors, ids, queries, mask)
        before = first.search(queries, k=5, nprobe=1, allow=mask)
        try:
            first.rebuild(nlist=0)
            raise AssertionError("invalid list count accepted")
        except RuntimeError:
            pass
        np.testing.assert_array_equal(first.search(queries, k=5, nprobe=1, allow=mask)[0], before[0])
        first.rebuild(clustering="emeans", epochs=1, nlist=7)
        assert first.nlist == 7 and len(first) == len(ids)
        exact(first, vectors, ids, queries, mask)
        first.save(str(directory / "rebuilt.ivf"))
        loaded = furivs.Index.load(str(directory / "rebuilt.ivf"))
        try:
            assert loaded.nlist == 7
            exact(loaded, vectors, ids, queries, mask)
            assert int(loaded.insert(base[7:8])[0]) == 103
        finally:
            loaded.close()
        first.delete(ids.astype(np.uint32))
        first.rebuild(nlist=2)
        assert len(first) == 0 and first.nlist == 2
        assert int(first.insert(base[:1])[0]) == 103
        first.compact()
        assert int(first.search(base[:1], k=1)[0][0, 0]) == 103
    finally:
        first.close()
    print("PASS selective filters, failed rebuild retention and ID-preserving retraining/reload", flush=True)

    for trainer in ["kmeans", "emeans"]:
        tiled = furivs.Index.build(base, nlist=4099, clustering=trainer, epochs=1, train_batch=16)
        try:
            assert tiled.nlist == 4099
            wide_queries = base[:32]
            got, distance = tiled.search(wide_queries, k=1, nprobe=4099)
            np.testing.assert_array_equal(got[:, 0], np.arange(32))
            np.testing.assert_allclose(distance, 0, atol=1e-6)
            tiled.save(str(directory / "tiled.ivf"))
            loaded = furivs.Index.load(str(directory / "tiled.ivf"))
            try:
                assert loaded.nlist == 4099
                np.testing.assert_array_equal(loaded.search(wide_queries, k=1, nprobe=4099)[0], got)
            finally:
                loaded.close()
        finally:
            tiled.close()
        print(f"PASS {trainer} with 4099 logical lists and all-list NPU probing", flush=True)

    projected_base = rng.uniform(-0.5, 0.5, (64, 400)).astype(np.float32)
    projected = furivs.Index.build(projected_base, family="openai_pca", nlist=3, clustering="emeans", epochs=1, train_batch=16)
    try:
        np.testing.assert_array_equal(projected.search(projected_base[:2], k=1)[0][:, 0], [0, 1])
        projected.rebuild(nlist=7, epochs=1)
        np.testing.assert_array_equal(projected.search(projected_base[:2], k=1)[0][:, 0], [0, 1])
        projected.save(str(directory / "projected.ivf"))
        loaded = furivs.Index.load(str(directory / "projected.ivf"))
        try:
            assert loaded.nlist == 7
            np.testing.assert_array_equal(loaded.search(projected_base[:2], k=1)[0][:, 0], [0, 1])
        finally:
            loaded.close()
    finally:
        projected.close()
    print("PASS PCA projection with dynamic lists, e-means, ID-preserving rebuild and reload", flush=True)

    legacy = furivs.Index.build(np.zeros((16, 4), np.float32), epochs=1)
    try:
        legacy_path = directory / "legacy.ivf"
        legacy.save(str(legacy_path))
        raw = bytearray(legacy_path.read_bytes())
        family_bytes = struct.unpack_from("<Q", raw, 8)[0]
        nlist_field = 8 + 8 + family_bytes + 8 + 12
        for invalid in [0, 4099, (1 << 64) - 1]:
            damaged = raw.copy()
            struct.pack_into("<Q", damaged, nlist_field + 8, invalid)
            legacy_path.write_bytes(damaged)
            try:
                furivs.Index.load(str(legacy_path))
                raise AssertionError(f"invalid v3 list count accepted: {invalid}")
            except RuntimeError:
                pass
        del raw[nlist_field:nlist_field + 16]
        for version in [2, 1]:
            raw[7] = version
            legacy_path.write_bytes(raw if version == 2 else raw[:-16])
            loaded = furivs.Index.load(str(legacy_path))
            try:
                assert len(loaded) == 16 and loaded.nlist == 4096
                assert float(loaded.search(np.zeros((1, 4), np.float32), 1)[1][0, 0]) == 0
            finally:
                loaded.close()
    finally:
        legacy.close()
    print("PASS legacy v1/v2 loads and v3 list-count validation", flush=True)

    # A valid sparse issued-ID history encoded in the existing file format.
    sparse = furivs.Index.build(np.zeros((1, 4), np.float32), nlist=1, epochs=1)
    try:
        path = directory / "sparse.ivf"
        sparse.save(str(path))
        raw = bytearray(path.read_bytes())
        assert raw[:8] == b"FURIVS\0\x03"
        cursor = 8

        def array(item_size):
            global cursor
            count = struct.unpack_from("<Q", raw, cursor)[0]
            cursor += 8
            start = cursor
            cursor += count * item_size
            return start, count

        array(1)  # family
        header, _ = array(4)
        issued = (1 << 31) + 17
        struct.pack_into("<I", raw, header + 8, issued)
        array(8)  # nlist
        array(4)  # mean
        array(4)  # scale
        array(4)  # projection dimension (zero)
        array(4)  # centroids
        rows, count = array(4)
        for i in range(count):
            if struct.unpack_from("<I", raw, rows + 4 * i)[0] == 0:
                struct.pack_into("<I", raw, rows + 4 * i, issued - 1)
        path.write_bytes(raw)
        sparse.close()
        sparse = furivs.Index.load(str(path))
        assert int(sparse.search(np.zeros((1, 4), np.float32), k=1, nprobe=1)[0][0, 0]) == issued - 1
        sparse.rebuild(nlist=3, epochs=1)
        assert int(sparse.insert(np.zeros((1, 4), np.float32))[0]) == issued
        sparse.save(str(path))
        sparse.close()
        sparse = furivs.Index.load(str(path))
        assert len(sparse) == 2
    finally:
        sparse.close()
    print("PASS sparse IDs above 2^31 retain their values and next ID across rebuild/save/load", flush=True)

    a = furivs.Server.build(np.zeros((64, 4), np.float32), nlist=1, epochs=1)
    try:
        b = furivs.Server.build(np.ones((64, 4), np.float32), nlist=3, epochs=1)
        try:
            query = np.zeros((1, 4), np.float32)
            assert a.search(query)[0].shape == (1, 10)
            assert b.search(query)[0].shape == (1, 10)
            with concurrent.futures.ThreadPoolExecutor(4) as pool:
                futures = [(i, pool.submit((a if i % 2 == 0 else b).search, query, 1, 1)) for i in range(20)]
                for i, future in futures:
                    assert float(future.result()[1][0, 0]) == (0 if i % 2 == 0 else 4)
            a.rebuild()
            assert float(a.search(query, 1, 1)[1][0, 0]) == 0
        finally:
            b.close()
    finally:
        a.close()
    del a, b
    gc.collect()
    print("PASS two served indexes on independent threads and ordered served rebuild", flush=True)

    # float16 input, cosine metric, Server filtered search, FlatIndex, and stats().
    cos_base = base.copy()
    cos_base[0] = 0.0  # zero-norm row must not produce NaN
    with furivs.Index.build(cos_base.astype(np.float16), metric="cosine", nlist=2, epochs=1) as cos_idx:
        q16 = cos_base[1:5].astype(np.float16)
        got, dists = cos_idx.search(q16, k=1, nprobe=2)
        np.testing.assert_array_equal(got[:, 0], np.arange(1, 5))
        assert np.all(np.isfinite(dists))
        np.testing.assert_allclose(dists[:, 0], 0.0, atol=1e-4)
        st = cos_idx.stats()
        for key in ("build_s", "device_s", "host_s", "scan_sub_s", "call_s", "latency_ms"):
            assert key in st
        try:
            cos_idx.search(np.zeros((1, 3), np.float16), k=1, nprobe=1)
            raise AssertionError("wrong float16 dim accepted")
        except ValueError:
            pass
        try:
            cos_idx.search(np.zeros((1, 4), np.float64), k=1, nprobe=1)
            raise AssertionError("float64 input accepted")
        except TypeError:
            pass
        cos_path = str(directory / "cosine.ivf")
        cos_idx.save(cos_path)
    with furivs.Index.load(cos_path, cosine=True) as cos_loaded:
        got, dists = cos_loaded.search(cos_base[1:5], k=1, nprobe=2)
        np.testing.assert_array_equal(got[:, 0], np.arange(1, 5))
        np.testing.assert_allclose(dists[:, 0], 0.0, atol=1e-4)

    with furivs.Server.build(base, metric="cosine", nlist=2, epochs=1) as srv:
        allow_mask = np.arange(len(base)) % 2 == 1
        flt = furivs.Filter(allow_mask)
        got, dists = srv.search(base[:4].astype(np.float16), k=3, nprobe=2, allow=flt)
        assert np.all(allow_mask[got])
        assert np.all(np.isfinite(dists))
        st = srv.stats()
        for key in ("build_s", "device_s", "host_s", "scan_sub_s", "call_s", "latency_ms"):
            assert key in st

    with furivs.FlatIndex.build(base.astype(np.float16), metric="cosine") as flat:
        assert flat.dim == 4 and len(flat) == len(base)
        got, dists = flat.search(base[:4].astype(np.float16), k=1)
        np.testing.assert_array_equal(got[:, 0], np.arange(4))
        np.testing.assert_allclose(dists[:, 0], 0.0, atol=1e-4)
        st = flat.stats()
        for key in ("upload_s", "scan_s", "readback_s", "rerank_s", "latency_ms"):
            assert key in st
    print("PASS float16, cosine metric, Server filtered search, FlatIndex, and stats", flush=True)

    # Outlier auto-overflow on insert/compact and auto_compact_overflow.
    full_base = rng.uniform(-0.5, 0.5, (1024, 4)).astype(np.float32)
    outlier = np.full((1, 4), 1e6, dtype=np.float32)
    with furivs.Index.build(full_base, nlist=1, epochs=1, reserve=0.0, auto_compact_overflow=4) as ov_idx:
        out_id = int(ov_idx.insert(outlier)[0])
        assert out_id == 1024 and len(ov_idx) == 1025 and ov_idx.overflow == 1
        got, dists = ov_idx.search(outlier, k=1, nprobe=1)
        assert int(got[0, 0]) == out_id and float(dists[0, 0]) == 0.0
        ov_idx.compact()
        assert len(ov_idx) == 1025 and ov_idx.overflow == 1
        got, dists = ov_idx.search(outlier, k=1, nprobe=1)
        assert int(got[0, 0]) == out_id and float(dists[0, 0]) == 0.0
        added = ov_idx.insert(full_base[:4])
        np.testing.assert_array_equal(added, np.arange(1025, 1029))
        assert len(ov_idx) == 1029 and ov_idx.overflow == 1
        got, dists = ov_idx.search(outlier, k=1, nprobe=1)
        assert int(got[0, 0]) == out_id and float(dists[0, 0]) == 0.0
        ov_path = str(directory / "outlier.ivf")
        ov_idx.save(ov_path)
    with furivs.Index.load(ov_path, auto_compact_overflow=4) as ov_loaded:
        assert len(ov_loaded) == 1029 and ov_loaded.overflow == 1
        got, dists = ov_loaded.search(outlier, k=1, nprobe=1)
        assert int(got[0, 0]) == out_id and float(dists[0, 0]) == 0.0
    print("PASS outlier auto-overflow, compact retention, and auto_compact_overflow", flush=True)
print("PASS index feature regressions", flush=True)
