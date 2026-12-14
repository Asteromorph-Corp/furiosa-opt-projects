"""RNGD regression tests for zero inputs, malformed files and update persistence.

python test_release_safety.py <directory containing furivs.abi3.so>
"""
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else ".")
import furivs

furivs.init()

with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "index.ivf"
    for family in ("sift", "openai_q4"):
        for trainer in ("kmeans", "emeans"):
            for value in (0.0, 7.5):
                base = np.full((4096, 32), value, dtype=np.float32)
                index = furivs.Index.build(base, family=family, clustering=trainer, epochs=1)
                try:
                    ids, distances = index.search(base[:4], k=10, nprobe=32)
                    assert (ids < 4096).all()
                    np.testing.assert_array_equal(distances, 0.0)
                    # Force device coarse probing as well as the tiny-batch host path.
                    large_ids, large_distances = index.search(base[:65], k=10, nprobe=32)
                    assert (large_ids < 4096).all()
                    np.testing.assert_array_equal(large_distances, 0.0)
                    assert len(index.insert(base[:0])) == 0
                    index.compact()
                    index.save(str(path))
                finally:
                    index.close()
                index = furivs.Index.load(str(path))
                try:
                    ids, distances = index.search(base[:4], k=10, nprobe=32)
                    assert (ids < 4096).all()
                    np.testing.assert_array_equal(distances, 0.0)
                finally:
                    index.close()
                print(f"PASS {family} {trainer} constant={value}: build/search/compact/save/load", flush=True)

    def array(payload, count):
        return struct.pack("<Q", count) + payload

    def u32(*values):
        return array(struct.pack("<" + "I" * len(values), *values), len(values))

    def floats(values):
        values = np.asarray(values, dtype="<f4")
        return array(values.tobytes(), values.size)

    # A minimal empty layout permits structural validation without issuing device commands.
    fields = [array(b"sift", 4), u32(0, 32, 0), floats(np.zeros(32)), floats([1]), u32(0),
              floats(np.zeros(4096 * 32)), u32(), u32(*([0] * 8192)), floats([]), u32(), floats([])]
    cases = {
        "empty scale": (3, floats([])),
        "extra scale": (3, floats([1, 2])),
        "zero scale": (3, floats([0])),
        "nan scale": (3, floats([np.nan])),
        "empty projection dimension": (4, u32()),
        "unexpected projection": (4, u32(32)),
        "zero dimension": (1, u32(0, 0, 0)),
        "unknown metric": (1, u32(2, 32, 0)),
        "reserved issued id": (1, u32(0, 32, 0xffffffff)),
        "empty mean": (2, floats([])),
        "centroid length": (5, floats([])),
        "nan centroid": (5, floats(np.full(4096 * 32, np.nan))),
        "unaligned rows": (6, u32(0)),
        "odd list endpoints": (7, u32(0)),
        "out of range list": (7, u32(0, 1, *([0] * 8190))),
        "unexpected row data": (8, floats([0])),
        "out of range overflow id": (9, u32(0)),
    }
    payloads = {}
    for name, (slot, replacement) in cases.items():
        damaged = fields.copy()
        damaged[slot] = replacement
        payloads[name] = b"FURIVS\0\2" + b"".join(damaged)
    for slot in range(len(fields)):
        damaged = fields.copy()
        damaged[slot] = struct.pack("<Q", 0xffffffffffffffff)
        payloads[f"huge length field {slot}"] = b"FURIVS\0\2" + b"".join(damaged)
    for name, row_ids, overflow_ids in (
        ("duplicate row ids", [0, 0], []),
        ("out of range row id", [2], []),
        ("duplicate row and overflow id", [0], [0]),
        ("duplicate overflow ids", [], [1, 1]),
    ):
        damaged = fields.copy()
        damaged[1] = u32(0, 32, 2)
        damaged[6] = u32(*(row_ids + [0xffffffff] * (1024 - len(row_ids))))
        damaged[7] = u32(0, 1, *([1, 1] * 4095))
        damaged[8] = floats(np.zeros(1024 * 32))
        damaged[9] = u32(*overflow_ids)
        damaged[10] = floats(np.zeros(len(overflow_ids) * 32))
        payloads[name] = b"FURIVS\0\2" + b"".join(damaged)
    damaged = fields.copy()
    damaged[0] = array(b"gist_huge", 9)
    damaged[5] = floats(np.full(4096 * 32, np.finfo(np.float32).max))
    payloads["coarse centroid quantization overflow"] = b"FURIVS\0\2" + b"".join(damaged)
    payloads["trailing bytes"] = b"FURIVS\0\2" + b"".join(fields) + b"extra"
    payloads["truncated file"] = b"FURIVS\0\2" + b"".join(fields)[:-2]
    for name, payload in payloads.items():
        path.write_bytes(payload)
        try:
            index = furivs.Index.load(str(path))
        except RuntimeError:
            pass
        else:
            index.close()
            raise AssertionError(f"corrupt index accepted: {name}")
    print(f"PASS {len(payloads)} malformed index files raise RuntimeError", flush=True)

    base = np.zeros((4096, 32), dtype=np.float32)
    base[0, 0] = np.nan
    try:
        furivs.Index.build(base, epochs=1)
    except RuntimeError:
        pass
    else:
        raise AssertionError("NaN input accepted")
    print("PASS nonfinite input rejected", flush=True)

    base = np.zeros((4096, 32), dtype=np.float32)
    index = furivs.Index.build(base, epochs=1)
    try:
        before = index.search(base[:4], k=10, nprobe=32)
        for value in (np.nan, np.inf, np.finfo(np.float32).max):
            try:
                index.insert(np.full((3, 32), value, dtype=np.float32))
            except RuntimeError:
                pass
            else:
                raise AssertionError(f"invalid insert accepted: {value}")
            assert len(index) == 4096
            after = index.search(base[:4], k=10, nprobe=32)
            np.testing.assert_array_equal(before[0], after[0])
            np.testing.assert_array_equal(before[1], after[1])
        np.testing.assert_array_equal(index.insert(base[:1]), [4096])
    finally:
        index.close()
    print("PASS rejected inserts preserve count, next ID and search results", flush=True)
