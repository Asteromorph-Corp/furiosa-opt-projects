"""RNGD regression: prefix routing copies must match full-capacity transfers exactly.

python test_emeans_routes.py <directory containing furivs.abi3.so>
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else ".")
import furivs

furivs.init()
rng = np.random.default_rng(42)
normal = rng.normal(size=(8193, 32)).astype(np.float32)
# Mostly identical points force overflow routing rounds; the last partial
# batch shrinks the live prefix, exposing stale-tail reads. Keep nonzero variance
# so the existing scalar quantizer has a nonzero scale.
skewed = np.zeros((8193, 32), dtype=np.float32)
skewed[-64:] = normal[-64:] + 10.
previous = os.environ.get("EMEANS_FULL_ROUTES")
try:
    for name, base, metric in (("normal-l2", normal, "l2"),
                               ("normal-ip", normal, "ip"),
                               ("overflow-tail", skewed, "l2")):
        with tempfile.TemporaryDirectory() as directory:
            reference = None
            for full in (True, False):
                os.environ["EMEANS_FULL_ROUTES"] = "1" if full else "0"
                index = furivs.Index.build(base, metric=metric, clustering="emeans",
                                           epochs=2, train_batch=1024)
                try:
                    ids, distances = index.search(base[:16], k=10, nprobe=64)
                    path = Path(directory) / "index.ivf"
                    index.save(str(path))
                finally:
                    index.close()
                snapshot = path.read_bytes()
                if reference is None:
                    reference = (ids, distances, snapshot)
                else:
                    np.testing.assert_array_equal(ids, reference[0])
                    np.testing.assert_array_equal(distances, reference[1])
                    assert snapshot == reference[2], "serialized index changed"
            print(f"PASS {name}: prefix/full index bytes, IDs and distances identical")
finally:
    if previous is None:
        os.environ.pop("EMEANS_FULL_ROUTES", None)
    else:
        os.environ["EMEANS_FULL_ROUTES"] = previous
