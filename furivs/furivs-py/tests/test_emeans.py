"""RNGD integration test for interchangeable trainers (run on the eval host).

python test_emeans.py <directory containing furivs.abi3.so>
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else ".")
import furivs

furivs.init()
rng = np.random.default_rng(42)
base = rng.normal(size=(8193, 32)).astype(np.float32)
queries = np.ascontiguousarray(base[:16])

for metric in ("l2", "ip"):
    for trainer in ("kmeans", "emeans"):
        idx = furivs.Index.build(
            base, metric=metric, clustering=trainer, epochs=2, train_batch=1024
        )
        try:
            ids, distances = idx.search(queries, k=10, nprobe=64)
            assert ids.shape == distances.shape == (16, 10)
            assert (ids < len(base)).all() and np.isfinite(distances).all()
            chosen = base[ids]
            expected = (
                ((chosen - queries[:, None]) ** 2).sum(axis=2)
                if metric == "l2"
                else -(chosen * queries[:, None]).sum(axis=2)
            )
            np.testing.assert_allclose(distances, expected, rtol=2e-5, atol=2e-5)
            if metric == "l2":
                assert np.mean(ids[:, 0] == np.arange(16)) >= 0.9
            with tempfile.TemporaryDirectory() as directory:
                path = str(Path(directory) / "index.ivf")
                idx.save(path)
                idx.close()
                loaded = furivs.Index.load(path)
                try:
                    ids2, distances2 = loaded.search(queries, k=10, nprobe=64)
                    np.testing.assert_array_equal(ids, ids2)
                    np.testing.assert_array_equal(distances, distances2)
                finally:
                    loaded.close()
        finally:
            idx.close()
        print(f"PASS {trainer} {metric}: build, search, exact distances, save/load")

# A logical update spans two 16,384-row device pieces; the centers must stay fixed
# across those pieces and EMA decay must be applied only once.
large = rng.normal(size=(16389, 32)).astype(np.float32)
idx = furivs.Index.build(large, clustering="emeans", epochs=2, train_batch=32768)
try:
    ids, distances = idx.search(large[:16], k=10, nprobe=64)
    assert (ids < len(large)).all() and np.isfinite(distances).all()
    assert np.mean(ids[:, 0] == np.arange(16)) >= 0.9
finally:
    idx.close()
print("PASS logical batch spanning device pieces")

server = furivs.Server.build(base, clustering="emeans", epochs=1, train_batch=1024)
try:
    ids, distances = server.search(queries, k=10, nprobe=64)
    assert ids.shape == (16, 10) and np.isfinite(distances).all()
finally:
    server.close()
for kwargs in ({"clustering": "unknown"}, {"clustering": "emeans", "epochs": 0}):
    try:
        furivs.Index.build(base, **kwargs)
    except ValueError:
        pass
    else:
        raise AssertionError(f"invalid options accepted: {kwargs}")
print("PASS Server.build and invalid options")
