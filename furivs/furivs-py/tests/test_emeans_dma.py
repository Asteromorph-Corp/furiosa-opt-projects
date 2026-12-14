"""SDK 0.10 batched routing writes must preserve index bytes and search results."""
import os
import sys
import tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else ".")
import furivs
furivs.init()
base = np.random.default_rng(42).normal(size=(8193, 32)).astype(np.float32)
previous = os.environ.get("EMEANS_BATCH_DMA")
try:
    for metric in ("l2", "ip"):
        reference = None
        with tempfile.TemporaryDirectory() as directory:
            for enabled in (False, True):
                os.environ["EMEANS_BATCH_DMA"] = "1" if enabled else "0"
                index = furivs.Index.build(base, metric=metric, clustering="emeans", epochs=2, train_batch=1024)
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
                    assert snapshot == reference[2]
        print(f"PASS {metric}: separate/batched DMA index bytes, IDs and distances identical")
finally:
    if previous is None:
        os.environ.pop("EMEANS_BATCH_DMA", None)
    else:
        os.environ["EMEANS_BATCH_DMA"] = previous
