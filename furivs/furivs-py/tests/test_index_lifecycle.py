#!/usr/bin/env python3
"""Check index-state invariants on a private RNGD index across real operations."""
import json
import os
import random
import sys
import tempfile
from pathlib import Path
import numpy as np

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else ".")
import furivs

index = furivs.Index.build(np.zeros((64, 32), np.float32), epochs=1, reserve=1.0)
live = set(range(64))
issued = 64
mask = np.arange(1024) % 2 == 0
allow = furivs.Filter(mask)
q = np.zeros((2, 32), np.float32)
trace = []


def check(step):
    assert len(index) == len(live), (step, len(index), len(live))
    for filtered in [False, True]:
        ids, dist = index.search(q, k=5, nprobe=32, allow=allow if filtered else None)
        for hits, ds in zip(ids, dist):
            got = [int(i) for i in hits if i != np.iinfo(np.uint32).max]
            assert len(got) == len(set(got)), (step, "duplicate", got)
            assert set(got) <= live, (step, "deleted/unknown ID", got, live)
            if filtered:
                assert all(mask[i] for i in got), (step, "disallowed ID", got)
            assert all(
                float(d) == 0.0
                for i, d in zip(hits, ds)
                if i != np.iinfo(np.uint32).max
            ), (step, "wrong distance", ds)
    trace.append(
        {"step": step, "live": len(live), "issued": issued, "overflow": index.overflow}
    )


rng = random.Random(20261117)
file = Path(tempfile.gettempdir()) / f"furivs-formal-history-{os.getpid()}.ivf"
try:
    check("build")
    for step in range(60):
        op = rng.choice(["insert", "delete", "compact", "reload", "rejected_insert"])
        if op == "insert":
            n = rng.choice([0, 1, 3])
            ids = index.insert(np.zeros((n, 32), np.float32)).tolist()
            assert ids == list(range(issued, issued + n))
            live.update(ids)
            issued += n
        elif op == "delete":
            ids = rng.sample(sorted(live), min(len(live), rng.choice([0, 1, 3]))) + [
                np.iinfo(np.uint32).max
            ]
            if len(ids) > 1:
                ids.append(ids[0])
            wanted = live.intersection(map(int, ids))
            assert index.delete(np.array(ids, np.uint32)) == len(wanted)
            live -= wanted
        elif op == "compact":
            index.compact()
        elif op == "reload":
            index.save(str(file))
            index.close()
            index = furivs.Index.load(str(file))
        else:
            try:
                index.insert(np.full((1, 32), np.nan, np.float32))
            except RuntimeError:
                pass
            else:
                raise AssertionError("nonfinite insert accepted")
        check(f"{step}:{op}")
    assert index.delete(np.array(sorted(live), np.uint32)) == len(live)
    live.clear()
    index.compact()
    check("delete-all/compact")
    ids = index.insert(np.zeros((3, 32), np.float32)).tolist()
    assert ids == list(range(issued, issued + 3))
    issued += 3
    live.update(ids)
    check("empty-index/overflow-insert")
    index.save(str(file))
    index.close()
    index = furivs.Index.load(str(file))
    check("overflow-save/load")
    print(
        json.dumps(
            {
                "status": "PASS",
                "module": furivs.__file__,
                "seed": 20261117,
                "checkpoints": len(trace),
                "searches": len(trace) * 2,
                "trace": trace,
            },
            indent=2,
        )
    )
finally:
    index.close()
    file.unlink(missing_ok=True)
