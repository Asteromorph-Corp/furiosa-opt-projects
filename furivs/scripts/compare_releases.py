"""Record public index behavior, then compare another wheel against that record on RNGD.

python3 scripts/compare_releases.py MODULE_DIR --record baseline.json
python3 scripts/compare_releases.py MODULE_DIR --compare baseline.json
"""
import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('module_dir', type=Path)
action = parser.add_mutually_exclusive_group(required=True)
action.add_argument('--record', type=Path)
action.add_argument('--compare', type=Path)
args = parser.parse_args()
sys.path.insert(0, str(args.module_dir.resolve()))
import furivs

furivs.init()
rng = np.random.default_rng(20261117)
base = rng.normal(size=(8193, 32)).astype(np.float32)
queries = np.ascontiguousarray(base[:65])
record = {}


def digest(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / 'index.ivf'
    for family, trainer, metric in (
        ('sift', 'kmeans', 'l2'),
        ('sift', 'kmeans', 'ip'),
        ('sift', 'emeans', 'l2'),
        ('sift', 'emeans', 'ip'),
        ('openai_q4', 'emeans', 'l2'),
    ):
        name = f'{family}/{trainer}/{metric}'
        index = furivs.Index.build(base, family=family, clustering=trainer,
                                   metric=metric, epochs=2, train_batch=1024, reserve=0.2)

        def capture(stage):
            ids, distances = index.search(queries, k=10, nprobe=32)
            index.save(str(path))
            record[f'{name}/{stage}'] = {
                'len': len(index), 'overflow': index.overflow,
                'ids': digest(ids), 'distances': digest(distances),
                'file': hashlib.sha256(path.read_bytes()).hexdigest(),
            }

        capture('build')
        inserted = index.insert(base[:65])
        np.testing.assert_array_equal(inserted, np.arange(len(base), len(base) + 65, dtype=np.uint32))
        record[f'{name}/inserted'] = inserted.tolist()
        capture('insert')
        assert index.delete(np.array([0, 1, 1, inserted[0], 0xffffffff], dtype=np.uint32)) == 3
        capture('delete')
        index.compact()
        capture('compact')
        index.close()
        index = furivs.Index.load(str(path))
        capture('reload')
        assert index.search(base[:0], k=10, nprobe=32)[0].shape == (0, 10)
        index.close()
        print(f'PASS {name}: build, insert, delete, compact, reload, empty query', flush=True)

if args.record:
    args.record.write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
    print(f'Recorded public behavior in {args.record}', flush=True)
else:
    expected = json.loads(args.compare.read_text())
    differences = [key for key in sorted(record.keys() | expected.keys()) if record.get(key) != expected.get(key)]
    if differences:
        for key in differences:
            print(f'DIFFERENT {key}\n  before={expected.get(key)}\n  after={record.get(key)}', flush=True)
        raise SystemExit(1)
    print('PASS baseline equivalence: IDs, distance bits, counts, next IDs, overflow and index-file bytes match', flush=True)
