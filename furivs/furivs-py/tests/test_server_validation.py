"""RNGD regressions for served inserts and per-request search validation."""
import concurrent.futures
import sys
import threading

import numpy as np

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else '.')
import furivs

server = furivs.Server.build(np.zeros((64, 32), np.float32), epochs=1)
try:
    for shape in [(1, 64), (2, 16), (0, 64), (1, 0)]:
        try:
            server.insert(np.zeros(shape, np.float32))
        except ValueError:
            pass
        else:
            raise AssertionError(f'wrong shape accepted: {shape}, index dimension 32')
    np.testing.assert_array_equal(server.insert(np.zeros((2, 32), np.float32)), [64, 65])
    assert server.insert(np.zeros((0, 32), np.float32)).size == 0
    print('PASS wrong-shape inserts rejected before mutation; valid inserts preserve IDs', flush=True)

    def search(kind, barrier=None):
        q = np.zeros((1, 32), np.float32)
        if kind == 'nan':
            q[0, 0] = np.nan
        if barrier is not None:
            barrier.wait(timeout=30)
        try:
            ids, _ = server.search(q, k=0 if kind == 'zero-k' else 1, nprobe=1)
        except RuntimeError as error:
            assert kind != 'valid', f'valid peer failed: {error}'
            return 'rejected'
        assert kind == 'valid', f'invalid {kind} request accepted: {ids.shape}'
        assert ids.shape == (1, 1)
        return 'ok'

    assert [search(k) for k in ['valid', 'zero-k', 'nan']] == ['ok', 'rejected', 'rejected']
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for bad in ['zero-k', 'nan']:
            for _ in range(30):
                barrier = threading.Barrier(2)
                replies = [pool.submit(search, kind, barrier) for kind in ['valid', bad]]
                assert [r.result() for r in replies] == ['ok', 'rejected']
    print('PASS 60 mixed concurrent request pairs: invalid requests rejected, valid peers succeed', flush=True)
finally:
    server.close()
