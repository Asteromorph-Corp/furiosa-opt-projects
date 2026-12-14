#!/usr/bin/env python3
"""Compare the NPU kernels of two builds by their runtime images.

Usage: kernel-images.py A_DIR B_DIR [--by-content]

Each directory is a build's `$CARGO_TARGET_DIR/furiosa-opt/kernel/<package>`. Only the runtime image (from the `FOP2`
magic on) is compared. Kernels are matched by file name, or by image with --by-content.
"""
import hashlib
import sys
from collections import Counter
from pathlib import Path


def image(path):
    data = path.read_bytes()
    return data[data.index(b'FOP2'):]


def by_content(a, b):
    digests = {side: {p.name: hashlib.sha256(image(p)).hexdigest() for p in side.iterdir()} for side in (a, b)}
    held = {side: Counter(names.values()) for side, names in digests.items()}
    shared = sum((held[a] & held[b]).values())
    only = {side: sorted(name for name, d in digests[side].items() if d not in held[other])
            for side, other in ((a, b), (b, a))}
    print(f'shared images {shared}, only in A {len(only[a])}, only in B {len(only[b])}')
    for label, side in (('only in A', a), ('only in B', b)):
        for name in only[side]:
            print(f'{label}: {name}')


def main():
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    if '--by-content' in sys.argv[3:]:
        return by_content(a, b)
    names_a, names_b = {p.name for p in a.iterdir()}, {p.name for p in b.iterdir()}
    same, differ = [], []
    for name in sorted(names_a & names_b):
        (same if image(a / name) == image(b / name) else differ).append(name)
    print(f'identical {len(same)}, different {len(differ)}, only in A {len(names_a - names_b)}, only in B {len(names_b - names_a)}')
    for label, names in (('different', differ), ('only in A', sorted(names_a - names_b)), ('only in B', sorted(names_b - names_a))):
        for name in names:
            print(f'{label}: {name}')


if __name__ == '__main__':
    main()
