#!/usr/bin/env python3
"""Find kernels whose gather reads a table the same launch wrote.

Usage: gather-hazards.py SCHEDULE.json...

On furiosa-opt 0.10.0 a byte-offset gather can read an HBM table before the same launch's write to it is visible.
Each file is one kernel's `--dump-schedule` output. Exits 1 when any kernel has such a gather.
"""
import json
import sys
from pathlib import Path

SAME_MEMORY = {'low_level_reshape', 'cluster_sync'}


def span(op):
    p = op['properties']
    return f"{Path(p.get('source_file', '?')).name}:{p.get('source_start')}"


def hazards(schedule):
    """The kernel's gather count and its `gather -> store` spans."""
    graph = json.loads(Path(schedule).read_text())['description']
    ops, inputs = graph['operators'], set(graph['inputs'])
    producer = {t: name for name, op in ops.items() for t in op['outputs']}
    gathers = [op for op in ops.values() if op['kind'] == 'dma_command_gather']
    found = set()
    for gather in gathers:
        table = gather['inputs'][0]
        while table not in inputs and table in producer:
            op = ops[producer[table]]
            if op['kind'] == 'dma.sto_d':
                found.add(f'{span(gather)} -> {span(op)}')
                break
            if op['kind'] not in SAME_MEMORY:
                break
            table = op['inputs'][0]
    return len(gathers), sorted(found)


def main(paths):
    failed = False
    for path in paths:
        gathers, found = hazards(path)
        if found:
            print(f"{Path(path).name.removesuffix('.schedule.json')}: {gathers} gathers, {len(found)} hazards")
            print(''.join(f'  HAZARD {f}\n' for f in found), end='')
            failed = True
    print(f'{len(paths)} kernels checked, {"hazards found" if failed else "no hazards"}')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
