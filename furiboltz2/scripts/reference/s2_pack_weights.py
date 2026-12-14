#!/usr/bin/env python3
"""Export hash-checked upstream weights into logical safetensor shards.

Keeps every checkpoint key and exact FP32 and buffer values. Matrix weights are packed as BF16 plus a BF16 residual.
"""
import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import inspect
import json
import os
from pathlib import Path
import time
import uuid

import torch
from safetensors.torch import save_file
from boltz.main import Boltz2DiffusionParams, MSAModuleArgs, PairformerArgsV2
from boltz.model.models.boltz2 import Boltz2
from generate import load_checkpoint


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def atomic_tensors(path, tensors):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    save_file(tensors, str(temp))
    os.replace(temp, path)


def storage_key(tensor):
    return (tensor.untyped_storage().data_ptr(), tensor.storage_offset(),
            tuple(tensor.shape), tuple(tensor.stride()), str(tensor.dtype))


def export(args):
    torch.set_num_threads(args.threads)
    manifest = json.loads(args.manifest.read_text())
    expected = manifest['checkpoints'][args.checkpoint_kind]
    path = Path(expected['path']).expanduser()
    if not path.is_absolute():
        path = args.manifest.parent/path
    digest = sha256(path)
    if digest != expected['sha256']:
        raise ValueError('Checkpoint SHA mismatch')
    started = time.perf_counter()
    checkpoint = load_checkpoint(path)
    raw_state, hp = checkpoint['state_dict'], checkpoint['hyper_parameters']
    accepted = set(inspect.signature(Boltz2.__init__).parameters)
    overrides = {'diffusion_process_args': asdict(Boltz2DiffusionParams()),
                 'pairformer_args': asdict(PairformerArgsV2()),
                 'msa_args': asdict(MSAModuleArgs()), 'use_kernels': False, 'ema': False}
    model_args = {k: v for k, v in hp.items() if k in accepted}
    model_args.update(overrides)
    model = Boltz2(**model_args).eval()
    strict_load = str(model.load_state_dict(raw_state, strict=True))
    state = model.state_dict()
    # Checkpoints may hold cloned entries of one Parameter; export the strict-loaded alias graph.
    normalized = [name for name, value in state.items() if not torch.equal(value, raw_state[name])]
    del checkpoint, raw_state
    out = args.out.expanduser()/digest
    out.mkdir(parents=True, exist_ok=True)
    aliases, canonical, seen = {}, {}, {}
    for name, tensor in sorted(state.items()):
        storage = storage_key(tensor)
        if storage in seen:
            aliases[name] = seen[storage]
        else:
            seen[storage] = name
            canonical[name] = tensor
    groups = defaultdict(dict)
    for name, tensor in canonical.items():
        groups[name.split('.')[0]][name] = tensor
    tensors, files = {}, {}
    for group, values in sorted(groups.items()):
        formats = defaultdict(dict)
        for name, source in values.items():
            value = source.detach().cpu().contiguous().clone()
            formats['native'][name] = value
            variants = {'native': {'file': group+'.native.safetensors', 'key': name,
                                   'dtype': str(value.dtype), 'shape': list(value.shape)}}
            # Matrix weights become BF16 operands; vectors and buffers keep their upstream dtype.
            if source.is_floating_point() and source.ndim >= 2:
                if not bool(torch.isfinite(source).all()):
                    raise ValueError(f'Nonfinite source weight: {name}')
                hi = source.to(torch.bfloat16).contiguous().clone()
                lo = (source.float()-hi.float()).to(torch.bfloat16).contiguous()
                formats['bf16'][name] = hi
                formats['bf16_lo'][name] = lo
                for fmt in ('bf16', 'bf16_lo'):
                    variants[fmt] = {'file': f'{group}.{fmt}.safetensors', 'key': name,
                                     'dtype': 'torch.bfloat16', 'shape': list(value.shape)}
                variants['bf16_hi'] = variants['bf16'].copy()
            tensors[name] = {'source_dtype': str(source.dtype), 'shape': list(source.shape),
                             'numel': source.numel(), 'variants': variants}
        for fmt, data in sorted(formats.items()):
            filename = f'{group}.{fmt}.safetensors'
            target = out/filename
            atomic_tensors(target, data)
            files[filename] = {'sha256': sha256(target), 'bytes': target.stat().st_size,
                               'format': fmt, 'group': group, 'tensors': len(data)}
        print('S2_WEIGHT_GROUP', group, len(values), flush=True)
    result = {
        'schema': 1, 'kind': 'furiboltz.weights.v1', 'complete': True,
        'checkpoint_kind': args.checkpoint_kind, 'checkpoint_sha256': digest,
        'checkpoint_file_bytes': path.stat().st_size,
        'strict_load': strict_load, 'prediction_overrides': overrides,
        'normalized_alias_keys': normalized,
        'native_semantics': 'exact actual inference model.state_dict after strict upstream constructor load; aliases canonicalized',
        'source_revision': manifest['source_revision'], 'torch': torch.__version__,
        'architecture': {'token_s': hp['token_s'], 'token_z': hp['token_z'],
                         'atom_s': hp['atom_s'], 'atom_z': hp['atom_z'],
                         'trunk_layers': hp['pairformer_args']['num_blocks'],
                         'source_tensors': len(state)},
        'packing': 'logical contiguous row-major; typed loader performs kernel interleaving once',
        'precision_decision': '52-s2-decisions, 2026-11-01',
        'bf16_residual_definition': 'hi=bf16(FP32), lo=bf16(FP32-float(hi)); hi aliases bf16 pack; no exactness claim',
        'tensors': tensors, 'aliases': aliases, 'files': files,
        'elapsed_s': time.perf_counter()-started,
    }
    atomic_json(out/'weights.json', result)
    print('S2_WEIGHTS', json.dumps({'manifest': str(out/'weights.json'),
          'canonical': len(tensors), 'aliases': len(aliases),
          'bytes': sum(x['bytes'] for x in files.values()), 'elapsed_s': result['elapsed_s']}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--checkpoint-kind', choices=('conf', 'aff'), required=True)
    p.add_argument('--out', type=Path, required=True, help='packed-weights root ($FURIBOLTZ_S2_PACKED); writes <out>/<checkpoint SHA-256>/')
    p.add_argument('--threads', type=int, default=4)
    export(p.parse_args())


if __name__ == '__main__':
    main()
