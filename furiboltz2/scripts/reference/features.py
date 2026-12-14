#!/usr/bin/env python3
"""Offline Boltz-2 input bridge, run with the pinned upstream CPU venv. Never contacts an MSA service."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import fields
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import random
import socket
import tempfile

import numpy as np
import torch
from safetensors.torch import save_file

SCHEMA = "furiboltz.features.v1"
DTYPES = {torch.bool: "BOOL", torch.int64: "I64", torch.float32: "F32"}
# The largest token count (fb-core `MAX_TOKENS`): static buckets up to 512, 256-token tiles above.
MAX_TOKENS = 2048


def atom_capacity(tokens: int) -> int:
    """The atom capacity of `tokens` (fb-core `atom_capacity`): 16384 up to 512 tokens, 65536 above (tiled)."""
    return 65536 if tokens > 512 else 16384


def token_capacity(tokens: int) -> int:
    """The smallest of 128, 256, 384 and 512 that holds `tokens`, or above 512 whole 256-token tiles."""
    return next((capacity for capacity in (128, 256, 384, 512) if tokens <= capacity), -(-tokens // 256) * 256)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_value(value):
    """Strict JSON, with explicit non-finite values (template thresholds can be inf)."""
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return {"type": "float", "value": repr(value)}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    return value


def write_json(path: Path, value):
    path.write_text(json.dumps(json_value(value), indent=2, sort_keys=True,
                               allow_nan=False) + "\n")


def array_json(array):
    if array is None:
        return None
    return {"dtype": np.lib.format.dtype_to_descr(array.dtype),
            "shape": list(array.shape), "data": json_value(array.tolist())}


@contextmanager
def offline():
    """Fail closed if any upstream parsing path attempts network access."""
    old_connect, old_connect_ex = socket.socket.connect, socket.socket.connect_ex

    def denied(*_args, **_kwargs):
        raise RuntimeError("Feature bridge is offline; network access is disabled")

    socket.socket.connect = socket.socket.connect_ex = denied
    try:
        yield
    finally:
        socket.socket.connect, socket.socket.connect_ex = old_connect, old_connect_ex


@contextmanager
def strict_msa(main, limit):
    """Detect depth overflow before upstream's parsers silently cut the MSA."""
    originals = {key: getattr(main, key) for key in ("parse_a3m", "parse_csv")}

    def checked(parser):
        def parse(*args, **kwargs):
            kwargs["max_seqs"] = limit + 1
            msa = parser(*args, **kwargs)
            if len(msa.sequences) > limit:
                raise ValueError(f"MSA exceeds capacity {limit}; refusing truncation")
            return msa
        return parse

    for name, parser in originals.items():
        setattr(main, name, checked(parser))
    try:
        yield
    finally:
        for name, parser in originals.items():
            setattr(main, name, parser)


def dataset_for(manifest, processed, cache, method):
    from boltz.data.module.inferencev2 import PredictionDataset

    class StrictDataset(PredictionDataset):
        # Upstream retries record zero on failure; do not let that fallback succeed for a skipped input.
        active = False

        def __getitem__(self, index):
            if self.active:
                raise RuntimeError("Upstream featurization failed; refusing record-zero fallback")
            self.active = True
            try:
                return super().__getitem__(index)
            finally:
                self.active = False

    dataset = StrictDataset(
        manifest=manifest, target_dir=processed / "structures",
        msa_dir=processed / "msa", mol_dir=cache / "mols",
        constraints_dir=processed / "constraints", template_dir=processed / "templates",
        extra_mols_dir=processed / "mols", override_method=method,
    )
    original = dataset.tokenizer.tokenize

    def tokenize(value):
        result = original(value)
        dataset.tokenized = result
        n = len(result.tokens)
        a = int(result.tokens["atom_num"].sum())
        if n < 1 or n > MAX_TOKENS:
            raise ValueError(f"Token count {n} outside capacity 1..{MAX_TOKENS}")
        if a < 1 or ((a + 31) // 32) * 32 > atom_capacity(n):
            raise ValueError(f"Atom count {a} outside capacity 1..{atom_capacity(n)} (32 aligned)")
        # Multimer MSA pairing may expand the merged depth; check after featurization too.
        return result

    dataset.tokenizer.tokenize = tokenize
    return dataset


def encode_batch(value, tensors, path=""):
    from boltz.data.types import Record
    if torch.is_tensor(value):
        name = path if "/" not in path else "__nested__/" + path
        tensor = value.detach().cpu().contiguous().clone()
        if tensor.dtype not in DTYPES:
            raise TypeError(f"Unsupported feature dtype {path}: {tensor.dtype}")
        tensors[name] = tensor
        return {"type": "tensor", "name": name}
    if isinstance(value, Record):
        return {"type": "record", "value": value.to_dict()}
    if isinstance(value, dict):
        return {"type": "dict", "items": {
            k: encode_batch(v, tensors, f"{path}/{k}" if path else k)
            for k, v in value.items()}}
    if isinstance(value, (list, tuple)):
        return {"type": "tuple" if isinstance(value, tuple) else "list",
                "items": [encode_batch(v, tensors, f"{path}/{i}")
                          for i, v in enumerate(value)]}
    if value is None or isinstance(value, (str, int, float, bool, np.generic)):
        return {"type": "scalar", "value": json_value(value)}
    raise TypeError(f"Unsupported batch field {path}: {type(value).__name__}")


def export(input_path: Path, out: Path, cache: Path, seed: int,
           max_msa_seqs: int = 8192, method: str | None = None):
    import boltz.main as main
    from boltz.data.module import inferencev2
    from boltz.data.types import Manifest, StructureV2
    from boltz.data import const
    if not 1 <= max_msa_seqs <= 8192:
        raise ValueError("max_msa_seqs must be in 1..8192")
    if method is not None and method.lower() not in const.method_types_ids:
        raise ValueError(f"Unknown conditioning method {method!r}")
    if not input_path.is_file():
        raise ValueError(f"Expected one local YAML/FASTA file: {input_path}")
    if not (cache / "mols").is_dir():
        raise ValueError(f"Missing offline CCD molecule cache: {cache / 'mols'}")
    if out.exists():
        raise FileExistsError(f"Bundle already exists: {out}; choose a new output directory")
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    threads = int(os.environ.get("FURIBOLTZ_CPU_THREADS", "8"))
    if not 1 <= threads <= 8:
        raise ValueError("FURIBOLTZ_CPU_THREADS must be in 1..8")
    torch.set_num_threads(threads)
    torch.set_grad_enabled(False)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".features-", dir=out.parent) as temp:
        root = Path(temp) / "bundle"
        with offline(), strict_msa(main, max_msa_seqs):
            main.process_inputs(
                data=[input_path], out_dir=root, ccd_path=cache / "ccd.pkl",
                mol_dir=cache / "mols", boltz2=True, use_msa_server=False,
                msa_server_url="", msa_pairing_strategy="greedy",
                max_msa_seqs=max_msa_seqs, preprocessing_threads=1,
            )
            processed = root / "processed"
            manifest = Manifest.load(processed / "manifest.json")
            if len(manifest.records) != 1 or manifest.records[0].id != input_path.stem:
                raise RuntimeError("Upstream input processing failed/skipped the requested record")
            record = manifest.records[0]
            if record.id in (".", "..") or Path(record.id).name != record.id:
                raise ValueError("Record ID must be a safe filename component")
            dataset = dataset_for(manifest, processed, cache, method)
            # DataLoader draws its base seed even with num_workers=0; calling dataset[0] would shift ref_pos's RNG.
            loader = torch.utils.data.DataLoader(dataset, batch_size=1, num_workers=0,
                pin_memory=True, shuffle=False, collate_fn=inferencev2.collate)
            batch = next(iter(loader))
        n = batch["token_pad_mask"].shape[-1]
        a = int(batch["atom_pad_mask"].sum().item())
        physical_atoms = batch["atom_pad_mask"].shape[-1]
        depth = batch["msa"].shape[-2]
        if depth > max_msa_seqs:
            raise ValueError(f"Merged MSA depth {depth} exceeds capacity {max_msa_seqs}")
        if physical_atoms > atom_capacity(n):
            raise ValueError(f"Physical atoms {physical_atoms} exceed capacity {atom_capacity(n)}")
        tensors = {}
        tree = encode_batch(batch, tensors)
        save_file(tensors, str(root / "features.safetensors"))
        specs = {}
        for name, tensor in sorted(tensors.items()):
            raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
            specs[name] = {"shape": list(tensor.shape), "dtype": DTYPES[tensor.dtype],
                           "sha256": sha256(raw)}
        structure = StructureV2.load(processed / "structures" / f"{record.id}.npz")
        write_json(root / "record.json", {"schema": "furiboltz.record.v1",
                                         "record": record.to_dict()})
        write_json(root / "structure.json", {"schema": "furiboltz.structure.v1", "fields": {
            field.name: array_json(getattr(structure, field.name)) for field in fields(structure)}})
        tokenized = dataset.tokenized
        atom_indices, atom_tokens = [], []
        for i, token in enumerate(tokenized.tokens):
            indices = range(int(token["atom_idx"]), int(token["atom_idx"] + token["atom_num"]))
            atom_indices.extend(indices)
            atom_tokens.extend([i] * len(indices))
        write_json(root / "maps.json", {"schema": "furiboltz.maps.v1",
            "tokens": array_json(tokenized.tokens), "token_bonds": array_json(tokenized.bonds),
            "chains": array_json(structure.chains), "chain_mask": structure.mask.tolist(),
            "atom_to_structure": atom_indices, "atom_to_token": atom_tokens,
            "token_asym_id": batch["asym_id"][0].tolist(),
            "token_residue_index": batch["residue_index"][0].tolist()})
        write_json(root / "batch.json", {"schema": "furiboltz.batch.v1", "batch": tree})
        hashes = {str(p.relative_to(root)): sha256(p.read_bytes())
                  for p in sorted(root.rglob("*")) if p.is_file()}
        provenance = {}
        for module in (main, inferencev2, __import__("boltz.data.feature.featurizerv2", fromlist=[""])):
            source = Path(inspect.getfile(module))
            provenance[module.__name__] = sha256(source.read_bytes())
        result = {"schema": SCHEMA, "target": record.id, "seed": seed, "method": method,
            "upstream": {"version": importlib.metadata.version("boltz"), "sources": provenance},
            "input": {"path": str(input_path), "sha256": sha256(input_path.read_bytes())},
            "lengths": {"tokens": n, "atoms": a, "physical_atoms": physical_atoms,
                        "msa_depth": depth, "token_capacity": token_capacity(n)},
            "max_msa_seqs": max_msa_seqs, "tensors": specs, "files": hashes}
        write_json(root / "manifest.json", result)
        root.rename(out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20261101)
    parser.add_argument("--max_msa_seqs", type=int, default=8192)
    parser.add_argument("--method")
    args = parser.parse_args()
    result = export(args.input.resolve(), args.out.resolve(), args.cache.expanduser().resolve(),
                    args.seed, args.max_msa_seqs, args.method)
    print(json.dumps({"bundle": str(args.out), "target": result["target"],
                      "tensors": len(result["tensors"]), "lengths": result["lengths"]}))


if __name__ == "__main__":
    main()
