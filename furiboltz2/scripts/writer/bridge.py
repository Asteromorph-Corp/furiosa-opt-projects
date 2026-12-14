#!/usr/bin/env python3
"""Lossless final-array transport to the pinned upstream Boltz writers."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import torch
from safetensors.torch import load_file, save_file
from boltz.data.types import Record
from boltz.data.write.writer import BoltzWriter, BoltzAffinityWriter
from precision import output_metadata, write_metadata

SCHEMA = "furiboltz.prediction.v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pack(value, tensors, name="prediction"):
    if torch.is_tensor(value):
        tensors[name] = value.detach().cpu().contiguous().clone()
        return {"type": "tensor", "name": name}
    if isinstance(value, dict):
        # Preserve integer keys and insertion order, both used by upstream confidence JSON.
        return {"type": "dict", "items": [[k, pack(v, tensors, f"{name}/{i}")]
                                             for i, (k, v) in enumerate(value.items())]}
    if isinstance(value, (list, tuple)):
        return {"type": type(value).__name__, "items": [pack(v, tensors, f"{name}/{i}")
                                                        for i, v in enumerate(value)]}
    if value is None or isinstance(value, (str, bool, int, float)):
        return {"type": "scalar", "value": value}
    raise TypeError(f"Unsupported prediction value {name}: {type(value)}")


def unpack(tree, tensors):
    kind = tree["type"]
    if kind == "tensor":
        return tensors[tree["name"]]
    if kind == "dict":
        return {k: unpack(v, tensors) for k, v in tree["items"]}
    if kind in ("list", "tuple"):
        values = [unpack(v, tensors) for v in tree["items"]]
        return tuple(values) if kind == "tuple" else values
    if kind == "scalar":
        return tree["value"]
    raise ValueError(f"Unsupported prediction node {kind}")


def restore_special(value):
    if isinstance(value, dict):
        if value.get("type") == "float" and set(value) == {"type", "value"}:
            return float(value["value"])
        return {k: restore_special(v) for k, v in value.items()}
    if isinstance(value, list):
        return [restore_special(v) for v in value]
    return value


def restore_batch(bundle):
    tensors = load_file(str(bundle / "features.safetensors"))
    tree = json.loads((bundle / "batch.json").read_text())["batch"]

    def decode(node):
        kind = node["type"]
        if kind == "tensor":
            return tensors[node["name"]]
        if kind == "dict":
            return {k: decode(v) for k, v in node["items"].items()}
        if kind in ("list", "tuple"):
            values = [decode(v) for v in node["items"]]
            return tuple(values) if kind == "tuple" else values
        if kind == "record":
            return Record.from_dict(restore_special(node["value"]))
        if kind == "scalar":
            return restore_special(node["value"])
        raise ValueError(f"Unsupported batch node {kind}")
    return decode(tree)


def save_capture(directory, prediction, features, options, affinity=None):
    directory.mkdir(parents=True, exist_ok=False)
    tensors = {}
    tree = pack(prediction, tensors)
    affinity_tree = pack(affinity, tensors, "affinity") if affinity is not None else None
    save_file(tensors, str(directory / "prediction.safetensors"))
    metadata = {"schema": SCHEMA, "backend": "captured-upstream-cpu-reference",
        "options": options, "features": {k: v["sha256"] for k, v in features["tensors"].items()},
        "prediction": tree, "affinity": affinity_tree,
        "arrays_sha256": digest((directory / "prediction.safetensors").read_bytes())}
    (directory / "prediction.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return metadata


def load_capture(directory):
    metadata = json.loads((directory / "prediction.json").read_text())
    if metadata["schema"] != SCHEMA:
        raise ValueError("Unsupported prediction schema")
    if digest((directory / "prediction.safetensors").read_bytes()) != metadata["arrays_sha256"]:
        raise ValueError("Prediction arrays SHA-256 mismatch")
    tensors = load_file(str(directory / "prediction.safetensors"))
    prediction = unpack(metadata["prediction"], tensors)
    affinity = unpack(metadata["affinity"], tensors) if metadata["affinity"] else None
    if prediction.get("exception", True):
        raise ValueError("Captured upstream prediction failed")
    return metadata, prediction, affinity


def write_prediction(bundle, prediction, output, output_format="mmcif", write_pae=True,
                     write_pde=True, affinity=None, metadata=None):
    batch = restore_batch(bundle)
    prediction = dict(prediction)
    if not write_pae:
        prediction.pop("pae", None)
    elif "pae" not in prediction:
        raise ValueError("PAE requested but absent from captured arrays")
    if not write_pde:
        prediction.pop("pde", None)
    elif "pde" not in prediction:
        raise ValueError("PDE requested but absent from captured arrays")
    output.mkdir(parents=True, exist_ok=True)
    writer = BoltzWriter(data_dir=bundle / "processed" / "structures", output_dir=output,
        output_format="mmcif" if output_format == "cif" else output_format, boltz2=True)
    writer.write_on_batch_end(None, None, prediction, [], batch, 0, 0)
    if writer.failed:
        raise RuntimeError("Upstream structure writer reported failure")
    if batch["record"][0].affinity:
        if affinity is None:
            raise ValueError("Affinity requested but capture has no affinity arrays")
        # The upstream writer also needs the scalar exception envelope next to the six affinity tensors.
        affinity = dict(affinity)
        if "exception" not in affinity:
            if prediction.get("exception") is not False:
                raise ValueError("Missing success marker for affinity writer")
            affinity["exception"] = False
        affinity_writer = BoltzAffinityWriter(data_dir=bundle / "processed" / "structures", output_dir=output)
        affinity_writer.write_on_batch_end(None, None, affinity, [], batch, 0, 0)
        if affinity_writer.failed:
            raise RuntimeError("Upstream affinity writer reported failure")
    if metadata is not None:
        write_metadata(output, batch["record"][0].id, metadata)
    return sorted(str(p.relative_to(output)) for p in output.rglob("*") if p.is_file())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--output_format", choices=("mmcif", "cif", "pdb"), default="mmcif")
    parser.add_argument("--write_pae", action="store_true")
    parser.add_argument("--write_pde", action="store_true")
    parser.add_argument("--precision", choices=("faithful", "fast"))
    args = parser.parse_args()
    metadata, prediction, affinity = load_capture(args.capture)
    retained = os.environ.get("FURIBOLTZ_DIAGNOSTIC_READBACK_DIR")
    if retained and metadata.get("backend") == "rngd" and metadata.get("device_execution") is True:
        # Optional: keep the device arrays outside the writer's staging directory.
        saved = Path(retained)
        saved.mkdir(parents=True, exist_ok=False)
        for name in ("prediction.json", "prediction.safetensors"):
            shutil.copyfile(args.capture / name, saved / name)
    policy = output_metadata(metadata, args.precision) if args.precision is not None else None
    files = write_prediction(args.features, prediction, args.out, args.output_format,
                             args.write_pae, args.write_pde, affinity, policy)
    print(json.dumps({"backend": metadata["backend"], "files": files}))


if __name__ == "__main__":
    main()
