"""Denoiser precision transport for the output writer."""
import json
from pathlib import Path
import shlex
import tempfile

SCOPE = "structure_module.score_model.forward"


def normalize_precision(value):
    if value not in ("faithful", "fast"):
        raise ValueError("precision must be faithful or fast")
    return value


def reference_precision(metadata):
    precision = metadata.get("precision") or {}
    value = metadata.get("options", {}).get("precision") or precision.get("selected")
    if value is not None:
        return normalize_precision(value)
    alias = precision.get("denoiser")
    if alias is None:
        return "faithful"  # Legacy pinned upstream FP32 score-model override.
    if alias in ("fp32", "faithful"):
        return "faithful"
    if alias in ("virtual_amp", "fast"):
        return "fast"
    raise ValueError("unrecognized reference denoiser precision: " + str(alias))


def output_metadata(metadata, requested):
    requested = normalize_precision(requested)
    declared = metadata.get("precision") or {}
    backend = metadata.get("backend")
    if "selected" in declared:
        selected = declared["selected"]
        if selected is not None:
            selected = normalize_precision(selected)
        variant = declared.get("variant")
    elif backend in ("captured-upstream-cpu-reference", "upstream-cpu-reference"):
        selected = reference_precision(metadata)
        variant = "upstream-fp32" if selected == "faithful" else "upstream-autocast-bf16"
    else:
        selected, variant = None, None
    if selected is not None and selected != requested:
        raise ValueError("writer precision differs from selected denoiser precision")
    if metadata.get("device_execution") and (selected is None or not variant):
        raise ValueError("device output has no confirmed denoiser precision/variant")
    result = dict(schema="furiboltz.output.metadata.v1", backend=backend,
                device_execution=bool(metadata.get("device_execution", False)),
                precision=dict(requested=requested, selected=selected, variant=variant, scope=SCOPE))
    if 'profile' in metadata:
        result['profile'] = metadata['profile']
    if metadata.get('draw_tape') is not None:
        if metadata.get('profile') != 'validation' or metadata['draw_tape'].get('consumed') is not True:
            raise ValueError('draw tape requires confirmed consumption in a validation profile')
        result.update(draw_tape=metadata['draw_tape'], validation_only=True, exit_evidence=False)
    if metadata.get('affinity_draw_tape') is not None:
        population=metadata['affinity_draw_tape']
        if (metadata.get('profile')!='validation' or population.get('consumed') is not True or
                population.get('multiplicity')!=5 or population.get('candidate')!='population' or
                population.get('pass_kind')!='affinity' or metadata.get('draw_tape',{}).get('consumed') is not True):
            raise ValueError('AFF tape requires both confirmed structure and full S5 validation consumption')
        result.update(affinity_draw_tape=population,validation_only=True,exit_evidence=False)
    return result


def write_metadata(output, record_id, metadata):
    if not record_id or record_id in (".", "..") or "/" in record_id or "\\" in record_id:
        raise ValueError("unsafe writer record ID")
    directory = Path(output) / record_id
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "furiboltz_metadata.json"
    path.write_text(json.dumps(metadata, indent=2, sort_keys=True, allow_nan=False) + "\n")


def precision_launcher(binary, mode, directory):
    """Per-oracle argv adapter; the upstream command builder/parser stay unchanged."""
    mode = normalize_precision(mode)
    binary = str(binary)
    if "/" in binary:
        binary = str(Path(binary).expanduser().resolve())
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", prefix=".furiboltz-precision-", suffix=".sh",
                                     dir=directory, delete=False) as stream:
        stream.write("#!/bin/sh\nexec " + shlex.quote(binary) + ' "$@" --precision ' + shlex.quote(mode) + "\n")
        path = Path(stream.name)
    path.chmod(0o700)
    return str(path)
