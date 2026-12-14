#!/usr/bin/env python3
"""Resident real upstream CPU model on frozen FeatureBundle inputs; JSON-lines worker."""
import argparse
from contextlib import redirect_stdout
from dataclasses import asdict
import functools
import inspect
import json
from pathlib import Path
import random
import socket
import sys
import time
import traceback
import numpy as np
import torch
from boltz.main import Boltz2DiffusionParams, PairformerArgsV2, MSAModuleArgs, BoltzSteeringParams
from boltz.model.models.boltz2 import Boltz2
from boltz.data.module.inferencev2 import Boltz2InferenceDataModule
from boltz.data.types import Manifest
from boltz.data.write.writer import BoltzWriter
from bridge import restore_batch, save_capture
from precision import normalize_precision

_old_init = Boltz2.__init__
@functools.wraps(_old_init)
def _init(self, *args, **kwargs):
    accepted = set(inspect.signature(_old_init).parameters)
    _old_init(self, *args, **{k: v for k, v in kwargs.items() if k in accepted})
Boltz2.__init__ = _init


def install_score_precision(model):
    """Select upstream autocast around score_model.forward only."""
    score_model = model.structure_module.score_model
    original = score_model.forward
    @functools.wraps(original)
    def score(*args, **kwargs):
        mode = normalize_precision(getattr(model, "_furiboltz_precision", "faithful"))
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=mode == "fast"):
            return original(*args, **kwargs)
    score_model.forward = score
    return model


class CpuModel:
    def __init__(self, cache, checkpoint=None, affinity_checkpoint=None):
        self.cache = Path(cache).expanduser().resolve()
        self.checkpoint = Path(checkpoint).expanduser() if checkpoint else self.cache / "boltz2_conf.ckpt"
        self.affinity_checkpoint = Path(affinity_checkpoint).expanduser() if affinity_checkpoint else self.cache / "boltz2_aff.ckpt"
        torch.set_num_threads(8)
        torch.set_float32_matmul_precision("highest")
        self.model = self._load(self.checkpoint)
        self.affinity_model = None
        self.loads = 1
        self.calls = 0

    def _load(self, checkpoint):
        model = Boltz2.load_from_checkpoint(checkpoint, strict=True, map_location="cpu", ema=False,
            use_kernels=False, diffusion_process_args=asdict(Boltz2DiffusionParams()),
            pairformer_args=asdict(PairformerArgsV2()), msa_args=asdict(MSAModuleArgs(subsample_msa=False)),
            steering_args=asdict(BoltzSteeringParams()), predict_args={}).eval()
        return install_score_precision(model)

    def _configure(self, model, options, affinity=False):
        model._furiboltz_precision = normalize_precision(options.get("precision", "faithful"))
        model.predict_args = {"recycling_steps": 5 if affinity else options["recycling_steps"],
            "sampling_steps": options["sampling_steps_affinity"] if affinity else options["sampling_steps"],
            "diffusion_samples": options["diffusion_samples_affinity"] if affinity else options["diffusion_samples"],
            "max_parallel_samples": 1 if affinity else options.get("max_parallel_samples"),
            "write_confidence_summary": not affinity, "write_full_pae": not affinity, "write_full_pde": not affinity}
        model.msa_module.subsample_msa = options.get("subsample_msa", False)
        model.msa_module.num_subsampled_msa = options.get("num_subsampled_msa", 1024)
        model.structure_module.step_scale = options.get("step_scale") or 1.5
        steering = model.steering_args
        steering["fk_steering"] = False if affinity else options.get("use_potentials", False)
        steering["physical_guidance_update"] = False if affinity else options.get("use_potentials", False)
        steering["contact_guidance_update"] = not affinity
        model.affinity_mw_correction = options.get("affinity_mw_correction", False)

    def predict(self, bundle, output_capture, options):
        options = dict(options, precision=normalize_precision(options.get("precision", "faithful")))
        bundle = Path(bundle)
        batch = restore_batch(bundle)
        record = batch["record"][0]
        if record.affinity and self.affinity_model is None:
            self.affinity_model = self._load(self.affinity_checkpoint)
            self.loads += 1
        seed = options.get("seed")
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed % 2**32)
            torch.manual_seed(seed)
        self._configure(self.model, options)
        started = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
            prediction = self.model.predict_step(batch, 0)
        if prediction.get("exception", True):
            raise RuntimeError("Upstream CPU structure prediction failed")
        affinity = None
        if record.affinity:
            interim = Path(output_capture).parent / "affinity-input"
            writer = BoltzWriter(bundle / "processed/structures", interim, "mmcif", boltz2=True)
            writer.write_on_batch_end(None, None, prediction, [], batch, 0, 0)
            processed = bundle / "processed"
            module = Boltz2InferenceDataModule(manifest=Manifest.load(processed / "manifest.json"),
                target_dir=interim, msa_dir=processed / "msa", mol_dir=self.cache / "mols", num_workers=0,
                constraints_dir=processed / "constraints", template_dir=processed / "templates",
                extra_mols_dir=processed / "mols", override_method="other", affinity=True)
            affinity_batch = next(iter(module.predict_dataloader()))
            self._configure(self.affinity_model, options, affinity=True)
            with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
                affinity = self.affinity_model.predict_step(affinity_batch, 0)
            if affinity.get("exception", True):
                raise RuntimeError("Upstream CPU affinity prediction failed")
        manifest = json.loads((bundle / "manifest.json").read_text())
        metadata = save_capture(Path(output_capture), prediction, manifest, options, affinity)
        self.calls += 1
        return {"capture": str(output_capture), "backend": "upstream-cpu-reference", "device_execution": False,
            "model_loads": self.loads, "prediction_index": self.calls, "inference_seconds": time.perf_counter() - started}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True)
    p.add_argument("--checkpoint")
    p.add_argument("--affinity_checkpoint")
    args = p.parse_args()
    def no_network(*_args, **_kwargs):
        raise RuntimeError("CPU backend is offline")
    socket.socket.connect = socket.socket.connect_ex = no_network
    with redirect_stdout(sys.stderr):
        model = CpuModel(args.cache, args.checkpoint, args.affinity_checkpoint)
    print(json.dumps({"ready": True, "backend": "upstream-cpu-reference", "model_loads": model.loads}), flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with redirect_stdout(sys.stderr):
                result = model.predict(request["features"], request["capture"], request["options"])
            print(json.dumps({"ok": True, "result": result}), flush=True)
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            print(json.dumps({"ok": False, "error": str(error)}), flush=True)


if __name__ == "__main__":
    main()
