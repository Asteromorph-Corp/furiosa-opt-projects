#!/usr/bin/env python3
"""Fresh native affinity crop/features from device structure outputs; no neural model."""
import argparse
from contextlib import redirect_stdout
import time
import traceback
import threading
from dataclasses import fields
import importlib.metadata
import inspect
import json
from pathlib import Path
import random
import shutil
import sys
import tempfile

import numpy as np
import torch
from safetensors.torch import save_file
import features as bridge


def prepare(a):
    if a.out.exists():raise FileExistsError(a.out)
    random.seed(a.seed);np.random.seed(a.seed%2**32);torch.manual_seed(a.seed)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'writer'))
    from bridge import load_capture,restore_batch
    from boltz.data.write.writer import BoltzWriter
    from boltz.data.types import Manifest,StructureV2
    from boltz.data.module.inferencev2 import PredictionDataset,collate
    metadata,prediction,_=load_capture(a.capture)
    original=json.loads((a.features/'manifest.json').read_text())
    assert metadata['features']=={k:v['sha256']for k,v in original['tensors'].items()},'fresh affinity structure input mismatch'
    manifest=Manifest.load(a.features/'processed/manifest.json')
    assert len(manifest.records)==1 and manifest.records[0].affinity
    record=manifest.records[0]
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.affinity-features-',dir=a.out.parent)as temporary:
        tmp=Path(temporary);predicted=tmp/'predictions';predicted.mkdir()
        writer=BoltzWriter(data_dir=a.features/'processed/structures',output_dir=predicted,output_format='mmcif',boltz2=True)
        writer.write_on_batch_end(None,None,prediction,[],restore_batch(a.features),0,0)
        assert not writer.failed,'upstream pre-affinity writer failed'
        class Strict(PredictionDataset):
            active=False
            def __getitem__(self,index):
                if self.active:raise RuntimeError('fresh affinity featurization failed; no recursive fallback')
                self.active=True
                try:return super().__getitem__(index)
                finally:self.active=False
        processed=a.features/'processed'
        dataset=Strict(manifest=manifest,target_dir=predicted,msa_dir=processed/'msa',mol_dir=a.cache/'mols',
            constraints_dir=processed/'constraints',template_dir=processed/'templates',extra_mols_dir=processed/'mols',
            override_method='other',affinity=True)
        crop=dataset.cropper.crop
        def capture_crop(*args,**kwargs):
            value=crop(*args,**kwargs);dataset.tokenized=value;return value
        dataset.cropper.crop=capture_crop
        with bridge.offline():
            batch=next(iter(torch.utils.data.DataLoader(dataset,batch_size=1,num_workers=0,pin_memory=True,
                shuffle=False,collate_fn=collate)))
        assert {'profile_affinity','deletion_mean_affinity','affinity_mw'}<=batch.keys()
        root=tmp/'bundle';root.mkdir();shutil.copytree(processed,root/'processed')
        native=predicted/record.id/f'pre_affinity_{record.id}.npz'
        shutil.copyfile(native,root/f'processed/structures/{record.id}.npz')
        tensors={};tree=bridge.encode_batch(batch,tensors)
        save_file(tensors,str(root/'features.safetensors'))
        specs={k:dict(shape=list(v.shape),dtype=bridge.DTYPES[v.dtype],
            sha256=bridge.sha256(v.reshape(-1).view(torch.uint8).numpy().tobytes()))for k,v in sorted(tensors.items())}
        structure=StructureV2.load(native)
        bridge.write_json(root/'record.json',dict(schema='furiboltz.record.v1',record=record.to_dict()))
        bridge.write_json(root/'structure.json',dict(schema='furiboltz.structure.v1',fields={f.name:bridge.array_json(getattr(structure,f.name))for f in fields(structure)}))
        tokens=dataset.tokenized
        atom_indices=[];atom_tokens=[]
        for i,t in enumerate(tokens.tokens):
            indices=list(range(int(t['atom_idx']),int(t['atom_idx']+t['atom_num'])))
            atom_indices+=indices;atom_tokens += [i]*len(indices)
        bridge.write_json(root/'maps.json',dict(schema='furiboltz.maps.v1',tokens=bridge.array_json(tokens.tokens),
            token_bonds=bridge.array_json(tokens.bonds),chains=bridge.array_json(structure.chains),chain_mask=structure.mask.tolist(),
            atom_to_structure=atom_indices,atom_to_token=atom_tokens,token_asym_id=batch['asym_id'][0].tolist(),
            token_residue_index=batch['residue_index'][0].tolist()))
        bridge.write_json(root/'batch.json',dict(schema='furiboltz.batch.v1',batch=tree))
        n=batch['token_pad_mask'].shape[-1];atoms=int(batch['atom_pad_mask'].sum());physical=batch['atom_pad_mask'].shape[-1]
        assert 1<=n<=256 and physical<=2048 and len(atom_indices)==atoms
        payload=dict(schema=bridge.SCHEMA,target=record.id,seed=a.seed,method='other',feature_mode='affinity',
            upstream=dict(version=importlib.metadata.version('boltz'),sources={
                'boltz.data.module.inferencev2':bridge.sha256(Path(inspect.getfile(sys.modules['boltz.data.module.inferencev2'])).read_bytes())}),
            input=original['input'],lengths=dict(tokens=n,atoms=atoms,physical_atoms=physical,
                msa_depth=batch['msa'].shape[-2],token_capacity=next(x for x in(128,256,384,512)if n<=x)),
            max_msa_seqs=8192,tensors=specs,files={str(f.relative_to(root)):bridge.sha256(f.read_bytes())for f in sorted(root.rglob('*'))if f.is_file()},
            parent_structure_features_sha256=bridge.sha256((a.features/'manifest.json').read_bytes()),
            parent_prediction_arrays_sha256=metadata['arrays_sha256'],
            model_rng_stream='separate device stream; shared-tape qualification is independent')
        bridge.write_json(root/'manifest.json',payload);root.rename(a.out)
    return dict(features=str(a.out),logical_n=n,native_affinity_profiles=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('features','capture','out','cache'):p.add_argument('--'+n,type=Path)
    p.add_argument('--seed',type=int)
    p.add_argument('--writer-socket',type=Path,help='Private resident writer endpoint, serve mode only')
    p.add_argument('--serve',action='store_true',help='Resident stdin JSON requests; identical upstream feature/writer operations')
    a=p.parse_args()
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
    if not a.serve:
        if any(getattr(a,n) is None for n in ('features','capture','out','cache','seed')):p.error('features/capture/out/cache/seed required')
        print(json.dumps(prepare(a)));return
    # The resident process reuses imports; each request's RNGs are reset inside prepare.
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'writer'))
    with redirect_stdout(sys.stderr):
        from bridge import load_capture,restore_batch
        from boltz.data.write.writer import BoltzWriter
        from boltz.data.types import Manifest,StructureV2
        from boltz.data.module.inferencev2 import PredictionDataset,collate
    lock=threading.Lock()
    if a.writer_socket is not None:
        from affinity_host_socket import start
        listener=start(a.writer_socket,lock)
    print(json.dumps(dict(ready=True,schema='furiboltz.affinity-host.v1')),flush=True)
    for line in sys.stdin:
        try:
            request=json.loads(line)
            if set(request)!={'features','capture','out','cache','seed'}:raise ValueError('invalid affinity host request fields')
            if type(request['seed']) is not int or request['seed']<0:raise ValueError('invalid affinity seed')
            args=argparse.Namespace(**{n:Path(request[n]) for n in ('features','capture','out','cache')},seed=request['seed'])
            started=time.perf_counter()
            with lock,redirect_stdout(sys.stderr):result=prepare(args)
            result.update(ok=True,host_seconds=time.perf_counter()-started)
        except Exception as error:
            traceback.print_exc(file=sys.stderr);result=dict(ok=False,error=repr(error))
        print(json.dumps(result),flush=True)


if __name__=='__main__':main()
