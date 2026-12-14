#!/usr/bin/env python3
"""Export deterministic Boltz-2 layer-0 CPU oracle fixtures (official checkpoint only)."""
import argparse
import collections
import hashlib
import json
import os
import sys
import typing
from pathlib import Path

import torch
from omegaconf import DictConfig, ListConfig
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.nodes import AnyNode
from safetensors.torch import save_file
from boltz.model.layers.pairformer import PairformerLayer

SOURCE_REV = 'b1ebfc46ecf57f5414e0d1a6f9027bbb122c53bc'
EXPECTED_HASH = '090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1'
OPS = ['tri_mul_out', 'tri_mul_in', 'tri_att_start', 'tri_att_end', 'attention', 'transition_z', 'transition_s', 'layer']

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def load_checkpoint(path):
    allowed = [DictConfig, ListConfig, ContainerMetadata, Metadata, AnyNode, typing.Any, int, list, dict, collections.defaultdict]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location='cpu', weights_only=True, mmap=True)

def evaluate(layer, op, sf, zf, mask, pm):
    if op in ('tri_mul_out', 'tri_mul_in'): return getattr(layer,op)(zf,pm,use_kernels=False)
    if op in ('tri_att_start','tri_att_end'): return getattr(layer,op)(zf,mask=pm,chunk_size=32,use_kernels=False)
    if op == 'attention':
        normalized = layer.pre_norm_s(sf)
        return layer.attention(s=normalized,z=zf,mask=mask,k_in=normalized)
    if op == 'transition_z': return layer.transition_z(zf)
    if op == 'transition_s': return layer.transition_s(sf)
    return layer(sf,zf,mask,pm,chunk_size_tri_attn=32,use_kernels=False)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--op', choices=OPS + ['all'], default='all')
    p.add_argument('--n', type=int, nargs='+', default=[16, 33, 64, 128, 256, 512])
    p.add_argument('--mask', choices=['valid', 'padded', 'asymmetric', 'all-masked'], default='valid')
    p.add_argument('--input', choices=['normal', 'constant', 'near-zero', 'bounded-large'], default='normal')
    p.add_argument('--seed', type=int, default=20261030)
    p.add_argument('--threads', type=int, default=8)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    if sha(a.checkpoint) != EXPECTED_HASH: raise SystemExit('checkpoint SHA-256 mismatch')
    ckpt = load_checkpoint(a.checkpoint)
    hp = ckpt['hyper_parameters']
    assert hp['token_s'] == 384 and hp['token_z'] == 128 and hp['pairformer_args']['num_heads'] == 16
    layer = PairformerLayer(token_s=384, token_z=128, num_heads=16, pairwise_head_width=32, pairwise_num_heads=4, post_layer_norm=hp['pairformer_args']['post_layer_norm'], v2=True).eval()
    prefix = 'pairformer_module.layers.0.'
    weights = {k[len(prefix):]: v for k, v in ckpt['state_dict'].items() if k.startswith(prefix)}
    layer.load_state_dict(weights, strict=True)
    # Inputs and parameters are rounded once to BF16; every upstream operation then runs in FP32.
    with torch.no_grad():
        for param in layer.parameters(): param.copy_(param.to(torch.bfloat16).float())
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    weightpath = out / 'layer0.weights.safetensors'
    temp_weights = weightpath.with_suffix('.tmp')
    save_file({k: v.detach().to(torch.bfloat16).contiguous() for k, v in layer.state_dict().items()}, str(temp_weights))
    os.replace(temp_weights, weightpath)
    inventory = {k: {'shape': list(v.shape), 'dtype': str(v.dtype)} for k, v in ckpt['state_dict'].items()}
    (out / 'checkpoint.inventory.json').write_text(json.dumps({'checkpoint_sha256': EXPECTED_HASH, 'state_dict': inventory}, indent=2)+'\n')
    del ckpt, weights
    ops = OPS if a.op == 'all' else [a.op]
    for n in a.n:
        if n < 1: raise ValueError('N must be positive')
        g = torch.Generator().manual_seed(a.seed + n)
        s = torch.randn((1,n,384), generator=g).to(torch.bfloat16)
        z = torch.randn((1,n,n,128), generator=g).to(torch.bfloat16)
        if a.input == 'constant': s.fill_(0.25); z.fill_(0.25)
        elif a.input == 'near-zero': s *= 1e-5; z *= 1e-5
        elif a.input == 'bounded-large': s *= 16; z *= 16
        mask = torch.ones((1,n), dtype=torch.float32)
        pm = torch.ones((1,n,n), dtype=torch.float32)
        if a.mask == 'padded': mask[:, max(1,n*3//4):] = 0; pm = mask[:,:,None]*mask[:,None,:]
        if a.mask == 'asymmetric': pm[:,::3,1::2] = 0
        if a.mask == 'all-masked': mask.zero_(); pm.zero_()
        sf,zf=s.float(),z.float()
        for op in ops:
            if op == 'layer' and n > 256: continue
            print(f'generating {op} n={n} mask={a.mask}', flush=True)
            intermediate = {}
            hooks = []
            if op == 'layer':
                for name in ['tri_mul_out','tri_mul_in','tri_att_start','tri_att_end','transition_z','pre_norm_s','attention','transition_s']:
                    def capture(_module, _args, output, *, name=name):
                        intermediate['intermediate.' + name] = output.detach().contiguous()
                    hooks.append(getattr(layer, name).register_forward_hook(capture))
            with torch.inference_mode():
                result = evaluate(layer,op,sf,zf,mask,pm)
            for hook in hooks: hook.remove()
            with torch.inference_mode(), torch.autocast('cpu',dtype=torch.bfloat16):
                amp_result = evaluate(layer,op,sf,zf,mask,pm)
            tensors = {'s':s.contiguous(),'z':z.contiguous(),'mask':mask.contiguous(),'pair_mask':pm.contiguous()}
            if op == 'layer':
                tensors.update({'expected.s':result[0].float().contiguous(),'expected.z':result[1].float().contiguous(),'expected_amp.s':amp_result[0].float().contiguous(),'expected_amp.z':amp_result[1].float().contiguous()})
                tensors.update(intermediate)
            else:
                tensors['expected.output'] = result.float().contiguous()
                tensors['expected_amp.output'] = amp_result.float().contiguous()
            name=f'{op}_n{n}_{a.mask}' + ('' if a.input == 'normal' else '_' + a.input); path=out / (name+'.safetensors')
            save_file(tensors, str(path))
            meta={'schema':1,'operator':op,'n':n,'batch':1,'mask':a.mask,'seed':a.seed+n,'source_revision':SOURCE_REV,'tt_bio_revision':'351c24ed30e9a55e3ed1f303a1140d1ce9bfd5d8','furiosa_opt_revision':'5ec376347e108689096928bc4be2c0e4176fd7c9','furiosa_opt_version':'0.9.0','rust_toolchain':'nightly-2026-05-01','config':{'c_z':128,'c_s':384,'tri_heads':4,'tri_head_dim':32,'single_heads':16,'single_head_dim':24,'transition_expansion':4},'checkpoint_sha256':EXPECTED_HASH,'checkpoint_prefix':prefix,'weights_file':weightpath.name,'weights_sha256':sha(weightpath),'fixture_sha256':sha(path),'torch':torch.__version__,'inputs':f'synthetic {a.input} activations rounded to BF16','weights':'official layer 0 rounded to BF16','reference':'upstream eval, use_kernels=False; FP32 operations on rounded inputs and parameters; residual only for layer','amp_reference':'upstream eval on same BF16-rounded inputs and parameters under torch.autocast(cpu, bfloat16); stored as FP32','output':'FP32','cmd':sys.argv}
            (out / (name+'.json')).write_text(json.dumps(meta,indent=2)+'\n')
            print(f'created {path} sha256={meta["fixture_sha256"]}', flush=True)

if __name__ == '__main__': main()
