import argparse
import contextlib
import hashlib
import json
import platform
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if __package__:
    from . import data, explicit_attention as eager
else:
    sys.path.insert(0, str(HERE))
    import data
    import explicit_attention as eager


def environment(device):
    env = dict(torch=str(torch.__version__), python=platform.python_version(), platform=platform.platform(),
               threads=torch.get_num_threads(), device=device, batch_size=10,
               accumulation='PyTorch operator internals may widen low precision, including softmax and math SDPA. No explicit upcast.',
               sources={p.name:data.sha(p) for p in sorted(HERE.glob('*.py'))},
               manifest=data.sha(HERE/'manifest.json'))
    if device == 'cuda':
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise RuntimeError('Expected one visible compute GPU')
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        env.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                   capability=list(torch.cuda.get_device_capability(0)), tf32=False,
                   reduced_precision_reduction=False)
    return env


def plan(shard, device):
    backends = {'eager':data.DTYPES}
    if device=='cpu':
        backends['sdpa'] = ('fp32','fp64')
    else:
        backends.update(math_sdpa=data.DTYPES, flash_sdpa=data.DTYPES)
    for seed in data.SEEDS:
        for site in eager.SITES:
            yield (shard,seed,24,site,'eager','fp64')
        for backend,types in backends.items():
            for dtype in types:
                for gap in data.GAPS:
                    yield (shard,seed,gap,'curve',backend,dtype)
                yield (shard,seed,'native','native',backend,dtype)
            for site in ('none','attn_agg_output'):
                if backend != 'eager':
                    yield (shard,seed,24,site,backend,'fp64')


def checkpoint(path, identity, compute):
    if path.exists():
        old = json.loads(path.read_text())
        if old['identity']==identity and old['checksum']==hashlib.sha256(data.encode(old['result'])).hexdigest():
            return old['result']
    result = compute()
    data.atomic(path,dict(identity=identity,result=result,checksum=hashlib.sha256(data.encode(result)).hexdigest()))
    return result


class Kernel:
    def __init__(self, backend):
        self.backend = backend
        self.ops = []

    def __call__(self,q,k,v):
        if self.ops:
            return F.scaled_dot_product_attention(q,k,v,is_causal=True)
        with torch.autograd.profiler.profile(use_cuda=False) as profile:
            out = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        self.ops = sorted(set(e.name for e in profile.function_events if 'attention' in e.name))
        expected = {'math_sdpa':'aten::_scaled_dot_product_attention_math',
                    'flash_sdpa':'aten::_scaled_dot_product_flash_attention'}
        if self.backend in expected:
            assert expected[self.backend] in self.ops, self.ops
        else:
            assert any(op.startswith('aten::_scaled_dot_product') for op in self.ops), self.ops
        return out


def measure(y, expected):
    finite = y.isfinite().all(-1)
    pred = y.argmax(-1).masked_fill(~finite,-1)
    good = pred.eq(expected)
    return dict(n=len(y), correct=int(good.sum()), nonfinite=int((~finite).sum()),
                nonfinite_elements=int((~y.isfinite()).sum()), all_zero_logits=int(y.eq(0).all(-1).sum()),
                predictions=pred.tolist(), expected=expected.tolist(), per_example_correct=good.tolist())


@torch.inference_mode()
def evaluate(case, inputs, device):
    shard,seed,gap,site,backend,dtype = case
    info,weights,freq,samples = inputs
    dt = data.DTYPES[dtype]
    sd, stats = data.cast(weights[gap],dt)
    if gap!='native':
        assert stats==info['gaps'][str(gap)][dtype]
    ids,labels = samples[seed]
    record = dict(circuit_id=info['circuit_id'], seed=seed, gamma=gap, site=site,
                  backend=device+'_'+backend, dtype=dtype, weights=stats, L=ids.size(1)-1,
                  input_sha256=info['samples'][str(seed)], requested_n=len(ids))
    rounded = eager.RoundTrip('none' if site in ('curve','native') else site)
    kernel = None if backend=='eager' else Kernel(backend)
    ctx = contextlib.nullcontext()
    if device=='cuda' and kernel:
        ctx = torch.backends.cuda.sdp_kernel(enable_flash=backend=='flash_sdpa',
                  enable_math=backend=='math_sdpa', enable_mem_efficient=False)
    try:
        with ctx:
            w = {k:v.to(device) for k,v in sd.items()}
            f = freq.to(dtype=dt).to(device)
            y = torch.cat([eager.forward(x,w,f,rounded,kernel)[:,-1,:].clone()
                           for x in ids.to(device).split(10)])
            assert y.dtype==dt and y.device.type==device
            record.update(measure(y,labels.to(device)),status='measured',rounding=rounded.record(),
                          operators=kernel.ops if kernel else ['matmul','softmax','matmul'],
                          softmax_dtype=dtype if not kernel else 'internal to SDPA',output_dtype=str(y.dtype))
    except RuntimeError as exc:
        msg = str(exc)
        if not any(x in msg.lower() for x in ('no available kernel','not implemented','not supported','no viable backend','only supports')):
            raise
        record.update(status='unsupported',error=msg,n=0,operators=[],nonfinite=None,all_zero_logits=None)
    return record


def run(out, shard, device, subset=None, backends=None):
    inputs = data.load(shard)
    env = environment(device)
    metrics = {}
    for case in plan(shard,device):
        if subset=='sites' and case[3] in ('native','curve'):
            continue
        if backends and case[4] not in backends:
            continue
        unit = device+'_'+'_'.join(map(str,case))
        ident = dict(unit=unit,env=env,source=inputs[0]['export_sha256'])
        metrics[unit] = checkpoint(out/'checkpoints'/(unit+'.json'),ident,
                                   lambda:evaluate(case,inputs,device))
        if len(metrics)%10==0:
            print(unit,flush=True)
    assert metrics
    return dict(device=device,shard=shard,environment=env,units=list(metrics),metrics=metrics)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device',choices=['cuda'],required=True)
    p.add_argument('--shard',type=int,choices=[0,1],required=True)
    p.add_argument('--shards',type=int,choices=[2],required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--backend',action='append',choices=['eager','math_sdpa','flash_sdpa'])
    args = p.parse_args()
    result = run(args.out,args.shard,args.device,backends=args.backend)
    assert any(r['status']=='measured' for r in result['metrics'].values())
    torch.cuda.synchronize()
    data.atomic(args.out/'evidence/results.json',result)


if __name__=='__main__':
    main()
