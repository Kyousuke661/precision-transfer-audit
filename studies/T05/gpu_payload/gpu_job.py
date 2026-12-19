"""compute entry point. No sampling of evaluation inputs."""
import argparse
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import json
import time
from pathlib import Path
import torch
from core import ARMS, UNITS, DISP, FB, REASONS, rng, run, truth
from training import SPEC, Store, atomic, encode, sha, train, raw, pack
from evaluate import evaluate, validate, compare, SIZES, OOD, replay, MODES, TYPES, probe, native_row

ROOT = Path(__file__).resolve().parent
LIMIT = 256*1024**2


def configure():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def sources():
    return {p.name:sha(p.read_bytes()) for p in sorted(ROOT.glob('*.py'))}


def budget():
    native = sum(n//256*m for n,m in SIZES.values())
    ood = sum(SIZES[k][1] for k in OOD)
    stages = dict(M0_reused=0,M1=4*native,M2=4*ood,M3=8*ood,M4=3*ood,M5=3*ood,M6=48)
    return dict(arm_eval=stages,shard_eval=sum(stages.values())*24,shard_train=24*2000*24,
                shard_reg=12*2000,shard_arms=24,timeout_seconds=24*3600,
                evidence_limit=LIMIT,arm_evidence_cap=1024**2,overhead_cap=1024**2,
                worst_return_bytes=(24+1)*1024**2)


def sync(device):
    if device=='cuda':
        torch.cuda.synchronize()
    return time.perf_counter()


def synthetic(root,device,shard,binding):
    seed = 'probe-'+str(shard)
    assert all(seed not in group for group in UNITS)
    attempt = 0
    while (root/('proof_%d'%attempt)).exists():
        attempt += 1
    root = root/('proof_%d'%attempt)
    def checkpoint(name):
        return Store(root/name,dict(binding,seed=seed))
    def advance(name,step):
        return train(seed,ARMS[3],device,checkpoint(name),set(),end=step,interval=1)
    advance('split',1)
    start = sync(device)
    w,meta = advance('split',2)
    elapsed = sync(device)-start
    # Repeat from the same global RNG state, independently of the checkpoint.
    direct,other = advance('direct',2)
    def snapshot(name):
        return encode(pack(checkpoint(name).get('train')))
    resume = snapshot('direct')==snapshot('split') and meta==other
    backward = all(r['grad']>0 and r['reg']>0 for r in meta['loss']) and meta['step']==2
    x = torch.randint(6,(256,128),generator=rng(seed,'fixture'))
    gpu_x = x.to(device)
    assert raw(truth(gpu_x))==raw(truth(x))
    model = {k:v.double() for k,v in w.items()}
    start = sync(device)
    with torch.no_grad():
        base = run(model,gpu_x)
        alt = run(model,gpu_x,'round')
        restored = run({k:v.double() for k,v in direct.items()},gpu_x)
        compare(base,restored)
        longest = all(o['h'].shape==(256,128,64) and not o['nf'].any() for o in (base,alt))
        shift = float((base['h']-alt['h']).abs().max())
        longest = bool(longest and shift>0 and (alt['d'].sum(1)>0).all())
        donor = replay(model,gpu_x,truth(gpu_x),dict(usable=False),base,'00')
        assert set(donor['available'])=={'1'}
    eval_time = sync(device)-start
    plan = budget()
    # Time the orthogonal path with all rows active, including host RNG overhead.
    start = sync(device)
    with torch.no_grad():
        random = run(model,gpu_x,MODES[2],keys=[(seed,'fixture',i) for i in range(len(x))])
    rand_time = sync(device)-start
    assert not random['nf'].any()
    # Small cross-backend comparison and execution of the actual probe code path.
    mini = gpu_x[:8,:48].contiguous()
    labels = truth(mini)
    native = {}
    with torch.no_grad():
        for dtype in TYPES:
            tag = str(dtype).split('.')[-1]
            try:
                native[tag] = native_row(run({k:v.to(dtype) for k,v in w.items()},mini),labels,
                                         dict(usable=False),False)
            except RuntimeError as err:
                if dtype==torch.float64 or not any(s in str(err).lower() for s in
                                                    ('not implemented','not supported','unsupported')):
                    raise
                native[tag] = dict(unsupported_dtype=tag,error=str(err)[:160])
        paired = probe(run(model,mini),run(model,mini,'probe'),labels,dict(sigma=None))
    assert paired['prefix_equal'] and paired['zero']=='0'*len(mini) and paired['nf']=='0'*len(mini)
    projected = (elapsed*plan['shard_train']/24+eval_time*plan['shard_eval']/(7*128)
                 +rand_time*24*176/128)
    peak = torch.cuda.max_memory_allocated() if device=='cuda' else None
    capacity = torch.cuda.get_device_properties(0).total_memory if device=='cuda' else None
    ok = (0<projected<plan['timeout_seconds'] and plan['worst_return_bytes']<LIMIT
          and (device=='cpu' or 0<peak<capacity))
    return dict(native=native,probe_prefix_equal=paired['prefix_equal'],backward_ok=backward,longest_ok=longest,resume_ok=resume,budget_ok=ok,
                preflight_pass=bool(backward and longest and resume and ok),peak_bytes=peak,
                total_memory=capacity,regularized_step_seconds=elapsed,seven_rollouts_seconds=eval_time,
                orthogonal_seconds=rand_time,projected_seconds_from_probe=projected,budget=plan,
                input_sha256=sha(raw(x)),truth_sha256=sha(raw(truth(x))),loss=meta['loss'],
                training_sha256=meta['weight_sha256'],shift_max=shift,shape=list(base['h'].shape),
                donor_max=donor['self_max_abs'],checkpoint_bytes=len(snapshot('split')))


def formal(root,device,units,data,binding):
    forbidden = validate(data)
    metrics = dict(seeds={},disp=DISP,fb=FB,feedback_unavailable='M0.usable is false',
                   cell_order=['00','10','01','11'],unavailable_donor='?',tie_steps='hex, first step most significant',
                   outcome=list(REASONS)+['unidentifiable_zero_displacement',
                   'identifiable_no_recovery','identifiable_recovered'])
    for seed in units:
        arms = metrics['seeds'][seed] = {}
        for arm in ARMS:
            store = Store(root/seed/arm,dict(binding,seed=seed,arm=arm))
            row = store.get('complete')
            if row is None:
                store.put('progress',dict(status='incomplete',Q=0))
                try:
                    w,meta = train(seed,arm,device,store,forbidden)
                    evaluation = evaluate(w,data,store,seed,arm)
                    meta['status'] = 'complete'
                    row = dict(training=meta,**evaluation)
                    assert len(encode(row))<=budget()['arm_evidence_cap']
                    store.put('complete',row)
                    store.put('progress',dict(status='complete',Q=evaluation['M0']['Q']))
                except Exception as exc:
                    store.put('progress',dict(status='incomplete',Q=0,error=str(exc)[:512]))
                    raise
            arms[arm] = row
            for key in ('shared_init','stream'):
                assert row['training'][key]==arms[ARMS[0]]['training'][key]
    return metrics


def load_mode(root):
    flag = root/'controller_preflight.json'
    inputs = root/'eval_inputs.json'
    if flag.exists():
        if inputs.exists() or json.loads(flag.read_bytes()).get('synthetic_only') is not True:
            raise ValueError('invalid preflight')
        return True,flag.read_bytes()
    return False,inputs.read_bytes()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device',required=True,choices=['cuda'])
    p.add_argument('--shard',required=True,type=int,choices=[0,1])
    p.add_argument('--shards',required=True,type=int,choices=[2])
    p.add_argument('--out',required=True,type=Path)
    a = p.parse_args()
    assert ROOT==Path('/payload') and a.out==Path('/out')
    probe,blob = load_mode(ROOT)
    configure()
    assert torch.cuda.device_count()==1 and torch.cuda.current_device()==0
    binding = dict(spec_sha256=SPEC,sources=sources(),input_sha256=sha(blob),synthetic_only=probe,
                   torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
                   shard=a.shard,tf32=torch.backends.cuda.matmul.allow_tf32,backend='eager')
    root = a.out/'checkpoints'
    store = Store(root,binding)
    units = ['probe-'+str(a.shard)] if probe else UNITS[a.shard]
    path = a.out/'evidence/results.json'
    result = dict(device='cuda',shard=a.shard,units=units,binding=binding,status='incomplete')
    store.put('status',result)
    try:
        if probe:
            metrics = synthetic(root,'cuda',a.shard,binding)
            result['metrics'] = metrics
            if not metrics['preflight_pass']:
                raise RuntimeError('synthetic checks failed')
        else:
            metrics = formal(root,'cuda',units,json.loads(blob),binding)
        torch.cuda.synchronize()
        result.update(metrics=metrics,status='complete',peak_bytes=torch.cuda.max_memory_allocated())
        payload = encode(result)
        assert len(payload)<=budget()['worst_return_bytes']<LIMIT
        atomic(path,payload)
        store.put('status',dict(status='complete',sha256=sha(payload)))
    except Exception as exc:
        result.update(status='incomplete',error=str(exc)[:512])
        store.put('status',result)
        atomic(path,encode(result))
        raise


if __name__=='__main__':
    main()
