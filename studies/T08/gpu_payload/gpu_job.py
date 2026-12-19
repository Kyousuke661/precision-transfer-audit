"""Controller entry point. T98 can never enter the evaluation branch."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch as t
from data_gen import ROOT,UNITS,Stream,development,formal,digest
from model_core import (BF,FP,DP,BASES,Loop,LaunchCache,configure,init,inputs,cast,train_step,
                        calibrate,score,correct)
from audit import Audit
from rules import require,BUCKETS
from storage import Store,Budget,atomic,encode,sha,sources,pack,unpack
from substitute import STATUS

CHUNK = 32
ARMS = ('A2','A3')
DTYPES = (BF,FP,DP,FP,DP)

def fixture():
    dev,seen = development()
    with np.load(ROOT/'dev_fixture.npz',allow_pickle=False) as f:
        require(f.files==list(dev) and all(f[k].dtype==v.dtype and np.array_equal(f[k],v)
                                           for k,v in dev.items()),'ABORT_DEV')
    return dev,seen

def trainer(seed,device,seen):
    w = init(seed,device)
    opt = t.optim.AdamW(list(w.values()),lr=.003,betas=(.9,.98),weight_decay=.01,foreach=False)
    return w,opt,Stream(seed,seen)

def weights(w,quant=False):
    return sha(b''.join(k.encode()+v.detach().to(BF if quant else FP).cpu().view(t.uint8).numpy().tobytes()
                        for k,v in w.items()))

def training(store,budget,seed,arm,seen,device,limit=3000,interval=1000):
    w,opt,stream = trainer(seed,device,seen)
    start,extra = 0,dict(initial=weights(w),loss_grad={})
    names = ['train_%d'%i for i in range(interval,limit+1,interval)]+['train_soft']
    latest = max(((v['step'],name) for name in names for v in [store.load(name)] if v),default=None)
    if latest:
        start,name = latest
        extra = store.restore(name,w,opt,stream)['extra']
    cache = LaunchCache(w,arm) if w["e"].is_cuda else None
    for step in range(start+1,limit+1):
        x,T = stream.batch(step)
        stats = train_step(w,opt,arm,x,T,step,cache)
        if step%100==0 or step==1:
            extra['loss_grad'][str(step)] = stats.tolist()
        if step%interval==0 or step==limit or budget.due():
            key = 'train_%d'%step if step%interval==0 or step==limit else 'train_soft'
            doc = store.snapshot(key,w,opt,stream,step,extra)
            require(doc==store.restore(key,w,opt,stream),'ABORT_CHECKPOINT')
            budget.tick(True)
        else:
            budget.tick()
    return w,dict(extra,stream=stream.state(),master=weights(w),w_q=weights(w,True),steps=limit)

@t.no_grad()
def baseline(w,x,y,j,band):
    vals = []
    for a,b in zip(x.split(CHUNK),y.split(CHUNK)):
        out = Loop(cast(w,DTYPES[j],j<3),a).run(x.shape[1])
        vals.extend(score(out,b,band))
    return vals

@t.no_grad()
def calibration(w,x,y,probe):
    def forward(dt):
        return Loop(cast(w,dt),x).run(x.shape[1])
    ref = forward(BF)
    band = calibrate(ref,y)
    master = forward(FP)
    n = int(correct(master,y)['S'].sum())
    info = dict(band=band,master_n=n,learned_master=n>=.9*len(x),
                native=score(ref,y,band),master=score(master,y,band))
    if probe:
        # Exercise the complete geometry computation even if the untrained model fails.
        synthetic = dict(h=t.eye(64,dtype=DP,device=x.device)[y]+.001*ref['h'],
                         peak=ref['peak'].clamp_min(2),logits=t.eye(6,device=x.device)[y])
        info['budget_band'] = calibrate(synthetic,y)
        require(info['budget_band']['calib_ok'],'ABORT_PROBE_BAND')
    return info

def partition(base):
    a,_,q,_,m = [base[k] for k in BASES]
    return [0 if not b['SB_full'] else 1 if u['SB_full'] else 2 if u['S'] else
            3 if v['S'] else 4 for b,u,v in zip(a,q,m)]

def qualify(base,band):
    return band['calib_ok'] and sum(s['SB_full'] for s in base['bf16_q'])>=128

def run_eval(w,data,store,budget,unit,arm,probe=False):
    device = w['e'].device
    arrays = list(data.values())
    x,y = inputs(arrays[0],device)
    cal = store.once('calib',lambda:calibration(w,x,y,probe))
    band = cal['budget_band'] if probe else cal['band']
    base = {}
    for key,array in list(data.items())[1:]:
        x,y = inputs(array,device)
        base[key] = {}
        for j,name in enumerate(BASES):
            base[key][name] = store.once('base_'+key+'_'+name,lambda:baseline(w,x,y,j,band))
            budget.tick(True)
    b64,b128 = list(base.values())[1:]
    q = qualify(b64,band)
    parts = partition(b64) if q else None
    indices = list(range(len(arrays[2]))) if probe else [i for i,p in enumerate(parts or []) if p==4]
    chunks,hits = [],0
    for start in range(0,len(indices),CHUNK):
        ids = indices[start:start+CHUNK]
        def work():
            padded = ids+[ids[0]]*(CHUNK-len(ids))
            a,b = inputs(arrays[2][padded],device)
            keys = ['%s/%s/{g}/%d'%(unit,arm,i) for i in padded]
            rows = Audit(w,a,b,band,keys,probe).run()[:len(ids)]
            for i,r in zip(ids,rows):
                r['index'] = i
                for graph,name in [('native0','bf16_q'),('q0','fp64_q'),('m0','fp64_m')]:
                    require(r['reads'][graph]==b64[name][i])
            return pack(rows)
        chunk = store.once('audit_chunk_%03d'%start,work)
        rows = unpack(chunk)
        require([r['index'] for r in rows]==ids,'ABORT_COVERAGE')
        hits += sum(r['bucket']==BUCKETS[7] for r in rows)
        chunks.append(chunk)
        budget.tick(True)
    return dict(calib=cal,base=base,Q_L64=q,Q_L128=qualify(b128,band),partition=parts,
                audit_chunks=chunks,mechanism='budget_only' if probe else
                'observed' if q else 'unidentified_unqualified',hits=hits if q else None,
                Y=hits/256 if q else 0)

def sync_time():
    t.cuda.synchronize()
    return time.monotonic()

def disk(path):
    return sum(f.stat().st_size for f in path.rglob('*') if f.is_file())

def training_shapes():
    return [(L,L+d) for L in (8,12,16,24,32) for d in ((0,2) if L==8 else (0,2,4))]


def check_update(w,opt,shadow,op,left,right):
    require(t.equal(left,right) and all(
        t.equal(p,shadow[k]) and t.equal(p.grad,shadow[k].grad) and
        all(t.equal(v,op.state[shadow[k]][f]) for f,v in opt.state[p].items())
        for k,p in w.items()),'ABORT_DETERMINISM_VIOLATION')


def exercise_cache(w,opt,arm,rows,seed,device,seen,cache):
    # First use includes warm-up, capture, replay and a complete update.
    # Compare against eager after each update, then revisit every shape
    # in reverse with changed inputs and parameters to detect stale buffers.
    shadow,op,_ = trainer(seed,device,seen)
    setup = {}
    shapes = training_shapes()
    for step,(L,T) in enumerate(shapes+shapes[::-1],1):
        batch = np.roll(rows,step*7,axis=0)[:64,:L].copy()
        start = sync_time()
        left = train_step(w,opt,arm,batch,T,step,cache)
        duration = sync_time()-start
        setup.setdefault('%dx%d'%(L,T),duration)
        right = train_step(shadow,op,arm,batch,T,step)
        check_update(w,opt,shadow,op,left,right)
    return setup


def bench_train(store,seen,dev,arm,seed,device):
    w,opt,stream = trainer(seed,device,seen)
    before = weights(w)
    rows = dev['dev_budget_L32']
    cache = LaunchCache(w,arm)
    setup = exercise_cache(w,opt,arm,rows,seed,device,seen,cache)
    offset = 2*len(setup)
    start = sync_time()
    stats = []
    for i in range(8):
        stream.batch(offset+i+1)
        stats.append(train_step(w,opt,arm,np.roll(rows,i*32,axis=0)[:64],36,offset+i+1,cache))
    step_time = (sync_time()-start)/len(stats)
    ok = bool(t.stack(stats).isfinite().all() and all(
        p.grad is not None and p.grad.isfinite().all() for p in w.values()) and weights(w)!=before)
    start = sync_time()
    last = offset+len(stats)
    saved = store.snapshot('train_probe',w,opt,stream,last,{})
    shadow,op,st = trainer(seed,device,seen)
    loaded = store.restore('train_probe',shadow,op,st)
    dt = sync_time()-start
    a,T = stream.batch(last+1)
    b,U = st.batch(last+1)
    left = train_step(w,opt,arm,a,T,last+1,cache)
    right = train_step(shadow,op,arm,b,U,last+1)
    check_update(w,opt,shadow,op,left,right)
    resume = (saved==loaded and np.array_equal(a,b) and T==U and weights(w)==weights(shadow)
              and all(t.equal(v,op.state[shadow[k]][f]) for k,p in w.items()
                      for f,v in opt.state[p].items()))
    return w,dict(backward_ok=ok,resume_ok=resume,seconds_per_step=step_time,
                  setup_seconds=setup,eager_equal=True,checkpoint_seconds=dt,checkpoint_bytes=disk(store.path),loss_grad=t.stack(stats).tolist())

def probe_job(store,budget,dev,seen,shard,device):
    timings = {}
    for arm in ARMS:
        w,timings[arm] = bench_train(store.child(arm),seen,dev,arm,800101+shard,device)
    data = dict(zip(('calib','id','ood64','ood128'),[dev['dev_budget_L%d'%i] for i in (32,32,64,128)]))
    ev = store.child('budget')
    # A cached probe would omit execution time. Never accept that as a fresh benchmark.
    require(not ev.path.exists(),'ABORT_STALE_PROBE')
    start = sync_time()
    result = run_eval(w,data,ev,budget,'probe-%d'%shard,'A3',True)
    elapsed = sync_time()-start
    start = sync_time()
    # Include actual calibration, per-example evidence, training metadata and JSON writes.
    dummy = dict(result,train=dict(loss_grad={str(i):timings['A3']['loss_grad'][-1] for i in range(31)},
                                   stream=Stream(800101,seen).state(),master=weights(w),w_q=weights(w,True),
                                   initial=weights(w)))
    buf = encode(dummy)
    atomic(store.path/'size_probe.json',buf)
    write = sync_time()-start
    longest = result['base']['ood128']
    longest_ok = len(longest)==len(BASES) and all(len(v)==256 and all(
        not r['nonfinite'] and not r['h_nf'] for r in v) for v in longest.values())
    rows = [r for c in result['audit_chunks'] for r in unpack(c)]
    coverage = dict(n=len(rows),donors=sum(sum(v['SelfReplayOK'] is True for v in r['donors'].values()) for r in rows),
                    profiles=sum(sum(len(v['reads']) for v in r['time'].values()) for r in rows),
                    injections=sum(sum(v is not None for v in r['inj'].values()) for r in rows),
                    fixed=sum(sum(v is not None for v in r['wb'].values()) for r in rows),
                    counter=sum(sum(len(v) for v in r['cf'].values()) for r in rows))
    require(coverage==dict(n=256,donors=256*7,profiles=256*15,injections=256*8,
                           fixed=256*4,counter=256*12),'ABORT_PROBE_COVERAGE')
    train = 6*sum(sum(r['setup_seconds'].values())+3000*r['seconds_per_step']+4*r['checkpoint_seconds'] for r in timings.values())
    estimate = train+12*(elapsed+write)
    ck = 6*sum(4*r['checkpoint_bytes'] for r in timings.values())+12*disk(ev.path)+len(buf)
    size = 12*len(buf)+len(encode(sources()))+65536
    peak = int(t.cuda.max_memory_allocated())
    ok = 1.15*estimate<=200*60 and 0<peak<=4*2**30 and ck<=2*2**30 and size<=64*2**20
    back = all(r['backward_ok'] for r in timings.values())
    resume = all(r['resume_ok'] for r in timings.values())
    return dict(backward_ok=back,longest_ok=longest_ok,resume_ok=resume,budget_ok=ok,
                preflight_pass=back and longest_ok and resume and ok,peak_bytes=peak,
                est_ckpt_bytes=ck,est_json_bytes=size,T_est_seconds=estimate,with_margin_seconds=1.15*estimate,
                training_seconds=train,eval_per_arm_seconds=elapsed,write_seconds=write,
                measured_arm_bytes=len(buf),training=timings,coverage=coverage,
                actual_calibration=result['calib']['band'],synthetic_geometry_only=True,
                longest_finite={k:sum(not s['nonfinite'] and not s['h_nf'] for s in v) for k,v in longest.items()})

def formal_job(store,budget,data,seen,units,device):
    results = {}
    for unit in units:
        seed = 810000+int(unit[-2:])
        pair = {}
        for arm in ARMS:
            child = store.child(unit+'/'+arm)
            w,train = training(child,budget,seed,arm,seen,device)
            result = run_eval(w,data,child,budget,unit,arm)
            pair[arm] = dict(result,train=train)
        for k in ('initial','stream'):
            require(pair['A2']['train'][k]==pair['A3']['train'][k],'ABORT_PAIR')
        results[unit] = pair
    return dict(results=results,step_codes=STATUS,peak_bytes=int(t.cuda.max_memory_allocated()))

def mode(root):
    marker = root/'controller_preflight.json'
    if marker.exists():
        require(json.loads(marker.read_bytes()).get('synthetic_only') is True,'ABORT_MARKER')
        return True
    require(root==Path('/payload'),'ABORT_FORMAL_FORBIDDEN')
    return False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cuda'],required=True)
    parser.add_argument('--shard',type=int,choices=[0,1],required=True)
    parser.add_argument('--shards',type=int,choices=[2],required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    probe = mode(ROOT)
    configure()
    require(t.cuda.device_count()==1 and t.cuda.is_bf16_supported(),'ABORT_CUDA')
    dev,seen = fixture()
    data = dev if probe else formal(seen)
    config = dict(shard=args.shard,synthetic_only=probe,dev_sha256=digest(dev),
                  torch=str(t.__version__),cuda=t.version.cuda,gpu=t.cuda.get_device_name(0),numpy=np.__version__)
    if not probe:
        config['eval_inputs_sha256'] = digest(data)
    store = Store(args.out/'checkpoints',config)
    budget = Budget(store)
    units = ['probe-%d'%args.shard] if probe else UNITS[args.shard]
    require(store.once('inputs',lambda:config)==config,'ABORT_INPUTS')
    metrics = (probe_job(store,budget,dev,seen,args.shard,'cuda:0') if probe else
               formal_job(store,budget,data,seen,units,'cuda:0'))
    metrics.update(config,code_sha256=store.binding['code_sha256'])
    sync_time()
    budget.tick(True)
    metrics['budget'] = store.load('shard_budget')
    raw = encode(dict(device='cuda',shard=args.shard,units=units,metrics=metrics))
    require(len(raw)<=64*2**20 and disk(store.path)<=2*2**30,'ABORT_SIZE')
    atomic(args.out/'evidence'/'results.json',raw)
    budget.tick(True)

if __name__=='__main__':
    main()
