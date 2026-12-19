"""compute entry point. No evaluation labels are constructed before the prediction seal."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse
import base64
import json
import math
import platform
import time
import zlib
from pathlib import Path
import numpy as np
import torch as t
import torch.nn.functional as F
from inputs import (ROOT,SPEC,UNITS,PLAN,atomic,lock,canon,sha,require,code,
                    draw,pool,truth,rng,sample,tag)
from decoder import BF,FP,cast,forward,initial,digest
from interventions import predict
from analysis_t10 import score_all,summarize

def configure():
    t.use_deterministic_algorithms(True)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False

def tokens(rows,device):
    a=t.as_tensor(rows,dtype=t.long,device=device)
    return t.cat((t.full_like(a[:,:1],6),a),1)

def lr(i):
    return .001*i/300 if i<=300 else .0001+.00045*(1+math.cos(math.pi*(i-300)/5700))

def state_hash(x):
    def encode(v):
        if isinstance(v,t.Tensor):
            a=v.detach().cpu().contiguous().numpy()
            return [str(a.dtype),list(a.shape),sha(a.tobytes())]
        if isinstance(v,dict):
            return {str(k):encode(z) for k,z in v.items()}
        if isinstance(v,(list,tuple)):
            return [encode(z) for z in v]
        return v
    return sha(canon(encode(x)))

def save_state(state,file):
    t.save(dict(state,checksum=state_hash(state)),file)

def load_state(path):
    obj=t.load(path,map_location='cpu',weights_only=False)
    expected=obj.pop('checksum')
    require(state_hash(obj)==expected,'state checksum')
    return obj

def train(folder,binding,seed,arm,device,steps=6000,batch=256,interval=1000,stop=None):
    path=folder/'state.pt'
    dev=t.device(device).type=='cpu'
    require(dev or (steps,batch,interval)==(6000,256,1000))
    key=[binding,seed,arm,str(device),steps,batch,interval]
    init=initial(seed)
    init_hash=digest(init)
    w={k:v.to(device).requires_grad_() for k,v in init.items()}
    groups=[dict(params=[v for k,v in w.items() if k.endswith('.weight')==decay],
                 weight_decay=.01 if decay else 0.) for decay in (True,False)]
    opt=t.optim.AdamW(groups,lr=.001,betas=(.9,.98),eps=1e-8,foreach=False)
    bg=rng('T10_TRAIN_V1:'+seed)
    start=skips=leaks=0
    chain=bytes(32)
    if path.exists():
        state=load_state(path)
        start=state['scheduler']['step']
        require(state['binding']==key and state['init_sha256']==init_hash and
                state['scheduler']['lr']==lr(start) and 0<start<=steps and
                digest(state['weights'])==state['weight_sha256'],'training resume mismatch')
        with t.no_grad():
            for k,v in w.items():
                v.copy_(state['weights'][k])
        opt.load_state_dict(state['optimizer'])
        bg.state=state['rng']
        chain=bytes.fromhex(state['train_stream_sha256'])
        skips=state['nonfinite_train_steps']
        leaks=state['prefix_leakage']
        del state
    for i in range(start+1,steps+1):
        rows=sample(bg,batch,24,[6] if dev else range(6))
        leaks+=sum(tag(row) not in ([6] if dev else range(6)) for row in rows)
        require(not leaks)
        chain=bytes.fromhex(sha(chain+rows.tobytes()))
        y=t.as_tensor(truth(rows),device=device)
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:
            group['lr']=lr(i)
        logits=forward(w if arm=='A2' else cast(w,BF),tokens(rows,device))
        loss=-(F.log_softmax(logits.float(),-1)*F.one_hot(y,6).float()).sum(-1).mean()
        loss.backward()
        norm=t.nn.utils.clip_grad_norm_(list(w.values()),1.,foreach=False)
        if (loss.isfinite()&norm.isfinite()).item():
            opt.step()
        else:
            skips+=1
        if i%interval==0 or i==steps:
            state=dict(binding=key,weights=w,optimizer=opt.state_dict(),scheduler=dict(step=i,lr=lr(i)),
                       rng=bg.state,prefix_leakage=leaks,init_sha256=init_hash,weight_sha256=digest(w),
                       train_stream_sha256=chain.hex(),nonfinite_train_steps=skips)
            atomic(path,state,save_state)
            del state
        if i==1 or i%100==0 or i==steps:
            atomic(folder/'progress.json',dict(binding=key,step=i,device=str(device),
                   saved_step=i if i==steps else i//interval*interval,nonfinite_train_steps=skips))
        if i==stop:
            raise InterruptedError
    overflow=sum(int((v.isfinite()&~v.to(BF).isfinite()).sum()) for v in w.values())
    return {k:v.detach() for k,v in w.items()},dict(init_sha256=init_hash,weight_sha256=digest(w),
           train_stream_sha256=chain.hex(),nonfinite_train_steps=skips,steps=steps,
           batch_size=batch,prefix_leakage=leaks,weight_overflow_params=overflow,device=str(device))

def compress(data):
    return base64.b64encode(zlib.compress(canon(data))).decode('ascii')

def unpack(data):
    return json.loads(zlib.decompress(base64.b64decode(data,validate=True)))

def run(root,device,units,shard,draw_hash,inputs,steps=6000,batch=256,interval=1000,bs=64,interrupt=None):
    cp=root/'checkpoints'
    version=dict(spec_sha256=SPEC,code=code(),draw_sha256=draw_hash,eval_inputs_sha256=sha(canon(inputs)),
                 units=units,shard=shard,device=str(device),config=[steps,batch,interval,bs],
                 torch=str(t.__version__),numpy=np.__version__,cuda=t.version.cuda)
    if (cp/'sealed.json').exists():
        sealed=json.loads((cp/'sealed.json').read_bytes())
        require(sealed['version']==version,'sealed configuration changed')
        for key,stamp in sealed['index'].items():
            require(sha((cp/'eval'/key).read_bytes())==stamp,'sealed batch changed')
        for seed in units:
            for arm in ('A2','A3'):
                require((cp/'train'/seed/arm/'state.pt').is_file(),'missing final weights')
    lock(cp/'config.json',version)
    atomic(cp/'progress.json',dict(device=str(device),shard=shard,stage='bound'))
    lock(cp/'inputs.json',inputs)
    training={}
    index={}
    for seed in units:
        training[seed]={}
        for arm in ('A2','A3'):
            w,meta=train(cp/'train'/seed/arm,version,seed,arm,device,steps,batch,interval)
            training[seed][arm]=meta
            if arm=='A3':
                for k in ('init_sha256','train_stream_sha256'):
                    require(training[seed]['A2'][k]==meta[k],k)
            for split,rows in inputs.items():
                for j in range(0,len(rows),bs):
                    key='%s/%s/%s/batch_%02d.json'%(seed,arm,split,j//bs)
                    path=cp/'eval'/key
                    binding=[version,key,meta]
                    if path.exists():
                        doc=json.loads(path.read_bytes())
                        require(doc['binding']==binding and sha(canon(doc['data']))==doc['sha256'],'eval checkpoint mismatch')
                    else:
                        sub=rows[j:j+bs]
                        keys=['%s:%s:%s:%s:%d'%(draw_hash,seed,arm,split,j+i) for i in range(len(sub))]
                        data=predict(w,tokens(sub,device),keys)
                        doc=dict(binding=binding,data=data,sha256=sha(canon(data)))
                        atomic(path,doc)
                    index[key]=sha(path.read_bytes())
                    atomic(cp/'progress.json',dict(device=str(device),shard=shard,stage='eval',batch=key,completed=len(index)))
                    if len(index)==interrupt:
                        raise InterruptedError
            del w
    lock(cp/'sealed.json',dict(version=version,index=index))
    blobs={}
    for key,h in index.items():
        raw=(cp/'eval'/key).read_bytes()
        require(sha(raw)==h,'changed after seal')
        blobs[key]=compress(json.loads(raw)['data'])
    scored,audit=score_all(inputs,units,blobs,unpack,bs,6 if device=="cpu" else 7)
    stats=summarize(scored,audit,training,sum(map(len,inputs.values())))
    metrics=dict(version,training=training,seal=index,batches=blobs,statistics=stats)
    return dict(device=t.device(device).type,units=units,shard=shard,metrics=metrics)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cuda'],required=True)
    parser.add_argument('--shard',type=int,choices=[0,1],required=True)
    parser.add_argument('--shards',type=int,choices=[2],required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    start=time.monotonic()
    dh,bg=draw(ROOT/'controller_draw.json')
    configure()
    require(t.cuda.is_available() and t.cuda.is_bf16_supported(),'CUDA BF16 required')
    device='cuda:0'
    cp=args.out/'checkpoints'
    inputs=pool(bg)
    result=run(args.out,device,UNITS[args.shard],args.shard,dh,inputs)
    t.cuda.synchronize()
    result['resources']=dict(python=platform.python_version(),torch=str(t.__version__),cuda=t.version.cuda,
        gpu=t.cuda.get_device_name(0),peak_bytes=t.cuda.max_memory_allocated(),wall_seconds=time.monotonic()-start)
    require(result['resources']['peak_bytes']<=4*2**30 and len(canon(result))<=256*2**20,'budget exceeded')
    atomic(args.out/'evidence'/'results.json',result)
    atomic(cp/'progress.json',dict(device=device,shard=args.shard,stage='complete'))

if __name__=='__main__':
    main()
