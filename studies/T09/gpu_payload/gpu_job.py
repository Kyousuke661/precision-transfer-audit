"""compute-only entry. Historical verification is separate from prospective scoring."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse, json, time, base64, zlib
from pathlib import Path
from collections import Counter
import numpy as np
import torch as t
import data_gen as dg
from inputs import ROOT,PLAN,parse_draw,sample_new,history,code,canon,sha,require,atomic,master
from model_core import configure,guard,Loop,cast,BF,FP,DP,BASES
from engine import CONDITIONS,A,N,E,STATES,predict,pack
from analysis_t09 import score,summarize,flips,B,M

def checkpoint(path,binding,compute):
    if path.exists():
        doc=json.loads(path.read_bytes())
        require(doc['binding']==binding and sha(canon(doc['data']))==doc['sha256'],'checkpoint')
        return doc['data']
    data=compute()
    atomic(path,dict(binding=binding,data=data,sha256=sha(canon(data))))
    return data

def checkpoint_batch(folder,binding,produce):
    cache={}
    def get(c):
        if not cache:
            cache.update(produce())
            require(set(cache)==set(CONDITIONS))
        return cache[c]
    result={}
    for c in CONDITIONS:
        path=folder/(c+'.json')
        result[c]=checkpoint(path,[binding,c],lambda:get(c))
        if cache:
            require(result[c]==cache[c],'non-repeatable prediction')
    return result

def sealed(folder,version,expected):
    index={}
    for key in expected:
        for c in CONDITIONS:
            path=folder/key/(c+'.json')
            doc=json.loads(path.read_bytes())
            require(doc['binding']==[[version,key],c] and doc['sha256']==sha(canon(doc['data'])))
            index[key+'/'+c]=doc['sha256']
    return checkpoint(folder/'sealed.json',version,lambda:index) == index

def compressed(data):
    return base64.b64encode(zlib.compress(canon(data),6)).decode()

def replay(w,old,rec,folder,version,device):
    report={}
    for split,x in old.items():
        scores={}
        for c,dt in zip(BASES,(BF,FP,DP,FP,DP)):
            def forward():
                output=[]
                for j in range(0,len(x),32):
                    tokens=t.as_tensor(x[j:j+32],device=device,dtype=t.long)
                    z=Loop(cast(w,dt,c.endswith('_q')),tokens).run(x.shape[1])['logits']
                    output.append(pack(z))
                return {k:sum([p[k] for p in output],[]) for k in output[0]}
            pred=checkpoint(folder/(split+'_'+c+'.json'),[version,rec['master'],split,c],forward)
            scores[c]=score(dict(pred,state=[0]*len(x)),dg.truth(x).tolist())
        mismatch={c:[j for j,(a,b) in enumerate(zip(scores[c],ref)) if a!=int(b)]
                  for c,ref in rec['reference'][split].items()}
        for c,ref in rec['reference'][split].items():
            require(len(ref)==len(scores[c]))
        rows=[{N:a,B:b,M:m} for a,b,m in zip(scores['bf16_q'],scores['fp64_q'],scores['fp64_m'])]
        report[split]=dict(scores=scores,mismatch=mismatch,flips=flips(rows),
                           missing_reference=sorted(set(BASES)-set(mismatch)))
    return report

def score_all(folder,version,keys,data):
    require(sealed(folder,version,keys),'seal')
    groups,details,states={}, {}, {c:Counter() for c in CONDITIONS[:-1]}
    for key in keys:
        seed,arm,split,j=key.split('/')
        pred=checkpoint_batch(folder/key,[version,key],lambda:None)
        truth=data[split]['labels'][int(j):int(j)+32]
        scores={}
        for c in CONDITIONS[:-1]:
            require(all(len(a)==len(truth) for a in pred[c].values()))
            scores[c]=score(pred[c],truth)
            states[c].update(STATES[i] for i in pred[c]['state'])
        rows=[dict(zip(scores,v)) for v in zip(*scores.values())]
        groups.setdefault(seed,[]).extend(rows)
        details[key]=dict(scores=scores,predictions_zlib_base64=compressed(pred),
            native_exp_prediction_disagreement=[i for i in range(len(rows)) if
                any(pred[N][field][i]!=pred[E][field][i] for field in ('pred','finite','unique'))])
    return dict(batches=details,summary=summarize(groups),
                states={c:{s:v[s] for s in STATES} for c,v in states.items()})

def batch_keys(units,plan):
    return ['%s/%s/%s/%d'%(s,a,k,j) for s in units for a in ('A2','A3') for k,n,L in plan for j in range(0,n,32)]

@t.no_grad()
def run(shard,out):
    started=time.monotonic()
    require(ROOT==Path('/payload') and out==Path('/out') and not (ROOT/'controller_preflight.json').exists())
    raw=(ROOT/'controller_draw.json').read_bytes()
    bg=parse_draw(raw)
    binding=json.loads((ROOT/'binding.json').read_bytes())
    records=binding['records']
    units=binding['units'][shard]
    device='cuda:0'
    configure()
    require(t.cuda.is_available() and t.cuda.is_bf16_supported() and t.cuda.device_count()==1,'cuda')
    env=dict(device=device,torch=str(t.__version__),cuda=t.version.cuda,gpu=t.cuda.get_device_name(0),
             numpy=np.__version__,shard=shard,code=code(),draw_sha256=sha(raw))
    cp=out/'checkpoints'
    require(checkpoint(cp/'identity.json',env,lambda:env)==env)
    old,excluded,hist=history(records,cp/'history')
    data,meta=sample_new(bg,excluded,PLAN)
    version=sha(canon([env,meta,hist]))
    require(checkpoint(cp/'inputs.json',version,lambda:data)==data)
    previous={}
    keys=batch_keys(units,PLAN)
    folder=cp/'predictions'
    def weights(seed,arm):
        rec=records[seed+arm]
        require(rec['shard']==shard and rec['seed']==seed and rec['arm']==arm)
        arrays=master(Path('/t08')/seed/(arm+'.npz'),rec)
        return {k:t.from_numpy(v).to(device) for k,v in arrays.items()}
    for seed in units:
        for arm in ('A2','A3'):
            w=weights(seed,arm)
            previous[seed+arm]=replay(w,old,records[seed+arm],cp/'historical'/seed/arm,version,device)
    current=None
    for key in keys:
        guard()
        seed,arm,split,idx=key.split('/')
        if current!=(seed,arm):
            w=weights(seed,arm)
            current=seed,arm
        j=int(idx)
        x=t.tensor(data[split]['inputs'][j:j+32],device=device,dtype=t.long)
        identity='|'.join([env['draw_sha256'],seed,arm,split])
        checkpoint_batch(folder/key,[version,key],lambda:predict(w,x,identity,j))
        peak=t.cuda.max_memory_allocated()
        require(peak<=4*2**30,'peak')
        checkpoint(cp/'progress'/key/'done.json',version,lambda:dict(device=device,key=key,peak=peak))
    measured=score_all(folder,version,keys,data)
    require(measured['summary']['n']==len(units)*2*sum(n for _,n,_ in PLAN))
    require(all(sum(counts.values())==measured['summary']['n'] for counts in measured['states'].values()))
    t.cuda.synchronize()
    peak=max([t.cuda.max_memory_allocated()]+[json.loads((cp/'progress'/k/'done.json').read_bytes())['data']['peak'] for k in keys])
    metrics=dict(env,**meta,history=hist,**measured,previous=previous,peak_bytes=peak,
                 elapsed_seconds=time.monotonic()-started,version=version,
                 verified={s+a:records[s+a]['master'] for s in units for a in ('A2','A3')})
    result=dict(device='cuda',shard=shard,units=units,metrics=metrics)
    require(peak<=4*2**30 and len(canon(result))<=256*2**20,'resource limit')
    atomic(out/'evidence/results.json',result)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cuda'],required=True)
    parser.add_argument('--shard',type=int,choices=[0,1],required=True)
    parser.add_argument('--shards',type=int,choices=[2],required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    run(args.shard,args.out)
