from base import *
import copy, time, subprocess
from collections import Counter
from functools import lru_cache

DT=['bfloat16','float16','float32','float64']
SS=['ID','OOD-16x']
def key(r):
    return '__'.join(str(r[k]) for k in ('writer','task','arm','chain'))

@lru_cache(None)
def inputs(task,s):
    es=ld.dataset(task,s)
    assert len(es)==200
    return es,batch_hash(es)

@torch.inference_mode()
def score(net,task,arm,es,dtype):
    ok=[None]*len(es)
    nan,inf,anybad,zero=[],[],[],{}
    for steps,ids in groups(es,'loop' if arm=='looped' else 'fixed').items():
        for off in range(0,len(ids),8):
            ix=ids[off:off+8]
            x,y=ld.encode(task,[es[i] for i in ix])
            out=net(x,steps) if arm=='looped' else net(x)
            assert out.dtype==dtype and out.device.type=='cpu'
            active=y!=-100
            a=(out.isnan().any(-1)&active).any(-1)
            b=(out.isinf().any(-1)&active).any(-1)
            hit=((out.argmax(-1)==y)|~active).all(-1)&~(a|b)
            for j,i in enumerate(ix):
                ok[i]=bool(hit[j])
                if a[j]: nan.append(i)
                if b[j]: inf.append(i)
                if not out[j].isfinite().all(): anybad.append(i)
                last=int(torch.where(active[j])[0][-1])
                if (out[j,last]==0).all(): zero[i]=int(y[j,last])
    return dict(correct=sum(ok),per_example_correct=ok,nan_indices=nan,inf_indices=inf,
                nonfinite_count=len(set(nan+inf)),any_nonfinite_indices=anybad,
                all_zero_final_logits_count=len(zero),zero_labels_by_index=zero,
                zero_label_histogram=dict(Counter(zero.values())),zero_last_hits=list(zero.values()).count(0),
                zero_exact_hits=sum(ok[i] for i in zero),supported_natively=True,error=None)

def resume(path,ident,s,action,n):
    cp=read(path) if path.exists() else {}
    if cp.get('identity')!=ident: cp=dict(identity=ident,split={})
    if s not in cp['split']:
        start=time.perf_counter()
        try: result=action()
        except (RuntimeError,NotImplementedError) as e:
            if not any(w in str(e).lower() for w in ['not implemented','unsupported','not supported']): raise
            result=dict(supported_natively=False,error=repr(e),correct=None,nonfinite_count=None,
                        all_zero_final_logits_count=None,per_example_correct=[None]*n)
        cp['split'][s]=dict(result,split=s,n=n,elapsed_s=time.perf_counter()-start)
        save(path,cp)

def worker(rank,count):
    torch.set_num_threads(1)
    v=version(__file__)
    idx=ld.artifact_index()
    rows=ld.valid_rows()
    assert len(set(map(key,rows)))==125
    rows.sort(key=lambda r:(r['arm']=='looped',r['task']))
    for r in rows[rank::count]:
        net,sd=frozen(r,idx)
        cpu=r['executed']['cpu']
        task=r['task']
        data={s:inputs(task,s)[1] for s in SS}
        archived=read(ld.ARCHIVE/'stage6_crosslab_study/results/chain_evaluation/cpu'/(cpu['key']+'.json'))
        assert all(data[s]==archived['splits'][s]['sha256'] for s in SS)
        for name in DT:
            dtype=getattr(torch,name)
            m=copy.deepcopy(net).to(dtype)
            ident=dict(version=v,**{k:r[k] for k in ['writer','task','arm','chain']},dtype=name,
                       artifact_sha256=cpu['artifact_sha256'],source=digest(sd),converted=digest(m.state_dict()),
                       freq=digest({'freq':m.freq}),dataset=data)
            for s in SS:
                resume(D/'checkpoints_4dtype'/f'{key(r)}__{name}.json',ident,s,
                       lambda:score(m,task,r['arm'],inputs(task,s)[0],dtype),200)
        print(key(r),flush=True)

if __name__=='__main__':
    if len(sys.argv)>1: worker(*map(int,sys.argv[1:]))
    else:
        os.environ.update(VECLIB_MAXIMUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
        jobs=[subprocess.Popen([sys.executable,'-B',__file__,str(i),'6']) for i in range(6)]
        assert [j.wait() for j in jobs]==[0]*6
