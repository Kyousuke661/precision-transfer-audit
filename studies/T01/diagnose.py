"""Matched batch replay of observed archive disagreements only."""
from base import *
from native_4dtype_sweep import inputs,key,DT
from mpmath_trajectory import cache
from collections import Counter

@torch.inference_mode()
def replay(net,r,s,changed,gold):
    es=inputs(r['task'],s)[0]
    results={}
    for i in changed:
        start=i//8*8
        x,y=ld.encode(r['task'],es[start:start+8])
        j=i-start
        loc=int(torch.where(y[j]!=-100)[0][-1])
        logits=net(x)[j,loc]
        target=int(y[j,loc])
        results[str(i)]=dict(batch_start=start,label=target,archived_correct=i not in gold['wrong'],
            logits=logits.tolist(),prediction=int(logits.argmax()),measured_correct=int(logits.argmax())==target,
            margin=float(logits[target]-torch.cat([logits[:target],logits[target+1:]]).max()))
    return results

def main():
    src=D/'native_4dtype_summary.json'
    data=read(src)
    idx=ld.artifact_index()
    audit={}
    for x in data['differences']:
        k=x['key']
        r=next(r for r in ld.valid_rows() if key(r)==k)
        assert r['arm']=='fixed'
        net,sd=frozen(r,idx)
        path=ld.ARCHIVE/'stage6_crosslab_study/results/chain_evaluation/cpu'/(r['executed']['cpu']['key']+'.json')
        gold=read(path)['splits'][x['split']]
        cp=read(D/'checkpoints_4dtype'/f'{k}__float32.json')['split'][x['split']]
        for threads in (1,2):
            torch.set_num_threads(threads)
            ident=dict(version=version(__file__),source=sha(src),archive=sha(path),weight=digest(sd),split=x['split'])
            result=cache(D/f'difference_{threads}.json',ident,lambda:replay(net,r,x['split'],x['changed_indices'],gold))
            audit[str(threads)]=result
            if threads==1: assert all(cp['per_example_correct'][int(i)]==a['measured_correct'] for i,a in result.items())
    selected=[]
    counts=Counter()
    for x in data['comparisons']:
        if x['higher']=='float16': continue
        counts[x['direction']]+=1
        if x.get('p_bonferroni',1)<.05:
            counts[x['direction']+'_adjusted']+=1
            if x['direction']=='inversion': selected.append(x)
    keys=sorted({x['key'] for x in selected})
    out=dict(thread_replay=audit,archive_differences=data['differences'],
        identical_across_threads=audit.get('1')==audit.get('2'),
        excluding_bf16_vs_fp16=dict(counts=counts,adjusted_inversions=selected,circuits=keys,
            circuit_count=len(keys),examples={k:data['cells'][k]['OOD-16x'] for k in keys}),
        limitation='Archived CPU and PyTorch build differ jointly. Within-host thread comparison cannot identify a unique cross-host cause.')
    save(D/'diagnostics.json',out)
    print(audit,counts,keys)
if __name__=='__main__': main()
