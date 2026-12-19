"""Re-evaluate the exact review batches to distinguish them from T01's length-64 pairs."""
from mpmath_trajectory import REF,TASK,TARGETS,cache,oracle,native
from base import *
import random

def replay(sd,seqs,dtype):
    rows=[]
    for i in range(0,len(seqs),10): rows.extend(native(sd,seqs[i:i+10],dtype))
    expected=list(map(oracle,seqs))
    covered=[any(s[:3]) for s in seqs]
    return dict(predictions=[r['prediction'] for r in rows],expected=expected,n=len(rows),L=len(seqs[0]),
                correct=sum(r['prediction']==y for r,y in zip(rows,expected)),nonfinite=0,
                all_zero_logits=sum(r['all_zero'] for r in rows),prefix_covered=sum(covered),
                zero_logits_on_covered=sum(r['all_zero'] and c for r,c in zip(rows,covered)))

def main():
    torch.set_num_threads(1)
    idx=ld.artifact_index()
    src=Path('upgrade_experiment_results.json')
    review=REF/'execution_summary.json'
    table={}
    for w,(chain,*_,h) in TARGETS.items():
        r=next(r for r in ld.valid_rows() if r['executed']['cpu']['artifact_sha256']==h)
        _,sd=frozen(r,idx)
        gap=read(src)['phase1b']['unmasking']['circuits'][w]['conditions']['gap_24']['fp32']
        for b in range(2): sd[f'blocks.{b}.k.weight'][:32]*=gap['key_scale_factor']
        for seed in (42,20261212):
            rng=random.Random(seed)
            seqs=[[rng.randrange(6) for _ in range(64)] for _ in range(200)]
            for mode,dtype in [('fp32',torch.float32),('fp64',torch.float64)]:
                tag=f'gap24_{seed}_{mode}'
                path=REF/'checks'/f'{w}_{tag}.json'
                cp=read(path)
                assert cp['identity']['condition']=='gap24'
                assert digest(sd)==cp['identity']['weight_fp32_sha256']==gap['identity']['weight_sha256']
                ident=dict(version=version(__file__),forward=sha(D/'mpmath_trajectory.py'),seed=seed,mode=mode,
                           input_sha256=hashlib.sha256(json.dumps(seqs).encode()).hexdigest(),
                           original=h,weight=digest(sd),check=sha(path),summary=sha(review),census=sha(src))
                x=cache(D/'replay'/path.name,ident,lambda:replay(sd,seqs,dtype))
                summary=read(review)[w][tag]
                table[path.stem]=dict(measured={k:x[k] for k in summary},reference=summary,
                   differences={k:[v,x[k]] for k,v in summary.items() if x[k]!=v},
                   prediction_differences=[i for i,(a,b) in enumerate(zip(x['predictions'],cp['result']['predictions'])) if a!=b])
    save(D/'gap_reconciliation.json',table)
    print({k:v['differences'] for k,v in table.items()})
if __name__=='__main__': main()
