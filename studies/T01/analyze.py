"""Pair in original example order, including all archived rows and nonfinite outcomes."""
from native_4dtype_sweep import DT,SS,key,inputs
from base import *
from itertools import combinations
from math import comb
from collections import Counter,defaultdict

def paired(a,b):
    assert len(a)==len(b)
    n01=sum(not x and y for x,y in zip(a,b))
    n10=sum(x and not y for x,y in zip(a,b))
    n11=sum(x and y for x,y in zip(a,b))
    n=n01+n10
    return dict(n01=n01,n10=n10,n11=n11,n00=len(a)-n-n11,
                p=min(1.,2*sum(comb(n,k) for k in range(min(n01,n10)+1))/2**n))

def compare(a,b,total):
    if not (a['supported_natively'] and b['supported_natively']):
        return dict(direction='unsupported')
    test=paired(a['per_example_correct'],b['per_example_correct'])
    d=test['n10']-test['n01']
    assert d==a['correct']-b['correct']
    return dict(test,p_bonferroni=min(1.,total*test['p']),
                direction='inversion' if d>0 else 'recovery' if d<0 else 'tie',
                nonfinite=bool(a['nonfinite_count'] or b['nonfinite_count']))

def audit(r,cp):
    identity=cp['identity']
    assert key(identity)==key(r) and identity['artifact_sha256']==r['executed']['cpu']['artifact_sha256']
    assert identity['version']['code']==sha(D/'native_4dtype_sweep.py')
    assert identity['version']['shared']==sha(D/'base.py')
    assert set(cp['split'])==set(SS)
    for s,x in cp['split'].items():
        assert identity['dataset'][s]==inputs(r['task'],s)[1]
        assert x['n']==len(x['per_example_correct'])==200 and x['split']==s
        if x['supported_natively']:
            assert all(type(i)==bool for i in x['per_example_correct'])
            assert sum(x['per_example_correct'])==x['correct']
            bad=set(x['nan_indices']+x['inf_indices'])
            assert len(bad)==x['nonfinite_count'] and not any(x['per_example_correct'][i] for i in bad)
            assert len(x['zero_labels_by_index'])==x['all_zero_final_logits_count']
        else: assert x['error']

def main():
    rows=ld.valid_rows()
    total=len(rows)*len(SS)*comb(len(DT),2)
    casting=defaultdict(Counter)
    pairs=[]
    discrepancies=[]
    reconciled=[]
    cells={}
    counts=defaultdict(Counter)
    bypair=defaultdict(Counter)
    folder=D/'checkpoints_4dtype'
    assert len(list(folder.glob('*.json')))==len(rows)*len(DT)
    for r in rows:
        k=key(r)
        cpu=r['executed']['cpu']
        archived=read(ld.ARCHIVE/'stage6_crosslab_study/results/chain_evaluation/cpu'/(cpu['key']+'.json'))
        cp={d:read(folder/f'{k}__{d}.json') for d in DT}
        casts=read(D/'conversion'/(k+'.json'))
        for d,x in cp.items():
            m=casts['casts'][d]
            assert casts['identity']['source']==x['identity']['source'] and m['converted']==x['identity']['converted']
            overflow=bool(m['nonfinite_parameters'])
            casting[d].update(changed_circuits=int(bool(m['changed'])),overflow_circuits=int(overflow))
            for split,y in x['split'].items():
                if y['nonfinite_count']:
                    casting[d][split+('_nonfinite_with_overflow' if overflow else '_nonfinite_without_overflow')]+=1
            audit(r,x)
            assert x['identity']['dtype']==d
        assert len({x['identity']['source'] for x in cp.values()})==1
        assert cp['float32']['identity']['source']==cp['float32']['identity']['converted']
        perfect=cp['float32']['split'][SS[-1]]['correct']==200
        for s in SS:
            outcomes={d:x['split'][s] for d,x in cp.items()}
            fp=outcomes['float32']
            gold=archived['splits'][s]
            assert cpu['accuracy'][ld.SPLITS.index(s)]==gold['correct']/2
            wrong=[i for i,b in enumerate(fp['per_example_correct']) if not b]
            record=dict(key=k,split=s,stage6_correct=gold['correct'],measured=fp['correct'],
                        changed_indices=sorted(set(gold['wrong'])^set(wrong)))
            reconciled.append(record)
            if record['changed_indices']:
                discrepancies.append(dict(record,archived_torch=archived['pytorch'],hardware=archived['hardware']))
            for d,x in outcomes.items():
                fields=['correct','n','supported_natively','nonfinite_count','all_zero_final_logits_count',
                        'zero_label_histogram','zero_last_hits','zero_exact_hits','error']
                cells.setdefault(k,{}).setdefault(s,{})[d]={f:x.get(f) for f in fields}
                c=counts['/'.join([r['task'],r['arm'],s,d])]
                c.update(circuits=1,unsupported=int(not x['supported_natively']))
                if x['supported_natively']:
                    c.update(correct=x['correct'],n=x['n'],nonfinite=x['nonfinite_count'],
                             nan=len(x['nan_indices']),inf=len(x['inf_indices']),
                             zero=x['all_zero_final_logits_count'],zero_last_hits=x['zero_last_hits'],
                             zero_exact_hits=x['zero_exact_hits'])
            for a,b in combinations(DT,2):
                data=compare(outcomes[a],outcomes[b],total)
                pairs.append(dict(data,key=k,split=s,lower=a,higher=b,fp32_16x_perfect=perfect,
                                  outcomes=[cells[k][s][a],cells[k][s][b]]))
                c=bypair['/'.join([s,a,b])]
                c[data['direction']]+=1
                c['with_nonfinite']+=int(data.get('nonfinite',False))
                if data.get('p_bonferroni',1)<0.05: c[data['direction']+'_adjusted_lt_0.05']+=1
    assert len(pairs)==total
    summary=dict(casts=casting,circuits=len(rows),arms=Counter(r['arm'] for r in rows),planned_tests=total,
                 performed_tests=sum('p' in x for x in pairs),split_cells=sum(len(o) for x in cells.values() for o in x.values()),
                 score_discrepancies=sum(r['stage6_correct']!=r['measured'] for r in reconciled),
                 sample_discrepancies=len(discrepancies),directions=Counter(x['direction'] for x in pairs),
                 nonfinite_cells=sum(x['nonfinite_count']>0 for v in cells.values() for o in v.values() for x in o.values() if x['supported_natively']),
                 unsupported_cells=sum(not x['supported_natively'] for v in cells.values() for o in v.values() for x in o.values()))
    save(D/'native_4dtype_summary.json',dict(metrics=summary,comparisons=pairs,by_pair=bypair,
         by_task_arm_split_dtype=counts,cells=cells,fp32_reconciliation=reconciled,differences=discrepancies,
         notes=['BF16 vs FP16 ordered by significand bits only. Exponent ranges differ.',
                'Native CPU PyTorch API dtypes, internal accumulation unspecified. Direct FP32 conversions can round or overflow.',
                'Exact two-sided McNemar. n10 means lower alone correct. Bonferroni over all planned comparisons.',
                'Stage6 full supervised sequence exact match. Active NaN or Inf fails. Last supervised position ties use index zero.',
                'Counts of pairs overlap in circuits. Nonfinite is a flag independent of direction.']))
    print(summary)
if __name__=='__main__': main()
