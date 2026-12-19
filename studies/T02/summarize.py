"""CPU evidence and sealed compute results. Holm family includes both writers and both seeds."""
import hashlib
import json
import math
from pathlib import Path
from gpu_payload import data, gpu_job
from native_equivalence import verify
from prepare import REVIEW

OUT = data.HERE.parent
TYPES = tuple(data.DTYPES)
TAU = {d:p*math.log(2) for d,p in zip(TYPES,(8,11,24,53))}


def paired(left,right):
    assert left['input_sha256']==right['input_sha256'] and left['expected']==right['expected']
    x,y = left['per_example_correct'],right['per_example_correct']
    assert len(x)==len(y)==left['n']==right['n']
    b = sum(i and not j for i,j in zip(x,y))
    c = sum(j and not i for i,j in zip(x,y))
    tail = sum(math.comb(b+c,k) for k in range(min(b,c)+1))
    return dict(n=len(x),b=b,c=c,p=min(1.,2*tail/(1<<(b+c))))


def holm(tests):
    high = 0.
    for i,t in enumerate(sorted(tests,key=lambda x:x['p'])):
        high = max(high,min(1.,(len(tests)-i)*t['p']))
        t['p_holm'] = high


def read_metrics(out):
    env = gpu_job.environment('cpu')
    rows = {}
    for shard in range(2):
        info,_,_,samples = data.load(shard)
        for case in gpu_job.plan(shard,'cpu'):
            unit = 'cpu_'+'_'.join(map(str,case))
            obj = json.loads((out/'checkpoints'/(unit+'.json')).read_text())
            assert obj['identity']==dict(unit=unit,env=env,source=info['export_sha256'])
            r = obj['result']
            assert hashlib.sha256(data.encode(r)).hexdigest()==obj['checksum']
            assert r['input_sha256']==info['samples'][str(case[1])]
            if r['status']=='measured':
                assert r['expected']==samples[case[1]][1].tolist() and r['n']==200
                assert sum(r['per_example_correct'])==r['correct']
            rows[case] = r
    return rows


def summarize(out=OUT):
    native = verify(out)
    rows = read_metrics(out)
    ref = json.loads((REVIEW/'execution_summary.json').read_text())
    tests, curves, comparisons, sites, discrepancies = [], [], [], [], []
    for shard in range(2):
        for seed in data.SEEDS:
            def get(gap,site,backend,d):
                return rows[shard,seed,gap,site,backend,d]
            circuit = get(24,'none','eager','fp64')['circuit_id']
            writer = circuit.split('/')[0]
            common = dict(circuit_id=circuit,seed=seed)
            for site in gpu_job.eager.SITES:
                r = get(24,site,'eager','fp64')
                sites.append(r)
            for g in data.GAPS:
                vals = [get(g,'curve','eager',d) for d in TYPES]
                for d,r in zip(TYPES,vals):
                    point = dict(common,gamma=g,dtype=d,tau=TAU[d],above_tau=g>=TAU[d],
                                 status=r['status'],n=r['n'],all_zero_logits=r['all_zero_logits'],
                                 nonfinite=r['nonfinite'],correct=r.get('correct'))
                    if r['n']:
                        point.update(accuracy=r['correct']/r['n'],perfect=r['correct']==r['n'])
                    curves.append(point)
                for i,(a,b) in enumerate(zip(vals,vals[1:])):
                    test = dict(common,gamma=g,left=TYPES[i],right=TYPES[i+1])
                    if a['n'] and b['n']:
                        tests.append(dict(test,**paired(a,b)))
                    else:
                        discrepancies.append(dict(test,issue='missing paired observations'))
            for mode,d,site,g in [('fp32','fp32','curve',24),('fp64','fp64','curve',24),
                                  ('fp64_round_attention_output','fp64','attn_agg_output',24),
                                  ('fp32','fp32','native','native'),('fp64','fp64','native','native')]:
                tag = '%s_%d_%s'%('gap24' if g==24 else 'native',seed,mode)
                target = ref[writer][tag]
                check = json.loads((REVIEW/'checks'/(writer+'_'+tag+'.json')).read_text())['result']
                for backend in ('eager','sdpa'):
                    r = get(g,site,backend,d)
                    diff = {k:[target[k],r.get(k)] for k in ('n','L','correct','nonfinite','all_zero_logits')
                            if target[k]!=r.get(k)}
                    mismatch = sum(i!=j for i,j in zip(r['predictions'],check['predictions'])) if r['n'] else None
                    comparison = dict(common,reference=tag,backend=backend,differences=diff,prediction_mismatch=mismatch)
                    comparisons.append(comparison)
                    if diff or mismatch:
                        discrepancies.append(comparison)
    holm(tests)
    transitions = []
    kernels = []
    for shard in range(2):
        for seed in data.SEEDS:
            cid = rows[shard,seed,24,'none','eager','fp64']['circuit_id']
            for d in TYPES:
                subset = [p for p in curves if (p['circuit_id'],p['seed'],p['dtype'])==(cid,seed,d)]
                transitions.append(dict(circuit_id=cid,seed=seed,dtype=d,
                    perfect_grid=[p['gamma'] for p in subset if p.get('perfect')],
                    tau_disagreement_grid=[p['gamma'] for p in subset if p['n'] and p['above_tau']!=p['perfect']]))
            for gap in data.GAPS:
                for d in ('fp32','fp64'):
                    a,b = [rows[shard,seed,gap,'curve',k,d] for k in ('eager','sdpa')]
                    if a['n'] and b['n']:
                        kernels.append(dict(circuit_id=cid,seed=seed,gamma=gap,dtype=d,
                            operators=b['operators'],n=a['n'],correct_eager=a['correct'],correct_sdpa=b['correct'],
                            mismatches=sum(i!=j for i,j in zip(a['predictions'],b['predictions']))))
    result = dict(transitions=transitions,kernel_comparison=kernels,
                  inversion_points=[t for t in tests if t['b']>t['c']],
                  stage='CPU only. compute pending. MPS excluded by deployment policy.',
                  provenance='execution_summary split.weight_sha256 authenticates archive only. Intervention digest absent there. See gpu_payload/manifest.json for census and gap24 checks, excluding latch.',
                  environment=gpu_job.environment('cpu'),native=native,curves=curves,sites=sites,
                  control_limit='V rows outside 0..5 vanish. An unchanged control cannot exclude generic nonzero noise.',
                  mcnemar=tests,method='Two-sided exact. b=left only, c=right only. Holm over all CPU eager adjacent pairs.',
                  references=comparisons,discrepancies=discrepancies,
                  records={'cpu_'+'_'.join(map(str,key)):val for key,val in rows.items()})
    from reconcile import BASE, reconcile
    if BASE.exists():
        result['compute'] = reconcile(result['records'])
        result['stage'] = 'Mac CPU and compute CUDA. MPS excluded by deployment policy.'
    data.atomic(out/'t02_summary.json',result)
    plot(curves,out)


def plot(curves,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mt
    colors = ['#087e79','#b76014','#4366b1','#973e79']
    fig,axes = plt.subplots(4,4,figsize=(14,9),sharex=True,sharey=True)
    groups = list(dict.fromkeys((p['circuit_id'],p['seed']) for p in curves))
    for col,(cid,seed) in enumerate(groups):
        for row,d in enumerate(TYPES):
            ax = axes[row,col]
            points = [p for p in curves if (p['circuit_id'],p['seed'],p['dtype'])==(cid,seed,d)]
            ax.axvline(TAU[d],ls='--',color='#657884',lw=1)
            ax.step([p['gamma'] for p in points],[p.get('accuracy',math.nan) for p in points],
                    where='post',color=colors[row],marker='o',ms=4)
            ax.set(ylim=(-.04,1.06),xticks=data.GAPS,yticks=[0,.5,1])
            ax.yaxis.set_major_formatter(mt.PercentFormatter(1,0))
            ax.tick_params(axis='x',labelsize=8,rotation=50)
            ax.grid(axis='y',alpha=.2)
            ax.spines[['top','right']].set_visible(False)
            if row==0:
                ax.set_title('%s  ·  seed %d'%(cid.split('/')[0],seed),fontsize=11)
            if col==0:
                ax.set_ylabel('%s\nτ = %.2f'%(d.upper(),TAU[d]),color=colors[row],weight='bold')
    fig.suptitle('Last-token accuracy   /   S3 · CPU eager · L = 64',fontsize=16)
    fig.supxlabel('Nominal gap γ     ·     dots show measurements, steps guide the eye, dashed lines mark p ln 2',fontsize=11)
    fig.tight_layout()
    fig.savefig(out/'cpu_curves.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    summarize()
