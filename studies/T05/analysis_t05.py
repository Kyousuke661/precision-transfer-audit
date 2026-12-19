"""Frozen descriptive analyses, applied across shards only after evidence is returned."""
import math
import statistics
from collections import Counter
from itertools import product

ARMS = ('A0_base','A1_reg','A2_norm','A3_norm_reg')
OOD = ('eval_ood_L48','eval_ood_L128')
CELLS = ('00','10','01','11')
STATES = ('zero_failure_opportunity','feedback_ineffective_or_inactive',
          'rounding_unidentifiable_no_positive_disp','identifiable_zero_substitution',
          'identifiable_positive_substitution')


def paired(a,b,metric,subset=None):
    if a[metric] is None:
        return None
    ids = list(range(len(a[metric]))) if subset is None else list(subset)
    def counts(rows):
        c = Counter(dict(n=0,gain=0,harm=0,before=0,after=0))
        if metric=='SB':
            c.update(band_only=0,symbol=0)
        for i in rows:
            u,v = int(a[metric][i]),int(b[metric][i])
            c.update(n=1,before=u,after=v,gain=int(u<v),harm=int(u>v))
            if metric=='SB' and u>v:
                c['band_only' if b['S'][i]=='1' else 'symbol'] += 1
        assert c['gain']-c['harm']==c['after']-c['before']
        return c
    all_rows = counts(ids)
    layers = {k:counts(i for i in ids if b['disp'][i]==k) for k in '0123'}
    assert all(sum(d[k] for d in layers.values())==n for k,n in all_rows.items())
    return dict(all=all_rows,by_disp=layers)


def classify(c,q,i):
    if not q:
        return 'ARM_INCOMPLETE_OR_ERROR'
    s = c['00']['S'][i]=='1'
    if q in (2,4):
        return 'Q%d_SYM_%s_BAND_UNUSABLE'%(q,'OK' if s else 'FAIL')
    native,r,f,j = (c[k]['SB'][i]=='1' for k in CELLS)
    r = r and c['10']['disp'][i]=='1'
    f_act = f and c['01']['fb'][i]=='1'
    joint = r and f_act and j
    if native:
        key = 'NATIVE_SB'
    elif s:
        key = 'J_AMP_ONLY_JOINT' if joint else ('J_AMP_ONLY_PARTIAL' if r or f_act else 'S00_UNIMPROVED_OOB')
    else:
        key = 'J1_CL' if joint else ('FAIL_FB_OK_NO_J1' if f else 'J5C_FB_FAIL')
    return 'Q%d_'%q+key


def donor_test(d,i,metric):
    nat,rnd = d['nat_addr'],d['rnd_addr']
    a,b = (v['available'][i]=='1' for v in (nat,rnd))
    full = 'unresolved_nat_donor_unavailable'
    if a:
        c = nat['cells']
        r = c['10'][metric][i]=='1' and c['10']['disp'][i]=='1'
        full = ('nat_rounding_fail' if not r else 'nat_full_J1' if
                c['01'][metric][i]==c['11'][metric][i]==c['01']['fb'][i]=='1'
                else 'nat_feedback_compat_fail')
    if not (a and b):
        return full,'unresolved_donor_unavailable_'+('both' if not a and not b else 'nat_only' if not a else 'rnd_only')
    return full,str(int(r))+rnd['cells']['00'][metric][i]


def h1(c,q,donors=None):
    size = len(c['00']['S'])
    ids = range(size)
    labels = [classify(c,q,i) for i in ids]
    res = dict(n=size,labels=labels,feedback_unavailable=q in (2,4))
    for metric in ('S','SB'):
        if c['00'][metric] is None:
            res[metric] = None
            continue
        table = Counter({''.join(k):0 for k in product('01',repeat=4)})
        table.update(''.join(c[k][metric][i] for k in CELLS) for i in ids)
        res[metric] = dict(table=table,C0=paired(c['00'],c['10'],metric),
                           C1=paired(c['01'],c['11'],metric),feedback=paired(c['00'],c['01'],metric))
        if q in (2,4):
            assert res[metric]['C0']==res[metric]['C1']
        if donors:
            for name,d in donors.items():
                use = [i for i in ids if d['available'][i]=='1']
                dc = d['cells']
                res[metric][name] = dict(unresolved=size-len(use),
                    transitions={k:Counter(c[k][metric][i]+dc[k][metric][i] for i in use) for k in CELLS},
                    C0=paired(dc['00'],dc['10'],metric,use),C1=paired(dc['01'],dc['11'],metric,use))
    if q in (1,3):
        res['J5c'] = labels.count('Q%d_J5C_FB_FAIL'%q)
    if q!=1:
        return res
    fail = [i for i in ids if c['00']['S'][i]=='0']
    active = [i for i in fail if c['01']['fb'][i]=='1']
    ok = [i for i in active if c['01']['SB'][i]=='1']
    sub = [i for i in ok if c['10']['disp'][i]=='1']
    u = [i for i in sub if labels[i]=='Q1_J1_CL']
    unbounded = [i for i in active if c['10']['disp'][i]=='1' and
                 all(c[k]['S'][i]=='1' for k in CELLS[1:]) and any(c[k]['B'][i]=='0' for k in CELLS[1:])]
    res.update(funnel=list(map(len,(ids,fail,active,ok,sub,u))),U_J1=u,J1_unbounded=unbounded,
               excluded=Counter(c['10']['disp'][i] for i in ok if i not in sub),
               state=STATES[0 if not fail else 1 if not ok else 2 if not sub else 3 if not u else 4])
    if donors:
        for m in ('S','SB'):
            pairs = [donor_test(donors,i,m) for i in u]
            res[m]['full'] = Counter(a for a,b in pairs)
            res[m]['cross'] = Counter(b for a,b in pairs)
    return res


def combine(row,key='M2'):
    def concatenate(a,b):
        if isinstance(a,dict):
            return {k:concatenate(a[k],b[k]) for k in a}
        return None if a is None else a+b
    return concatenate(*(row[s][key] for s in OOD))


def median(values):
    return statistics.median(values) if values else None


def h3(pairs):
    safety,delta,delta_b,ratios,details = Counter(),{}, {},{},{}
    dn = dq = 0
    missing = []
    for seed,(a,b) in pairs.items():
        qa,qb = a['M0']['Q'],b['M0']['Q']
        if not qa or not qb:
            missing.append(seed)
            continue
        dn += int(qb<=2)-int(qa<=2)
        dq += int(qb==1)-int(qa==1)
        learned = max(qa,qb)<=2
        sigma = learned and all((v['M0']['sigma'] or 0)>0 for v in (a,b))
        x,y = (combine(r)['00'] for r in (a,b))
        for m,d,valid in [('S',delta,learned),('SB',delta_b,qa==qb==1)]:
            if valid:
                d[seed] = (y[m].count('1')-x[m].count('1'))/len(x[m])
        p,r = (v[OOD[0]]['M6'] for v in (a,b))
        count = Counter()
        rho = dict(state=[],margin=[])
        eff = []
        for i in range(len(p['nf'])):
            common = x['S'][i]==y['S'][i]=='1'
            count['common'] += int(common)
            for field,label in [('nf','probe_nf'),('ov','bf16_ovf')]:
                u,v = p[field][i]=='1',r[field][i]=='1'
                for arm,hit in [('base',u),('reg',v),('both',u and v)]:
                    for group,include in [('all',True),('common',common)]:
                        count[arm+'_'+label+'_'+group] += int(include and hit)
            if not (common and sigma) or any(t[k][i]=='1' for t in (p,r) for k in ('ov','zero')):
                continue
            if p['nf'][i]==r['nf'][i]=='1':
                continue
            eff.append(i)
            for m in rho:
                if r['nf'][i]=='1':
                    value = math.inf
                elif p['nf'][i]=='1':
                    value = 0.
                else:
                    u,v = p[m][i],r[m][i]
                    count[m+'_both_zero_drift'] += int(u==v==0)
                    value = (v+1e-12)/(u+1e-12)
                rho[m].append(value)
            for arm,t in [('base',p),('reg',r)]:
                count[arm+'_last_fail'] += int(t['last_fail'][i])
        for side in ('base','reg'):
            count[side+'_last_fail_rate'] = count[side+'_last_fail']/len(eff) if eff else None
        safety.update({k:v for k,v in count.items() if not k.endswith('_rate')})
        details[seed] = dict(counts=count,sigma_eligible=sigma,Q_eff=eff,
                             I={m:median(v) for m,v in rho.items()})
        if len(eff)>=16:
            ratios[seed] = details[seed]['I']
    n = len(ratios)
    M = {m:median([v[m] for v in ratios.values()]) for m in ('state','margin')}
    rates = {m:sum(v[m]<1 for v in ratios.values())/n if n else None for m in M}
    def drop(d):
        return len(d)>=4 and median(list(d.values()))<-.02 and sum(v<0 for v in d.values())*2>len(d)
    reject = dn<=-2 or dq<=-2 or drop(delta) or drop(delta_b) or (n>=6 and
        (max(M.values())>=1.15 or (safety['reg_probe_nf_common']>safety['base_probe_nf_common']
        and any(math.inf in v.values() for v in ratios.values()))))
    gates = dict(nonnegative=dn>=0 and dq>=0,safe=not (safety['reg_probe_nf_all'] or safety['reg_bf16_ovf_all']),
        support=min(n,len(delta),len(delta_b))>=6,
        tolerance=bool(delta and delta_b and min(median(list(d.values())) for d in (delta,delta_b))>=-.02),
        drift=bool(n and max(M.values())<=.85 and min(rates.values())>=.8))
    decision = ('INCOMPLETE_BLOCKED' if missing or len(pairs)!=12 else 'REJECT' if reject else
                'ADOPT_CANDIDATE' if all(gates.values()) else 'INDECISIVE')
    return dict(decision=decision,gates=gates,missing=missing,safety=safety,deltaS=delta,deltaSB=delta_b,
                deltaN_sym=dn,deltaN_Q1=dq,details=details,P_valid=list(ratios),M=M,rates=rates)


def analyze(seeds):
    rows,transitions,reg = {},{},{}
    for seed,arms in seeds.items():
        rows[seed] = {}
        for name,r in arms.items():
            q = r['M0']['Q']
            rows[seed][name] = (dict(labels=['ARM_INCOMPLETE_OR_ERROR']*512) if not q else
                dict(**h1(combine(r),q,combine(r,'M3')),
                     splits={s:h1(r[s]['M2'],q,r[s]['M3']) for s in OOD}))
    for a,b in ((0,2),(1,3)):
        table = Counter()
        positive = []
        for seed,r in rows.items():
            x,y = (r[ARMS[i]]['labels'] for i in (a,b))
            table.update(u+'->'+v for u,v in zip(x,y))
            if 'Q1_J1_CL' in x:
                positive.append(seed)
        transitions[ARMS[a]] = dict(table=table,positive=positive,
            destination={k:v for k,v in table.items() if k.startswith('Q1_J1_CL->')},
            status='INDECISIVE_INSUFFICIENT_BASELINE_J1' if len(positive)<2 else 'descriptive')
    for i in (0,2):
        reg[ARMS[i]] = h3({s:(r[ARMS[i]],r[ARMS[i+1]]) for s,r in seeds.items()})
    descriptions = {}
    for arm in ARMS:
        sample = [r[arm] for r in rows.values()]
        descriptions[arm] = dict(
            qualification=Counter(r[arm]['M0']['Q'] for r in seeds.values()),
            opportunities=Counter(v['state'] for v in sample if 'state' in v),
            identifiable_J1=describe([len(v['U_J1']) for v in sample if v.get('state') in STATES[-2:]]),
            paired={m+'_'+c+'_'+k:describe([v[m][c]['all'][k] for v in sample if v.get(m)])
                    for m in ('S','SB') for c in ('C0','C1','feedback') for k in ('gain','harm')})
    return serializable(dict(H1=rows,H2=transitions,H3=reg,seed_descriptions=descriptions))


def describe(values):
    seq = sorted(values)
    if not seq:
        return dict(n=0,median=None,iqr=None,range=None)
    def quantile(p):
        index = (len(seq)-1)*p
        lo = int(index)
        return seq[lo]+(index-lo)*(seq[math.ceil(index)]-seq[lo])
    return dict(n=len(seq),median=median(seq),iqr=quantile(.75)-quantile(.25),range=[seq[0],seq[-1]])


def serializable(value):
    if isinstance(value,dict):
        return {k:serializable(v) for k,v in value.items()}
    if isinstance(value,list):
        return [serializable(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):
        if value==math.inf:
            return '+inf'
        raise ValueError('undefined derived measurement')
    return value
