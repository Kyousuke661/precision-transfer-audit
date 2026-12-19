"""Columnar evidence. Row order always follows the original split."""
import math
import torch
from core import DISP, FB, MODES, REASONS, finite, norm2, read, run, truth
from training import raw

CELLS = ('00','10','01','11')
OOD = ('eval_ood_L48','eval_ood_L128')
SIZES = dict(dev_cal=(512,24),eval_id_L24=(512,24),eval_ood_L48=(256,48),
             ctrl_freq_shift_L48=(256,48),ctrl_prefix_pair_L48=(256,48),eval_ood_L128=(256,128))
TYPES = (torch.float64,torch.float32,torch.float16,torch.bfloat16)
CONTROLS = ('qk_scores_bf16','zero_attn_ablation','static_bf16_in_fp64')


def validate(data):
    if set(data)!=set(SIZES):
        raise ValueError('suite keys')
    seen = set()
    for key,(n,m) in SIZES.items():
        rows = data[key]
        if type(rows)!=list or len(rows)!=n:
            raise ValueError(key)
        for i,row in enumerate(rows):
            if (type(row)!=list or len(row)!=m or
                any(type(v)!=int or not 0<=v<6 for v in row) or bytes(row) in seen):
                raise ValueError((key,i))
            seen.add(bytes(row))
            if key.startswith('ctrl_prefix') and i%2:
                if [j for j,(a,b) in enumerate(zip(rows[i-1],row)) if a!=b]!=[3]:
                    raise ValueError('pair')
    return {r for r in seen if len(r)==24}


def steps(out,y):
    valid,p = read(out['h'],out['l'])
    return valid&(p==y)


def calibrate(h,l,y):
    h,l,y = h.cpu().double(),l.cpu().double(),y.cpu()
    valid,p = read(h,l)
    s = (valid&(p==y)).all(1)
    allfinite = bool((finite(h)&finite(l)).all())
    learned = allfinite and int(s.sum())>=.95*len(s)
    data = dict(cal_all_finite=allfinite,sym_learned=learned,N_cal=s.nonzero().flatten().tolist(),
                positions=int(s.sum())*h.shape[1],sigma=None,center=None,mu=None,sep=None,
                radius=None,q99=None,inband=None,counts=torch.bincount(y[s].flatten(),minlength=6).tolist())
    def finish(reason):
        data.update(usable=reason is None,band_unusable_reason=reason,
                    Q=(1 if learned else 3)+int(reason is not None))
        return data
    if not allfinite:
        return finish('cal_nonfinite')
    if not s.any():
        return finish('cal_correct_empty')
    a,b = h[s].flatten(0,1),y[s].flatten()
    def average(v):
        return v.cumsum(0)[-1]/len(v)
    center = average(a)
    sigma = average((a-center).square().sum(-1)).sqrt()
    if finite(center):
        data['center'] = center
    if sigma.isfinite():
        data['sigma'] = float(sigma)
    if min(data['counts'])==0:
        return finish('cal_missing_class')
    mu = torch.stack([average(a[b==i]) for i in range(6)])
    sep = torch.pdist(mu).min()
    if finite(mu).all():
        data['mu'] = mu
    if sep.isfinite():
        data['sep'] = float(sep)
    if not sep.isfinite() or sep<=0:
        return finish('cal_zero_or_nonfinite_sep')
    dist = norm2(h[s]-mu[y[s]]).amax(1)
    q = torch.quantile(dist,.99,interpolation='linear').item()
    radius = min(max(1.5*q,1e-4),.45*float(sep))
    ratio = int((dist<=radius).sum())/len(h)
    data.update(radius=radius,q99=q if math.isfinite(q) else None,inband=ratio)
    return finish(None if ratio>=.90 else 'cal_inband_below_090')


def digits(v):
    return ''.join(map(str,v.long().tolist()))


def numbers(v):
    return [x if math.isfinite(x) else ('nan' if math.isnan(x) else ('+inf' if x>0 else '-inf')) for x in v.tolist()]


def displacement(o):
    d = o['d'].sum(1)
    return torch.where(o['ov'].any(1),3,torch.where(~d.isfinite(),2,(d>0).long()))


def summary(o,y,cal):
    s = steps(o,y)
    b = None
    if cal['usable']:
        b = finite(o['h'])&(norm2(o['h'].double()-cal['mu'][y])<=cal['radius'])
    fb = o['fb'].sum(1)
    return dict(S=digits(s.all(1)),B=digits(b.all(1)) if b is not None else None,
                SB=digits(s.all(1)&b.all(1)) if b is not None else None,
                disp=digits(displacement(o)),fb=digits(torch.where(fb.isfinite(),(fb>0).long(),2)),
                nf=digits(o['nf'].any(1)),tokens=int(s.sum()),total=s.numel())


def native_row(o,y,cal,pair):
    row = summary(o,y,cal)
    if pair:
        ok,p = read(o['h'][:,-1],o['l'][:,-1])
        row.update(pair_correct=digits(steps(o,y).all(1).reshape(-1,2).all(1)),
                   pair_distinct=digits(ok[::2]&ok[1::2]&(p[::2]!=p[1::2])))
    return row


def compare(a,b,tol=0.,mask=None,prefix=None):
    maximum = 0.
    for k in a:
        pairs = zip(a[k][:prefix],b[k][:prefix]) if k=='addr' else [(a[k][:,:prefix],b[k][:,:prefix])]
        for u,v in pairs:
            if mask is not None:
                u,v = u[mask],v[mask]
            if not u.numel():
                continue
            if tol==0:
                assert raw(u)==raw(v),k
            else:
                assert torch.allclose(u,v,atol=tol,rtol=0,equal_nan=True),k
                maximum = max(maximum,float(torch.where(u.isfinite(),(u.double()-v.double()).abs(),0.).max()))
    return maximum


def drift(h,l,hp,lp,y,sigma):
    def margins(log):
        return (log.gather(1,y[:,None])-log)[~torch.nn.functional.one_hot(y,6).bool()].reshape(len(y),5)
    orig,alt = margins(l),margins(lp)
    scalar = orig.amin(1)
    return (norm2(hp-h)/sigma,(alt-orig).abs().amax(1)/scalar,alt.amin(1)-scalar)


def probe(base,alt,y,cal):
    compare(base,alt,prefix=23)
    state,margin,change = drift(base['h'][:,-1],base['l'][:,-1],alt['h'][:,-1],alt['l'][:,-1],
                                y[:,-1],cal['sigma'] or float('nan'))
    ok = steps(base,y).all(1)
    return dict(ov=digits(alt['ov'][:,23]),zero=digits(alt['d'][:,23]==0),
                nf=digits(alt['nf'].any(1)),last_fail=digits(~steps(alt,y)[:,-1]),
                state=numbers(state) if cal['sigma'] else None,
                margin=[v if hit else None for v,hit in zip(numbers(margin),ok.tolist())],
                scalar_change=numbers(change),prefix_equal=True)


def grid(w,x,y,cal,donor=None,record=None):
    outs,rows = {},{}
    for cell in CELLS:
        o = run(w,x,'round' if cell[0]=='1' else 'native',cal if cell[1]=='1' else None,donor)
        if cell[1]=='1' and not cal['usable']:
            compare(outs[cell[0]+'0'],o)
        rows[cell] = summary(o,y,cal)
        if record is not None:
            record(cell,rows[cell])
        outs[cell] = o
    return outs,rows


def replay(w,x,y,cal,origin,cell,record=None):
    addr = origin['addr']
    available = torch.stack([a.isfinite().flatten(1).all(1) for a in addr],1).all(1)
    outs,rows = grid(w,x,y,cal,addr,record)
    diff = compare({k:origin[k] for k in ('h','l')},{k:outs[cell][k] for k in ('h','l')},1e-12,available)
    original = summary(origin,y,cal)
    for key in ('S','B'):
        if original[key] is not None:
            assert all(u==v for u,v,on in zip(original[key],rows[cell][key],available.tolist()) if on)
    for row in rows.values():
        for key,v in list(row.items()):
            if isinstance(v,str):
                row[key] = ''.join(c if on else '?' for c,on in zip(v,available.tolist()))
        del row['tokens'],row['total']
    return dict(available=digits(available),cells=rows,self_max_abs=diff)


def falsify(w,x,y,cal,idx,mode,keys):
    if not idx:
        return dict(status='no_eligible_candidates',indices=[])
    out = run(w,x[idx],mode,keys=keys)
    target = y[idx]
    row = summary(out,target,cal)
    h,l = out['h'],out['l']
    b = finite(h)&(norm2(h-cal['mu'][target])<=cal['radius'])
    top = l.topk(2).values
    reasons = out['reason']
    # A nonfinite input without an earlier mismatch is an identifiable failure.
    bad = ~out['peak'].isfinite()
    before = bad.long().cumsum(1)==0
    reasons = torch.where(before,reasons,0)
    first = (reasons!=0).long().argmax(1)
    why = reasons.gather(1,first[:,None]).flatten()
    zero = (out['d']==0).all(1)&~bad.any(1)
    status = torch.where(why!=0,why,torch.where(zero,6,7))
    recovered = steps(out,target).all(1)&b.all(1)&~bad.any(1)
    status = torch.where((status==7)&recovered,8,status)
    prior = (torch.arange(x.shape[1],device=x.device)[None,:]<first[:,None])
    cos = out['cos']
    return dict(indices=idx,cells=row,outcome=digits(status),
                first_mismatch=torch.where(why>0,first,-1).tolist(),
                pre_overflow_B=digits((b|~prior).all(1)&(why==1)),
                hidden_peak=numbers(h.abs().flatten(1).amax(1)),
                aggregate_peak=numbers(out['peak'].amax(1)),written_peak=numbers(out['post'].amax(1)),
                ties=(top[:,:,0]==top[:,:,1]).sum(1).tolist(),
                tie_steps=[format(int(bits,2),'x') for bits in
                           (''.join(map(str,r)) for r in (top[:,:,0]==top[:,:,1]).long().tolist())],
                cos_min=numbers(torch.where(cos.isfinite(),cos,float('inf')).amin(1)),
                cos_max=numbers(torch.where(cos.isfinite(),cos,-float('inf')).amax(1)),
                rel_max=numbers(torch.where(out['rel'].isfinite(),out['rel'],0.).amax(1)))


def eligible(cells,q):
    if q!=1:
        return []
    return [i for i,v in enumerate(cells['00']['S']) if v=='0' and
            all(cells[k]['SB'][i]=='1' for k in ('10','01','11')) and
            cells['10']['disp'][i]=='1' and cells['01']['fb'][i]=='1']


@torch.no_grad()
def evaluate(w,data,store,seed,arm):
    device = w['tok'].device
    def cached(key,fn):
        item = store.get(key)
        if item is None:
            item = fn()
            store.put(key,item)
        return item
    fp = {k:v.double() for k,v in w.items()}
    def calibration():
        hidden,logs,labels,outputs = [],[],[],[]
        for x in torch.tensor(data['dev_cal'],device=device).split(256):
            o = run(fp,x)
            outputs.append(o)
            hidden.append(o['h'])
            logs.append(o['l'])
            labels.append(truth(x))
        stats = calibrate(torch.cat(hidden),torch.cat(logs),torch.cat(labels))
        local = dict(stats)
        if local['mu'] is not None:
            local['mu'] = local['mu'].to(device)
        parts = [summary(o,y,local) for o,y in zip(outputs,labels)]
        stats['native'] = {k:None if v is None else (''.join(p[k] for p in parts) if isinstance(v,str)
                           else sum(p[k] for p in parts)) for k,v in parts[0].items()}
        return stats
    cal = cached('M0',calibration)
    if cal['mu'] is not None:
        cal['mu'] = cal['mu'].to(device)
    results = dict(M0={k:v.tolist() if torch.is_tensor(v) else v for k,v in cal.items()},M1={})
    for dtype in TYPES:
        label = str(dtype).split('.')[-1]
        model = {k:v.to(dtype) for k,v in w.items()}
        def native(key):
            if dtype==torch.float64 and key=='dev_cal':
                return cal['native']
            try:
                parts = []
                for x in torch.tensor(data[key],device=device).split(256):
                    parts.append(native_row(run(model,x),truth(x),cal,key.startswith('ctrl_prefix')))
                return {k:None if v is None else (''.join(p[k] for p in parts) if isinstance(v,str)
                        else sum(p[k] for p in parts)) for k,v in parts[0].items()}
            except RuntimeError as err:
                if dtype==torch.float64 or not any(s in str(err).lower() for s in ('not implemented','not supported','unsupported')):
                    raise
                return dict(unsupported_dtype=label,error=str(err)[:160])
        results['M1'][label] = {key:cached('M1_'+label+'_'+key,lambda:native(key)) for key in data}
    static = {k:v.bfloat16().double() for k,v in w.items()}
    for split in OOD:
        x = torch.tensor(data[split],device=device)
        y = truth(x)
        def stage(key,fn):
            return cached(key+'_'+split,fn)
        def recorder(label):
            def record(cell,row):
                # Replay dense addresses only when a dependent stage was interrupted.
                old = stage(label+'_'+cell,lambda:row)
                assert row==old
            return record
        baseline = {}
        def closed():
            outs,rows = grid(fp,x,y,cal,record=recorder('M2'))
            baseline.update({k:outs[k] for k in ('00','10')})
            assert rows['00']==results['M1']['float64'][split]
            return rows
        cells = stage('M2',closed)
        result = dict(M2=cells,M3={},M4={},M5={})
        for name,cell in [('nat_addr','00'),('rnd_addr','10')]:
            def donor():
                if cell not in baseline:
                    baseline[cell] = run(fp,x,'round' if cell=='10' else 'native')
                return replay(fp,x,y,cal,baseline[cell],cell,recorder('M3_'+name))
            result['M3'][name] = stage('M3_'+name,donor)
        baseline.pop('10',None)
        if split==OOD[1]:
            baseline.clear()
        for mode in CONTROLS:
            frozen = mode==CONTROLS[-1]
            result['M4'][mode] = stage('M4_'+mode,lambda:summary(run(static if frozen else fp,x,mode,static=frozen),y,cal))
        idx = eligible(cells,cal['Q'])
        keys = [(seed,arm,i+(256 if split==OOD[1] else 0)) for i in idx]
        for mode in MODES:
            result['M5'][mode] = stage('M5_'+mode,lambda:falsify(fp,x,y,cal,idx,mode,keys))
        if split==OOD[0]:
            result['M6'] = stage('M6',lambda:probe(baseline.get('00') or run(fp,x),run(fp,x,'probe'),y,cal))
        results[split] = result
    return results
