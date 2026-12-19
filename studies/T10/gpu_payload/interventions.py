"""Prediction only. Site codes follow SITE in order. BOS participates in every write."""
import numpy as np
import torch as t
from inputs import rng,require
from decoder import BF,FP,DP,cast,forward

N,E,P,B,M,I,H,D,O,F,C=ARMS=(
    'B_bf16_native','B_bf16_exp','B_fp32_q','B_fp64_q','B_fp64_master',
    'I_av_bf16','I_av_orth_free','F_av_dir','F_av_opp','F_av_orth','C_route_donor')
A='A_same_pred_audit'
PRIMARY=(N,B,I)
MODES={I:'dir',H:'free_orth',D:'dir',O:'opp',F:'fixed_orth'}
SITE=('missing_record','pre_nonfinite','target_overflow','no_perturbation_passthrough',
      'construction_error','matched_writeback','applied_writeback_degeneration','writeback_apply_error')
OK,ZERO,PRE,NF,DEG,TARGET,UNAVAILABLE=STATES=(
    'identifiable_matched','no_active_writeback','shared_pre_writeback_nonfinite',
    'nonfinite_after_writeback','unidentifiable_degenerate_perturbation',
    'unidentifiable_target_overflow','unidentifiable_donor_unavailable')

def different(a,b):
    return (a.contiguous().view(t.int64)!=b.contiguous().view(t.int64)).flatten(1).any(1)

def finite(x):
    return x.isfinite().flatten(1).all(1)

def unit(x):
    size=t.linalg.vector_norm(x,dim=-1,keepdim=True)
    return size,x/t.where(size>0,size,1.)

def orth(delta,noise):
    length,u=unit(delta)
    def reject(x):
        return x-(x*u).sum(-1,keepdim=True)*u
    size,v=unit(reject(noise))
    fallback=t.nn.functional.one_hot(delta.abs().argmin(-1),128).to(DP)
    return length*t.where(size<1e-12,unit(reject(fallback))[1],v)

def audit(z,mode,noise=None,proposal=None,applied=None):
    target=z.to(BF).double()
    pre=z.isfinite().all(-1)
    good=target.isfinite().all(-1)
    delta=target-z
    size,u=unit(delta)
    active=size.squeeze(-1)>0
    if proposal is None:
        proposal=delta if mode=='dir' else -delta if mode=='opp' else orth(delta,noise)
    if applied is None:
        applied=t.where(active[...,None],target if mode=='dir' else z+proposal,z)
    expected={'dir':1.,'opp':-1.}.get(mode,0.)
    def check(w,tol):
        mag,v=unit(w)
        return ((mag/size-1).abs().squeeze(-1)<=tol)&(((u*v).sum(-1)-expected).abs()<=tol)&w.isfinite().all(-1)
    maximum=z.abs().amax(-1)
    ulp=t.nextafter(maximum,t.full_like(maximum,float('inf')))-maximum
    same=(applied.contiguous().view(t.int64)==z.contiguous().view(t.int64)).all(-1)
    result=t.where(ulp>1e-13*size.squeeze(-1),6,7)
    result=t.where(check(applied-z,1e-11),5,result)
    result=t.where(~check(proposal,1e-12),4,result)
    result=t.where(~active,t.where(same,3,7),result)
    return applied,t.where(~pre,1,t.where(~good,2,result))

def noise_for(keys,mode,l,z):
    return t.from_numpy(np.stack([np.random.Generator(rng(
        'T10_ORTH_V1:%s:%s:%d'%(k,mode,l))).standard_normal(tuple(z.shape[1:])) for k in keys])).to(z.device)

def strings(x):
    return [''.join(map(str,row)) for row in x.long().cpu().tolist()]

class Hook:
    def __init__(self,arm,keys,base=None,donor=None):
        self.arm,self.keys,self.base,self.donor=arm,keys,base,donor
        self.routes=[]
        self.sites={}
        self.route=[]
        self.pre=[]
        self.available=[]

    def address(self,l,a,v):
        used=a
        if self.arm in (D,O,F):
            used=self.base.routes[l]
        if self.arm==C:
            b=self.base.routes[l]
            d=self.donor.routes[l]
            shift,replace=different(d,b),different(d,a)
            if l==0:
                require(not (shift|replace).any().item(),'layer zero mismatch')
            self.route.append(t.stack([shift,replace,(~shift)&replace&(l>=2)],1))
            self.available.append(finite(d))
            used=t.where(replace[:,None,None,None],d,a)
        self.pre.append(finite(v)&finite(used))
        self.routes.append(used)
        return used

    def write(self,l,z):
        self.pre[-1]&=finite(z)
        modes=('dir','opp','fixed_orth','free_orth') if self.arm==B else (
            [MODES[self.arm]] if self.arm in MODES else [])
        y=z
        for mode in modes:
            noise=noise_for(self.keys,mode,l,z) if mode.endswith('orth') else None
            y,site=audit(z,mode,noise)
            self.sites.setdefault(mode,[]).append(site)
        return z if self.arm==B else y

    def details(self):
        out={'pre':strings(t.stack(self.pre,1))}
        if self.route:
            out['available']=strings(t.stack(self.available,1))
            out['route']=[strings(x) for x in t.stack(self.route,2).unbind(1)]
        if self.sites:
            out['sites']={k:strings(t.cat(v,1)) for k,v in self.sites.items()}
        return out

def classify(c,rec,j,width):
    active=deg=overflow=False
    status=None
    for l,good in enumerate(rec['pre'][j]):
        if c==C and rec['available'][j][l]=='0':
            return UNAVAILABLE,overflow
        if good=='0':
            status=NF if active else PRE
            break
        if c==C:
            active |= rec['route'][1][j][l]=='1'
            continue
        s=rec['sites'][MODES[c]][j][l*width:(l+1)*width]
        if '2' in s:
            if c not in (I,D):
                return TARGET,overflow
            overflow=True
            status=NF
            break
        active |= '5' in s or '6' in s
        deg |= '6' in s
    if not status and 'X' in rec['pred'][j]:
        status=NF if active else PRE
    return status or (DEG if deg else OK if active else ZERO),overflow

def pack(logits):
    best=logits.amax(-1,keepdim=True)
    unique=(logits==best).sum(-1)==1
    ids=t.where(logits.isfinite().all(-1),t.where(unique,logits.argmax(-1),6),7)
    return [s.translate(str.maketrans('67','TX')) for s in strings(ids)]

@t.no_grad()
def predict(w,x,keys):
    q=cast(w,BF)
    double=cast(q,DP)
    out={}
    base=Hook(B,keys)
    donor=Hook(I,keys)
    for c in (B,I,N,E,P,M,H,D,O,F,C):
        weights=q if c in (N,E) else cast(q,FP) if c==P else cast(w,DP) if c==M else double
        hook=base if c==B else donor if c==I else Hook(c,keys,base,donor) if c in ARMS[5:] else None
        logits=forward(weights,x,hook,c==E)
        rec=out[c]=dict(pred=pack(logits))
        if c==B:
            out[A]=base.details()
        if c in ARMS[:5]:
            rec['state']=['baseline_nonfinite' if 'X' in s else 'baseline_finite' for s in rec['pred']]
        else:
            rec.update(hook.details())
            states=[classify(c,rec,j,x.size(1)) for j in range(len(keys))]
            rec['state']=[s for s,_ in states]
            rec['real_bf16_overflow']=[o for _,o in states]
            for j,s in enumerate(rec['state']):
                if s in (TARGET,UNAVAILABLE):
                    rec['pred'][j]=None
    return out
