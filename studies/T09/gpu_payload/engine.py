"""One time slice at a time. No supervision or scoring in this module."""
import math
import numpy as np
import torch as t
import torch.nn.functional as F
from inputs import sha, require
from model_core import BF,FP,DP,Loop,cast,norm,grid

N,E,P,B,M,I,Q,R,C,S,W,O0,O1,O2,V,A = CONDITIONS = (
    'B_bf16_native','B_bf16_exp','B_fp32_q','B_fp64_q','B_fp64_master',
    'I_av_bf16','C_qk_bf16','C_res_bf16','C_route_av_donor_no_av',
    'F_av_sust','F_av_once','F_ortho_sust_r0','F_ortho_sust_r1','F_ortho_sust_r2',
    'F_opp_sust','A_same_pred_audit')
MATCH=(O0,O1,O2,V)
STATES=('identifiable_matched','shared_pre_writeback_nonfinite','no_active_writeback_shared',
        'nonfinite_after_matched_writeback','unidentifiable_donor_address_unavailable',
        'unidentifiable_schedule_unavailable','unidentifiable_construction_failed',
        'unidentifiable_target_overflow','unidentifiable_writeback_mismatch')
OK,PRE,ZERO,NF,DONOR,SCHEDULE,BUILD,TARGET,MISMATCH=range(9)

def finite(x):
    return x.isfinite().flatten(1).all(1)

def first(state,*events):
    for mask,value in events:
        state=t.where((state==OK)&mask,value,state)
    return state

def priority(state,recipient,address,aggregate,schedule):
    return first(state,(~recipient,NF),(~address,DONOR),(~aggregate,NF),(~schedule,SCHEDULE))

def generator(key):
    return np.random.PCG64(int(sha(key.encode()),16))

def normal(raw,d):
    u=((raw>>11).astype(np.float64)+1.)*2.**-53
    radius=np.sqrt(-2*np.log(u[...,::2]))
    theta=2*np.pi*u[...,1::2]
    out=np.empty_like(u)
    out[...,::2]=radius*np.cos(theta)
    out[...,1::2]=radius*np.sin(theta)
    return out[...,:d]

class Noise:
    def __init__(self,keys):
        self.keys=keys
        self.bg=[generator('T09_ORTHO_V3|'+k) for k in keys]

    def step(self,live,L,d,device):
        even=d+d%2
        raw=np.zeros((len(live),L,even),np.uint64)
        for j,(active,bg) in enumerate(zip(live,self.bg)):
            if active:
                raw[j]=bg.random_raw((L,even))
            else:
                bg.advance(L*even)
        return t.from_numpy(normal(raw,d)).to(device)

def unit(delta):
    length=delta.norm(dim=-1,keepdim=True)
    return length,delta/t.where(length>0,length,1.)

def proposal(delta,z,keys,step):
    if z is None:
        return -delta
    d=delta.size(-1)
    assert d>=3
    length,u=unit(delta)
    perp=z-(z*u).sum(-1,keepdim=True)*u
    size,direction=unit(perp)
    small=(size.squeeze(-1)<1e-12)&(length.squeeze(-1)>0)
    if small.any():
        for j,p in small.nonzero().tolist():
            direction[j,p]=math.nan
            for attempt in range(1,8):
                key='T09_ORTHO_V3_FB|%s|%d|%d|%d'%(keys[j],step,p,attempt)
                v=t.from_numpy(normal(generator(key).random_raw(d+d%2),d)).to(delta.device)
                q=v-v.dot(u[j,p])*u[j,p]
                if q.norm()>=1e-12:
                    direction[j,p]=q/q.norm()
                    break
    return direction*length

def measure(a,delta,shift,mode):
    size,u=unit(delta)
    on=size.squeeze(-1)>0
    y=t.where(on[...,None],a+shift,a)
    actual=y-a
    mag,v=unit(actual)
    err=t.where(on,(mag/size).squeeze(-1).sub(1).abs(),0.)
    cosine=(u*v).sum(-1)
    worst=t.where(on,cosine.abs() if mode=='orth' else cosine if mode=='opp' else -cosine,-2.)
    bad=(on & ((mag.squeeze(-1)==0)|~mag.squeeze(-1).isfinite()|~err.isfinite()|
              (err>1e-4)|~worst.isfinite()|(worst>(1e-4 if mode=='orth' else -1+1e-4)))).any(1)
    return y,(~finite(t.where(on[...,None],shift,0.)),~finite(y),bad),on.sum(1),err.amax(1),worst.amax(1)

def write(state,a,delta,shift,mode):
    y,(b,o,m),count,err,cos=measure(a,delta,shift,mode)
    return first(state,(b,BUILD),(o,TARGET),(m,MISMATCH)),y,count,err,cos

class Explicit(Loop):
    def start(self,h,address=None):
        w=self.w
        z=norm((h+self.e).to(BF),w['g1'])
        def head(k):
            return (z@w[k]).to(BF).reshape(*z.shape[:2],4,16).transpose(1,2)
        scores=((head('q')@head('k').transpose(-1,-2)).to(BF)/4).to(BF)
        a=(scores.float()-self.bias).masked_fill(self.mask,-math.inf).softmax(-1).to(BF)
        return a,(a@head('v')).to(BF)

    def finish(self,h,y):
        w=self.w
        o=(y.transpose(1,2).reshape_as(h)@w['o']).to(BF)
        r=(h+o).to(BF)
        z=norm((r+self.e).to(BF),w['g2'])
        f=F.gelu(((z@w['w1']).to(BF)+w['b1']).to(BF),approximate='none')
        return o,(r+((f@w['w2']).to(BF)+w['b2']).to(BF)).to(BF)

def address_value(loop,h,address):
    z=norm(h+loop.e,loop.w['g1'])
    v=(z@loop.w['v']).view(*z.shape[:2],4,16).transpose(1,2)
    a=(address@v).transpose(1,2).reshape_as(h)
    return finite(h)&finite(v),a

def finish(loop,h,a):
    return loop.finish(h,a.view(*h.shape[:2],4,16).transpose(1,2))[1]

def pack(logits):
    return dict(pred=logits.argmax(-1).tolist(),finite=logits.isfinite().all(-1).tolist(),
                unique=((logits==logits.amax(-1,keepdim=True)).sum(-1)==1).tolist())

def record(stats,mask,count,err,cos):
    stats[0]+=mask*count
    stats[1]=t.maximum(stats[1],t.where(mask,err.nan_to_num(0.,0.,0.),0.))
    stats[2]=t.maximum(stats[2],t.where(mask,cos.nan_to_num(-2.,-2.,-2.),-2.))

def details(stats):
    return dict(active=stats[0].tolist(),max_ratio_error=stats[1].tolist(),
                worst_cosine=stats[2].tolist())

@t.no_grad()
def predict(w,x,identity,offset):
    n,T=x.shape
    device=x.device
    loops={c:(Explicit if c==E else Loop)(cast(w,BF if c in (N,E) else FP if c==P else DP,c!=M),
             x,qk=c==Q,hgrid=c==R) for c in CONDITIONS[:8]}
    h={c:t.zeros_like(loops.get(c,loops[B]).e) for c in CONDITIONS[:-1]}
    def vec(value):
        return t.full((n,),value,device=device)
    def stats():
        return [vec(0),vec(0).double(),vec(-2).double()]
    state={c:vec(OK) for c in h}
    terminal={c:vec(-1) for c in h}
    div={c:vec(-1) for c in h}
    overflow={c:vec(False) for c in h}
    log={c:stats() for c in h}
    audit={c:stats() for c in (S,)+MATCH}
    failed={c:vec(0) for c in audit}
    skipped=vec(0)
    start=vec(-1)
    noises={c:Noise(['%s|%d|%d'%(identity,offset+j,r) for j in range(n)]) for r,c in enumerate(MATCH[:3])}
    for step in range(T):
        addresses={}
        prior=state.copy()
        for c in (B,I,N,E,P,M,Q,R):
            loop=loops[c]
            addr,y=loop.start(h[c])
            good=finite(h[c])&finite(addr)&finite(y)
            if c in (B,I):
                addresses[c]=addr
            if c==B:
                base=y.transpose(1,2).reshape_as(h[c])
                shift=grid(base)-base
                begins=(start<0)&(state[B]==OK)&good&(shift!=0).flatten(1).any(1)
                start=t.where(begins,step,start)
                audit_ok=good&(state[B]==OK)&finite(shift)
                skipped+=(~audit_ok).long()
                ref=t.where(audit_ok[:,None,None],shift,0.)
            if c==I:
                rounded=grid(y)
                overflow[c]|=(state[c]==OK)&good&~finite(rounded)
                y=rounded
            h[c]=loop.finish(h[c],y)[1]
            state[c]=first(state[c],(~(good&finite(h[c])&finite(y)),NF))
        pre=start<0
        for c in (C,S,W)+MATCH:
            addr=addresses[I if c==C else B]
            rec,a=address_value(loops[B],h[c],addr)
            st=state[c]
            if c!=C:
                st=first(st,(pre&(state[B]!=OK),PRE))
            st=priority(st,rec,finite(addr),finite(a),available if c in MATCH else vec(True))
            if c in (S,W):
                act=(st==OK)&(~pre if c==S else start==step)
                rounded=grid(a)
                over=act&~finite(rounded)
                overflow[c]|=over
                st=first(st,(over,NF))
                if c==S:
                    available=st==OK
                    delta=t.where((act&available)[:,None,None],rounded-a,0.)
                else:
                    require(t.equal(rounded[begins].view(t.int64),initial[begins].view(t.int64)),'first shared write')
                if c==S:
                    initial=rounded
                log[c][0]+=((rounded!=a).any(-1).sum(1)*(act&~over))
                a=t.where(act[:,None,None],rounded,a)
            if c in MATCH:
                mode='opp' if c==V else 'orth'
                noise=noises.get(c)
                z=None
                if noise:
                    live=((delta!=0)|(ref!=0)).flatten(1).any(1).tolist()
                    z=noise.step(live,a.size(1),a.size(2),device)
                keys=noise.keys if noise else None
                perturb=proposal(delta,z,keys,step)
                before=st==OK
                st,a,count,err,cos=write(st,a,delta,perturb,mode)
                record(log[c],before,count,err,cos)
                audit_shift=proposal(ref,z,keys,step)
                status,_,count,err,cos=write(vec(OK),base,ref,audit_shift,mode)
                failed[c]+=audit_ok&(status!=OK)
                record(audit[c],audit_ok,count,err,cos)
            if c==S:
                status,_,count,err,cos=write(vec(OK),base,ref,ref,'direct')
                failed[c]+=audit_ok&(status!=OK)
                record(audit[c],audit_ok,count,err,cos)
            h[c]=finish(loops[B],h[c],a)
            state[c]=first(st,(~finite(h[c]),NF))
        for c in (B,)+tuple(k for k in h if k!=B):
            logits=loops.get(c,loops[B]).read(h[c])
            ids=logits.argmax(-1)
            if c==B:
                baseline=ids
            div[c]=t.where((div[c]<0)&(ids!=baseline).any(1),step,div[c])
            if step==T-1:
                if c in (S,W)+MATCH:
                    state[c]=first(state[c],(pre&~finite(logits),PRE))
                state[c]=first(state[c],(~finite(logits),NF))
        for c in h:
            terminal[c]=t.where((prior[c]==OK)&(state[c]!=OK),step,terminal[c])
    out={}
    for c in h:
        if c in (S,W)+MATCH:
            state[c]=first(state[c],(start<0,ZERO))
        out[c]=dict(pack(loops.get(c,loops[B]).read(h[c])),state=state[c].tolist(),
                    terminal_step=terminal[c].tolist(),first_div=div[c].tolist(),t_star=start.tolist(),real_bf16_overflow=overflow[c].tolist(),
                    **details(log[c]))
    # -2 is the no-active-position sentinel. For the directed audit,
    # convert the largest negative cosine back to the smallest cosine.
    audit[S][2]=t.where(audit[S][2]==-2,-2.,-audit[S][2])
    out[A]=dict(skipped=skipped.tolist(),checks={c:dict(details(audit[c]),failed=failed[c].tolist()) for c in audit})
    return out
