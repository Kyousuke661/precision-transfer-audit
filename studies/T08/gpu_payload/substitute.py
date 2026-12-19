import hashlib
import math
import numpy as np
import torch as t
from model_core import grid,score
from rules import substitution

MODES = ('cont_offgrid_rep_075','cont_offgrid_rep_099','opp_eqnorm','rand_eqnorm')
STATUS = ('active','step_zero_disp','step_target_overflow','step_unsplit_coord',
          'step_support_lt_2','step_ortho_fail','step_norm_cos_mismatch','nonfinite_input')

def changed(x,y):
    return ((x!=y)&~(x.isnan()&y.isnan())).flatten(1).any(1)

def perturb(u,mode,noise=None):
    u = u.flatten(1)
    g = grid(u)
    d = g-u
    mask = d!=0
    count = mask.sum(1)
    dn = d.norm(dim=1)
    code = t.zeros_like(count)
    alpha = 1.
    if mode in MODES[:2]:
        alpha = .75 if mode==MODES[0] else .99
        c = u+alpha*d
        split = (c>t.minimum(u,g)) & (c<t.maximum(u,g)) & (grid(c)!=c)
        code = code.masked_fill((mask&~split).any(1),3)
        c = t.where(split,c,u)
    elif mode==MODES[2]:
        c = u-d
    else:
        r = noise.masked_fill(~mask,0.)
        direction = d/dn[:,None]
        r = r-(r*direction).sum(1,keepdim=True)*direction
        rn = r.norm(dim=1)
        code = code.masked_fill(~rn.isfinite()|(rn==0),5).masked_fill(count<2,4)
        c = t.where((code==0)[:,None],u+r*(dn/rn)[:,None],u)
    delta = c-u
    actual = delta.norm(dim=1)
    cosine = ((delta/actual[:,None])*(d/dn[:,None])).sum(1)
    ok = ((actual/(dn*alpha)-1).abs()<=(1e-3 if alpha<1 else 1e-4))
    ok &= cosine>=.9999 if alpha<1 else cosine<=-.9999 if mode==MODES[2] else cosine.abs()<=.001
    code = code.masked_fill((code==0)&~ok,6).masked_fill(count==0,1)
    code = code.masked_fill(~g.isfinite().all(1),2).masked_fill(~u.isfinite().all(1),7)
    return c,code,dn,actual,cosine

class Control:
    def __init__(self,mode,ids,band):
        self.mode,self.ids,self.band = mode,ids,band
        self.events = []
        self.stopped = None

    def __call__(self,loop,k,h,u):
        noise = None
        if self.mode==MODES[3]:
            def direction(key):
                seed = int.from_bytes(hashlib.sha256(('%s/%d'%(key,k)).encode()).digest(),'big')
                return np.random.Generator(np.random.PCG64(seed)).standard_normal(u[0].numel())
            noise = t.as_tensor(np.stack([direction(key) for key in self.ids]),device=u.device)
        c,code,dn,actual,cos = perturb(u,self.mode,noise)
        stop = (code==2)|(code==7)
        self.stopped = stop if self.stopped is None else self.stopped|stop
        y = t.where(self.stopped[:,None],u.flatten(1),c).view_as(u)
        o,hc = loop.finish(h,y)
        oo,ho = loop.finish(h,u)
        og,hg = loop.finish(h,grid(u))
        overflow = hc.double().norm(dim=-1).amax(1)>3*self.band['M']
        self.events.append(t.stack([code,dn,actual,cos,changed(hc,ho),changed(hc,hg),
                                    changed(o,oo),changed(o,og),overflow],1))
        return y,o,hc

    def summarize(self,read):
        result = []
        for steps,row in zip(t.stack(self.events,1).tolist(),read):
            active,log = [],[]
            nf = ovf = first = None
            exceeded = False
            for k,(code,dn,d,cos,a,b,oa,ob,over) in enumerate(steps,1):
                code = int(code)
                if code==7:
                    nf = k
                    break
                if code==2:
                    ovf = k
                if code>1 and first is None:
                    first = STATUS[code]
                flags = None
                if code==0:
                    active.append((bool(a),bool(b)))
                    flags = [bool(a),bool(b),bool(oa),bool(ob)]
                log.append([code,*[v if math.isfinite(v) else None for v in (dn,d,cos)],flags])
                if ovf:
                    break
                exceeded |= bool(over)
            outcome = substitution(len(log),first,active,bool(nf or row['h_nf'] or row['nonfinite']),row)
            result.append(dict(outcome,steps=log,k_nf_in=nf,k_ovf=ovf,first_mismatch=first,
                               prior_overflow=exceeded if ovf else None,diagnostic_only=bool(nf or ovf),read=row))
        return result
