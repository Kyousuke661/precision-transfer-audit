"""Shared eager recurrence. RNG streams for data, initialization and noise stay on CPU."""
import hashlib
import itertools
import math
import torch
from torch.nn import functional as F

ARMS = ('A0_base','A1_reg','A2_norm','A3_norm_reg')
UNITS = [['seed_%04d' % (100*i+j) for j in range(1,7)] for i in (1,2)]
PERMS = list(itertools.permutations(range(3)))
TABLE = torch.tensor([[PERMS.index(tuple(a[i] for i in b)) for b in PERMS] for a in PERMS])
MODES = ('cont_offgrid_strict','opp_eqnorm','rand_eqnorm')
REASONS = ('none','mismatch_bf16_target_overflow','mismatch_not_strictly_offgrid',
           'mismatch_opp_unmatched','mismatch_single_active_coord','mismatch_orthogonal_unmatched')
DISP = ('disp_zero','disp_positive_finite','disp_nonfinite_other','disp_bf16_target_overflow')
FB = ('fb_zero','fb_positive_finite','fb_nonfinite')


def rng(*parts):
    key = hashlib.sha256('|'.join(map(str,parts)).encode()).digest()
    return torch.Generator().manual_seed(int.from_bytes(key[:8],'big') >> 1)


def truth(x):
    table = TABLE.to(x.device)
    state = torch.zeros_like(x[:,0])
    out = []
    for col in x.unbind(1):
        state = table[state,col]
        out.append(state)
    return torch.stack(out,1)


def init(seed,arm,device):
    g = rng(seed,'init')
    def sample(*shape):
        return torch.randn(*shape,generator=g,dtype=torch.float32)*.02
    w = dict(tok=sample(6,64),start=sample(64))
    for name,n,m in [('q',64,64),('k',64,64),('v',64,64),('o',64,64),
                     ('up',256,64),('down',64,256),('head',6,64)]:
        w[name],w[name+'b'] = sample(n,m),torch.zeros(n)
    if arm in ARMS[2:]:
        for key in ('nq','nkv','nmlp'):
            w[key] = torch.ones(64)
    return {k:v.to(device).requires_grad_() for k,v in w.items()}


def rope(dtype,device,static=False):
    p = torch.arange(8,dtype=torch.float64)
    theta = torch.arange(129,dtype=torch.float64)[:,None]*10000.**(-p/8)
    return tuple((a.bfloat16() if static else a).to(device,dtype) for a in (theta.cos(),theta.sin()))


def rotate(v,cs,i):
    a,b = v.reshape(len(v),4,8,2).unbind(-1)
    c,s = (z[i] for z in cs)
    return torch.stack((a*c-b*s,b*c+a*s),-1).flatten(-2)


def norm(w,key,x):
    if key not in w:
        return x
    return w[key]*(x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6))


def linear(w,key,x):
    return F.linear(x,w[key],w[key+'b'])


def update(w,z,a):
    r = z+linear(w,'o',a)
    return r+linear(w,'down',F.silu(linear(w,'up',norm(w,'nmlp',r))))


def finite(x):
    return x.isfinite().all(-1)


def norm2(x):
    return torch.linalg.vector_norm(x,dim=-1)


def read(h,l):
    top,idx = l.topk(2,dim=-1)
    return finite(h)&finite(l)&(top[...,0]>top[...,1]),idx[...,0]


def feedback(h,l,cal):
    ok,p = read(h,l)
    mu = cal['mu'][p]
    gate = ok & (norm2(h-mu)<=.45*cal['sep'])
    return torch.where(gate[:,None],h-.5*(h-mu),h)


def regularize(w,taps,g):
    z,a,h = [torch.stack(v) for v in zip(*taps)]
    with torch.no_grad():
        b = a.bfloat16().float()
        odd = torch.arange(4,device=a.device)[:,None]%2==1
        bad = odd & ~(finite(a)&finite(b))
        fallback = odd & ~bad & (norm2(b-a)==0)
        use = ~odd | fallback
        length = norm2(a)
        noise = torch.randn(a.shape,generator=g).to(a.device)
        for _ in range(4):
            invalid = ~finite(noise)|(norm2(noise)==0)
            if not invalid.any():
                break
            noise[invalid] = torch.randn((int(invalid.sum()),64),generator=g).to(a.device)
        valid = finite(a)&(length>0)&length.isfinite()&finite(noise)&(norm2(noise)>0)
        random_delta = (length/256)[...,None]*(noise/norm2(noise)[...,None])
        delta = torch.where(use[...,None],torch.where(valid[...,None],random_delta,0.),
                            torch.where(bad[...,None],0.,b-a))
        var = (h-h.mean(1,keepdim=True)).square().sum(-1).mean(1)
        scale = var/65536
        good = var.isfinite()&(scale>0)
        counts = torch.stack([bad.sum(),fallback.sum(),(use&~valid).sum(),(~good).sum()])
    alt = update(w,z.flatten(0,1),(a+delta).flatten(0,1)).reshape_as(h)
    ratio = (alt-h).square().sum(-1)/torch.where(good,scale,1.)[:,None]
    return torch.where(good[:,None],ratio.clamp_max(1e4),0.).mean(),counts,delta,var


def perturb(a,mode,keys,t):
    b = a.bfloat16().double()
    delta = b-a
    active = delta!=0
    n = active.sum(-1)
    length = norm2(delta)
    ok = finite(a)&finite(b)
    reason = torch.zeros_like(n)
    reason[finite(a)&~finite(b)] = 1
    if mode == MODES[0]:
        out = a+.75*delta
    elif mode == MODES[1]:
        out = a-delta
    else:
        # Independent streams, generated only on the actual active coordinates.
        d = torch.zeros_like(a)
        reason[ok&(n==1)] = 4
        rows = (ok&(n>=2)).nonzero().flatten().tolist()
        if rows:
            mask = active[rows].cpu()
            generators = [rng(*keys[i],t) for i in rows]
            di = delta[rows]
            accepted = torch.zeros(len(rows),dtype=torch.bool,device=a.device)
            for _ in range(5):
                e = torch.zeros(mask.shape,dtype=torch.double)
                for j,g in enumerate(generators):
                    e[j,mask[j]] = torch.randn(int(mask[j].sum()),generator=g,dtype=torch.double)
                e = e.to(a.device)
                unit = di/length[rows,None]
                e = e-(e*unit).sum(-1,keepdim=True)*unit
                valid = finite(e)&(norm2(e)>0)&~accepted
                d[rows] = torch.where(valid[:,None],e*(length[rows]/norm2(e))[:,None],d[rows])
                accepted |= valid
                if accepted.all():
                    break
        out = a+d
    out = torch.where(ok[:,None]&active,out,a)
    actual = out-a
    size = norm2(actual)
    cos = ((actual/size[:,None])*(delta/length[:,None])).sum(-1)
    rel = (size-length).abs()/length
    support = ((actual==0)|active).all(-1)&finite(out)&finite(actual)
    if mode == MODES[0]:
        strict = (out>a.minimum(b))&(out<a.maximum(b))&(out.bfloat16().double()!=out)
        match = support&(strict|~active).all(-1)
        code = 2
    elif mode == MODES[1]:
        match = support&(rel<=1e-6)&(cos<=-.9999)
        code = 3
    else:
        match = support&(rel<=1e-3)&(cos.abs()<=.05)
        code = 5
    reason[ok&(n>0)&(reason==0)&~match] = code
    return out,reason,cos,rel


def run(w,x,mode='native',cal=None,donor=None,keys=None,train=False,
        recompute=False,fixture=None,static=False):
    batch = len(x)
    cs = rope(w['tok'].dtype,x.device,static)
    history = [w['start'].expand(batch,-1)]
    cache,addresses,taps,logs,states,diag = [],[],[],[],[],[]
    def kv(m,j):
        m = norm(w,'nkv',m)
        return rotate(linear(w,'k',m),cs,j),linear(w,'v',m).reshape(batch,4,16)
    for t,col in enumerate(x.unbind(1)):
        z = F.embedding(col,w['tok'])
        if fixture == 'direct':
            z = z+history[-1]
        q = rotate(linear(w,'q',norm(w,'nq',z)),cs,t+1)
        if recompute:
            cache = [kv(m,j) for j,m in enumerate(history)]
        else:
            cache.append(kv(history[-1],t))
        k,v = [torch.stack(group,2) for group in zip(*cache)]
        scores = (k*q.unsqueeze(2)).sum(-1)/4
        used = scores.bfloat16().to(scores.dtype) if mode=='qk_scores_bf16' else scores
        addr = used.softmax(-1) if donor is None else donor[t]
        if fixture=='recent' and donor is None:
            addr = torch.zeros_like(addr)
            addr[:,:,-1] = 1
        a = (addr.unsqueeze(-1)*v).sum(2).flatten(1)
        written = a
        if mode=='round' or (mode=='probe' and t==23):
            written = a.bfloat16().to(a.dtype)
        elif mode=='zero_attn_ablation':
            written = torch.zeros_like(a)
        elif mode in MODES:
            written,reason,cos,rel = perturb(a,mode,keys,t)
        raw = update(w,z,written)
        log = linear(w,'head',raw)
        h = raw
        if cal is not None and cal['usable']:
            h = feedback(raw,log,cal)
            log = linear(w,'head',h)
        history.append(h)
        logs.append(log)
        if train:
            if t in (5,10,15,20):
                taps.append((z,a,raw))
            continue
        states.append(h)
        addresses.append(addr)
        src,dst = (scores.flatten(1),used.flatten(1)) if mode=='qk_scores_bf16' else (a,written)
        ov = finite(src)&~finite(dst)
        if mode in MODES:
            ov = reason==1
        fields = dict(d=norm2(dst.double()-src.double()),fb=norm2(h.double()-raw.double()),
                      ov=ov,peak=a.abs().amax(-1),post=written.abs().amax(-1),
                      nf=~finite(a)|~finite(written)|~finite(h)|~finite(log))
        if mode in MODES:
            fields.update(reason=reason,cos=cos,rel=rel)
        diag.append(fields)
    logits = torch.stack(logs,1)
    if train:
        return logits,taps
    return dict(h=torch.stack(states,1),l=logits,addr=addresses,
                **{key:torch.stack([row[key] for row in diag],1) for key in diag[0]})
