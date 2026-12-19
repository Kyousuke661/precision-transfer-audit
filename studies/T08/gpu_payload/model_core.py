import math
import torch as t
import torch.nn.functional as F
from data_gen import truth

BF,FP,DP = t.bfloat16,t.float32,t.float64
BASES = ('bf16_q','fp32_q','fp64_q','fp32_m','fp64_m')

def configure():
    t.use_deterministic_algorithms(True)
    t.backends.cuda.matmul.allow_tf32 = False
    t.backends.cudnn.allow_tf32 = False
    t.backends.cudnn.benchmark = False
    guard()

def guard():
    if (not t.are_deterministic_algorithms_enabled() or t.is_deterministic_algorithms_warn_only_enabled()
        or t.backends.cuda.matmul.allow_tf32 or t.backends.cudnn.allow_tf32 or t.is_autocast_enabled()):
        raise RuntimeError('ABORT_DETERMINISM_VIOLATION')

def init(seed,device):
    g = t.Generator().manual_seed(seed)
    def normal(i,j,s=None):
        return t.randn(i,j,generator=g,dtype=FP)*(s if s else i**-.5)
    w = dict(e=normal(7,64,.02),q=normal(64,64),k=normal(64,64),v=normal(64,64),
             o=normal(64,64,1/64),w1=normal(64,128),w2=normal(128,64,8192**-.5),
             head=normal(64,6),b1=t.zeros(128),b2=t.zeros(64),b=t.zeros(6),
             g1=t.ones(64),g2=t.ones(64),alpha=t.tensor([2.,1.,.5,.25]).expm1().log())
    return {k:t.nn.Parameter(v.to(device)) for k,v in w.items()}

def cast(w,dt,quant=False):
    return {k:(v.to(BF) if quant else v).to(dt) for k,v in w.items()}

def norm(x,g):
    a = x if x.dtype==DP else x.float()
    return (a*t.rsqrt(a.square().mean(-1,keepdim=True)+1e-6)*g.to(a.dtype)).to(x.dtype)

def grid(x):
    return x.to(BF).double()

def inputs(x,device):
    return t.as_tensor(x,device=device,dtype=t.long),t.as_tensor(truth(x),device=device)

class Loop:
    def __init__(self,w,x,match=False,qk=False,hgrid=False):
        self.w,self.match,self.qk,self.hgrid = w,match,qk,hgrid
        self.e = F.embedding(F.pad(x,(1,0),value=6),w['e'])
        self.dt = self.e.dtype
        self.acc = DP if self.dt==DP else FP
        p = t.arange(x.shape[1]+1,device=x.device)
        dist = p[:,None]-p[None,:]
        self.mask = (dist<=0)&(p[:,None]!=0) | ((p[:,None]==0)&(p[None,:]!=0))
        self.bias = F.softplus(w['alpha'].to(self.acc))[:,None,None]*dist.to(self.acc)
        self.wo = w['o'].double() if match else w['o']

    def start(self,h,address=None):
        w = self.w
        z = norm(h+self.e,w['g1'])
        def heads(key):
            return (z@w[key]).view(*z.shape[:2],4,16).transpose(1,2)
        if address is None:
            s = (heads('q')@heads('k').transpose(-1,-2))/4
            if self.qk:
                s = grid(s)
            address = (s.to(self.acc)-self.bias).masked_fill(self.mask,-math.inf).softmax(-1).to(self.dt)
        v = heads('v')
        a = address.to(self.dt)
        y = a.double()@v.double() if self.match else a@v
        return a,y

    def finish(self,h,y):
        w = self.w
        o = (y.transpose(1,2).reshape_as(h)@self.wo).to(self.dt)
        r = h+o
        z = norm(r+self.e,w['g2'])
        out = r+(F.gelu(z@w['w1']+w['b1'],approximate='none')@w['w2']+w['b2'])
        return o,grid(out) if self.hgrid else out

    def read(self,h):
        return h[:,1:]@self.w['head']+self.w['b']

    def run(self,T,on=(),donor=None,trace=False,control=None,train=False):
        h = t.zeros_like(self.e)
        history,peaks = [],[]
        for k in range(1,T+1):
            a,u = self.start(h,None if donor is None else donor[k-1][0])
            if control is not None:
                y,o,h = control(self,k,h,u)
            else:
                y = grid(u) if k in on else u
                o,h = self.finish(h,y)
            if trace:
                history.append((a,y,o,h))
            if not train:
                peaks.append(h.double().norm(dim=-1).amax(1))
        logits = self.read(h)
        if train:
            return logits
        return dict(h=h[:,1:].double(),peak=t.stack(peaks,1).amax(1),logits=logits,steps=history)

def backward(w,arm,tokens,target,T):
    logits = Loop(cast(w,BF if arm=='A3' else FP),tokens).run(T,train=True)
    loss = F.nll_loss(logits.float().log_softmax(-1).flatten(0,1),target.flatten())
    loss.backward()
    return loss.detach()


class LaunchCache:
    """Record explicit eager kernels. No fusion, compilation or optimizer capture.

    One cache per arm. Each replay reads only external inputs and live FP32
    parameters. Intermediates are dead before another shape launches. The
    shared pool never carries state between graphs. Clip and AdamW consume
    the current gradients immediately, outside capture, on the same stream.
    """
    def __init__(self,w,arm):
        self.w,self.arm = w,arm
        self.pool = t.cuda.graph_pool_handle()
        self.stream = t.cuda.Stream()
        self.entries = {}

    def __call__(self,tokens,target,T):
        key = (tuple(tokens.shape),T)
        if key not in self.entries:
            x,y = tokens.clone(),target.clone()
            self.stream.wait_stream(t.cuda.current_stream())
            with t.cuda.stream(self.stream):
                backward(self.w,self.arm,x,y,T)
            t.cuda.current_stream().wait_stream(self.stream)
            for p in self.w.values():
                p.grad = None
            graph = t.cuda.CUDAGraph()
            with t.cuda.graph(graph,pool=self.pool,stream=self.stream):
                loss = backward(self.w,self.arm,x,y,T)
            self.entries[key] = graph,x,y,loss,[p.grad for p in self.w.values()]
        graph,x,y,loss,grads = self.entries[key]
        x.copy_(tokens)
        y.copy_(target)
        graph.replay()
        for p,g in zip(self.w.values(),grads):
            p.grad = g
        return loss


def train_step(w,opt,arm,x,T,step,cache=None):
    guard()
    lr = .003*step/200 if step<=200 else .0003+.00135*(1+math.cos(math.pi*(step-200)/2800))
    opt.param_groups[0]['lr'] = lr
    opt.zero_grad(set_to_none=True)
    tokens,target = inputs(x,w['e'].device)
    loss = backward(w,arm,tokens,target,T) if cache is None else cache(tokens,target,T)
    gn = t.nn.utils.clip_grad_norm_(list(w.values()),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return t.stack([loss.detach(),gn])

def correct(out,target):
    z = out['logits']
    finite = z.isfinite().all(-1)
    zero = (z==0).all(-1)
    top = z==z.amax(-1,keepdim=True)
    tie = top.sum(-1)>1
    good = finite & ~zero & ~tie & top.gather(-1,target.unsqueeze(-1)).squeeze(-1)
    return dict(S=good.all(1),S_term=good[:,-1],zero=zero.any(1),tie=tie.any(1),
                nonfinite=(~finite).any(1),h_nf=~out['peak'].isfinite())

def calibrate(out,target):
    ok = correct(out,target)['S']
    n = int(ok.sum())
    info = dict(n=n,learned=n>=.9*len(ok),calib_ok=False)
    def fail(reason):
        return dict(info,reason=reason)
    if not info['learned']:
        return fail('empty' if not n else 'not_learned')
    h,y,peak = out['h'][ok],target[ok],out['peak'][ok]
    length = h.norm(dim=-1)
    if not (length.isfinite().all() and peak.isfinite().all() and length.min()>=1e-6):
        return fail('invalid_norm')
    groups = [y==i for i in range(6)]
    info.update(counts=[int(m.sum()) for m in groups],sequences=[int(m.any(1).sum()) for m in groups])
    if min(info['counts'])<200 or min(info['sequences'])<20:
        return fail('coverage')
    unit = h/length.unsqueeze(-1)
    e = t.stack([h[m].mean(0) for m in groups])
    u = t.stack([unit[m].mean(0) for m in groups])
    if not (u.norm(dim=-1)>=.2).all():
        return fail('weak_direction')
    a = u/u.norm(dim=-1,keepdim=True)
    pairs = t.triu_indices(6,6,1,device=h.device)
    i,j = pairs
    if ((e[i]-e[j]).norm(dim=-1).min()<1e-3 or (1-(a[i]*a[j]).sum(-1)).min()<1e-3):
        return fail('class_separation')
    def radius(d):
        return 1.5*d.sort().values[math.ceil(.99*(len(d)-1))]
    ra = t.stack([radius((1-(unit[m]*a[i]).sum(-1)).clamp(0,2)) for i,m in enumerate(groups)])
    re = t.stack([radius((h[m]-e[i]).norm(dim=-1)) for i,m in enumerate(groups)])
    return dict(info,calib_ok=True,M=float(peak.max()),m=float(length.min()),ang=a.tolist(),
                euc=e.tolist(),ra=ra.clamp_max(2).tolist(),re=re.tolist())

def score(out,target,band):
    rows = correct(out,target)
    if band['calib_ok']:
        h = out['h']
        n = h.norm(dim=-1)
        safe = n.isfinite() & (n>0)
        unit = h/t.where(safe,n,t.ones_like(n)).unsqueeze(-1)
        def get(name):
            return t.tensor(band[name],device=h.device,dtype=DP)
        def inside(d,r):
            true = d.gather(-1,target.unsqueeze(-1)).squeeze(-1)
            return (safe & (true<=get(r)[target]) & (true==d.amin(-1))
                    & ((d==true.unsqueeze(-1)).sum(-1)==1)).all(1)
        ang = inside((1-(unit.unsqueeze(-2)*get('ang')).sum(-1)).clamp(0,2),'ra')
        euc = inside((h.unsqueeze(-2)-get('euc')).norm(dim=-1),'re')
        bn = ~rows['h_nf'] & (out['peak']<=3*band['M']) & (n.amin(1)>=.1*band['m'])
        rows.update(B_norm=bn,B_ang=ang,B_euc=euc,B_full=bn&ang,SB_full=rows['S']&bn&ang,
                    SB_euc=rows['S']&bn&euc,ang_only_norm_overflow=ang&(out['peak']>3*band['M']))
    result = [dict(zip(rows,values)) for values in t.stack(list(rows.values()),1).tolist()]
    for row in result:
        if not band['calib_ok']:
            row.update(dict.fromkeys(('B_norm','B_ang','B_euc','B_full','SB_full','SB_euc','ang_only_norm_overflow')))
        row['state'] = ('fail_nonfinite' if row['nonfinite'] or row['h_nf'] else
                        'fail_finite' if not row['S'] else 'SB_ok' if row['SB_full'] else
                        'S_only_oob' if band['calib_ok'] else 'S_uncalibrated')
    return result
