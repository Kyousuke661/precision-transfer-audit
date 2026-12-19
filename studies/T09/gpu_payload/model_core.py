import math
import torch as t
import torch.nn.functional as F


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

def cast(w,dt,quant=False):
    return {k:(v.to(BF) if quant else v).to(dt) for k,v in w.items()}

def norm(x,g):
    a = x if x.dtype==DP else x.float()
    return (a*t.rsqrt(a.square().mean(-1,keepdim=True)+1e-6)*g.to(a.dtype)).to(x.dtype)

def grid(x):
    return x.to(BF).double()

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
