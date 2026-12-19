import math
import numpy as np
import torch as t
import torch.nn.functional as F
from inputs import rng, sha, require

BF,FP,DP=t.bfloat16,t.float32,t.float64

def initial(seed):
    shapes={'W_emb':(7,128),'head.weight':(6,128),'head.bias':(6,),
            'final.scale':(128,),'final.bias':(128,)}
    for l in range(6):
        pre='layers.%d.'%l
        shapes[pre+'distance']=(4,25)
        for name in ('ln1','ln2'):
            for k in ('scale','bias'):
                shapes[pre+name+'.'+k]=(128,)
        for k in ('Q','K','V','O','W1','W2'):
            out=512 if k=='W1' else 128
            shapes[pre+k+'.weight']=(out,512 if k=='W2' else 128)
            shapes[pre+k+'.bias']=(out,)
    g=np.random.Generator(rng('T10_INIT_V1:'+seed))
    w={}
    for k,s in sorted(shapes.items()):
        if k.endswith('scale'):
            a=np.ones(s,np.float32)
        elif k.endswith(('bias','distance')):
            a=np.zeros(s,np.float32)
        else:
            a=g.normal(0,.02,s).astype(np.float32)
            if k.endswith(('.O.weight','.W2.weight')):
                a*=1/math.sqrt(12)
        w[k]=t.from_numpy(a)
    require(sum(v.numel() for v in w.values())==1192158)
    return w

def digest(w):
    return sha(b''.join(k.encode()+v.detach().cpu().contiguous().numpy().tobytes() for k,v in sorted(w.items())))

def cast(w,dtype):
    return {k:v.to(dtype) for k,v in w.items()}

def forward(w,x,hook=None,explicit=False,depth=6):
    dt=w['W_emb'].dtype
    def boundary(a):
        return a.to(BF) if explicit else a
    def linear(a,k):
        return boundary(F.linear(a,w[k+'.weight'],w[k+'.bias']))
    def norm(a,k):
        return boundary(F.layer_norm(a,(128,),w[k+'.scale'],w[k+'.bias'],1e-5))
    n,T=x.shape
    h=boundary(F.one_hot(x,7).to(dt)@w['W_emb'])
    i=t.arange(T,device=x.device)
    d=i[:,None]-i[None,:]
    mask=d<0
    D=F.one_hot(d.clamp(0,24),25).permute(2,0,1).to(dt)
    for l in range(depth):
        p='layers.%d.'%l
        u=norm(h,p+'ln1')
        q,k,v=[linear(u,p+j).view(n,T,4,32).transpose(1,2) for j in 'QKV']
        scores=boundary(boundary(q@k.transpose(-1,-2))/math.sqrt(32))
        bias=boundary(t.einsum('hd,dij->hij',w[p+'distance'],D))
        a=boundary(boundary(scores+bias).masked_fill(mask,-math.inf).softmax(-1))
        if hook:
            a=hook.address(l,a,v)
        z=boundary(a@v).transpose(1,2).reshape_as(h)
        if hook:
            z=hook.write(l,z)
        h=boundary(h+linear(z,p+'O'))
        u=norm(h,p+'ln2')
        h=boundary(h+linear(boundary(F.gelu(linear(u,p+'W1'),approximate='none')),p+'W2'))
    return linear(norm(h,'final'),'head')[:,1:]
