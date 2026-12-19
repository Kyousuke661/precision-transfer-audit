"""T08 data streams. No evaluation data are materialized at import."""
import hashlib
import itertools
import struct
from pathlib import Path
import numpy as np

SPEC = 'c3849ec67c24841ca9e0d90d09dca3ea4ea112fdac1049b3ddab04f4a363336a'
ROOT = Path(__file__).resolve().parent
DEV = [('dev_consistency',32,8),('dev_smoke',48,16)] + [
    ('dev_budget_L%d'%n,256,n) for n in (32,64,128)]
EVAL = [('eval_calib',256,32),('eval_id',256,32),
        ('eval_ood_L64',256,64),('eval_ood_L128',256,128)]
UNITS = [['t08_s%02d'%i for i in range(j,j+6)] for j in (1,7)]
PERMS = list(itertools.permutations(range(3)))
TABLE = np.array([[PERMS.index(tuple(a[i] for i in b)) for b in PERMS] for a in PERMS])

def truth(x):
    y = np.empty(x.shape,np.int64)
    state = 0
    for t in range(x.shape[1]):
        state = y[:,t] = TABLE[x[:,t],state]
    return y

def digest(data):
    h = hashlib.sha256()
    for key,x in data.items():
        h.update(key.encode()+b'\0'+struct.pack('<I',x.ndim))
        h.update(struct.pack('<'+'I'*x.ndim,*x.shape))
        h.update(x.astype('<i4',copy=False).tobytes())
    return h.hexdigest()

def codes(x):
    return (x[:,:8] @ (6**np.arange(7,-1,-1))).tolist()

def draw(rng,n,L,seen,unique):
    parts, rejects = [],0
    while n:
        rows = rng.integers(0,6,(n,L),dtype=np.int32)
        keep = []
        for i,c in enumerate(codes(rows)):
            if c in seen:
                rejects += 1
            else:
                keep.append(i)
                if unique:
                    seen.add(c)
        parts.append(rows[keep])
        n -= len(keep)
    return np.concatenate(parts).astype('<i4',copy=False),rejects

def sample(seed,plan,seen):
    rng = np.random.Generator(np.random.PCG64(seed))
    return {k:draw(rng,n,L,seen,True)[0] for k,n,L in plan}

def development():
    seen = set()
    data = sample(800001,DEV,seen)
    if len(seen)!=848:
        raise ValueError('ABORT_DEV')
    return data,seen

def formal(seen):
    if ROOT != Path('/payload') or (ROOT/'controller_preflight.json').exists() or len(seen)!=848:
        raise ValueError('ABORT_FORMAL_FORBIDDEN')
    data = sample(820000,EVAL,seen)
    if len(seen)!=1872:
        raise ValueError('ABORT_PREFIX')
    return data

class Stream:
    def __init__(self,seed,seen):
        self.rng = np.random.Generator(np.random.PCG64(seed+10000))
        self.seen = seen
        self.rejects = 0
        self.chain = ''
    def batch(self,t):
        lengths = (8,12) if t<=800 else (12,16,24) if t<=1800 else (16,24,32)
        L = int(self.rng.choice(lengths))
        T = L+int(self.rng.choice((0,2) if t<=800 else (0,2,4)))
        x,r = draw(self.rng,64,L,self.seen,False)
        self.rejects += r
        self.chain = hashlib.sha256(self.chain.encode()+struct.pack('<II',L,T)+x.tobytes()).hexdigest()
        return x,T
    def state(self):
        return dict(rng=self.rng.bit_generator.state,rejects=self.rejects,chain=self.chain)
    def restore(self,s):
        self.rng.bit_generator.state = s['rng']
        self.rejects,self.chain = s['rejects'],s['chain']
