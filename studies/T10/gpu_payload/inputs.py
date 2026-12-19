import hashlib
import itertools
import json
import os
import re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
SPEC = 'a74e3a1a1dabdd8acb020b5410c72b34be7ab8b03b16c93284aa61bca8ce4027'
UNITS = [['t10_s%02d' % i for i in range(j,j+6)] for j in (1,7)]
PLAN = {'new_L16':384, 'new_L24':384, 'new_L32':256}
PERMS = list(itertools.permutations(range(3)))
TABLE = np.array([[PERMS.index(tuple(a[i] for i in b)) for b in PERMS] for a in PERMS])
LIMIT = (2**64//6)*6

def require(ok, msg='invalid T10 data'):
    if not ok:
        raise ValueError(msg)

def canon(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def sha(b):
    return hashlib.sha256(b).hexdigest()

def code():
    return {p.name:sha(p.read_bytes()) for p in sorted(ROOT.glob('*.py'))}

def atomic(p, x, save=None):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp = p.with_suffix('.tmp')
    with tmp.open('wb') as f:
        if save:
            save(x,f)
        else:
            f.write(canon(x))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)

def lock(p,x):
    if p.exists():
        require(p.read_bytes()==canon(x),'seal mismatch '+str(p))
    else:
        atomic(p,x)

def draw(path):
    raw = path.read_bytes()
    def unique(pairs):
        require(len(dict(pairs))==len(pairs),"duplicate draw fields")
        return dict(pairs)
    d = json.loads(raw,object_pairs_hook=unique)
    require(d['task']=='T10' and re.fullmatch('[a-fA-F0-9]{64}',d['seed_hex']),'invalid draw')
    return sha(raw), np.random.PCG64(2**256+int(d['seed_hex'],16))

def rng(key):
    return np.random.PCG64(int(sha(key.encode('ascii')),16))

def tag(row):
    k=0
    for a in row[:8]:
        k=k*6+int(a)
    return int.from_bytes(hashlib.sha256(('T10_PREFIX_V1:%d'%k).encode()).digest()[:8],'big')%8

def accepted(raw):
    return raw[raw<np.uint64(LIMIT)]

def digits(bg,n):
    raw=bg.random_raw(n)
    ok=accepted(raw)
    if len(ok)<n:
        return np.concatenate(((ok%6).astype(np.uint8),digits(bg,n-len(ok))))
    return (ok%6).astype(np.uint8)

def sample(bg,n,L,buckets,seen=None):
    # Buffer contiguous digits. Rewind unused raw values at a batch boundary.
    state=bg.state
    raw=bg.random_raw(n*(L+8)+128)
    data=(accepted(raw)%6).astype(np.uint8)
    pos=0
    rows=[]
    while len(rows)<n:
        if pos+L>len(data):
            raw=np.concatenate((raw,bg.random_raw(n*8+128)))
            data=(accepted(raw)%6).astype(np.uint8)
        prefix=data[pos:pos+8]
        pos+=8
        key=prefix.tobytes()
        if tag(prefix) not in buckets or (seen is not None and key in seen):
            continue
        if seen is not None:
            seen.add(key)
        rows.append(data[pos-8:pos+L-8])
        pos+=L-8
    consumed=int(np.flatnonzero(raw<np.uint64(LIMIT))[pos-1])+1
    bg.state=state
    bg.advance(consumed)
    return np.stack(rows)

def pool(bg,plan=PLAN,bucket=7):
    seen=set()
    return {k:sample(bg,n,int(k[5:]),[bucket],seen).tolist() for k,n in plan.items()}

def truth(rows):
    a=np.asarray(rows)
    y=np.zeros_like(a,dtype=np.int64)
    for j in range(a.shape[1]):
        y[:,j]=TABLE[a[:,j],y[:,j-1]]
    return y
