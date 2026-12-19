import hashlib, json, re, io, os
from pathlib import Path
import numpy as np
import data_gen as dg

KEYS='e q k v o w1 w2 head b1 b2 b g1 g2 alpha'.split()
PLAN=[('new_L32',256,32),('new_L48',256,48),('new_L64',512,64)]
ROOT=Path(__file__).resolve().parent

def require(ok,why='binding'):
    if not ok:
        raise ValueError(why)

def canon(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()

def sha(x):
    return hashlib.sha256(x).hexdigest()

def atomic(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        f.write(canon(obj))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)

def code():
    return {f.name:sha(f.read_bytes()) for f in ROOT.iterdir() if f.suffix in ('.py','.json')}

def master(path,record):
    raw=path.read_bytes()
    require(sha(raw)==record['sha256'],'npz')
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        w={k:z[k] for k in KEYS}
    h=hashlib.sha256()
    for k,v in w.items():
        require(v.dtype==np.float32 and np.isfinite(v).all(),'dtype/finite')
        h.update(k.encode()+v.tobytes(order='C'))
    require(h.hexdigest()==record['master'],'master')
    return w

def train_prefix(k,seen,steps):
    local=set(seen)
    stream=dg.Stream(810000+k,local)
    result=set()
    for t in range(1,steps+1):
        x,_=stream.batch(t)
        result.update(dg.codes(x))
    require(local==seen and not result.intersection(seen),'training leakage')
    return result,stream.chain

def history(records,folder=None,rebuild=False):
    dev,seen=dg.development()
    ndev=len(seen)
    old=dg.sample(820000,dg.EVAL,seen)
    digest=dg.digest(old)
    all_seen=set(seen)
    chains={}
    version=sha(canon([{k:v for k,v in code().items() if k in ("inputs.py","data_gen.py","binding.json")},dg.digest(dev),digest,records]))
    for k in range(1,13):
        seed='t08_s%02d'%k
        a,b=[records[seed+arm] for arm in ('A2','A3')]
        require(a['eval_hash']==b['eval_hash']==digest and a['step']==b['step'])
        path=folder/(seed+'.json') if folder else None
        if path and path.exists() and not rebuild:
            cp=json.loads(path.read_bytes())
            require(cp['version']==version and cp['digest']==sha(canon(cp['prefix'])))
            prefix,chain=cp['prefix'],cp['chain']
        else:
            prefix,chain=train_prefix(k,seen,a['step'])
            prefix=sorted(prefix)
        require(chain==a['chain']==b['chain'],'train chain')
        if path and (rebuild or not path.exists()):
            atomic(path,dict(version=version,prefix=prefix,digest=sha(canon(prefix)),chain=chain))
        chains[seed]=chain
        all_seen.update(prefix)
    space=len(dg.PERMS)**8-len(all_seen)
    require(space>=1024,'space')
    return old,all_seen,dict(dev=ndev,eval=len(seen)-ndev,train=len(all_seen)-len(seen),excluded=len(all_seen),
        remaining=space,chains=chains,verified_arms=len(records),eval_inputs_sha256=digest,version=version)

def parse_draw(raw):
    d=json.loads(raw)
    require(d.get('task')=='T09' and isinstance(d.get('seed_hex'),str) and re.fullmatch('[a-fA-F0-9]{64}',d['seed_hex']),'draw')
    return np.random.PCG64(2**256+int(d['seed_hex'],16))

def sample_new(bg,excluded,plan):
    seen=set(excluded)
    size=len(dg.PERMS)
    limit=2**64-2**64%size
    data,rejects={},{}
    for name,n,L in plan:
        rows=[]
        rejects[name]=0
        while len(rows)<n:
            row=[]
            while len(row)<L:
                raw=int(bg.random_raw())
                if raw<limit:
                    row.append(raw%size)
            key=dg.codes(np.asarray([row]))[0]
            if key in seen:
                rejects[name]+=1
                require(rejects[name]<=10**6,'exhausted')
                continue
            seen.add(key)
            rows.append(row)
        data[name]=dict(inputs=rows,labels=dg.truth(np.asarray(rows)).tolist())
    codes=[k for part in data.values() for k in dg.codes(np.asarray(part['inputs']))]
    leakage=len(codes)-len(set(codes)-excluded)
    require(leakage==0,'prefix')
    return data,dict(eval_inputs_sha256=sha(canon(data)),rejects=rejects,leakage=leakage)
