import base64
import hashlib
import io
import json
import os
from pathlib import Path
import time
import zlib
import numpy as np
import torch as t
from rules import require
from data_gen import ROOT,SPEC

def encode(obj):
    return json.dumps(obj,allow_nan=False,separators=(',',':'),sort_keys=True).encode()

def sha(buf):
    return hashlib.sha256(buf).hexdigest()

def sources():
    return {f.name:sha(f.read_bytes()) for f in sorted(ROOT.iterdir()) if f.suffix in ('.py','.npz')}

def atomic(path,buf):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('wb') as f:
        f.write(buf)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)

def pack(rows):
    # Transpose the three floating point columns before compression; lossless.
    cols = []
    def strip(row):
        copy = dict(row,cf={})
        for graph,items in row['cf'].items():
            copy['cf'][graph] = None if items is None else {}
            for mode,r in (items or {}).items():
                steps = []
                for code,dn,d,cos,flags in r['steps']:
                    steps.append([code,flags])
                copy['cf'][graph][mode] = dict(r,steps=steps)
        return copy
    small = [strip(row) for row in rows]
    # Use canonical traversal (keys sorted by JSON) for reconstitution.
    for row in rows:
        for graph,items in sorted(row['cf'].items()):
            for mode,r in sorted((items or {}).items()):
                cols.extend(s[1:4] for s in r['steps'])
    raw = np.array(cols,dtype='<f8').reshape(-1,3).T.copy().view('u1').reshape(3,-1,8).transpose(0,2,1).tobytes()
    return [base64.b64encode(zlib.compress(buf,6)).decode() for buf in (encode(small),raw)]

def unpack(packed):
    meta,raw = [zlib.decompress(base64.b64decode(v,validate=True)) for v in packed]
    rows = json.loads(meta)
    values = np.frombuffer(raw,'u1').reshape(3,8,-1).transpose(0,2,1).copy().view('<f8').reshape(3,-1).T
    i = 0
    for row in rows:
        for items in row['cf'].values():
            for r in (items or {}).values():
                for step in r['steps']:
                    step[1:1] = [float(v) if np.isfinite(v) else None for v in values[i]]
                    i += 1
    require(i==len(values),'ABORT_CORRUPT')
    return rows

class Store:
    def __init__(self,path,config):
        self.path = Path(path)
        self.binding = dict(config=config,spec=SPEC,code_sha256=sha(encode(sources())))
    def child(self,name):
        other = object.__new__(Store)
        other.path,other.binding = self.path/name,self.binding
        return other
    def save(self,name,value):
        doc = dict(binding=self.binding,name=str(self.path/name),value=value)
        atomic(self.path/(name+'.json'),encode(dict(doc,sha256=sha(encode(doc)))))
    def load(self,name):
        p = self.path/(name+'.json')
        if not p.exists():
            return None
        doc = json.loads(p.read_bytes())
        check = doc.pop('sha256')
        require(check==sha(encode(doc)) and doc['binding']==self.binding and
                doc['name']==str(self.path/name),'ABORT_CHECKPOINT')
        return doc['value']
    def once(self,name,work):
        value = self.load(name)
        if value is None:
            self.save(name,work())
            value = self.load(name)
        return value
    def snapshot(self,name,w,opt,stream,step,extra):
        arrays = {}
        for k,p in w.items():
            arrays[k] = p.detach().cpu().numpy()
            for field,v in opt.state[p].items():
                arrays[k+'_'+field] = v.detach().cpu().numpy()
        buf = io.BytesIO()
        np.savez(buf,**arrays)
        data = buf.getvalue()
        key = name+'_'+sha(data)+'.npz'
        atomic(self.path/key,data)
        self.save(name,dict(file=key,stream=stream.state(),step=step,extra=extra))
        return self.load(name)
    def restore(self,name,w,opt,stream):
        doc = self.load(name)
        data = (self.path/doc['file']).read_bytes()
        require(doc['file']==name+'_'+sha(data)+'.npz','ABORT_CHECKPOINT')
        with np.load(io.BytesIO(data),allow_pickle=False) as f,t.no_grad():
            for k,p in w.items():
                p.copy_(t.from_numpy(f[k]))
                if doc['step']:
                    opt.state[p] = {field:t.from_numpy(f[k+'_'+field]).to(
                        'cpu' if field=='step' else p.device) for field in ('step','exp_avg','exp_avg_sq')}
        stream.restore(doc['stream'])
        return doc

class Budget:
    def __init__(self,store,clock=time.monotonic):
        self.store,self.clock = store,clock
        prev = store.load('shard_budget') or {}
        self.start = clock()-prev.get('seconds',0)
        self.soft = prev.get('soft',False)
        self.last = clock()
    def due(self):
        return not self.soft and self.clock()-self.start>=110*60
    def tick(self,checked=False):
        elapsed = self.clock()-self.start
        if checked and self.due():
            self.soft = True
        if checked or self.clock()-self.last>10 or elapsed>=240*60:
            self.store.save('shard_budget',dict(seconds=elapsed,soft=self.soft))
            self.last = self.clock()
        require(elapsed<240*60,'ABORT_HARD_LIMIT')
