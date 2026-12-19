import base64
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from core import ARMS, F, init, regularize, rng, run, truth

SPEC = 'e1e5430a1209366d2beee49ac78438b61d85dabf226a51f4a41c889d602fbd53'
COUNTERS = ('reg_odd_nonfinite_count','reg_odd_fallback_count',
            'reg_zero_or_nonfinite_a_count','reg_degenerate_var_count')


def sha(b):
    return hashlib.sha256(b).hexdigest()


def encode(obj):
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp,path)


def raw(t):
    t = t.detach().cpu().contiguous()
    return ctypes.string_at(t.data_ptr(),t.numel()*t.element_size())


def pack(x):
    if torch.is_tensor(x):
        return {'tensor':base64.b64encode(raw(x)).decode(),'dtype':str(x.dtype).split('.')[-1],
                'shape':list(x.shape),'device':str(x.device)}
    if isinstance(x,dict):
        return {str(k):pack(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):
        return [pack(v) for v in x]
    return x


def unpack(x):
    if isinstance(x,dict) and 'tensor' in x:
        data = bytearray(base64.b64decode(x['tensor'],validate=True))
        return torch.frombuffer(data,dtype=getattr(torch,x['dtype'])).reshape(x['shape']).to(x['device'])
    if isinstance(x,dict):
        return {k:unpack(v) for k,v in x.items()}
    if isinstance(x,list):
        return [unpack(v) for v in x]
    return x


class Store:
    def __init__(self,root,binding):
        self.root = root
        self.binding = binding
        if self.get('binding') is None:
            if root.exists() and any(root.glob('*.json')):
                raise ValueError('missing binding')
            self.put('binding',binding)

    def put(self,name,value):
        body = dict(binding=self.binding,name=name,value=pack(value))
        atomic(self.root/(name+'.json'),encode(dict(body=body,sha256=sha(encode(body)))))

    def get(self,name):
        path = self.root/(name+'.json')
        if not path.exists():
            return None
        item = json.loads(path.read_bytes())
        b = item['body']
        if sha(encode(b))!=item['sha256'] or b['binding']!=self.binding or b['name']!=name:
            raise ValueError('checkpoint mismatch '+name)
        return unpack(b['value'])


def batch(g,forbidden,store,step):
    x = torch.randint(6,(128,24),generator=g)
    hits = [i for i,row in enumerate(x.tolist()) if bytes(row) in forbidden]
    if hits:
        store.put('collision',dict(step=step,indices=hits,batch=x,status='incomplete'))
        raise ValueError('training intersection')
    return x


def rate(step):
    if step<=100:
        return .002*step/100
    return .0001+.00095*(1+math.cos(math.pi*(step-100)/1900))


def digest_weights(w):
    return sha(encode(pack({k:v.cpu() for k,v in w.items()})))


def train(seed,arm,device,store,forbidden,end=2000,interval=500):
    if store.get('collision') is not None:
        raise ValueError('training intersection')
    w = init(seed,arm,device)
    g,r = rng(seed,'train_stream'),rng(seed,'reg')
    opt = torch.optim.AdamW(list(w.values()),lr=.002,weight_decay=.01,foreach=False)
    saved = store.get('train')
    if saved is None:
        meta = dict(step=0,shared_init=digest_weights({k:v for k,v in w.items() if not k.startswith('n')}),
                    intersections=[],counts=dict.fromkeys(COUNTERS,0),stream='',loss=[],status='incomplete')
    else:
        meta = saved['meta']
        if meta['step']>end or meta['lr']!=rate(meta['step']):
            raise ValueError('scheduler mismatch')
        with torch.no_grad():
            for key,param in w.items():
                param.copy_(saved['weights'][key])
        state = saved['optimizer']
        state['state'] = {int(k):v for k,v in state['state'].items()}
        opt.load_state_dict(state)
        g.set_state(saved['sampler'])
        r.set_state(saved['reg'])
        torch.set_rng_state(saved['cpu'])
        if device=='cuda':
            torch.cuda.set_rng_state(saved['gpu'])
    for step in range(meta['step']+1,end+1):
        data = batch(g,forbidden,store,step)
        meta['stream'] = sha(meta['stream'].encode()+raw(data))
        meta['intersections'].append(0)
        x = data.to(device)
        y = truth(x)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr'] = rate(step)
        logits,taps = run(w,x,train=True)
        ce = F.cross_entropy(logits.flatten(0,1),y.flatten())
        reg = ce.new_zeros(())
        if arm in (ARMS[1],ARMS[3]):
            reg,counts,_,_ = regularize(w,taps,r)
            for k,n in zip(COUNTERS,counts.tolist()):
                meta['counts'][k] += n
        loss = ce+.1*reg
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(list(w.values()),1.,error_if_nonfinite=True)
        opt.step()
        if step%interval==0 or step==end:
            meta.update(step=step,lr=rate(step),weight_sha256=digest_weights(w))
            meta['loss'].append(dict(step=step,ce=float(ce.detach()),reg=float(reg.detach()),grad=float(grad)))
            store.put('train',dict(meta=meta,weights=w,optimizer=opt.state_dict(),sampler=g.get_state(),
                                   reg=r.get_state(),cpu=torch.get_rng_state(),
                                   gpu=torch.cuda.get_rng_state() if device=='cuda' else None))
    return {k:v.detach() for k,v in w.items()},meta
