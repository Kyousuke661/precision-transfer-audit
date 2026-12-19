"""Batched trajectories. Keep kernel shapes fixed by padding with eligible rows only."""
import torch as t
from model_core import BF,DP,Loop,cast,score,grid
from rules import (require,REP,METRICS,injection,address,temporal,layer,classify,BUCKETS)
from substitute import changed,Control,MODES

def compare(left,right,cols=(0,1,2,3)):
    diff = t.stack([t.stack([changed(x[c],y[c]) for c in cols],1)
                    for x,y in zip(left['steps'],right['steps'])],1)
    return diff,changed(left['logits'],right['logits'])

def exact(left,right,error=REP):
    diff,z = compare(left,right)
    require(not (diff.any()|z.any()),error)

def trajectory_changed(diff,z):
    # PyTorch 2.1 accepts a single reduction dimension. Keep the batch axis.
    return diff.flatten(1).any(1) | z

def stored(left,right,inactive):
    diff,z = compare(left,right,(3,))
    require(not (trajectory_changed(diff,z)&inactive).any())

def validity(trace,mask):
    issues = []
    for a,*_ in trace['steps']:
        x = a.double()
        issues.append(t.stack([~x.isfinite().flatten(1).all(1),((x!=0)&mask).flatten(1).any(1),
                               (x<0).flatten(1).any(1),((x.sum(-1)-1).abs()>.01).flatten(1).any(1)],1))
    rows = []
    for steps in t.stack(issues,1).tolist():
        bad = {name:next((k for k,s in enumerate(steps,1) if s[j]),None)
               for j,name in enumerate(('k_nf','forbidden','negative','row_sum'))}
        rows.append(dict(bad,valid=not any(bad.values()),SelfReplayOK=None))
    return rows

def subset(out,idx):
    if idx is None:
        return out
    return dict(steps=[tuple(v.index_select(0,idx) for v in values) for values in out['steps']],
                logits=out['logits'].index_select(0,idx))

def select(flags,device):
    ids = [j for j,f in enumerate(flags) if f]
    if not ids or len(ids)==len(flags):
        return ids,None
    return ids,t.tensor(ids+[ids[0]]*(len(flags)-len(ids)),device=device)

def take(x,idx):
    return x if idx is None else x.index_select(0,idx)

def kcheck(k0,da,dh):
    if k0 is not None:
        require(not any(da[:k0]) and not any(dh[:k0]),REP)

def replay_record(valid,read,base,own,diffs,delta,fixed=None,k0=None):
    da,dy,do,dh = zip(*diffs)
    kcheck(k0,da,dh)
    status = injection(True,valid,any(da),any(dh))
    inj = dict(read=read,injection=status,changed_a=any(da) if valid else None,
               changed_h=any(dh),merged=any(dh) and not dh[-1],delta_A_max=delta if valid else None,
               absorption=('aggregation' if not any(dy) else 'projection' if not any(do)
                           else 'residual_mlp') if status=='absorbed' else None)
    wb = None if fixed is None else dict(own=own,cross=read,changed_h=any(fixed),
                                         merged=any(fixed) and not fixed[-1])
    return inj,wb

def bits(vec):
    return sum(int(v)<<i for i,v in enumerate(vec))

def disp_summary(steps):
    result = dict(zip(('DispY','DispO','DispH'),map(bits,zip(*steps))))
    for name,seq in [('all',steps),('early',steps[:32]),('late',steps[32:]),('prefix',steps[:-1])]:
        y,o,h = [any(row[j] for row in seq) for j in range(3)]
        result[name] = dict(EffAct=h,ZeroDisp=not y,Absorbed=y and not h,
                            site=('resid_mlp_absorbed' if o else 'proj_cast_absorbed') if y and not h else None)
    return result

class Audit:
    def __init__(self,w,x,target,band,keys,force=False):
        self.w,self.x,self.target,self.band,self.keys,self.force = w,x,target,band,keys,force
        self.T = x.shape[1]
        self.all = set(range(1,self.T+1))
        self.rows = [dict(donors={},reads={},inj={},wb={},disp={},time={},cf={}) for _ in keys]
        self.refs = {}
        self.params = {'q':cast(w,DP,True),'m':cast(w,DP),'B':cast(w,BF,True)}

    def loop(self,g,idx=None,**kw):
        return Loop(self.params['B' if g=='native' else g],take(self.x,idx),match=g=='B',**kw)

    def reference(self,g,on):
        loop = self.loop(g)
        key = g+str(int(on))
        ref = loop.run(self.T,self.all if on else (),trace=True)
        self.refs[key] = ref
        valid = validity(ref,loop.mask)
        reads = score(ref,self.target,self.band)
        for r,v,s in zip(self.rows,valid,reads):
            r['donors'][key],r['reads'][key] = v,s
        ids,idx = select([v['valid'] for v in valid],self.x.device)
        if ids:
            src = subset(ref,idx)
            exact(src,self.loop(g,idx).run(self.T,self.all if on else (),src['steps'],True))
            for j in ids:
                valid[j]['SelfReplayOK'] = True
        if self.force:
            require(len(ids)==len(self.rows),'ABORT_PROBE_DONOR')
        if on:
            self.displacement(loop,ref,g)

    def displacement(self,loop,ref,g):
        h = t.zeros_like(loop.e)
        flags,checks = [],[]
        for a,y,o,next_h in ref['steps']:
            addr,u = loop.start(h)
            yg = grid(u)
            og,hg = loop.finish(h,yg)
            oo,ho = loop.finish(h,u)
            dy,do,dh = changed(yg,u),changed(og,oo),changed(hg,ho)
            flags.append(t.stack([dy,do,dh],1))
            checks.append(changed(a,addr)|changed(y,yg)|changed(o,og)|changed(next_h,hg)|
                          (dh&~do)|(do&~dy))
            h = next_h
        require(not (t.stack(checks).any()|changed(loop.read(hg),ref['logits']).any()))
        disp = t.stack(flags,1)
        stored(ref,self.refs[g+'0'],~disp[:,:,2].any(1))
        for r,steps in zip(self.rows,disp.tolist()):
            r['disp'][g] = disp_summary(steps)

    def inject(self,name,src,g,on,flags,fixed=False):
        base = g+str(int(on))
        for r in self.rows:
            r['inj'][name] = None
            if fixed:
                r['wb'][name] = None
        ids,idx = select([flag and r['donors'][src]['valid'] for flag,r in zip(flags,self.rows)],self.x.device)
        if not ids:
            return
        donor = subset(self.refs[src],idx)
        dest = subset(self.refs[base],idx)
        out = self.loop(g,idx).run(self.T,self.all if on else (),donor['steps'],True)
        reads = score(out,take(self.target,idx),self.band)
        diff = compare(out,dest)[0].tolist()
        delta = t.stack([(x[0].double()-y[0].double()).abs().flatten(1).amax(1)
                         for x,y in zip(out['steps'],dest['steps'])]).amax(0).tolist()
        wb = compare(out,donor,(3,))[0].squeeze(-1).tolist() if fixed else None
        for i,j in enumerate(ids):
            r = self.rows[j]
            rec,pair = replay_record(r['donors'][base]['valid'],reads[i],r['reads'][base],
                                   r['reads'][src],diff[i],delta[i],wb[i] if fixed else None,
                                   r.get('k0') if g=='B' else None)
            r['inj'][name] = rec
            if fixed:
                r['wb'][name] = pair

    def profiles(self,g,flags):
        ids,idx = select(flags,self.x.device)
        reason = 'NOT_RUN_UNDO_NOT_ESTABLISHED' if g=='B' else 'NOT_RUN_B01_AV_'+g.upper()+'_FAILED'
        for r in self.rows:
            r['time'][g] = reason
        if not ids:
            return
        ref = subset(self.refs[g+'1'],idx)
        early,last = set(range(1,33)),{self.T}
        loop = self.loop(g,idx)
        for j in ids:
            self.rows[j]['time'][g] = {'reads':[]}
        for p in (last,self.all-last,early,early|last,self.all-early):
            out = loop.run(self.T,p,trace=True)
            closed = bits([k not in p for k in range(1,self.T+1)])
            inactive = [not (self.rows[j]['disp'][g]['DispH']&closed) for j in ids]
            stored(ref,out,t.tensor(inactive+[inactive[0]]*(len(self.rows)-len(ids)),device=self.x.device))
            for j,s in zip(ids,score(out,take(self.target,idx),self.band)):
                self.rows[j]['time'][g]['reads'].append(s)
        for j in ids:
            r = self.rows[j]
            data,d = r['time'][g],r['disp'][g]
            for m in METRICS:
                v = [s[m] for s in data['reads']]
                # Forced budget paths are also run for unsuccessful references.
                data[m] = (temporal(v,d['early']['EffAct'],d['late']['EffAct'])
                           if r['reads'][g+'1']['SB_full'] else dict(bits=v,label='budget_only'))

    def fp(self,g):
        self.reference(g,False)
        self.reference(g,True)
        for site in (['qk','hgrid'] if g=='q' else ['qk']):
            out = self.loop(g,**{site:True}).run(self.T)
            for r,s in zip(self.rows,score(out,self.target,self.band)):
                r['reads'][g+site] = s
        enabled = [self.force or r['reads'][g+'1']['SB_full'] for r in self.rows]
        self.inject('bf_in_'+g,'native0',g,False,[True]*len(enabled))
        self.inject(g+'_av_off',g+'1',g,False,enabled)
        self.inject(g+'_av_on',g+'0',g,True,enabled,True)
        self.profiles(g,enabled)
        for r in self.rows:
            def value(name,m='S'):
                a = r['inj'][name]
                return a['read'][m] if a else None
            v = r['donors']
            av = r['reads'][g+'1']['SB_full']
            if av and not self.force:
                require(r['disp'][g]['all']['EffAct'] and not r['reads'][g+'0']['S'])
            r[g] = layer(av,r['reads'][g+'qk']['S'],value('bf_in_'+g),value(g+'_av_off'),
                         value(g+'_av_on','SB_full'),v['native0']['valid'],v[g+'1']['valid'],
                         v[g+'0']['valid'],term_of(r,g))
        del self.refs[g+'0'],self.refs[g+'1']

    def counter(self,g,candidates):
        ids,idx = select([a and (self.force or r['reads'][g+'1']['SB_full'])
                          for a,r in zip(candidates,self.rows)],self.x.device)
        for r in self.rows:
            r['cf'][g] = None
        if not ids:
            return
        loop = self.loop(g,idx)
        keys = [self.keys[j].replace('{g}',g) for j in ids]
        for j in ids:
            self.rows[j]['cf'][g] = {}
        for mode in MODES:
            ctrl = Control(mode,keys+[keys[0]]*(len(self.rows)-len(ids)),self.band)
            out = loop.run(self.T,control=ctrl)
            for j,result in zip(ids,ctrl.summarize(score(out,take(self.target,idx),self.band))):
                self.rows[j]['cf'][g][mode] = result

    @t.no_grad()
    def run(self):
        self.reference('native',False)
        for g in ('q','m'):
            self.fp(g)
        self.reference('B',False)
        self.reference('B',True)
        delta,z = compare(self.refs['B1'],self.refs['native0'])
        native = (~trajectory_changed(delta,z)).tolist()
        diffs = compare(self.refs['B1'],self.refs['B0'],(3,))[0].squeeze(-1).tolist()
        enabled = []
        for r,same,d in zip(self.rows,native,diffs):
            on = r['reads']['B1']['SB_full']
            r['native_on_exact'] = on and same
            r['k0'] = d.index(True)+1 if any(d) else None
            enabled.append(self.force or (on and r['disp']['B']['all']['EffAct'] and not r['reads']['B0']['S']))
        self.profiles('B',enabled)
        candidates = []
        for r in self.rows:
            d = r['disp']['B']['all']
            r.update(classify(r['q'],r['m'],r['reads']['B1']['SB_full'],r['reads']['B0']['S'],
                              not d['ZeroDisp'],d['EffAct'],term_of(r,'B')))
            candidates.append(self.force or r['bucket'] in BUCKETS[7:])
            r['cross'] = {}
            for m in METRICS:
                labels = [v[m]['label'] for v in r['time'].values() if isinstance(v,dict)]
                if r['bucket']==BUCKETS[7] and not self.force:
                    require(len(labels)==3 and 'T_terminal_sufficient' not in labels)
                r['cross'][m] = ('CROSS_GRAPH_TEMPORAL_INCOMPLETE' if len(labels)!=3 else
                                 'T_graph_temporal_split' if len(set(labels))>1 else
                                 'CROSS_GRAPH_DUAL_SEGMENT_JOINT' if labels[0]=='T_dual_segment_joint' else labels[0])
        self.inject('fwd','B1','B',False,candidates,True)
        self.inject('rev','B0','B',True,candidates,True)
        for r,c in zip(self.rows,candidates):
            r['address'] = address(r['inj']['fwd'],r['inj']['rev'],r['wb']['fwd'],r['wb']['rev']) if c else None
        self.refs.clear()
        for g in ('q','m','B'):
            self.counter(g,candidates)
        return self.rows

def term_of(r,g):
    profile = r['time'][g]
    return profile['S']['bits'][0] if isinstance(profile,dict) else None
