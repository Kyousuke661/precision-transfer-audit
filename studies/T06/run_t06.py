import os,sys,hashlib,json,subprocess,resource,time,tempfile,random,itertools,math,struct,zlib,base64
from collections import Counter,defaultdict
from pathlib import Path
from decimal import Decimal as D,getcontext
from functools import lru_cache
start=time.monotonic()
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np
import torch
torch.set_num_threads(1)
getcontext().prec=80
P=Path('experiments_upgrade/icml2027_rounding')
R=P/'runs/T06'
SPEC=P/'specs/T06_research.md'
PIN='48e9bb6d939fc75cc5dc863748d817a29ab6eff261343a51cd84659dd734018f'
REF='refs/icml/specs/T06:'
def enc(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False,ensure_ascii=False,default=lambda v:v.item()).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def git(*args):return subprocess.check_output(['git',*args])
def check(v,*msg):
    if not v:raise ValueError(msg)
def write(path,x):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial')
    tmp.write_bytes(enc(x))
    tmp.replace(path)
def read(path):return json.loads(path.read_bytes())
def seal(x):return dict(x,digest=sha(enc(x)))
def load(path):
    x=read(path)
    h=x.pop('digest')
    check(sha(enc(x))==h,path)
    return x
def binding():
    return dict(spec_sha256=PIN,code_sha256=sha(enc({p.name:sha(p.read_bytes()) for p in R.glob('*.py')})),versions=[sys.version,str(torch.__version__),np.__version__])
def audit():
    check(git('branch','--show-current').strip()==b'feat/icml-T06')
    check(SPEC.read_bytes()==git('show',REF+'spec.md') and sha(SPEC.read_bytes())==PIN)
    anchors=json.loads(git('show',REF+'basis.json'))['anchors']
    out={}
    for (task,anchor),commit,names in zip(sorted(anchors.items()),
        'ad81deaff5ecc416e3e96dc256b2520c3ad7d82c 62470b9d0c278d2e83b667574ab4b2589a5bf8c2 19c78a2ef814f0c9f63c2ec075f96551ecb0e386 b9d314aeef4bb2c56490787a6db47a7e9036fa15 e7c9111b193e55476429dc21346a2901298898cf e61d923674b372940b4b38b59ad854567e539a97'.split(),
        ['native_4dtype_summary.json mpmath_trajectories.json gap_reconciliation.json','t02_summary.json','results.json blind_binding.json','results.json','results.json','registration.json prospective.py']):
        root=Path.cwd().parents[1]/('icml-'+task)/'project'
        check(git('-C',str(root),'rev-parse','HEAD').decode().strip()==commit)
        hashes={}
        for name in ['handback.json','summary.md']+names.split():
            rel=P/'handbacks'/(task+'_'+name) if name in ('handback.json','summary.md') else P/'runs'/task/name
            b=git('show',commit+':'+str(rel))
            check((root/rel).read_bytes()==b,name)
            hashes[name]=sha(b)
            if name=='handback.json':inventory={x['path']:x['sha256'] for x in json.loads(b)['artifacts']}
            elif name!='summary.md':check(inventory[str(rel)]==sha(b))
            if name=='blind_binding.json':blind=json.loads(b)
            if name=='prospective.py':
                for s in [b'while len(perms) < 3',b'r.randrange(3)',b'auto_fp=sha(encode([S,perms,s0,inputs]))']:check(s in b)
        check(sha((hashes['handback.json']+hashes['summary.md']).encode())==anchor,task)
        out[task]=dict(commit=commit,hashes=hashes,evidence=anchor)
    check((blind['source_commit'],blind['rule_sha256'],blind['registration_sha256'])==(commit,hashes['prospective.py'],hashes['registration.json']))
    return dict(upstream=out,source_commit=blind['source_commit'],old_perms=3,new_perms=4,scope='different complete fingerprints only; partial overlap and equivalence possible',frozen=git('rev-parse',REF[:-1]).decode().strip())
windows={'S_crit':(10.85,11.10),'S_low':(12.10,12.50),'S_over':(9.85,10.15)}
def rng(*key):return random.Random(int(sha(enc(key)),16))
def screen(perms,s0,inputs):
    n=len(perms[0])
    check(len(set(map(tuple,perms)))==4 and all(sorted(p)==list(range(n))!=p for p in perms) and len(inputs)==63)
    order=[s0]
    for i in order:
        for p in perms:
            if p[i] not in order:order.append(p[i])
    s=[s0]
    for i in inputs:s.append(perms[i][s[-1]])
    het=[t-s[:t].count(s[t-1]) for t in range(32,64)]
    if len(order)==n and s[1]!=s0 and len(set(s[:32]))>=3 and min(het)>=20 and het[-1]>=44:return s,het
def fps(p,s,i):
    n=len(p[0])
    def bfs(q):
        order=[s]
        for a in order:
            for perm in q:
                if perm[a] not in order:order.append(perm[a])
        return [[order.index(perm[a]) for a in order] for perm in q]
    return {k:sha(enc(v)) for k,v in zip(('auto_fp','struct_fp','iso_fp'),([n,p,s,i],[n,p,s],min(map(bfs,itertools.permutations(p)))))}
def draw(split,seen,gate=None):
    if split=='eval':verify_gate(gate)
    rows=[]
    rejects={}
    for layer,w in windows.items():
        for n in range(4,7):
            cell=f'{layer}_{n}'
            r=rng('t06_'+split+'_20261217',cell)
            counts=Counter(auto_fp=0,struct_fp=0,iso_fp=0)
            accepted=0
            for attempt in range(10000):
                p=[]
                while len(p)<4:
                    a=r.sample(range(n),n)
                    if a!=list(range(n)) and a not in p:p.append(a)
                s=r.randrange(n)
                i=[r.randrange(4) for _ in range(63)]
                if not screen(p,s,i):continue
                f=fps(p,s,i)
                hits=[k for k,v in f.items() if v in seen]
                if hits:
                    counts.update(hits)
                    continue
                seen.update(f.values())
                rows.append(dict(split=split,layer=layer,S=n,machine_id=f'{split}_{cell}_{accepted}',cell=cell,perms=p,inputs=i,s0=s,gamma_eff=r.uniform(*w),**f))
                accepted+=1
                if accepted==(3 if split=='dev' else 8):break
            else:raise ValueError(cell)
            rejects[cell]=dict(counts,attempts=attempt+1)
    return rows,rejects
def fixtures():
    for layer,g,name in zip(windows,[10.85,12.30,10.15],['F_crit_strong_only','F_low_both_recover','F_over_bf16_only']):
        if layer=='S_over':
            p=[[1,2,3,0],[0,2,1,3],[0,1,3,2],[1,0,2,3]]
            i=[0]+[1,2,2,1]*6+[3]+[1]*32+[3]+[2]*4
        else:
            p=[[1,2,3,4,0,5],[1,2,5,4,0,3],[1,0,2,3,4,5],[0,2,1,3,4,5]]
            i=[0]*52+[1]+[2]*10
        yield dict(split='fixture',layer=layer,S=len(p[0]),machine_id=name,perms=p,inputs=i,s0=0,gamma_eff=g,**fps(p,0,i))
delta=2**-9
core='E_nat E_bf16 E_strong E_free C_nat C_bf16'.split()
neg=['E_opp','E_rand']
arms=core+neg
groups=['ON_fix','OFF_fix','ON_free','hist_ON_fix','hist_OFF_fix','hist_ANCH_fix']
def continuous(a,strong):
    d=np.sign(a)-a
    raw=d/(1+abs(d)/(10*delta))
    inner=abs(a)<.5
    req=np.where(inner,(2*delta if strong else 10/266)*a,np.clip(raw,-delta,delta) if strong else raw)
    if strong:check(max(abs(req))<=delta,'request')
    y=np.where(inner,(1+(2*delta if strong else 10/266))*a,a+req)
    check(np.all((abs(a)>2**43)|(abs(y-a)<=(1 if strong else 10)*delta)),'movement')
    return y,bool(strong and np.any((~inner)&(abs(raw)>delta)))
def bf(a):
    return torch.from_numpy(a).to(torch.bfloat16).double().numpy()
def cat(v):
    return 'nan' if math.isnan(v) else '+inf' if v>0 else '-inf'
def bits(x):
    return struct.unpack('>Q',struct.pack('>d',x))[0]
def bf_ref(x,double=True):
    # Integer ties-to-even, including gradual underflow and carry into infinity.
    if not math.isfinite(x) or not x:return x
    if double:
        with np.errstate(over='ignore'):x=float(np.float32(x))
        if not math.isfinite(x):return x
    m,e=math.frexp(abs(x))
    if e>128:return math.copysign(math.inf,x)
    unit=2.**(max(-125,e)-8)
    v=round(abs(x)/unit)*unit
    return math.copysign(v if v<2**128 else math.inf,x)
def dec(x):return D.from_float(float(x))
def cont_ref(x,strong):
    u=dec(x)
    h=D(1)/512
    if abs(u)<D('.5'):return (1+2*(h if strong else D(5)/266))*u
    d=D(1).copy_sign(u)-u
    v=d/(1+abs(d)/(10*h))
    return u+(min(h,max(-h,v)) if strong else v)
@lru_cache(None)
def exp80(x):return x.exp()
class Reference:
    def __init__(self):
        self.count=Counter()
        self.worst=Counter()
        self.diff=[]
    def test(self,key,x,y,scale=0):
        self.count[key]+=1
        if not math.isfinite(x) or not y.is_finite():
            check(not math.isfinite(x) and not y.is_finite() and cat(x)==cat(float(y)))
            return
        err=abs(dec(x)-y)/max(1,abs(y),scale)
        check(err<=D('1e-11'),key,x,y,err)
        self.worst[key]=max(self.worst[key],float(err))
    def rounding(self,a,b):
        for x,y in zip(a,b):
            self.count['bf16']+=1
            check(bits(y)==bits(bf_ref(x)) or math.isnan(y) and math.isnan(x),x,y,bf_ref(x))
            if bits(y)!=bits(bf_ref(x,False)):self.diff.append([float(x),str(y),str(bf_ref(x,False))])
    def aggregate(self,H,z,g,w,V,a):
        q=list(map(dec,H[-1]))
        for j,row in enumerate(H):
            terms=[x*dec(y)/len(q) for x,y in zip(q,row)]+[dec(g) if j==len(H)-1 else D(0)]
            self.test('score',z[j],sum(terms),sum(map(abs,terms)))
        zz=list(map(dec,z))
        top=max(zz)
        ex=[exp80(v-top) for v in zz]
        total=sum(ex)
        for x,y in zip(w,ex):self.test('weight',x,y/total)
        ww=list(map(dec,w))
        for x,col in zip(a,V.T):
            terms=[u*dec(v) for u,v in zip(ww,col)]
            self.test('aggregate',x,sum(terms),sum(map(abs,terms)))
    def update(self,y,h,p,c):
        for x,v in zip(y,h[p]):
            u=dec(x)
            terms=[(D('1.5') if c else D('.5'))*u,( -1 if c else 1)*max(0,u-D('.5')),(1 if c else -1)*max(0,-u-D('.5'))]
            self.test('update',v,sum(terms),sum(map(abs,terms)))
def aggregate(H,C,t,g,group,ref=None):
    A=H[:t] if group=='ON_free' else C[:t]
    z=A@A[-1]/A.shape[1]
    z[-1]+=g
    w=np.exp(z-z.max())
    w/=w.sum()
    V=H[:t]
    mask=(C[:t]!=C[t-1]).any(axis=1)
    if 'OFF' in group or 'ANCH' in group:
        V=V.copy()
        V[mask]=C[t-1] if 'ANCH' in group else V[mask]-C[:t][mask]+C[t-1]
    a=w@V
    if ref:ref.aggregate(A,z,g,w,V,a)
    return a,w
def stageA(H,C,g,hist,ref):
    a,w=aggregate(H,C,32,g,'ON_fix',ref)
    off=aggregate(H,C,32,g,'OFF_fix',ref)[0]
    ell=w@(C[:32]-C[31])
    err=max(abs(a-off-ell))
    check(max(abs(ell))>0 and err<=(1e-12 if hist else 1e-13))
    out=dict(on=a.tolist(),off_inst=off.tolist(),ell=ell.tolist(),residual=err)
    if hist:
        anch=aggregate(H,C,32,g,'ANCH_fix',ref)[0]
        mask=(C[:32]!=C[31]).any(axis=1)
        het=w[mask]@(H[:32]-C[:32])[mask]
        err=max(abs(off-anch-het))
        check(max(abs(het))>0 and err<=1e-12)
        out.update(anch=anch.tolist(),het_err=het.tolist(),history_residual=err)
    return a,out
def direction_step(a,b,arm,key,ref):
    d=b-a
    norm=np.linalg.norm(d)
    fallback=0
    if arm=='E_opp':y=a-d
    elif norm==0:y=a.copy()
    else:
        while True:
            r=rng(*key,*([fallback] if fallback else []))
            v=np.array([r.gauss(0,1) for _ in a])
            u=v-d*((v@d)/(d@d))
            if np.linalg.norm(u)>1e-14:break
            fallback+=1
        y=a+u*(norm/np.linalg.norm(u))
    actual=y-a
    length=np.linalg.norm(actual)
    if ref:
        dd=[dec(x)-dec(z) for x,z in zip(b,a)]
        aa=[dec(x)-dec(z) for x,z in zip(y,a)]
        nd=sum(x*x for x in dd).sqrt()
        na=sum(x*x for x in aa).sqrt()
        if arm=='E_rand' and norm:
            vv=list(map(dec,v))
            k=sum(x*z for x,z in zip(vv,dd))/(nd*nd)
            proj=[x-k*z for x,z in zip(vv,dd)]
            factor=nd/sum(x*x for x in proj).sqrt()
            target=[x*factor for x in proj]
        else:target=[-x for x in dd]
        for x,z,q in zip(y,a,target):ref.test('direction_output',x,dec(z)+q,abs(dec(z))+abs(q))
    if max(norm,length)<1e-11:return y,fallback,None
    ratio=length/norm if norm else None
    cos=actual@d/(norm*length) if length and norm else None
    if ref and cos is not None:
        ref.test('cos',cos,sum(x*z for x,z in zip(dd,aa))/(nd*na))
        ref.test('ratio',ratio,na/nd)
    why='zero' if cos is None else 'norm' if abs(ratio-1)>1e-3 else 'angle' if (cos>-.99 if arm=='E_opp' else abs(cos)>.05) else None
    return y,fallback,(ratio,cos,why)
def score(h,c,s):
    if not np.isfinite(h).all():return False,False,None,None
    m=h[s]-max(np.delete(h,s))
    err=max(abs(h-c))
    return bool(m>0),bool(err<=.25),m,err
def pack(rows):
    return base64.b64encode(zlib.compress(np.asarray(rows,dtype='<f8').tobytes())).decode()
def trajectory(m,H,C,s,g,group,arm,shared,ref):
    H=H.copy()
    events={k:[] for k in 'active saturation exceeded_delta inner_zone large_mag off_bf16_grid off_codeword'.split()}
    trace=[]
    moves=[]
    matches=[]
    bad=[]
    fallback=0
    firstB=firstS=nf=overflow=preB=kind=None
    margins=[]
    errors=[]
    for t in range(32,64):
        a=shared if t==32 and shared is not None else aggregate(H,C,t,g,group,ref)[0]
        if t==32 and shared is not None:check(a.tobytes()==shared.tobytes())
        sat=False
        y=a
        if np.isfinite(a).all():
            if arm in ('E_strong','E_free'):
                y,sat=continuous(a,arm=='E_strong')
                if ref:
                    for x,v in zip(a,y):ref.test('continuous',v,cont_ref(x,arm=='E_strong'))
            elif arm.endswith('bf16') or arm in neg:
                b=bf(a)
                if ref:ref.rounding(a,b)
                y=b
                if not np.isfinite(b).all():
                    overflow=t
                    preB=firstB is None
                    bad.append([t,'target_overflow'])
                elif arm in neg:
                    y,f,row=direction_step(a,b,arm,(m['split'],m['machine_id'],t),ref)
                    fallback+=f
                    if row:
                        matches.append([t,*row[:2]])
                        if row[2]:bad.append([t,row[2]])
        trace.append((a,y,sat))
        if not np.isfinite(y).all():
            nf=t
            kind=[cat(x) for x in y if not math.isfinite(x)]
            break
        move=y-a
        moves.append(move)
        # Grid membership is inspected after the operator, without casting.
        flags=[np.linalg.norm(move)>=1e-11,sat,max(abs(move))>delta,min(abs(a))<.5,max(abs(a))>2**43,
               any(bf_ref(x,False)!=x for x in y),np.any(y!=C[t-1])]
        for values,flag in zip(events.values(),flags):
            if flag:values.append(t)
        p=m['perms'][m['inputs'][t-1]]
        c=arm.startswith('C')
        pos=np.maximum(y-.5,0)
        minus=np.maximum(-y-.5,0)
        H[t,p]=1.5*y-pos+minus if c else .5*y+pos-minus
        if ref:ref.update(y,H[t],p,c)
        ok,bounded,margin,error=score(H[t],C[t],s[t])
        if margin is None:
            nf=t
            kind=[cat(x) for x in H[t] if not math.isfinite(x)]
            break
        margins.append(margin)
        errors.append(error)
        if not ok and firstS is None:firstS=t
        if not bounded and firstB is None:firstB=t
    S=int(firstS is None and nf is None)
    B=int(firstB is None and nf is None)
    out=dict(S=S,B=B,SB=S*B,first_nonfinite_step=nf,nonfinite_classes=kind,
             first_oob=firstB or nf,first_symbol_failure=firstS or nf,
             min_margin=min(margins,default=None),max_error=max(errors,default=None),
             active_step_count=len(events['active']),zero_disp=nf is None and not events['active'],
             accidental_all_on_bf16_grid=nf is None and not events['off_bf16_grid'],
             delta_f64=pack(moves),max_abs_delta=max((max(abs(x)) for x in moves),default=None),
             bf16_target_overflow_step=overflow,B_before_overflow=preB,
             **{k+'_steps':v for k,v in events.items()})
    if arm in neg:
        out.update(fallback_count=fallback,mismatch=bad,matched=bool(matches and events['active'] and not bad),
                   match_steps=[x[0] for x in matches],ratio_cos_f64=pack([x[1:] for x in matches if None not in x]))
    return out,trace
def first_clip(left,right):
    for t,((a,y,sat),(u,v,_)) in enumerate(zip(left,right),32):
        if a.tobytes()!=u.tobytes():return dict(step=t,verified=False)
        if y.tobytes()!=v.tobytes():
            valid=sat and min(abs(a))>=.5 and all(continuous(a,b)[0].tobytes()==x.tobytes() for b,x in [(True,y),(False,v)])
            return dict(step=t,verified=valid,input_sha256=sha(a.tobytes()))
    return dict(step=None,verified=False)
def machine(m,ref=None):
    s,het=screen(m['perms'],m['s0'],m['inputs'])
    C=2*np.eye(m['S'])[s]-1
    g=m['gamma_eff']-4/m['S']
    tracks={}
    stage={}
    clips={}
    for hist in (False,True):
        H=C.copy()
        if hist:H[:31]*=9
        shared,stage['P_hist' if hist else 'P_exact']=stageA(H,C,g,hist,ref)
        for group in groups[3:] if hist else groups[:3]:
            tracks[group]={}
            traces={}
            for arm in arms if group in ('ON_fix','ON_free') else core:
                tracks[group][arm],traces[arm]=trajectory(m,H,C,s,g,group,arm,None if hist else shared,ref)
                if not hist:check(traces[arm][0][0].tobytes()==shared.tobytes())
            clips[group]=first_clip(traces['E_strong'],traces['E_free'])
    return dict(machine=m,stageA=stage,n_het=het,tracks=tracks,first_clip=clips,analysis=classify(tracks,clips))
def amplitude(s,sb,t,tb):
    if not s or sb:return 'outside_amplitude_baseline'
    if not t:return 'symbol_lost'
    return 'restored' if tb else 'still_outside'
def direction(routes):
    if len(routes) not in (1,2):raise ValueError()
    if not all(x[0] and x[1] for x in routes):return 'no_bf16_recovery_candidate'
    if not all(x[2] and x[3] for x in routes):return 'eligible_but_unidentifiable'
    return 'identifiable_recovered' if all(x[4] for x in routes) else 'identifiable_no_recovery'
def clipping(s,f,*,finite,outer,observable,verified_first_clip):
    label=('removal_did_not_rescue','removal_rescued','reverse_loss','both_pass')[2*s+f]
    return (s,f),label if all([finite,outer,observable,verified_first_clip]) else 'undecided'
def status(rows):
    if any(x['zero_disp'] for x in rows):return 'zero_disp'
    if any(x['first_nonfinite_step'] for x in rows):return 'actual_policy_nonfinite'
    if any(x['exceeded_delta_steps'] for x in rows):return 'actual_policy_exceeded_delta'
    return 'same_bound'
def base(r,M):
    c=all(r[a][M] for a in core[-2:])
    n=r['E_nat']
    return ('native_already_pass' if n[M] else 'native_s_only_oob' if n['S'] else 'sub_eligible' if c else 'explicit_c_fail'),c
def bucket(ns,n,t,c,amp):
    if not all(c):return 'J5c'
    if any(x and not y for x,y in zip(n,t)):return 'J5a'
    if all(n):return 'J3'
    if not any(ns) and all(t):return 'J1'
    if all(ns) and not any(n) and amp==['restored']*2:return 'J_amp_SB'
    if any(x!=y for x,y in [ns,n,t]):return 'J2'
    return 'J4'
policies=['E_strong','E_bf16','E_free']
def classify(T,clips):
    routes=[T['ON_fix'],T['ON_free']]
    fix,free=routes
    off=T['OFF_fix']
    out={}
    for a in policies+neg:
        for r,key in zip(routes,['fix','free']):
            out['amplitude/'+a+'/'+key]=amplitude(r['E_nat']['S'],r['E_nat']['SB'],r[a]['S'],r[a]['SB'])
        out['amplitude_joint/'+a]=[ [out['amplitude/'+a+'/'+key],base(r,'SB')[1]] for r,key in zip(routes,['fix','free'])]
    for M in ('S','SB'):
        d={}
        bases,c=map(list,zip(*(base(r,M) for r in routes)))
        ok=[v=='sub_eligible' for v in bases]
        rows=[r[a] for a in policies[:2] for r in (fix,off)]
        b=[x[M] for x in rows]
        f=[free[a][M] for a in policies[:2]]
        d.update(fixed=b,free=f,baseline=bases,c_ok=c,displacement=status(rows))
        reason=bases[0] if not ok[0] else 'zero_displacement' if status(rows)=='zero_disp' else None
        main='undecided' if reason else ['both_fail','bf16_only','strong_only','both_recover'][2*b[0]+b[2]]
        tag='off_fail' if not b[1]*b[3] else ('both_off_pass' if b[0]*b[2] else 'persistent_both_fail' if not (b[0] or b[2]) else 'persistent_fix')
        dual=all(ok) and status(rows+[free[a] for a in policies[:2]])!='zero_disp' and f==b[::2] and sum(f)==1
        d.update(main=main,reason=reason,off_tag=tag,dual_exclusive=dual,main_cross=[main,reason,tag,status(rows),dual])
        for a in policies:
            pair=[fix[a][M],off[a][M]]
            label=['both_fail','persistent_fail','reverse_pair','both_pass'][2*pair[0]+pair[1]]
            disp=dict(zero_disp='zero_disp_unid',actual_policy_nonfinite='nonfinite_fail',actual_policy_exceeded_delta='exceeded_delta_finite',same_bound='within_delta_active')[status([fix[a],off[a]])]
            d['persistent/'+a]=label
            d['flags/'+a]=[pair==[0,1],pair==[1,0]]
            d['cross/'+a]=[label,bases[0],c[0],disp]
            d['bucket/'+a]=bucket([r['E_nat']['S'] for r in routes],[r['E_nat'][M] for r in routes],[r[a][M] for r in routes],c,[x[0] for x in out['amplitude_joint/'+a]])
        for a in core:
            d['history/'+a]=[T['hist_'+k+'_fix'][a][M] for k in ('OFF','ANCH')]
            d['history_ON/'+a]=T['hist_ON_fix'][a][M]
        for a in neg:
            rr=[(o,r['E_bf16'][M],bool(r['E_bf16']['active_step_count'] and not r['E_bf16']['first_nonfinite_step']),r[a]['matched'],r[a][M]) for o,r in zip(ok,routes)]
            for k,l in [('fix',1),('dual',2)]:
                d['direction/'+a+'/'+k]=direction(rr[:l])
                d['direction_inputs/'+a+'/'+k]=rr[:l]
        for k,l in [('fix',1),('dual',2),('free',2)]:
            sl=slice(1 if k=='free' else 0,l)
            for a in policies+neg:
                d['all_base/'+k+'/'+a]=[all(ok[sl]),all(r['E_bf16'][M] for r in routes[sl]),all(r[a][M] for r in routes[sl])]
        for k,r in T.items():
            both=[r['E_strong'],r['E_free']]
            kw=dict(finite=not any(x['first_nonfinite_step'] for x in both),outer=not any(x['inner_zone_steps'] for x in both),
                    observable=all(x['active_step_count'] and not x['large_mag_steps'] for x in both),verified_first_clip=clips[k]['verified'])
            pair,label=clipping(*(x[M] for x in both),**kw)
            d['observed/'+k]=pair
            d['clipping/'+k]=label
            d['clip_cross/'+k]=[pair,label,kw]
        out.update({M+'/'+k:v for k,v in d.items()})
    return out
def scalar(q,once,rounding):
    e=0.
    exact=D(0)
    history=[]
    for t in range(32):
        x=0 if once and t else q
        z=e+x
        v=exact+D(str(x))
        if rounding:
            y=bf(np.array([1-z*delta]))[0]
            check(y==bf_ref(1-z*delta))
            e=1.5*(1-y)/delta
            exact=D('1.5')*(1-dec(bf_ref(float(1-v/512))))*512
        else:
            e=1.5*(z-min(1,z/(1+z/10)))
            exact=D('1.5')*(v-min(1,v/(1+v/10)))
        check(abs(dec(e)-exact)<=D('1e-11')*max(1,abs(exact)))
        history.append(e)
        if e>128:break
    return dict(q=q,once=once,bf16=rounding,e=history,first_oob=len(history) if e>128 else None)
def boundaries():
    scalar_rows=[scalar(q,o,b) for o in [False,True] for q in ([.75,.99,1.5] if o else [.75,.99]) for b in [False,True]]
    b=1/6
    ideal=D(1)/6
    bounds=[]
    check(1024*D('-10.85').exp()<D('.02'))
    for t in range(32,64):
        z=b+.02*(t-1)
        v=ideal+D('.02')*(t-1)
        b=max(b,1.5*(z-min(1,z/(1+z/10))))
        ideal=max(ideal,D('1.5')*(v-min(1,v/(1+v/10))))
        check(abs(dec(b)-ideal)<D('1e-11') and v<50 and (t>48 or ideal==D(1)/6))
        bounds.append([t,b,str(ideal),float(abs(dec(b)-ideal))])
    check(ideal<73<128)
    probe=[0.,.1,.5,.99,1.,1-10*delta/9,1+10*delta/9,1+2*delta,1-delta,2.,2.**43,2.**44+2**-8,2.**52,3.4e38,1e308]
    a=np.array([x for v in probe for u in (v,-v) for x in (math.nextafter(u,-math.inf),u,math.nextafter(u,math.inf))]+list(np.linspace(-2,2,4097)))
    small=a[abs(a)<=2]
    worst=[]
    wide=[]
    with np.errstate(over='ignore'):
        for strong in (True,False):
            y,_=continuous(a,strong)
            worst.append(float(max(abs(dec(z)-cont_ref(x,strong)) for x,z in zip(small,y[abs(a)<=2]))))
            check(worst[-1]<=2**-50)
            wide.append([dict(u=x,delta=z-x,local=abs(x)<=2**43) for x,z in zip(a,y) if abs(x)>=2**43])
    for x in small:
        if abs(x)>=.5:
            d=abs(abs(dec(x))-1)
            check(abs(cont_ref(x,True)-dec(x))>=min(D(1)/512,D('.9')*d))
    ex=np.array([.99,.1])
    st=continuous(ex,True)[0]-ex
    fr=continuous(ex,False)[0]-ex
    check(st[0]==delta and fr[0]>delta and st[1]<delta and st[1]!=fr[1])
    ref=Reference()
    a=np.append(a,[math.inf,-math.inf,math.nan])
    y=bf(a)
    ref.rounding(a,y)
    nonfinite=[[str(x),cat(v),cat(bf_ref(x))] for x,v in zip(a,y) if not math.isfinite(v)]
    zero=np.array([-1.,1.])
    leakage={a:max(abs(x-zero)) for a,x in [('bf16',bf(zero)),('strong',continuous(zero,True)[0]),('free',continuous(zero,False)[0])]+[(k,direction_step(zero,bf(zero),k,('zero',),None)[0]) for k in neg]}
    check(not any(leakage.values()))
    return dict(scalar=scalar_rows,critical=bounds,max_error=worst,large=wide,probe=ex.tolist(),strong=st.tolist(),free=fr.tolist(),bf16=vars(ref),nonfinite=nonfinite,zero_leakage_control=leakage)
def budget(dev,projected_eval,fixed,replay,peak_rss):
    items=[dev,projected_eval,fixed,replay]
    for p in items:
        if len(p)!=2 or not all(math.isfinite(x) and x>=0 for x in p) or not p[0]:raise ValueError()
    if not math.isfinite(peak_rss) or peak_rss<=0:raise ValueError()
    return peak_rss<=2**31 and all(max(3*dev[i],sum(p[i] for p in items))<=limit for i,limit in enumerate((600,128*2**20)))
def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
def disk(root):
    return sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
def hard(seconds,size,peak,limits=(600,128*2**20,2**31)):
    check(all(v<=l for v,l in zip((seconds,size,peak),limits)),'resource stop',seconds,size,peak)
def peak_bound(dev,tree):return max(3*dev,tree)
def checkpoint(root,m,ref=None,existing=False):
    path=root/'checkpoints'/m['split']/(m['machine_id']+'.json')
    key=dict(**binding(),split=m['split'],machine_id=m['machine_id'],auto_fp=m['auto_fp'])
    if path.exists():
        rec=load(path)
        check(rec['key']==key and rec['data']['machine']==m,path)
    else:
        check(not existing,path)
        rec=dict(key=key,data=machine(m,ref))
        if ref:rec['reference']=vars(ref)
        write(path,seal(rec))
    return rec,path
def tables(rows,n):
    counts=defaultdict(Counter)
    for row in rows:
        for key,v in row['analysis'].items():
            c=counts[key]
            if '/observed/' in key or '/history/' in key:
                for pair in itertools.product(range(2),repeat=2):c[enc(pair).decode()]+=0
            if '/persistent/' in key:
                for label in ('persistent_fail','reverse_pair','both_pass','both_fail'):c[label]+=0
            c[v if isinstance(v,str) else enc(v).decode()]+=1
    check(len(rows)==n and all(sum(c.values())==n for c in counts.values()))
    return counts
def summary(rows,split):
    return {k:tables([r for r in rows if r['machine']['layer']==k],9 if split=='dev' else 24) for k in windows}
def verify_gate(path):
    gate=load(path)
    check(gate['binding']==binding() and budget(**gate['budget']) and gate['passed'])
    for name,h in gate['files'].items():check(sha((path.parent/name).read_bytes())==h,name)
    return gate
resources=R/'resources.json'
gatepath=R/'dev_gate.json'
def elapsed():return time.monotonic()-start
def prior():
    return read(resources) if resources.exists() else dict(stages=[],units={})
def guard(extra=0):
    global peak_disk
    size=disk(R)+extra
    peak_disk=max(peak_disk,size)
    hard(previous+elapsed(),size,rss())
peak_disk=previous=0
def measured(root,m,log,ref=None):
    tick=time.monotonic()
    hit=(root/'checkpoints'/m['split']/(m['machine_id']+'.json')).exists()
    rec,path=checkpoint(root,m,ref)
    if hit and m['machine_id'] in log:
        guard()
        return rec
    log[m['machine_id']]=[time.monotonic()-tick,path.stat().st_size,rss()]
    guard()
    return rec
def checked_command(args):
    tick=time.monotonic()
    proc=subprocess.run(['python3','-B',*map(str,args)],capture_output=True,text=True)
    row=dict(cmd=' '.join(proc.args),wall_seconds=time.monotonic()-tick,exit_code=proc.returncode,stdout=proc.stdout,stderr=proc.stderr)
    print(row,flush=True)
    check(proc.returncode==0,row)
    return row
def develop(log):
    if gatepath.exists():return verify_gate(gatepath)
    check(read(R/'audit.json')==audit())
    tests=checked_command(['-m','pytest','-q','-p','no:cacheprovider',R/'test_t06.py'])
    integrity=checked_command(['verification/verify_workspace_integrity.py'])
    bound=boundaries()
    bound['fixtures']={}
    for m in fixtures():
        rec=measured(R,m,log,Reference())
        bound['fixtures'][m['machine_id']]=dict(reference=rec['reference'],analysis=rec['data']['analysis'],stageA=rec['data']['stageA'])
    write(R/'boundaries.json',bound)
    rows,rejects=draw('dev',set())
    data=[measured(R,m,log)['data'] for m in rows]
    # Dry run includes serialization, reread and byte comparisons, scaled below.
    tick=time.monotonic()
    dry=enc(dict(raw=data,tables=summary(data,'dev'),collisions=rejects,fixtures=bound))
    for m in rows:checkpoint(R,m,existing=True)
    duration=time.monotonic()-tick
    measurements=log
    cells={}
    for m in rows:
        pair=measurements[m['machine_id']][:2]
        cells[m['cell']]=list(map(max,zip(cells.get(m['cell'],pair),pair)))
    projected=[8*sum(x[i] for x in cells.values()) for i in range(2)]
    files={str(p.relative_to(R)):sha(p.read_bytes()) for p in [R/'audit.json',R/'boundaries.json',*sorted((R/'checkpoints').rglob('*.json'))]}
    dev=[previous+elapsed(),disk(R)]
    # Four dev-equivalent serializations plus one for metadata and receipts.
    fixed=[5*(duration+integrity['wall_seconds']+tests['wall_seconds']),5*len(dry)+len(enc(files))+len(enc(log))*10]
    replay=[dev[0]+projected[0]+fixed[0],dev[1]+projected[1]+fixed[1]]
    child=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    peak=rss()+child
    # Reserve for two parsed copies and JSON buffers using observed heap growth.
    growth=max(0,rss()-baseline)
    tree=peak+5*growth+4*fixed[1]
    args=dict(dev=dev,projected_eval=projected,fixed=fixed,replay=replay,peak_rss=peak_bound(peak,tree))
    print(args,flush=True)
    check(budget(**args),'budget',args)
    gate=dict(binding=binding(),files=files,dev_count=len(rows),tests=tests,integrity=integrity,
              projected_cell_max=cells,dry_bytes=len(dry),dry_seconds=duration,baseline_rss=baseline,
              self_rss=rss(),child_rss=child,tree_bound=tree,growth=growth,budget=args,passed=True,
              method='fixed = five dry serializations and checks plus manifests; replay = dev + eval + fixed; tree = parent + max serial child + five measured dev RSS increments + four fixed byte buffers')
    write(gatepath,seal(gate))
    return gate
def batches():
    seen=set()
    dev=draw('dev',seen)
    ev=draw('eval',seen,gatepath)
    check(len(seen)==3*(len(dev[0])+len(ev[0])))
    return dict(dev=dev,eval=ev)
def collect(root,sets):
    result=dict(binding=binding(),audit=read(R/'audit.json'),fingerprint_collision_reject_counts={},raw={},tables={},
                encoding='delta_f64 and ratio_cos_f64: base64(zlib(little endian float64 rows)), columns S and 2 respectively; match_steps ordered by t; grid/codeword refer to corrected aggregate; events are absolute step lists',
                fixtures=[checkpoint(root,m,existing=True)[0]['data'] for m in fixtures()],boundaries=read(root/'boundaries.json'))
    for split,(rows,rejects) in sets.items():
        data=[]
        for m in rows:
            data.append(checkpoint(root,m,existing=True)[0]['data'])
            guard()
        result['raw'][split]=data
        result['tables'][split]=summary(data,split)
        result['fingerprint_collision_reject_counts'][split]=rejects
    blob=enc(result)
    guard(len(blob))
    write(root/'results.json',result)
    guard()
def reproduce(sets):
    with tempfile.TemporaryDirectory(dir=R) as directory:
        tmp=Path(directory)
        b=boundaries()
        b['fixtures']={}
        for m in fixtures():
            rec,path=checkpoint(tmp,m,Reference())
            b['fixtures'][m['machine_id']]=dict(reference=rec['reference'],analysis=rec['data']['analysis'],stageA=rec['data']['stageA'])
            guard()
        write(tmp/'boundaries.json',b)
        for rows,_ in sets.values():
            for m in rows:
                rec,path=checkpoint(tmp,m)
                check(path.read_bytes()==(R/path.relative_to(tmp)).read_bytes(),path)
                guard()
        collect(tmp,sets)
        for path in tmp.rglob('*.json'):check(path.read_bytes()==(R/path.relative_to(tmp)).read_bytes(),path)
        before=sha((tmp/'results.json').read_bytes())
        collect(tmp,sets)
        check(before==sha((tmp/'results.json').read_bytes()))
        return dict(clean_and_resume=before,files=len(list(tmp.rglob('*.json'))))
def main(stage):
    global previous,baseline
    check(sys.platform=='darwin' and torch.get_num_threads()==1 and __debug__)
    baseline=rss()
    state=prior()
    previous=sum(x['seconds'] for x in state['stages'])
    log=state['units']
    guard()
    record=dict(stage=stage)
    try:
        if stage=='audit':
            out=audit()
            if (R/'audit.json').exists():check(read(R/'audit.json')==out)
            else:write(R/'audit.json',out)
        elif stage=='dev':develop(log)
        else:
            verify_gate(gatepath)
            sets=batches()
            if stage=='eval':
                for m in sets['eval'][0]:measured(R,m,log)
            elif stage=='summarize':collect(R,sets)
            elif stage=='reproduce':record.update(reproduce(sets))
            else:raise ValueError(stage)
        guard()
    except Exception as e:
        record['failure']=repr(e)
        raise
    finally:
        record.update(seconds=elapsed(),peak_disk_bytes=peak_disk,ru_maxrss_bytes=rss(),child_max_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        state['stages'].append(record)
        write(resources,state)
        print(record,flush=True)
if __name__=='__main__':main(sys.argv[1])
