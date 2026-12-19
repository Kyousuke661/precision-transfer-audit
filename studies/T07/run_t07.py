"""T07. Run from the repository root, with bytecode disabled."""
import copy, hashlib, json, math, os, platform, random, resource, subprocess, sys, time
from pathlib import Path
from tempfile import TemporaryDirectory
import torch

D=Path(__file__).resolve().parent.relative_to(Path.cwd())
R=D.parents[1]
SPEC=R/'specs/T07_research.md'
MAN=R/'protocol/T07_SOURCES.json'
UP=Path.cwd().parents[1]/'icml-T01/project'
TASK='s3_state_tracking'
GROUP=('e','r','r2','s','sr','sr2')
ARMS="""native_fp64 native_fp16 explicit_fp16 B00 B10 B01 B11 B10_weights_only
B10_freq_only B10_rope_trig16 B01_qk_scores L_on L_off addr_B00__q16_on
addr_B01__q16_off addr_B10__q16_off addr_L_on__q16_off cont_offgrid_rep
opp_eqnorm rand_eqnorm B01_withdraw_after_first""".split()
CE=ARMS[-4:]
DONORS=dict(zip(ARMS[13:17],['B00','B01','B10','L_on']))
UNKNOWN='unobserved'

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def pack(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode('ascii')

def fp(x):
    return sha(pack(x))

def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp')
    tmp.write_bytes(pack(x)+b'\n')
    tmp.replace(p)

def checkpoint(p,key,compute):
    if p.exists():
        data=json.loads(p.read_bytes())
        check(data['key']==key and data['sha']==fp([key,data['rows']]),'checkpoint mismatch')
        return data['rows']
    rows=compute()
    save(p,dict(key=key,rows=rows,sha=fp([key,rows])))
    return rows

def git(*args):
    return subprocess.check_output(['git','--no-replace-objects',*args])

def verified(root,name,h):
    p=root/name
    check(not Path(name).is_absolute() and '..' not in Path(name).parts and
          p.resolve()==(Path.cwd()/name if root==Path.cwd() and
          (name.startswith('archive/') or name==str(SPEC)) else p.absolute()) and p.is_file(),'unauthorized path')
    b=p.read_bytes()
    check(sha(b)==h,'digest mismatch '+name)
    return b

def audit():
    check(git('branch','--show-current').strip()==b'feat/icml-T07','branch')
    check(platform.system()=='Darwin' and str(torch.__version__)=='2.8.0' and
          torch.get_num_threads()==1 and sys.dont_write_bytecode and
          all(os.getenv(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','PYTHONDONTWRITEBYTECODE')),'environment')
    for p,n,h in [(SPEC,'spec.md','bf62cf40b64e9e0f39c0399302fb2db82377b3adaab1518ee03ac102fce3d71a'),
                  (MAN,'sources.json','35c1d3f11cf1007d704ecae78a9321ed4f8a5f600fb87bae4624c98c4b5308d1')]:
        check(verified(Path.cwd(),str(p),h)==git('show','refs/icml/specs/T07:'+n),'frozen ref')
    m=json.loads(MAN.read_bytes())
    for name,h in m['read_only'].items():
        verified(Path.cwd(),name,h)
    for name,h in m['t01'].items():
        check(verified(UP,name,h)==git('show',m['commit']+':'+name),'T01 commit')
    src=Path(next(p for p in m['read_only'] if p.endswith('/model.py'))).resolve().parent
    sys.path.insert(0,str(src.parent))
    from src import harness, tasks, model, oracle, spec
    for mod in (harness,tasks,model,oracle,spec):
        check(Path(mod.__file__).parent==src,'module origin')
    history=set()
    for split,d in m['splits'].items():
        es=tasks.dataset(TASK,split)
        ids=[fp(e.x) for e in es]
        check(sha(json.dumps([(e.x,e.y) for e in es]).encode())==d['batch_sha256'] and
              ids==d['input_sha256'] and len(set(ids))==d['count'] and not history.intersection(ids),'batch')
        history.update(ids)
        x,y=harness.encode(TASK,es)
        for i,e in enumerate(es):
            n=len(e.x)
            check(oracle.s3_state_tracking(e.x)[0]==e.y and x[i,0]==1 and
                  (y[i]!=-100).nonzero().flatten().tolist()==[n] and y[i,n]==GROUP.index(e.y[-1])
                  and model.steps(n)==max(3,(n+1)//2),'terminal')
    return m,history

def digest(state):
    h=hashlib.sha256()
    for k,t in sorted(state.items()):
        h.update(f'{k}\0{t.dtype}\0{tuple(t.shape)}\0'.encode())
        h.update(t.contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

def networks(m):
    from src.harness import model_for
    sd=torch.load(next(p for p in m['read_only'] if p.endswith('.pt')),map_location='cpu',weights_only=True)
    check(digest(sd)==m['source'] and all(t.dtype==torch.float32 for t in sd.values()),'source')
    net=model_for(TASK).eval()
    net.load_state_dict(sd,strict=True)
    nets={}
    for dt,expected in m['converted'].items():
        net2=copy.deepcopy(net).to(getattr(torch,dt))
        check(dict(parameters=digest(net2.state_dict()),freq=digest({'freq':net2.freq}))==expected,'conversion')
        nets[dt]=net2
    lo,hi=nets['float16'],nets['float64']
    static=copy.deepcopy(lo).double()
    w,f=copy.deepcopy(static),copy.deepcopy(hi)
    w.freq=hi.freq
    f.freq=static.freq
    return {a:(lo if a in ('native_fp16','explicit_fp16','L_on','L_off') else
               static if a in ('B10','B11','B10_rope_trig16') else
               w if a=='B10_weights_only' else f if a=='B10_freq_only' else hi) for a in ARMS}

def isolate(groups,history,sizes=(60,30,200)):
    seen=set(history)
    check(set(groups)=={'dev','eval'},'splits')
    for name,n in [('dev',sum(sizes[:2])),('eval',sizes[2])]:
        check(len(groups[name])==n,'size')
        for i,x in enumerate(groups[name]):
            lo,hi=(6,16) if name=='dev' and i<sizes[0] else (385,512)
            check(type(x)==list and lo<=len(x)<=hi and all(t in GROUP for t in x),'illegal')
            check(fp(x) not in seen,'collision')
            seen.add(fp(x))

def sample(draw,history,sizes=(60,30,200)):
    seen=set(history)
    groups={'dev':[],'eval':[]}
    for name,seed in [('dev',70001),('eval',70101)]:
        rng=random.Random(seed)
        for split,n,limit in ([('ID',sizes[0],300),('OOD-16x',sizes[1],300)] if name=='dev'
                              else [('OOD-16x',sizes[2],400)]):
            for i in range(limit):
                x=list(draw(TASK,split,i,rng).x)
                if len(x)<(6 if split=='ID' else 385) or fp(x) in seen:
                    continue
                seen.add(fp(x))
                groups[name].append(x)
                n-=1
                if not n:
                    break
            check(n==0,'generation_budget_exhausted')
    isolate(groups,history,sizes)
    return groups

def bucket(b00,s,r,b,dr,ds):
    if b00:
        return 'inv_b00_inconsistent'
    if b and s!=r:
        return ('e_run_pure' if r else 'e_stat_pure')+('' if (dr if r else ds) else '_zero_delta')
    if b:
        return 'e_both_indep' if s else 'e_synergy'
    return 'e_neither' if not (s or r) else f'e_antagonism_{int(s)}{int(r)}0'

def primary(bins):
    n=len(bins)
    r,s=[bins.count('e_'+a+'_pure') for a in ('run','stat')]
    d=r+s
    p=min(1.,2*sum(math.comb(d,i) for i in range(min(r,s)+1))/2**d)
    verdict=('no_native_inversions_reproduced' if not n else
             'no_discordant_single_factor_examples' if not d else
             ('run' if r>s else 'stat')+'_dominant' if p<.01 and 2*max(r,s)>n else
             'mixed_non_single_factor_or_unexplained')
    return dict(N_inv=n,n_run=r,n_stat=s,n_disc=d,p=p,decision=verdict)

def boundary(on,off):
    if not all(isinstance(v,torch.Tensor) for v in (on,off)):
        return None
    return not finite(off) or not torch.equal(on,off)

def undo(ok,delta,f,s,diff):
    if not ok:
        return 'undo_bg_fail',''
    if not delta:
        return 'undo_zero_delta',''
    if any(x in (None,UNKNOWN) for x in (f,s,diff)):
        return 'undo_undeterminable','missing_trace'
    if not f:
        return ('undo_propagated_breaks','nonfinite_break') if not s and diff else ('undo_undeterminable','nonfinite_ambiguous')
    if not diff:
        return ('undo_absorbed','') if s else ('undo_undeterminable','zero_diff_mismatch')
    return ('undo_propagated_survives','') if s else ('undo_propagated_breaks','finite_break')

def verdict(labels):
    domain=set(labels)-{'undo_bg_fail','undo_zero_delta'}
    if not domain:
        return 'no_eligible_examples'
    if domain & {'undo_absorbed','undo_propagated_survives'}:
        return 'falsified'
    return 'unresolved_due_to_undeterminable' if 'undo_undeterminable' in domain else 'not_falsified_on_tested_explicit_graph'

def finite(x):
    a,b=torch.aminmax(x)
    return math.isfinite(a.item()) and math.isfinite(b.item())

def terminal(z,y,internal=UNKNOWN):
    f=finite(z)
    arg=int(z.argmax()) if f else None
    tie=f and int((z==z.max()).sum())>1
    zero=f and bool((z==0).all())
    return dict(F_out=f,S_term=f and not tie and arg==y,argmax_class=arg,tie_flag=tie,
                all_zero_final_logits=zero,zero_exact_hit=zero and arg==y,
                logits=[v if math.isfinite(v) else str(v) for v in z.tolist()],
                F_explicit=internal,legal_mask=UNKNOWN if internal==UNKNOWN else True)

def same(x,y):
    return torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))

def withdrawn(first,shared,later,counter):
    return first is not None and shared and later and counter

def state(eligible,identifiable,recovered):
    if not eligible:
        return 'no_eligible'
    if not identifiable:
        return 'eligible_but_unidentifiable'
    return 'identifiable_recovered' if recovered else 'identifiable_no_recovery'

def q16(x):
    return x.half().double()

def perturb(u,kind,key):
    """Rows are positions in a single head, columns only active channels."""
    q=q16(u)
    d=q-u
    good=torch.isfinite(d).all(1)
    moved=(d!=0).any(1)|~good
    errors=['']*len(u)
    def fail(mask,why):
        for i in mask.nonzero().flatten().tolist():
            errors[i]=errors[i] or why
    fail(~good,'target_nonfinite')
    valid=moved & good
    norm=lambda x: torch.linalg.vector_norm(x,dim=1,keepdim=True)
    dn=norm(d)
    if kind==CE[0]:
        z=u.clone()
        for c in (.75,.5):
            v=u+c*d
            ok=(v>torch.minimum(u,q)) & (v<torch.maximum(u,q)) & (v!=q16(v)) & torch.isfinite(v)
            z=torch.where(ok & (z==u) & torch.isfinite(d),v,z)
        fail(((d!=0)&(z==u)).any(1),'unsplittable_coord')
    elif kind==CE[1]:
        z=torch.where(good[:,None],u-d,u)
    else:
        z=u.clone()
        if u.shape[1]<2:
            fail(valid,'active_dim_lt2')
        else:
            ids=valid.nonzero().flatten().tolist()
            if ids:
                # Same CPython MT seed and choices as the original. Avoid
                # serializing the shared prefix and creating a Python RNG wrapper per row.
                import _random
                prefix=pack(key)[:-1]+(b',' if key else b'')
                rng=_random.Random(0)
                draw=rng.random
                seed_rng=rng.seed
                dims=range(u.size(1))
                numbers=[]
                for i in ids:
                    seed_rng(int.from_bytes(hashlib.sha256(prefix+str(i).encode()+b']').digest(),'big'))
                    numbers.append([int(draw()*65536)-32768 for _ in dims])
                noise=torch.tensor(numbers,dtype=u.dtype)
                unit=d[ids]/dn[ids]
                v=noise-(noise*unit).sum(1,keepdim=True)*unit
                z[ids]=u[ids]+v*(dn[ids]/norm(v))
    w=z-u
    wn=norm(w)
    cos=((w/wn)*(d/dn)).sum(1)
    ratio=(wn/dn).flatten()
    fail(valid & ~torch.isfinite(z).all(1),'write_nonfinite')
    if kind==CE[0]:
        ok=((w.sign()==d.sign()) & (w.abs()<=d.abs())).all(1) & (wn.flatten()>0) & (cos>=.5)
    else:
        ok=((ratio-1).abs()<=1e-4) & ((cos<=-.9999) if kind==CE[1] else (cos.abs()<=1e-4))
    fail(valid & ~ok,'actual_write_mismatch')
    return z,int(moved.sum()),next(((i,e) for i,e in enumerate(errors) if e),None)

def attention(scores,mask):
    scores.masked_fill_(mask,-math.inf)
    mx=scores.amax().item()
    a=scores.softmax(-1)
    # A legal -inf is ignored only above the diagonal.
    scores.masked_fill_(mask,0.)
    ok=math.isfinite(mx) and finite(scores) and finite(a)
    legal=bool((a.masked_fill(~mask,0)==0).all())
    return a,ok and legal,legal

def rope(net,n):
    angles=torch.arange(n)[None,:,None]*net.freq[:,None,:]
    return angles.cos(),angles.sin()

def project(block,x,u,matched):
    v=u.transpose(1,2).reshape_as(x)
    if matched:
        return (x.double()+torch.nn.functional.linear(v,block.o.weight.double())).half()
    return x+block.o(v)

def active(block):
    return ((block.v.weight.abs().amax(1)>0)&(block.o.weight.abs().amax(0)>0)).reshape(4,16)

@torch.inference_mode()
def run_one(nets,seq,seed,profile=None):
    from src import model,harness,oracle,spec
    truth=oracle.s3_state_tracking(seq)[0]
    tok,lab=harness.encode(TASK,[spec.Example(tuple(seq),truth)])
    n=tok.size(1)
    y=int(lab[0,-1])
    steps=model.steps(n-1)
    rows={}
    trig=rope(nets['native_fp16'],n)
    observed=[]
    start=time.perf_counter()
    def tap(module,args):
        if not observed:
            observed.extend(args[1:])
    hook=nets['native_fp16'].blocks[0].register_forward_pre_hook(tap)
    try:
        for a in ARMS[:2]:
            z=nets[a](tok,steps)
            if profile is not None:
                profile[a]=time.perf_counter()-start
                start=time.perf_counter()
            rows[a]=dict(terminal(z[0,-1],y),sdpa_accumulation=UNKNOWN,B_amp=UNKNOWN,S_amp=UNKNOWN)
    finally:
        hook.remove()
    check(len(observed)==2 and all(same(x,y) for x,y in zip(observed,trig)),'trig16')
    names=ARMS[2:]+['diag00','diag01']
    nets=dict(nets,diag00=nets['B00'],diag01=nets['B01'])
    tables={a:rope(nets[a],n) for a in names}
    tables['B10_rope_trig16']=tuple(x.double() for x in trig)
    gap=max(float((x.double()-y).abs().max()) for x,y in zip(trig,tables['B10']))
    masks=[active(b) for b in nets['B00'].blocks]
    mask=torch.ones(n,n,dtype=torch.bool).triu(1)
    inv=~mask
    xs={a:nets[a].W_E(tok) for a in names}
    info={a:dict(count=0,first=None,last=None,first_error=None,peak=0.,finite=True,legal=True) for a in names}
    donors=dict(DONORS,diag00='B00',diag01='B01')
    for a in donors:
        info[a].update(addr_diff_donor_B00=False,donor_nonfinite=False)
    shared=True
    later=False
    diff=False
    stat=False
    identity=fp(seq)
    # Q,K depend only on coordinate 63. Verify it on every use. The other
    # heads have identically zero V for finite inputs. Keep the full 16-wide
    # active head and all four score/softmax checks. Fall back to dense AV
    # for nonfinite operands, since NaN times zero need not be zero.
    routes={}
    for net in set(nets.values()):
        for block in net.blocks:
            check(all(not l.weight[:,:63].count_nonzero() for l in (block.q,block.k))
                  and not block.v.weight[16:].count_nonzero(),'sparsity')
    # Verify support before eliminating structural zeros. Retain original
    # inner dimensions for AV. Nonfinite states always take the dense path.
    compact={}
    for net in set(nets.values()):
        for block in net.blocks:
            eye=torch.eye(64,dtype=block.v.weight.dtype)
            check(torch.equal(block.v.weight[:6],eye[6:12]) and
                  not block.v.weight[6:].count_nonzero() and
                  torch.equal(block.o.weight[12:18],eye[:6]) and
                  block.o.weight.count_nonzero()==6,'routing support')
            f,g=block.fc1,block.fc2
            check(not f.weight[48:].count_nonzero() and not f.bias[48:].count_nonzero()
                  and not g.weight[:,48:].count_nonzero() and not g.bias.count_nonzero(),
                  'MLP support')
            compact[block]=(f.weight[:48],f.bias[:48],g.weight[:,:48].contiguous())
    fixed={a:xs[a][...,63].clone() for a in names}
    for k in range(steps*2):
        addr={}
        b=k%2
        pre=xs['B01']
        for a in names:
            x=xs[a]
            block=nets[a].blocks[b]
            rec=info[a]
            matched=a in ('L_on','L_off')
            def heads(layer):
                return layer(x).reshape(1,n,4,16).transpose(1,2)
            sparse=rec['finite']
            if not sparse:
                v=heads(block.v)
            cacheable=rec['finite'] and torch.equal(x[...,63],fixed[a])
            if a in donors:
                A,ok,legal,_,cached=addr[donors[a]]
                A=A.double()
                baseline=addr['B00']
                if k<2 or not (cached and baseline[-1]):
                    rec['donor_nonfinite'] |= not finite(A)
                    rec['addr_diff_donor_B00'] |= not torch.equal(A,baseline[0])
                rec['finite'] &= not rec['donor_nonfinite']
                rec['legal'] &= legal
            else:
                if not cacheable or (a,b) not in routes:
                    q,key=[model.rotate(heads(layer),*tables[a]) for layer in (block.q,block.k)]
                    scores=(q@key.transpose(-1,-2))/4
                    count=0
                    if a=='B01_qk_scores':
                        rounded=q16(scores)
                        count=int(((scores!=rounded)&inv).sum())
                        scores=torch.where(mask,scores,rounded)
                    A,ok,legal=attention(scores,mask)
                    route=(A,ok,legal,count,cacheable)
                    if cacheable:
                        routes[a,b]=route
                else:
                    route=routes[a,b]
                A,ok,legal,count,_=route
                rec['count']+=count
                rec['finite'] &= ok
                rec['legal'] &= legal
                if a in ('B00','B10','B01','L_on'):
                    addr[a]=route
            if sparse and rec['finite']:
                val=x.new_zeros(1,1,n,16)
                val[0,0,:,:6]=x[0,:,6:12]
                av=A[:,:1]
                u=av.double()@val.double() if matched else av@val
            else:
                if sparse:
                    v=heads(block.v)
                u=A.double()@v.double() if matched else A@v
            rec['finite'] &= finite(u)
            if a in ('B01','B11','L_on','diag01','addr_B00__q16_on',CE[-1]):
                w=q16(u)
                count=int(((w!=u)&masks[b][:u.size(1),None,:]).sum())
                if count:
                    rec['count']+=count
                    if rec['first'] is None:
                        rec['first']=k
                    rec['last']=k
                if a=='B01':
                    first=info[a]['first']
                    ref=w
                if a==CE[-1]:
                    if k==first:
                        shared=same(pre,x) and same(ref,w)
                    if first is not None and k>first:
                        later |= count>0
                    else:
                        u=w
                else:
                    u=w
            elif a in CE[:3]:
                for h,act in enumerate(masks[b]):
                    if not act.any():
                        continue
                    z,count,error=perturb(u[0,h][:,act],a,[seed,identity,k//2,b,h])
                    u[0,h,:,act]=z
                    rec['count']+=count
                    if error and not rec['first_error']:
                        rec['first_error']=[k,h,*error]
            if u.size(1)==1:
                residual=x.clone()
                values=x[0,:,12:18]
                if matched:
                    values=values.double()
                residual[0,:,12:18]=values+u[0,0,:,:6]
                if not finite(u):
                    full=u.new_zeros(1,4,n,16)
                    full[:,:1]=u
                    residual=project(block,x,full,matched)
            else:
                residual=project(block,x,u,matched)
            if a=='L_on':
                on=residual
            if a=='L_off':
                diff |= boundary(on,residual)
            if rec['finite'] and finite(residual):
                f,bias,g=compact[block]
                linear=torch.nn.functional.linear
                inner=linear(residual,f,bias).relu_()
                out=residual+linear(inner,g)
            else:
                out=residual+block.fc2(block.relu(block.fc1(residual)))
            rec['finite'] &= finite(u)
            for value in (residual,out):
                low,high=torch.aminmax(value)
                peak=max(-float(low),float(high))
                if math.isfinite(peak):
                    rec['peak']=max(rec['peak'],peak)
                else:
                    rec['finite']=False
            xs[a]=out
            if a=='B10':
                stat |= not torch.equal(out,xs['B00'])
            if a.startswith('diag'):
                check(same(out,xs[donors[a]]),'diagonal mismatch')
    for a in names:
        logits=nets[a].head(xs[a])
        rec=info[a]
        rec['finite'] &= finite(logits)
        rows[a]=dict(terminal(logits[0,-1],y,rec['finite']),**rec)
        rows[a]['legal_mask']=rec['legal']
        if a.startswith('diag'):
            check(same(logits,nets[a].head(xs[donors[a]])),'diagonal readout')
            del rows[a]
    diff |= boundary(nets['L_on'].head(xs['L_on'])[0,-1],nets['L_off'].head(xs['L_off'])[0,-1])
    rows['L_off']['boundary_diff_nonzero']=diff
    rows['B10']['forward_delta']=stat
    rows['B10_rope_trig16'].update(trig_max_abs_diff=gap,trig_bitwise=True)
    rows['B00']['diagonals_bitwise']=True
    rows[CE[-1]].update(shared=shared,k_star=first,later_counterfactual=later,
        identifiable=withdrawn(first,shared,first is not None and info['B01']['last']>first,later))
    for a in CE[:3]:
        rows[a]['identifiable']=bool(rows[a]['count'] and not rows[a]['first_error'])
    for a in ARMS:
        rows[a].update(input_fp=identity,length=n-1,target=y)
    if profile is not None:
        profile["explicit_and_checks"]=time.perf_counter()-start
    return rows

def compare(x,y):
    gap=max(abs(float(a)-float(b)) for a,b in zip(x['logits'],y['logits'])) if x['F_out'] and y['F_out'] else None
    return dict(max_abs_diff=gap,**{k:x[k]==y[k] for k in
        ('F_out','S_term','argmax_class','all_zero_final_logits','tie_flag','zero_exact_hit')})

def binding():
    return dict(code=sha(Path(__file__).read_bytes()),sources=sha(MAN.read_bytes()),spec=sha(SPEC.read_bytes()),
                python=platform.python_version(),torch=str(torch.__version__),threads=torch.get_num_threads())

def preflight(m):
    nets=networks(m)
    synthetic=[[GROUP[(j*i+i//7)%6] for i in range(512)] for j in (1,5)]
    start=time.perf_counter()
    runs=[]
    profiles=[]
    with TemporaryDirectory(dir=D) as folder:
        for seq in synthetic:
            profiles.append({})
            runs.append(run_one(nets,seq,0,profiles[-1]))
            print('synthetic',len(runs),time.perf_counter()-start,flush=True)
        for a in ARMS:
            checkpoint(Path(folder)/(a+'.json'),[binding(),a,fp(synthetic)],lambda:[r[a] for r in runs])
        size=sum(p.stat().st_size for p in Path(folder).iterdir())
        raw=len(pack(runs))
        elapsed=time.perf_counter()-start
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    factor=200/len(runs)*1.25
    limits=dict(eval_seconds=45*60,rss_bytes=4*1024**3,raw_results_bytes=64*1024**2,checkpoint_bytes=256*1024**2)
    measured=dict(eval_seconds=elapsed,rss_bytes=rss,raw_results_bytes=raw,checkpoint_bytes=size)
    projected={k:v*factor if k!='rss_bytes' else v for k,v in measured.items()}
    exceeded=[k for k in limits if projected[k]>limits[k]]
    data=dict(stage='synthetic_preflight',profiles=profiles,measured=measured,projection_factor=factor,projected=projected,
              limits=limits,exceeded=exceeded,examples=len(runs),arms=len(ARMS),length=len(synthetic[0]),
              b00=[compare(r['B00'],r['native_fp64']) for r in runs],binding=binding())
    check(pack(runs)==(D/'initial_synthetic.json').read_bytes().strip(),'synthetic regression')
    save(D/'synthetic.json',runs)
    save(D/'resources.json',data)
    print(data,flush=True)
    check(not exceeded,'preflight_budget_exceeded: '+str(exceeded))

def read(path):
    return json.loads(path.read_bytes())

def lock_inputs(history,generate):
    from src import tasks
    p=D/'inputs.json'
    lock=D/'lock.json'
    if not p.exists():
        check(generate and not lock.exists(),'missing locked inputs')
        groups=sample(tasks.draw,history)
        save(lock,dict(binding=binding(),sha256=sha(pack(groups)+b'\n')))
        save(p,groups)
    check(read(lock)==dict(binding=binding(),sha256=sha(p.read_bytes())),'input hash')
    groups=read(p)
    isolate(groups,history)
    return groups

def batch(root,split,seqs,nets=None):
    rows=[]
    base=[binding(),read(D/'lock.json')['sha256'],split]
    for i in range(0,len(seqs),20):
        chunk=seqs[i:i+20]
        ids=list(map(fp,chunk))
        files={a:root/'checkpoints'/f'{split}_{i//20:02}_{a}.json' for a in ARMS}
        key=lambda a:base+[i,a,ids]
        have={a:checkpoint(p,key(a),None) for a,p in files.items() if p.exists()}
        if len(have)<len(ARMS):
            check(nets is not None,'incomplete checkpoint')
            start=time.perf_counter()
            fresh=[run_one(nets,x,70001 if split=='dev' else 70101) for x in chunk]
            for a,p in files.items():
                values=[row[a] for row in fresh]
                have[a]=checkpoint(p,key(a),lambda:values)
                check(have[a]==values,'resume mismatch')
            save(root/f'time_{split}_{i//20}.json',dict(seconds=time.perf_counter()-start,
                 rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,ids=ids))
            print(split,i,len(chunk),flush=True)
        check(all([v['input_fp'] for v in have[a]]==ids for a in ARMS),'row identity')
        rows.extend({a:have[a][j] for a in ARMS} for j in range(len(chunk)))
    return rows

def fidelity(row):
    return {a:compare(row[a],row['native_fp64' if a=='B00' else 'native_fp16'])
            for a in ('B00','explicit_fp16','L_on')}

def dev_gate(root,rows):
    for row in rows[:60]:
        c=fidelity(row)['B00']
        check(all(c[k] for k in ('F_out','S_term','argmax_class')) and
              c['max_abs_diff'] is not None and c['max_abs_diff']<=1e-12,'ID fidelity')
    times=[read(root/f'time_dev_{i}.json') for i in (3,4)]
    factor=200/30*1.25
    limits=read(D/'resources.json')['limits']
    measure=dict(eval_seconds=sum(t['seconds'] for t in times),
        rss_bytes=max(t['rss'] for t in times),raw_results_bytes=len(pack(rows[60:])),
        checkpoint_bytes=sum(p.stat().st_size for p in (root/'checkpoints').glob('dev_0[34]_*.json')))
    projected={k:v*factor if k!='rss_bytes' else v for k,v in measure.items()}
    gate=dict(measured=measure,projected=projected,limits=limits,
              exceeded=[k for k,v in projected.items() if v>limits[k]],dev_digest=fp(rows))
    if root==D:
        resources=read(D/'resources.json')
        resources['dev']=gate
        save(D/'resources.json',resources)
    check(not gate['exceeded'],'dev_budget_exceeded')

def execute(root,groups,m,stage):
    nets=networks(m)
    if stage in ('dev','reproduce'):
        dev=batch(root,'dev',groups['dev'],nets)
        dev_gate(root,dev)
        if stage=='dev':
            return
    else:
        dev=batch(root,'dev',groups['dev'])
        gate=read(D/'resources.json')['dev']
        check(not gate['exceeded'] and gate['dev_digest']==fp(dev),'dev gate')
    ev=batch(root,'eval',groups['eval'],None if stage=='summarize' else nets)
    if stage=='eval':
        res=read(D/'resources.json')
        times=[read(root/f'time_eval_{i}.json') for i in range(10)]
        res['eval']=dict(eval_seconds=sum(t['seconds'] for t in times),rss_bytes=max(t['rss'] for t in times),
            checkpoint_bytes=sum(p.stat().st_size for p in (root/'checkpoints').glob('*.json')))
        save(D/'resources.json',res)
        check(all(v<=res['limits'][k] for k,v in res['eval'].items()),'eval budget')
        return
    from analysis_t07 import summarize
    result=summarize(sys.modules[__name__],dev,ev,groups,m)
    check(len(pack(result))+1<=64*1024**2,'results budget')
    save(root/'results.json',result)

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    m,history=audit()
    stage,=sys.argv[1:]
    if stage=='preflight':
        check(not (D/'inputs.json').exists(),'already locked')
        save(D/'provenance.json',dict(binding=binding(),verified=m,history_count=len(history),
                                      frozen_ref=git('rev-parse','refs/icml/specs/T07').decode().strip()))
        preflight(m)
    else:
        data=read(D/'resources.json')
        check(data['binding']==binding() and not data['exceeded'],'preflight gate closed')
        groups=lock_inputs(history,stage=='generate')
        if stage=='reproduce':
            with TemporaryDirectory(dir=D) as tmp:
                execute(Path(tmp),groups,m,stage)
                check((Path(tmp)/'results.json').read_bytes()==(D/'results.json').read_bytes(),'replay')
                print('byte-identical',sha((D/'results.json').read_bytes()))
        elif stage!='generate':
            check(stage in ('dev','eval','summarize'),'stage')
            execute(D,groups,m,stage)
        else:
            print(read(D/'lock.json'))
