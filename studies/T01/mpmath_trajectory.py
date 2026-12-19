from base import *
from mpmath import mp
import mpmath, random, time
from stage3src.oracle import REFERENCES
from stage3src.spec import GROUP
mp.dps=120
TASK='s3_state_tracking'
TARGETS={'glm-5.4':(2,8,0,16,6,4,'d52ab4840bef3ba92318e9ec965beb42708d6899ac8d467adcc4b85d3868eeaa'),
         'deepseek-v4-pro':(1,0,6,12,63,8,'f7ec8a875dc52ec579372a7fe8e4c9f2aaf4a948557faf57a1fdcb1a649bef78')}
REF=P.parent/'icml_review'
def oracle(seq):
    return GROUP.index(REFERENCES[TASK](tuple(GROUP[i] for i in seq))[0][0])
MUL=[[oracle([i,j]) for j in range(6)] for i in range(6)]
def fmt(x):
    return mp.nstr(x,mp.dps,min_fixed=0,max_fixed=0) if x else '0.0e+0'
def val(v):
    return mp.mpf(float(v))

def structure(w,sd):
    _,tok,z,tmp,c,n,_=TARGETS[w]
    glm=w=='glm-5.4'
    target={k:torch.zeros_like(v) for k,v in sd.items()}
    for i in range(8): target['W_E.weight'][i,[tok+max(0,i-2),z,c]]=1
    for i in range(6): target['head.weight'][i,z+i]=1
    for block in range(2):
        pre=f'blocks.{block}.'
        a={k[len(pre):]:v for k,v in target.items() if k.startswith(pre)}
        a['q.weight'][:2*n,c]=sd['blocks.0.q.weight'][:2*n,c]
        a['k.weight'][:2*n:2,c]=sd['blocks.0.k.weight'][0,c]
        for i in range(6):
            a['v.weight'][i,z+i]=a['o.weight'][tmp+i,i]=1
            for slot,col in [(36+i if glm else i,z+i),(42+i,tmp+i)]:
                a['fc1.weight'][slot,col]=1
                a['fc2.weight'][col,slot]=-1
            for j in range(6):
                u=6*i+j+(0 if glm else 6)
                a['fc1.weight'][u,[tmp+i,tok+j]]=2 if glm else 1
                a['fc1.bias'][u]=-3 if glm else -1.5
                a['fc2.weight'][z+MUL[i][j],u]=1 if glm else 2
    assert all(torch.equal(target[k],v) for k,v in sd.items())

def dense(sd,freq,seq):
    # All heads, channels, residuals and biases. No lag or gate simplification.
    a={k:mp.matrix([[val(x) for x in row] for row in t.reshape(len(t),-1).tolist()]) for k,t in sd.items()}
    N=len(seq)+1
    x=mp.matrix([list(a['W_E.weight'][i,:]) for i in [1]+[j+2 for j in seq]])
    def rotate(y):
        for i in range(N):
            for j in range(0,64,2):
                angle=i*val(freq[j//16,(j%16)//2])
                co,si=mp.cos(angle),mp.sin(angle)
                u,v=y[i,j],y[i,j+1]
                y[i,j],y[i,j+1]=u*co-v*si,u*si+v*co
        return y
    def linear(x,name):
        y=x*a[name+'.weight'].T
        if name+'.bias' in a: y+=mp.ones(N,1)*a[name+'.bias'].T
        return y
    for step in range(2*ld.steps(len(seq))+1):
        yield x,linear(x,'head')
        if step==2*ld.steps(len(seq)): break
        p=f'blocks.{step%2}.'
        q,k=map(rotate,[linear(x,p+'q'),linear(x,p+'k')])
        v=linear(x,p+'v')
        att=mp.zeros(N,64)
        for j in range(0,64,16):
            sl=slice(j,j+16)
            scores=q[:,sl]*k[:,sl].T/4
            weights=mp.zeros(N,N)
            for i in range(N):
                row=[mp.exp(scores[i,m]) for m in range(i+1)]
                den=mp.fsum(row)
                for m,u in enumerate(row): weights[i,m]=u/den
            att[:,sl]=weights*v[:,sl]
        h=x+linear(att,p+'o')
        x=h+linear(linear(h,p+'fc1').apply(lambda t:max(t,0)),p+'fc2')

def kernel(w,sd,freq,L):
    structure(w,sd)
    _,_,_,_,c,n,_=TARGETS[w]
    q=list(map(val,sd['blocks.0.q.weight'][:2*n,c]))
    scale=val(sd['blocks.0.k.weight'][0,c])/4
    f=list(map(val,freq[0,:n]))
    scores=[scale*mp.fsum(q[2*j]*mp.cos(d*u)-q[2*j+1]*mp.sin(d*u)
                          for j,u in enumerate(f)) for d in range(L+1)]
    a=[mp.exp(s-scores[1]) for s in scores]
    den=[mp.fsum(a[:i+1]) for i in range(L+1)]
    assert den[-1]<2 and a[1]==1
    return a,den,scores[1]-max(scores[:1]+scores[2:])

def sparse(seq,a,den):
    # Each site holds at most one nonzero. Only lag one's channel can
    # exceed 1/2, but every lag on that channel enters the dot product.
    L=len(seq)
    labels=[0]*(L+1)
    values=[mp.one]*(L+1)
    yield labels,values
    for _ in range(2*ld.steps(L)):
        new=[mp.one]
        ids=[0]
        active=[[] for _ in GROUP]
        for i in range(L+1):
            if values[i]: active[labels[i]].append((i,values[i]))
            if i==0: continue
            k=labels[i-1]
            v=mp.zero
            if values[i-1]:
                numerator=mp.fdot((a[i-j],u) for j,u in active[k])
                v=max(mp.zero,2*(numerator/den[i])-1)
            ids.append(MUL[k][seq[i-1]] if v else 0)
            new.append(v)
        labels,values=ids,new
        yield labels,values

def validate(w,sd,freq):
    seq=[i%6 for i in range(16)]
    a,den,_=kernel(w,sd,freq,len(seq))
    z=TARGETS[w][2]
    maxerr=mp.zero
    for t,((x,y),(labels,values)) in enumerate(zip(dense(sd,freq,seq),sparse(seq,a,den))):
        for i,token in enumerate([1]+[v+2 for v in seq]):
            row=list(map(val,sd['W_E.weight'][token]))
            row[z]=mp.zero
            row[z+labels[i]]=values[i]
            maxerr=max(maxerr,max(abs(u-v) for u,v in zip(row+row[z:z+6],list(x[i,:])+list(y[i,:]))))
    assert t==2*ld.steps(len(seq)) and maxerr<mp.mpf('1e-100')
    return dict(L=len(seq),sequence=seq,max_absolute_error=fmt(maxerr),half_steps=t,
                compared='all residual coordinates and readout logits at every position including BOS and initialization')

def trajectory(seq,k):
    a,den,gap=k
    trace=[]
    truth=0
    for t,(labels,values) in enumerate(sparse(seq,a,den)):
        i=min(t,len(seq))
        if 0<t<=len(seq): truth=MUL[truth][seq[t-1]]
        trace.append(dict(t=t,i=i,maximum=fmt(values[i]),defect=fmt(1-values[i]),
                          correct_channel=truth,correct_value=fmt(values[i] if labels[i]==truth else 0),
                          final_logits=[fmt(values[-1] if labels[-1]==j else 0) for j in range(6)]))
    assert truth==oracle(seq)
    return dict(trajectory=trace,logits=trace[-1]['final_logits'],prediction=labels[-1],
                all_zero=not values[-1],gap=fmt(gap),first_defect=next((r for r in trace if mp.mpf(r['defect'])),None),
                first_zero=next((r['t'] for r in trace if not mp.mpf(r['maximum'])),None))

@torch.inference_mode()
def native(sd,seqs,dtype):
    net=ld.model(TASK,'looped').eval().to(dtype)
    net.load_state_dict(sd)
    x=torch.tensor([[1]+[2+i for i in seq] for seq in seqs])
    y=net(x,ld.steps(len(seqs[0])))[:,-1]
    assert y.dtype==dtype and y.isfinite().all()
    return [dict(logits=row.tolist(),prediction=int(row.argmax()),all_zero=bool((row==0).all())) for row in y]

def cache(path,identity,fn):
    if path.exists():
        cp=read(path)
        if cp['identity']==identity: return cp['result']
    start=time.perf_counter()
    result=fn()
    save(path,dict(identity=identity,result=result,elapsed_s=time.perf_counter()-start))
    return result

def main():
    torch.set_num_threads(1)
    source=Path('upgrade_experiment_results.json')
    summary=REF/'execution_summary.json'
    v=dict(version(__file__),mpmath=mpmath.__version__,dps=mp.dps,census=sha(source),review=sha(summary))
    idx=ld.artifact_index()
    samples=ld.dataset(TASK,'OOD-16x')
    seed=42
    index=random.Random(seed).randrange(len(samples))
    ex=samples[index]
    real=[GROUP.index(x) for x in ex.x]
    assert GROUP[oracle(real)]==ex.y[0]
    result=dict(version=v,sampling=dict(seed=seed,index=index,label=ex.y[0],dataset_sha256=batch_hash(samples)),
                interpretation='120 decimal digits, numerical approximation only. Zero ties choose index 0.',circuits={})
    for w,(chain,_,_,_,c,_,expected) in TARGETS.items():
        r=next(r for r in ld.valid_rows() if (r['writer'],r['task'],r['arm'],r['chain'])==(w,TASK,'looped',chain))
        net,sd=frozen(r,idx)
        ref=read(summary)[w]
        assert sha(idx[expected])==expected==ref['split']['weight_sha256']==r['executed']['cpu']['artifact_sha256']
        assert batch_hash(samples)==ref['split']['dataset_sha256']
        gap=read(source)['phase1b']['unmasking']['circuits'][w]['conditions']['gap_24']['fp32']
        assert gap['identity']['artifact_sha256']==expected
        scaled={k:v.clone() for k,v in sd.items()}
        for j in range(2): scaled[f'blocks.{j}.k.weight'][:32]*=gap['key_scale_factor']
        h=digest(scaled)
        assert h==gap['identity']['weight_sha256']
        checks={}
        for path in sorted((REF/'checks').glob(w+'_gap24_*.json')):
            cp=read(path)
            meta=cp['identity']
            if meta['condition']!='gap24': continue
            assert meta['weight_fp32_sha256']==h and meta['artifact_sha256']==expected
            tag=path.stem[len(w)+1:]
            assert ref[tag]=={k:cp['result'][k] for k in ref[tag]}
            checks[tag]=dict(path=str(path),sha256=sha(path),weight_fp32_sha256=h,summary_matches=True)
        assert len(checks)==6
        out=result['circuits'][w]=dict(artifact_sha256=expected,chain=chain,checks=checks,
            key_scale_factor=gap['key_scale_factor'],K_fp32=float(scaled['blocks.0.k.weight'][0,c]),
            gap24_sha256=h,original_state_sha256=digest(sd),freq=net.freq.tolist(),cases={})
        for cond,weights,L in [('native',sd,512),('gap24',scaled,64)]:
            common=dict(version=v,writer=w,artifact=expected,tensor_sha256=digest(weights),freq=out['freq'],condition=cond)
            def run(tag,identity,fn):
                return cache(D/'mp_checkpoints'/f'{w}_{cond}_{tag}.json',dict(common,**identity),fn)
            out[cond+'_validation']=run('dense',{},lambda:validate(w,weights,net.freq))
            print(w,cond,out[cond+'_validation'],flush=True)
            for split,seqs in [('pair',[[1]+[0]*(L-1),[1]+[0]*(L-2)+[1]])]+([('OOD-16x',[real])] if cond=='native' else []):
                ident=dict(split=split,sequences=seqs,sampling=result['sampling'])
                cases=out['cases'][cond+'_'+split]=[dict(L=len(s),sequence=s,expected=oracle(s)) for s in seqs]
                for name,dtype in [('fp32',torch.float32),('fp64',torch.float64)]:
                    rows=run(split+'_'+name,ident,lambda:native(weights,seqs,dtype))
                    for row,case in zip(rows,cases): case[name]=row
                    if cond=='native' and split=='pair':
                        out[name+'_reference_match']=[row['logits'] for row in rows]==ref[name]['logits']
                k=kernel(w,weights,net.freq,len(seqs[0]))
                for i,s in enumerate(seqs):
                    cases[i]['mp']=run(split+f'_mp_{i}',dict(ident,i=i),lambda:trajectory(s,k))
                    print(w,cond,split,i,cases[i]['mp']['first_zero'],flush=True)
    save(D/'mpmath_trajectories.json',result)

if __name__=='__main__': main()
