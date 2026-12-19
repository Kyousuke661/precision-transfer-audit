"""Independent first-defect calculation in absolute RoPE coordinates."""
from base import *
from mpmath_trajectory import TARGETS,mp,val,fmt,cache
def measure(sd,freq,c,case):
    # At t=1 all sites previously held e, so BOS, r, e have states e,r,e.
    # At t=2 the r contribution at site 2 comes solely from site 1.
    def vec(kind,pos):
        x=list(map(val,sd['blocks.1.'+kind+'.weight'][:16,c]))
        out=[]
        for j,f in enumerate(freq[0]):
            a,b=x[2*j:2*j+2]
            u=pos*val(f)
            out.extend([a*mp.cos(u)-b*mp.sin(u),b*mp.cos(u)+a*mp.sin(u)])
        return out
    q=vec('q',2)
    scores=[mp.fdot(q,vec('k',i))/4 for i in range(3)]
    ratios=[mp.exp(scores[i]-scores[1]) for i in (0,2)]
    d=2*sum(ratios)/(1+sum(ratios))
    err=abs(d-mp.mpf(case['mp']['first_defect']['defect']))
    assert err<mp.mpf('1e-100') and case['mp']['first_defect']['t']==2
    return dict(defect=fmt(d),difference=fmt(err),self_gap=fmt(scores[1]-scores[2]),
                bos_gap=fmt(scores[1]-scores[0]),inside_literal_interval=bool(mp.mpf('1e-55')<=d<=mp.mpf('1e-25')))
def main():
    path=D/'mpmath_trajectories.json'
    data=read(path)
    idx=ld.artifact_index()
    results={}
    for w,(_,_,_,_,c,_,h) in TARGETS.items():
        r=next(r for r in ld.valid_rows() if r['executed']['cpu']['artifact_sha256']==h)
        net,sd=frozen(r,idx)
        ident=dict(version=version(__file__),input=sha(path),artifact=h)
        results[w]=cache(D/'mp_checkpoints'/f'{w}_seed_check.json',ident,
                         lambda:measure(sd,net.freq,c,data['circuits'][w]['cases']['native_pair'][0]))
    save(D/'seed_check.json',dict(results=results,formula='2*(exp(-self_gap)+exp(-bos_gap))/(1+exp(-self_gap)+exp(-bos_gap))',
         disposition='HUMAN_GATE: magnitude hypothesis outside stated range; keep traces and distinguish collapse from seed magnitude.'))
    print(results)
if __name__=='__main__': main()
