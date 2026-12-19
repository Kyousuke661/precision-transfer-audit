from native_4dtype_sweep import DT,key
from base import *

def main():
    idx=ld.artifact_index()
    torch.set_num_threads(1)
    v=version(__file__)
    for r in ld.valid_rows():
        net,sd=frozen(r,idx)
        p=D/'conversion'/(key(r)+'.json')
        ident=dict(version=v,artifact_sha256=r['executed']['cpu']['artifact_sha256'],source=digest(sd))
        cp=read(p) if p.exists() else {}
        if cp.get('identity')!=ident: cp=dict(identity=ident,casts={})
        for name in DT:
            if name in cp['casts']: continue
            dtype=getattr(torch,name)
            conv={k:t.to(dtype) for k,t in sd.items()}
            assert all(t.isfinite().all() for t in sd.values())
            overflow={k:int((~t.isfinite()).sum()) for k,t in conv.items() if not t.isfinite().all()}
            cp['casts'][name]=dict(converted=digest(conv),nonfinite_parameters=overflow,
                changed=sum(int((conv[k].double()!=t.double()).sum()) for k,t in sd.items()),
                rounded_to_zero=sum(int(((conv[k]==0)&(t!=0)).sum()) for k,t in sd.items()),
                frequency_changes=int((net.freq.to(dtype).double()!=net.freq.double()).sum()))
            save(p,cp)
if __name__=='__main__': main()
