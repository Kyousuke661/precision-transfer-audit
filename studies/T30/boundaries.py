"""CPU probes, including nonrepresentable FP64 midpoints as exact rationals."""
from fractions import Fraction
import math
import sys
from pathlib import Path
import prospective as p

torch = p.torch


def probes():
    rounding = {}
    for d,bits in p.BITS.items():
        cases = []
        for sign in (-1,1):
            for side,mid in (("inner",1-Fraction(1,2**(bits+1))),
                             ("outer",1+Fraction(1,2**bits))):
                center = float(sign*mid)
                for x in (math.nextafter(center,-math.inf),center,math.nextafter(center,math.inf)):
                    a = torch.tensor(x,dtype=p.F)
                    got = p.rt(a,d).item()
                    via = p.rt(a.float(),d).item()
                    exact_side = abs(Fraction(x)) > mid if side=="outer" else abs(Fraction(x)) < mid
                    neighbor = 1+2**(1-bits) if side=="outer" else 1-2**(-bits)
                    expected = sign*(neighbor if exact_side else 1)
                    cases.append(dict(midpoint=str(sign*mid),side=side,input=x,
                                      exact_midpoint=Fraction(x)==sign*mid,actual=got,
                                      via_float32=via,ideal_direct=expected,
                                      double_rounding_signature=got==via and got!=expected))
        rounding[d] = cases
    limits = {}
    for d,exp in (("float16",15),("bfloat16",127)):
        b = p.BITS[d]
        largest = torch.finfo(getattr(torch,d)).max
        midpoint = largest+2**(exp-b)
        tiny = torch.finfo(getattr(torch,d)).tiny*2**(1-b)
        limits[d] = []
        for sign in (-1,1):
            for x in (tiny/2,tiny,largest,math.nextafter(largest,math.inf),
                      math.nextafter(midpoint,0),midpoint,math.nextafter(midpoint,math.inf),
                      2.**(exp+1)):
                a = torch.tensor(sign*x,dtype=p.F)
                limits[d].append(dict(input=a.item(),output=p.number(p.rt(a,d).item())))
    updates = []
    for kind in "CE":
        for rho in (1.5,2.,2.5):
            for x in (.5,1.,2.**52,1e308,(rho-1)/rho):
                for sign in (-1,1):
                    u = torch.tensor([sign*x],dtype=p.F)
                    y,mid = p.update(u,kind,rho)
                    updates.append(dict(kind=kind,rho=rho,u=u.item(),y=p.number(y.item()),
                                        stages={k:p.number(v.item()) for k,v in mid.items()},
                                        reason=p.failure(dict(**mid,y_t=y,h_t=y),0)))
    return dict(rounding=rounding,limits=limits,updates=updates,
                bf16_double_rounding_observed=any(r["double_rounding_signature"]
                                                  for r in rounding["bfloat16"]))


if __name__=="__main__":
    p.atomic(Path(sys.argv[1]),p.encode(probes()))
