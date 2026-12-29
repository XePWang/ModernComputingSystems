"""Recompute the data in 1.1, 1.2, 1.4, 1.6. Numbers and origin per block."""
from math import prod, log, isclose
from fractions import Fraction as F

def values():
    # OSTEP ch. 7 figures 7.2, 7.3
    area=3*100+2*10+10
    assert area==100+110+120==120+210
    yield "jobs, response (s), waiting (s)",(area/120,area/3,(area-120)/3)
    # SPEC 35592. Elapsed time for 32 copies. Use unrounded published CSV.
    t,u=283.731182,242.960210
    yield "GCC time saved / throughput gain (%)",((1-u/t)*100,(t/u-1)*100)
    ratios=[148.906752/138.592640,186.499680/159.700448,402.647712/380.612448]
    yield "geometric ratio and log contributions",(prod(ratios)**.1,*[log(q)/log(prod(ratios))*100 for q in ratios])
    # Hennessy & Patterson 5e section 1.9. The printed average CPI is rounded.
    old=F(2,100)*20/2
    first=1-old+old/10
    after=old/10/first
    second=F(1,2)+F(1,2)/F(8,5)
    assert 10*after/(1-after+10*after)==old and first>second
    yield "share, faster sqrt, all FP, optimum sqrt, new share",(old,1/first,1/second,1/(1-old),after)
    # Yang et al. Table I, BerkeleyGW GPP v5-v8
    ts=[.873,1.022,.996,.717]
    rate=[2.901,2.392,2.548,3.710]
    work=[t*r for t,r in zip(ts,rate)]
    yield "work per run (TFLOP)",work
    yield "v5 to v8 time saved, change in work, naive saving (%)",((1-ts[-1]/ts[0])*100,(work[-1]/work[0]-1)*100,(1-rate[0]/rate[-1])*100)
    # Weiss 7.5, table 7.2
    for p,s in [(4,3.76),(8,6.96)]:
        f=(p/s-1)/(p-1)
        assert isclose(1/(f+(1-f)/p),s)
        yield f"p={p} efficiency, effective serial fraction",(s/p,f)
    # Coz, table 3 & section 4.2.2. Time saved vs throughput.
    assert 20+1+22+21==64
    yield "ferret rate increase (%)",((1/(1-.2127)-1)*100,)

if __name__=="__main__":
    for name,numbers in values():
        print(name,*(format(float(v),".8g") for v in numbers))
