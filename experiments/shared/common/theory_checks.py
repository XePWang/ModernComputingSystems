"""Arithmetic independent of LaTeX. Keys refer to the chapter bibliographies."""
from fractions import Fraction as Q
from statistics import geometric_mean, harmonic_mean
from math import prod
from cmath import exp, pi


def main():
    # Ch 1, SPEC CPU 2017, selected Base Ratio, benchmarks in table order.
    results = {
        "br01HPE": [4.51,8.54,14.0,2.54,8.76,11.7,4.50,4.13,16.2,21.1],
        "br01Super": [5.93,9.72,10.8,4.86,9.22,9.92,4.91,4.55,9.45,6.05]}
    scores = [(geometric_mean(r),harmonic_mean(r)) for r in results.values()]
    assert scores[0][0]>scores[1][0] and scores[0][1]<scores[1][1]
    for key,(g,h) in zip(results,scores):
        print(key, f"geometric {g:.6f}, harmonic {h:.6f}")
    # Ch 9, br09CMOS Eq. 5.35: fF, V, MHz, one charge per cycle.
    e = 15*Q(5,2)**2
    assert e == Q('93.75')
    print("br09CMOS",float(e),"fJ",float(e*500/1000),"uW")
    # Ch 14, s11hdf Figs. 4-5. Cold chunk per row vs. once per chunk.
    row = 717*4
    chunk = prod([4,30,9])*row
    total = 15*chunk
    assert total == 46461600 and chunk//row == 1080
    print("s11hdf",chunk,row,"amplification",chunk//row,"cold GB",total*(chunk//row)/1e9)
    # Ch 16, Philly table 4 and Ghodsi et al. table 1. Ties go to B.
    print("sched13Philly",float(1-Q('98.0')/Q('114.8')))
    capacity = [9,18]
    demand = {'A':[1,4],'B':[3,1]}
    count = dict.fromkeys(demand,0)
    trace = []
    left = capacity.copy()
    while min(left)>0:
        key = min(('B','A'),key=lambda k:max(Q(count[k]*v,c) for v,c in zip(demand[k],capacity)))
        if any(a<b for a,b in zip(left,demand[key])):
            break
        left = [a-b for a,b in zip(left,demand[key])]
        count[key]+=1
        trace.append((key,*left))
    assert count == {'A':3,'B':2} and left == [0,4]
    print("sched13DRF",trace)
    # Ch 19, same initial particle IDs before and after RCB.
    assert sum([292,69,0,0]) == sum([86,91,89,95]) == 361
    print("sysLammpsBalance",361,"max 292 -> 95")
    # Ch 20, br20DSP, example 3.7. Direct, wrapped and DFT routes.
    x, h = [1,3,2,4],[2,1,3]
    n = len(x)
    linear = [0]*(len(x)+len(h)-1)
    for i,u in enumerate(x):
        for j,v in enumerate(h):
            linear[i+j] += u*v
    circle = [sum(linear[t::n]) for t in range(n)]
    def dft(a,sign=-1):
        return [sum(v*exp(sign*2j*pi*t*k/n) for t,v in enumerate(a)) for k in range(n)]
    X,H = dft(x),dft(h+[0])
    Y = [p*q for p,q in zip(X,H)]
    assert max(abs(u-v) for u,v in zip(Y,[60,2,-16,2]))<1e-12
    assert max(abs(u/n-v) for u,v in zip(dft(Y,1),circle))<1e-12
    assert circle == [12,19,10,19]
    print("br20DSP",linear,"folded and inverse DFT",circle)


if __name__ == "__main__":
    main()
