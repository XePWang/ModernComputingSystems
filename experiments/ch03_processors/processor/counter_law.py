"""Trace replay vs. independent trials with the same empirical taken rate."""
from pathlib import Path
import sys
from collections import defaultdict
from itertools import islice
from cbp_trace import records, BRANCH

def counts(seq):
    p = sum(seq) / len(seq)
    q = 1-p
    state, misses = 2, 0
    law = [0,0,1,0]
    finite = 0.
    for bit in seq:
        misses += int((state>=2) != bool(bit))
        state = min(3,max(0,state+2*bit-1))
        finite += sum(law[:2])*p + sum(law[2:])*q
        a,b,c,d = law
        law = [(a+b)*q,a*p+c*q,b*p+d*q,(c+d)*p]
    return [len(seq),sum(seq),misses,finite,len(seq)*p*q/(p*p+q*q)]

if __name__ == '__main__':
    src = Path(sys.argv[1])
    banks = [defaultdict(list),defaultdict(list)]
    for pc,kind,taken,*_ in islice((t for t in records(src) if t[1] in BRANCH),4096):
        if kind == 3:
            banks[0][pc].append(taken)
            banks[1][(pc^(pc>>4))&15].append(taken)
    for bank in banks:
        print([sum(x) for x in zip(*(counts(seq) for seq in bank.values()))])
        for i in sorted(bank,key=lambda k:-len(bank[k]))[:5]:
            print(hex(i),counts(bank[i]),''.join(map(str,bank[i][:60])))
