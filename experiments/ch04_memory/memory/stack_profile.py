"""Compute full LRU curve and paired flags from the unmodified CBP input."""
from collections import Counter,OrderedDict
from pathlib import Path
import sys
from cache_reference_trace import records,resident,reuse_distances

def record(path):
    for _,_,_,_,addr,size in records(path):
        if addr is None:
            continue
        yield from range(addr//32,(addr+size-1)//32+1)

def compare(seq,dist,n):
    sets=[OrderedDict() for _ in range(n//2)]
    cross=Counter()
    for line,d in zip(seq,dist):
        two=resident(sets[line%(n//2)],line,2)
        full=d is not None and d<n
        cross[two,full]+=1
    return [cross[False,False],cross[False,True],cross[True,False],cross[True,True]]

if __name__=='__main__':
    src=Path(sys.argv[1])
    seq=list(record(src))
    dist=list(reuse_distances(seq))
    print('references, cold, max:',len(seq),dist.count(None),max(x for x in dist if x is not None))
    print('lines full_misses mm mh hm hh')
    for n in (16,32,64,128,256,512,1024):
        row=compare(seq,dist,n)
        print(n,row[0]+row[2],*row)
    print('at 120:',dist.count(120))
