"""MPICH Fig. 12. Count payload chunks and track a full source set at every step.
Use from monograph root:
python -B -X utf8 experiments/ch13_networks/collectives/count_13.py
"""

from pathlib import Path as _Path
_src = _Path(__file__).resolve().parent
_exp = _src.parents[1]
_book = _exp.parent
_out = _book / ".work/experiments" / _src.relative_to(_exp) / _Path(__file__).stem
_out.mkdir(parents=True, exist_ok=True)

import json
from pathlib import Path
D=Path(__file__).resolve().parent
E=list('ABCDEFGH')
P=range(13)
X={i:{j:frozenset([i]) for j in E} for i in P}
R=[0,2,4,6,8,10,11,12]
pairs=[(i,i+1) for i in range(0,10,2)]
exact=frozenset(P)
stages=[]
def transfer(label, msgs):
    before={i:dict(X[i]) for i in P}
    for u,v,h,merge in msgs:
        for j in h:
            if merge:
                assert not before[v][j] & before[u][j]
                X[v][j] = before[u][j] | before[v][j]
            else:
                X[v][j] = before[u][j]
    stages.append(dict(label=label,sent=sum(len(h) for _,_,h,_ in msgs),messages=msgs))
def values():
    return {i:{k:sorted(v) for k,v in X[i].items()} for i in R}
transfer('exchange_halves',[(a,b,E[4:],True) for a,b in pairs]+[(b,a,E[:4],True) for a,b in pairs])
transfer('return_second',[(b,a,E[4:],False) for a,b in pairs])
snapshots=[values()]
for stride in [1,2,4]:
    keep={}
    msgs=[]
    for i,u in enumerate(R):
        half=len(X[u])//2
        blocks=sorted(X[u])
        sel=half if (i & stride) else 0
        keep[u]=blocks[sel:sel+half]
        msgs.append((u,R[i^stride],blocks[half-sel:2*half-sel],True))
    transfer('scatter_'+str(stride),msgs)
    for u in R:
        X[u]={j:X[u][j] for j in keep[u]}
    snapshots.append(values())
assert ''.join(list(X[u])[0] for u in R)=='AECGBFDH'
assert all(next(iter(X[u].values()))==exact for u in R)
for stride in [4,2,1]:
    transfer('gather_'+str(stride),[(u,R[i^stride],sorted(X[u]),False) for i,u in enumerate(R)])
    snapshots.append(values())
transfer('return_results',[(a,b,E,False) for a,b in pairs])
assert all(set(X[u])==set(E) and all(s==exact for s in X[u].values()) for u in P)
m=[s['sent'] for s in stages]
assert m==[40,20,32,16,8,8,16,32,40]
assert sum(m)==212 and 2*(len(P)-1)*len(E)==192
result=dict(total_blocks=sum(m),minimum_blocks=192,actual_vectors=sum(m)/len(E),minimum_vectors=24,stages=stages,snapshots=snapshots)
(_out/'mpich13.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
print(m,sum(m),sum(m)/len(E),[(u,list(snapshots[3][u])) for u in R])
