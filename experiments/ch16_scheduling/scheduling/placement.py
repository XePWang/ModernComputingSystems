"""Integer feasibility analysis of Ghodsi et al. NSDI 2011 Fig. 8.
All demand vectors are the paper's. Compute the highest sorted vector
of normalized dominant shares for independent static phases, not the
observed dynamic execution order of Mesos. No real-valued solver needed."""
from fractions import Fraction as F
from itertools import product
import argparse, json
from pathlib import Path
C=(4,14)
N=48
def feasible(d,x,y,n):
    return all(x*d[0][j]+y*d[1][j]<=n*c for j,c in enumerate(C))
def score(d,x,y):
    return tuple(max(F(count*a,N*b) for a,b in zip(req,C)) for count,req in zip((x,y),d))
def case(d):
    m=score(d,1,1)
    s=min(1/sum(F(d[i][j],N*C[j])/m[i] for i in range(2)) for j in range(2))
    per=[(x,y) for x,y in product(range(C[0]+1),repeat=2) if feasible(d,x,y,1)]
    def best(points):
        v=max(tuple(sorted(score(d,x,y))) for x,y in points)
        return {'lexicographic_max':list(map(str,v)),'winners':[
            {'x':x,'y':y,'shares':list(map(str,score(d,x,y)))} for x,y in sorted(points) if tuple(sorted(score(d,x,y)))==v]}
    pooled={(x,y) for x,y in product(range(N*C[0]+1),repeat=2) if feasible(d,x,y,N)}
    p={(0,0)}
    for _ in range(N):p={(x+i,y+j) for x,y in p for i,j in per}
    winners=best(p)
    assert p<=pooled
    return {'requests':d,'one_node_patterns':per,'continuous':[str(s/a) for a in m],
            'pooled_integer':best(pooled),'per_node_integer':winners}
if __name__=='__main__':
    r=[case(d) for d in [((1,10),(1,1)),((2,4),(1,3)),((1,7),(1,4))]]
    assert all([(r[i]['per_node_integer']['winners'][0]['x'],r[i]['per_node_integer']['winners'][0]['y'])==p
               for i,p in enumerate([(48,144),(48,96),(44,78)])])
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    ap.parse_args().output.write_text(json.dumps(r, indent=2)+'\n', encoding='utf8')
