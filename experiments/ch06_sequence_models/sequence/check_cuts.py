"""Recompute fixed-score scale and frozen Mamba kernels from local forward passes."""
from pathlib import Path
import math
import json
import sys

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
def load(name):
    return json.loads((folder / (name + '.json')).read_text(encoding='utf-8-sig'))

mla = load('mla-absorb')
rows = mla['positions']
for scale in [1 / math.sqrt(192), mla['softmax_scale']]:
    z = [scale*(r['content_score']+r['rotary_score']) for r in rows]
    weights = [math.exp(x-max(z)) for x in z]
    p = [x / math.fsum(weights) for x in weights]
    if scale == mla['softmax_scale']:
        assert max(abs(a-b['probability']) for a,b in zip(p,rows)) < 1e-12
    print(scale, p[0],p[-1],sum(x*r['explicit_value_coordinate_0'] for x,r in zip(p,rows)))

m = load('mamba-kernel')
a,b,c,u,dt = (m[k] for k in ('a','B','C','u','dt'))
rank = len(a[0])
for cut in range(1,len(u)):
    left = [[c[t][i]*math.prod(a[j][i] for j in range(cut,t+1))
             for i in range(rank)] for t in range(cut,len(u))]
    right = [[dt[h]*b[h][i]*math.prod(a[j][i] for j in range(h+1,cut))
              for h in range(cut)] for i in range(rank)]
    err = max(abs(sum(left[t-cut][i]*right[i][h] for i in range(rank))-m['K'][t][h])
              for t in range(cut,len(u)) for h in range(cut))
    hist = sum(left[-1][i]*sum(right[i][h]*u[h] for h in range(cut)) for i in range(rank))
    new = sum(m['K'][-1][h]*u[h] for h in range(cut,len(u)))
    assert err < 2e-14 and abs(hist+new-sum(m['K_times_u'][-1]))<2e-12
    print(cut,err,hist,new,hist+new)
