"""Verify all tree certificates independently of NetworkX or generator using Python's standard library.
Run python -B -X utf8 experiments/ch13_networks/collectives/check_witness.py from monograph root.
"""

from pathlib import Path as _Path
_src = _Path(__file__).resolve().parent
_exp = _src.parents[1]
_book = _exp.parent
_out = _book / ".work/experiments" / _src.relative_to(_exp) / _Path(__file__).stem
_out.mkdir(parents=True, exist_ok=True)

from collections import Counter
import ast
from fractions import Fraction
import hashlib
import json
from pathlib import Path

D = Path(__file__).resolve().parent
topo = D/'mi250.json'
assert hashlib.sha256(topo.read_bytes()).hexdigest()=='793bdce739e3d59de06acbd81668db349f6c562347f25d1b0886f2ffa915a48e'
V=json.loads(topo.read_text('utf8'))
def verify(mode):
    witness = json.loads((D/f'witness-{mode}.json').read_text('utf8'))
    table = (D/f'forest-{mode}.json').read_bytes()
    assert hashlib.sha256(table).hexdigest()==witness['tree_sha']
    n=16 if mode.endswith('half') else 32
    k,U=witness['k'],Fraction(witness['U'])
    assert witness['n']==n and Fraction(witness['algbw'])==n*k/U
    edge={}
    m=n//2
    for i in range(n):
        for j in range(n):
            if i//m==j//m and (val:=V['MI250_ADJ_MAT'][i%m][j%m]):
                edge[i,j]=val*V['xGMI_BW']
        edge[n,i]=edge[i,n]=V['MI250_IB_BW']
    count=Counter()
    traffic=Counter()
    detours=Counter()
    extras=[]
    for row in json.loads(table):
        src,qty,paths=row['root'],row['count'],row['edges']
        assert 0<=src<n and type(qty) is int and qty>0 and len(paths)==n-1
        count[src]+=qty
        dest=set(range(n))-{src}
        links=set()
        incoming=[]
        for path in paths:
            assert len(path)==2 or (len(path)==3 and path[1]==n)
            u,v=path[0],path[-1]
            assert 0<=u<n and v in dest
            dest.remove(v)
            links.add((u,v))
            for a,b in zip(path,path[1:]):
                assert (a,b) in edge
                traffic[a,b]+=qty
                if a>=2 and b<2: incoming.append([a,b])
            if len(path)==3:detours[u//m,v//m]+=qty
        assert sum(u//m!=v//m for u,v in links)==1
        if len(incoming)>int(src>=2): extras.append([src,qty,incoming])
        seen={src}
        layers=[[src]]
        while len(seen)<n:
            new={v for u,v in links if u in seen}-seen
            assert new
            layers.append(sorted(new))
            seen |= new
        assert layers==row['layers']
    assert count==Counter({i:k for i in range(n)})
    assert all(amt<=int(edge[e]*U) for e,amt in traffic.items())
    cut={e:b for e,b in edge.items() if e[0]>=2 and e[1]<2}
    prev=max(Fraction(int(b*U)-int((b*U).denominator==1),b) for b in edge.values())
    need=(n-2)*k
    # This one cut proves infeasibility for every smaller U. All trees above are the witness at U.
    assert sum(int(prev*b) for b in cut.values())<need<=sum(traffic[e] for e in cut)
    assert sum(traffic.values())==witness['physical'] and sum(traffic[e] for e in cut)==witness['entering_first_pair']
    if mode.startswith('auto'):
        assert (n-2)*k==sum(cut.values())*U
        assert Fraction(V['xGMI_BW']*(n-2),sum(cut.values())).denominator==k
    return dict(n=n,k=k,previous=str(prev),U=str(U),bottleneck=sum(cut.values()),required=need,
                prior_capacity=sum(int(prev*b) for b in cut.values()), actual=sum(traffic[e] for e in cut),
                capacity=sum(int(U*b) for b in cut.values()),extras=extras,switch_passes={str(k):v for k,v in detours.items()})
results=[verify(c) for c in ['1','3','4','auto','1half','autohalf']]
print(results)
(_out/'witness-check.json').write_text(json.dumps(results,indent=2),encoding='utf8')
