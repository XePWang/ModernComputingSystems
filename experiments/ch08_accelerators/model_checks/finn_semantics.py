"""Check branch counts, affine outputs and class order under two FINN BN paths."""
from pathlib import Path
import json
import math
from itertools import combinations


EXP = Path(__file__).resolve().parents[2]

def read(name):
    return json.loads((EXP / name).read_text(encoding="utf-8-sig"))


prefix = 'ch08_accelerators/accelerators/'
run, model = read(prefix+'replay_finn_bn.json'), read(prefix+'finn-cnv.json')
assert run['model'] == model['onnx_model_sha256']
old, fixed = run['original'], run['corrected']
bn = model['bn1_channel0']
gain = bn['gamma'] / math.sqrt(bn['variance'] + bn['epsilon'])
threshold = bn['mean'] - bn['beta']/gain
width = model['layers'][1]['mw']
print(f'fixed cutoff={threshold:.6f}, minimum matches={math.ceil((threshold+width)/2)}')
for side in ('left', 'right'):
    changes = [(i, x, y) for i,(x,y) in enumerate(zip(old[side]['counts'], fixed[side]['counts'], strict=True)) if x!=y]
    print(side, 'changed groups (index, original, corrected)', changes)
    for label, record in [('original',old), ('corrected',fixed)]:
        cell = record[side]
        matches = sum(cell['counts'])
        dot = 2*matches - width
        assert dot == cell['dot']
        z = gain*(dot-threshold)
        if label == 'corrected':
            assert abs(z-cell['channel0_bn'])<1e-5
        print(f"  {label}: {matches} {dot} BN={cell['channel0_bn']:.6f} fixed-rule={z:.6f}")

offset, divisor, scale, bias = run['final_affine']
assert scale/divisor > 0
for r in (old,fixed):
    scores = [(x-offset)/divisor*scale+bias for x in r['matmul']]
    assert max(abs(x-y) for x,y in zip(scores,r['scores'],strict=True))<1e-5
    top = sorted(range(len(scores)),key=scores.__getitem__,reverse=True)
    print(f'top2={top[:2]} best={scores[top[0]]:.6f} margin={scores[top[0]]-scores[top[1]]:.6f}')
def ordering(r,i,j):
    d = r['matmul'][i] - r['matmul'][j]
    return (d>0)-(d<0)
counts = {-1:0,0:0,1:0}
for i,j in combinations(range(len(old['scores'])),2):
    counts[ordering(old,i,j)*ordering(fixed,i,j)] += 1
print('strict reversals, tied in either, same strict order:', *counts.values())
