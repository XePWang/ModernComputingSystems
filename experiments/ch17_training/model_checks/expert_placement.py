"""Exhaustive two-node placements of the recorded OLMoE routes, one group per rank."""
from itertools import combinations
from collections import Counter
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]

DATA = EXP / 'ch17_training/training'


d = json.loads((DATA / 'olmoe-dispatch.json').read_text(encoding='utf8'))
assert d['model_revision'] == '6d84c48581ece794365f2b8e9cfb043c68ade9c5'
routes = [r for sentence in d['rows'] for r in sentence['experts']]
assert d['experts'] == 64 and len(routes) == 27
assert all(len(set(r)) == len(r) == 8 for r in routes)
frequency = Counter(e for r in routes for e in r)
assert [frequency[i] for i in range(64)] == d['counts']
assert frequency[6] == 24 and sum(frequency.values()) == 216
groups = [{e // 4 for e in r} for r in routes]
universe = set(range(16))
witness = {}
hist = Counter()
for rest in combinations(range(1, 16), 7):
    left = {0, *rest}
    right = universe - left
    work = sum(frequency[e] for g in left for e in range(4*g, 4*g+4))
    split = sum(bool(r & left and r & right) for r in groups)
    copies = sum(len({(e // 4) in left for e in r}) for r in routes)
    assert copies == len(routes) + split
    key = max(work, 216 - work), split
    hist[key] += 1
    witness.setdefault(key, [0, *rest])
    if rest == tuple(range(1, 8)):
        print('contiguous', key, copies, copies * 4, 'KiB')
assert sum(hist.values()) == 6435
print('peak_assignments split_rows copies KiB layouts_at_point left_groups')
best = 28
for key in sorted(hist):
    peak, split = key
    if split < best:
        print(peak, split, 27+split, 4*(27+split), hist[key], witness[key])
        best = split
