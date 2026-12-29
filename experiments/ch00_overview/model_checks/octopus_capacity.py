"""Maximum simultaneous cross-island pairs, with a certificate from each residual cut."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import csv
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]

DATA = Path(sys.argv[1])


file = DATA / 'oct.csv'
assert sha256(file.read_bytes()).hexdigest() == '9cb42dc1cb7d121f075e0db4a460d1f70ec57b8e95f74f188571dd9d3fda160d'
adj = [set() for _ in range(96)]
for r in csv.DictReader(file.read_text(encoding='utf8').splitlines()):
    adj[int(r['server'])].add(int(r['pool']))
assert all(len(s) == 8 for s in adj)
assert Counter(p for s in adj for p in s) == Counter({p: 4 for p in range(192)})

def optimum(left, right, common, limit):
    cap = {}
    for h in left:
        cap['S', h] = 1
        for p in sorted(adj[h] & common):
            cap[h, ('in', p)] = 16
    for p in sorted(common):
        cap[('in', p), ('out', p)] = limit
    for h in right:
        cap[h, 'T'] = 1
        for p in sorted(adj[h] & common):
            cap[('out', p), h] = 16
    res = defaultdict(dict)
    for (a, b), c in cap.items():
        res[a][b], res[b][a] = c, 0
    value = 0
    while True:
        prev, queue = {'S': None}, ['S']
        for a in queue:
            for b, c in res[a].items():
                if c and b not in prev:
                    prev[b] = a
                    queue.append(b)
        if 'T' not in prev:
            break
        b = 'T'
        while b != 'S':
            a = prev[b]
            res[a][b] -= 1
            res[b][a] += 1
            b = a
        value += 1
    cut = [(a, b, c) for (a, b), c in cap.items() if a in prev and b not in prev]
    pairs = []
    for p in sorted(common):
        x = [h for h in left if res['in', p].get(h, 0)]
        y = [h for h in right if res[h].get(('out', p), 0)]
        assert len(x) == len(y) <= limit
        pairs.extend((a, p, b) for a, b in zip(x, y))
    assert value == len(pairs) == sum(c for a, b, c in cut)
    assert len({h for a, p, b in pairs for h in [a, b]}) == 2 * value
    assert all(p in adj[a] & adj[b] for a, p, b in pairs)
    if '--cert' in sys.argv:
        print('limit', limit, 'pairs', pairs, 'cut', cut)
    return value

print('islands reachable_pairs common_devices exclusive shared')
hist = Counter()
for i, j in combinations(range(6), 2):
    left, right = [range(16*k, 16*k+16) for k in (i, j)]
    cross = [adj[u] & adj[v] for u in left for v in right]
    hist.update(map(len, cross))
    common = set.union(*cross)
    opt = [optimum(left, right, common, c) for c in (1, 16)]
    assert opt[0] <= opt[1]
    print(i, j, sum(map(bool, cross)), len(common), *opt)
assert hist == {0: 3422, 1: 406, 2: 12}
