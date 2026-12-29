"""Recompute the worked traces in print chapter 15. Run with Python 3.10+.
The figures use the authors' event order, not pixel positions or estimated times.
"""

from pathlib import Path as _Path
_src = _Path(__file__).resolve().parent
_exp = _src.parents[1]

from collections import Counter
from itertools import combinations, product
from math import comb, expm1, isclose, sqrt
from pathlib import Path
import json

BASE = Path(__file__).resolve().parent


def archived(stem):
    folder = (_exp / "ch14_storage/storage") if stem=="bgl-lustre" else BASE
    return json.loads((folder / f"{stem}.json").read_text(encoding="utf-8"))


def rollback():
    # Elnozahy et al., CSUR 34(3), fig. 7, m0..m7. Number the black bars
    # on each process 0,1,2. 3 means no such saved prefix on that line.
    # sender, first local checkpoint including send, receiver, first including receive
    edges = [(1, 1, 0, 1), (2, 1, 1, 1), (0, 2, 2, 1), (1, 2, 0, 2),
             (2, 2, 1, 2), (0, 3, 2, 2), (2, 3, 1, 3), (1, 3, 0, 3)]

    def broken(p):
        return [i for i, (a, s, b, r) in enumerate(edges) if p[b] >= r and p[a] < s]

    feasible = [p for p in product(range(3), repeat=3) if not broken(p)]
    trace = [(2, 2, 2)]
    messages = []
    while holes := broken(trace[-1]):
        i, = holes
        messages.append(i)
        _, _, b, r = edges[i]
        p = list(trace[-1])
        p[b] = r - 1
        trace.append(tuple(p))
    assert feasible == [trace[-1]] == [(0, 0, 0)] and messages == list(range(5, -1, -1))
    return dict(checked=27, consistent=feasible, trace=trace, messages=messages)


def placement():
    # Wang et al., Gemini, fig. 3a,b. Identical host sets listed once.
    bad = {}
    for name, groups in {"pair": [{1, 2}, {3, 4}],
                         "ring": [{1, 2}, {2, 3}, {3, 4}, {1, 4}]}.items():
        bad[name] = [f for f in combinations(range(1, 5), 2) if any(s <= set(f) for s in groups)]
    # coefficient of z^2 in ((1+z)^2 - z^2)^2
    coeff = sum(comb(2, i)*comb(2, 2-i) for i in range(2) if 2-i < 2)
    assert [6-len(bad[k]) for k in ["pair", "ring"]] == [coeff, 2] == [4, 2]
    return bad


def checkpoint():
    # Bautista-Gomez et al., SPECFEM3D weak scaling. Use seconds.
    m, c, observed = 12*3600, 2, 6*60
    lo, hi = 0., float(m)
    for _ in range(70):
        t = (lo + hi)/2
        if t/m + expm1(-(t+c)/m) > 0:
            hi = t
        else:
            lo = t
    young = sqrt(2*c*m)

    def overhead(t):
        return c/t + t/(2*m)

    a = observed/young
    assert isclose(overhead(observed)/overhead(young), (a+1/a)/2)
    assert round(t, 2) == 414.36 and round(young, 2) == 415.69
    return dict(root=t, first_order=young, overhead_at_360=overhead(observed),
                first_order_min=overhead(young), scr_coverage=(59+104)/191)


def iterator():
    # Mohan et al., CheckFreq, fig. 5. Compare the two red frames in panel (b).
    order = [1, 5, 8, 2, 6, 4, 7, 3]
    actual = Counter(order[:4]+[4, 2, 1, 5])
    missed = sorted((Counter(order)-actual).elements())
    repeated = sorted((actual-Counter(order)).elements())
    assert missed == [3, 6, 7] and repeated == [1, 2, 5]
    return dict(missing=missed, repeated=repeated, restored=order[4:])


def observations():
    obs = archived('reshard-observed')
    pts = [0, 334, 667, 1000]
    rows = [[max(0, min(b, j+250)-max(a, j)) for j in range(0, 1000, 250)]
            for a, b in zip(pts, pts[1:])]
    nonempty = sum(bool(x) for row in rows for x in row)
    assert rows == [[250, 84, 0, 0], [0, 166, 167, 0], [0, 0, 83, 250]]
    assert obs["totals"] == {"logical_tensor_bytes": sum(map(sum, rows))*513*4,
                             "requested_container_bytes": nonempty*515320,
                             "file_api_data_bytes_returned": 3124830}
    missing = archived('dcp-missing-shard')['results']
    assert [r["local_completed"] for r in missing] == [False, False, True]
    assert all(set(r["failures"]) == {"0", "1"} for r in missing)
    gray = archived('gray-observed')
    changes = {f'{r["physical_step"]}{r["variable"]}': r["unequal"] for r in gray['resume_stoch']}
    assert (changes['701U'], changes['701V'], changes['702V']) == (262144, 0, 224548)
    assert not any(r["unequal"] for r in gray['resume_quiet'])
    minute = archived('bgl-lustre')['busiest_minute']
    assert minute['distinct_locations'] == minute['entries'] == 480
    assert len(minute['per_rack']) == 39
    return dict(rows=rows, reads=nonempty*2, **obs['totals'], different_cells=changes,
                alerts=minute['entries'], racks=len(minute['per_rack']))


if __name__ == '__main__':
    for test in (rollback, placement, checkpoint, iterator, observations):
        print(test.__name__, json.dumps(test()))
