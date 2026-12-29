"""Enumerate NCCL's two abstract inter-node trees from the parent of each rank.

Optional --library checks every edge against compiled NCCL v2.21.5-1 trees.cc.
"""

import argparse
import ctypes
import json
from collections import Counter
from pathlib import Path


def base_parent(rank, size):
    if rank == 0:
        return -1
    bit = rank & -rank
    candidate = (rank ^ bit) | (2 * bit)
    return candidate if candidate < size else rank ^ bit


def parents(size):
    initial = [base_parent(rank, size) for rank in range(size)]
    if size % 2:
        rename = lambda r: (r + 1) % size
    else:
        rename = lambda r: size - 1 - r
    other = [-1] * size
    for rank, parent in enumerate(initial):
        other[rename(rank)] = rename(parent) if parent >= 0 else -1
    return initial, other


def check(size, library):
    one, two = parents(size)
    levels, middle = [], []
    kids = []
    for tree in (one, two):
        child = {rank:[] for rank in range(size)}
        for rank,parent in enumerate(tree):
            if parent >= 0:
                child[parent].append(rank)
        kids.append(child)
        middle.append({k for k,v in child.items() if v})
        root, = (k for k,p in enumerate(tree) if p == -1)
        frontier = [root]
        counts = []
        while frontier:
            counts.append(len(frontier))
            frontier = [c for p in frontier for c in child[p]]
        assert sum(counts) == size and max(map(len, child.values())) <= 2
        levels.append(counts)
    if library:
        func = library.ncclGetDtree
        func.argtypes = [ctypes.c_int,ctypes.c_int] + [ctypes.POINTER(ctypes.c_int)]*8
        func.restype = ctypes.c_int
        for rank in range(size):
            out = [ctypes.c_int(-1) for _ in range(8)]
            assert func(size,rank,*(ctypes.byref(v) for v in out)) == 0
            for i,tree in enumerate((one,two)):
                parent, left, right, unused = [v.value for v in out[4*i:4*i+4]]
                assert parent == tree[rank] and sorted(c for c in (left,right) if c >= 0) == kids[i][rank]
    intersection = sorted(middle[0] & middle[1])
    return dict(size=size, roots=[one.index(-1),two.index(-1)],
                edges=[size-1,size-1], internal=[len(x) for x in middle],
                shared_internal=intersection, levels=levels,
                depths=[len(x)-1 for x in levels],
                internal_roles_histogram=dict(sorted(Counter(
                    int(r in middle[0])+int(r in middle[1]) for r in range(size)).items())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    lib = ctypes.CDLL(str(args.library.resolve())) if args.library else None
    # 12 and 13 are illustrated in the tagged source. 4096 is 24576/6,
    # Summit's node count at the largest GPU run in Jeaugey's 2019 article.
    data = [check(n,lib) for n in (12,13,4096)]
    args.output.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
