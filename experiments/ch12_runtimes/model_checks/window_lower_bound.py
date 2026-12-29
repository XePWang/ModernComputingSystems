"""Bound completion time using precedence-induced windows on the Cholesky DAG."""
from pathlib import Path
import math
from collections import defaultdict
import json
from functools import cache


EXP = Path(__file__).resolve().parents[2]

# Each row contains a task index, its predecessor indices and its duration in ns.
src = EXP/'ch12_runtimes/runtimes/cholesky-dag.json'
parents, children, cost = {}, defaultdict(set), {}
for i, deps, duration in json.loads(src.read_text(encoding='utf8')):
    assert i not in parents and duration >= 0
    parents[i] = set(deps)
    for j in deps:
        children[j].add(i)
    cost[i] = duration

def delays(graph):
    @cache
    def delay(i):
        return max((delay(j)+cost[j] for j in graph[i]),default=0)
    return {i:delay(i) for i in cost if cost[i]}

head, tail = delays(parents), delays(children)
span = max(head[i]+cost[i] for i in head)
work = sum(cost.values())
print('tasks, work_ns, span_ns:',len(head),work,span)
windows = []
for a in set(head.values()):
    for b in set(tail.values()):
        w = sum(cost[i] for i in head if head[i]>=a and tail[i]>=b)
        if w:
            windows.append((w,a,b))
assert all(a+b<span for w,a,b in windows)
needed = max((w+span-a-b-1)//(span-a-b) for w,a,b in windows)
print('workers necessary for span, work only / window test:',math.ceil(work/span),needed)
for p in sorted({2,8,9,needed-1,needed}):
    t,a,b,w = max((a+b+w/p,a,b,w) for w,a,b in windows)
    print(f'p={p}: simple_ms={max(span,work/p)/1e6:.6f} '
          f'window_ms={max(span,t)/1e6:.6f} head_ns={a} tail_ns={b} work_ns={w}')
