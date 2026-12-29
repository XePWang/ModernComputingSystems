"""Measure simultaneous idle intervals on two CPUs within a runnable wait."""
from pathlib import Path
import json


EXP = Path(__file__).resolve().parents[2]

def read(name):
    return json.loads((EXP / name).read_text(encoding="utf-8-sig"))


d = read('ch11_isolation/isolation/perfetto-systemui.json')
start, end = 0, d['duration_ns']
spans = d['slices']
cpus = sorted({s['cpu'] for s in spans})
assert len(cpus)==2
cuts = sorted({t for s in spans for t in (s['start'],s['stop'])})
assert cuts[0]==start and cuts[-1]==end
states = []
for a,b in zip(cuts,cuts[1:]):
    here = [s for s in spans if s['start']<=a and s['stop']>=b]
    assert sorted(s['cpu'] for s in here) == cpus
    states.append((a,b,tuple(s['idle'] for s in sorted(here,key=lambda x:x['cpu']))))

def summarize(a,b):
    totals = [0,0]
    both = run = longest = 0
    for left,right,idle in states:
        n = max(0,min(b,right)-max(a,left))
        if not n:
            continue
        for j in range(2):
            totals[j] += idle[j]*n
        if all(idle):
            both += n
            run += n
            longest = max(longest,run)
        else:
            run = 0
    lower,upper = max(0,sum(totals)-(b-a)),min(totals)
    assert lower <= both <= upper
    print(f'{a-start}:{b-start} marginal={totals} bound=[{lower},{upper}] '
          f'joint={both} ({both/(b-a):.2%}) longest={longest}')

mid = (start+end)//2
print('ns, CPUs',cpus)
for a,b in [(start,end),(start,mid),(mid,end)]:
    summarize(a,b)
