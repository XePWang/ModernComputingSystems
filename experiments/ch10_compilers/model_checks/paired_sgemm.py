"""Compare SGEMM variants with paired measurements and equal-code controls."""
from pathlib import Path
import json
from statistics import median


EXP = Path(__file__).resolve().parents[2]

def read(name):
    return json.loads((EXP / name).read_text(encoding="utf-8-sig"))


d = read('ch10_compilers/compilers/sgemm-allocation.json')
rows = {v['cap']:v for v in d['variants'] if v['arch']==d['device']['arch']}
group = [cap for cap,r in rows.items() if r['sass_sha256']==rows[None]['sass_sha256']]
assert len(group)==3 and len({r['result_sha256'] for r in rows.values()}) == 1
n = d['device']['measured_rounds']
times = {k:v['kernel_ms'] for k,v in rows.items()}
assert all(len(v)==n for v in times.values())
print('same SASS:',group,'rounds:',n)
for k,t in times.items():
    diff = [x-y for x,y in zip(times[None],t)]
    print(f'cap={k} median={median(t):.6f} ms paired saving={median(diff):+.6f} ms '
          f'faster than uncapped={sum(x>0 for x in diff)}/{n}')
for k in (80,64):
    gap = [min(times[c][j] for c in group)-times[k][j] for j in range(n)]
    print(f'cap={k} faster than all controls={sum(x>0 for x in gap)}/{n} '
          f'gap vs fastest control=[{min(gap):+.6f},{max(gap):+.6f}] ms')
