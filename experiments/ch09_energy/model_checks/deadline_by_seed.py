"""Choose minimum-energy configurations with mean and per-run deadlines."""
from pathlib import Path
import math
import csv
from collections import defaultdict
from hashlib import sha256
from statistics import mean


EXP = Path(__file__).resolve().parents[2]

import sys
source = Path(sys.argv[1])

def rows(name, expected):
    p = source/name
    assert sha256(p.read_bytes()).hexdigest() == expected
    with p.open(encoding='utf8', newline='') as f:
        for r in csv.DictReader(f):
            if r['dataset']=='librispeech':
                yield r

epochs = defaultdict(list)
for r in rows('summary_train.csv','076b35615349ee624403006e5ad67fd9ebda92af690c7750f8bb0c2ab92c0cf4'):
    if r['target_metric']=='40':
        epochs[int(r['batch_size'])].append(float(r['target_epoch']))
points = {}
for r in rows('summary_power_v100.csv','f0b066dd1a451bd78f730e001ac3a7c411979bc7f0846f12c1a9fb604aa90628'):
    b = int(r['batch_size'])
    if epochs[b] and all(map(math.isfinite,epochs[b])):
        times = [e*float(r['time_per_epoch']) for e in epochs[b]]
        points[b,int(r['power_limit'])] = (times,mean(times)*float(r['average_power']))
assert len(points)==105
print(len(points), 'configurations')
deadline = mean(points[48,175][0])
for limit in (deadline,round(deadline)):
    for name,stat in [('mean',mean),('all runs',max)]:
        e,choice,t = min((e,k,t) for k,(t,e) in points.items() if stat(t)<=limit)
        hits = sum(x<=limit for x in t)
        print(f'{limit:.2f}s {name}: batch,cap={choice} mean={mean(t):.2f}s '
              f'max={max(t):.2f}s on time={hits}/{len(t)} mean energy={e:.2f}J')
