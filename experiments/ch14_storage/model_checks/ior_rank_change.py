"""Compare IOR slow-rank sets with and without open/close time."""
from pathlib import Path
import json
import csv
from hashlib import sha256


EXP = Path(__file__).resolve().parents[2]

def read(name):
    return json.loads((EXP / name).read_text(encoding="utf-8-sig"))


d = read('ch14_storage/storage/aurora-fields.json')
import sys
folder = Path(sys.argv[1])
for case in ('ior-easy-write','ior-hard-write'):
    f = folder/(case+'.csv')
    assert sha256(f.read_bytes()).hexdigest()==d['sha256'][f.name]
    with f.open(encoding='utf8',newline='') as stream:
        rows = list(csv.DictReader(stream))
    ranks = {int(r['rank']):(float(r['runtime']),float(r['runtime-with-openclose'])) for r in rows}
    n = len(ranks)
    assert len(rows)==n==d['results'][case]['tasks']
    order = [sorted(ranks,key=lambda i:-ranks[i][k]) for k in (0,1)]
    cutoff = n//100
    groups = []
    for k in (0,1):
        edge = ranks[order[k][cutoff-1]][k]
        groups.append({i for i,t in ranks.items() if t[k]>=edge})
    overlap = groups[0] & groups[1]
    print(f'{case}: slowest 1% with ties, counts={list(map(len,groups))} common={len(overlap)}')
    for i in (order[0][0],order[1][0],order[0][-1]):
        transfer,total = ranks[i]
        position = [1+sum(t[k]>ranks[i][k] for t in ranks.values()) for k in (0,1)]
        print(f'  rank={i} slow positions={position} transfer={transfer:.6f}s '
              f'including open/close={total:.6f}s gap={total-transfer:.6f}s')
