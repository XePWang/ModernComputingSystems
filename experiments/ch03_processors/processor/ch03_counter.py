"""Smith 两位饱和计数器在 CBP 公开整数轨迹上的复算。只重放已知实际路径。"""

from pathlib import Path as _Path
_src = _Path(__file__).resolve().parent
_exp = _src.parents[1]

import argparse
import json
from statistics import median
from collections import Counter
from itertools import islice
from pathlib import Path

from cbp_trace import BRANCH, records
from tage_folded_trace import replay, path_mix

HERE = Path(__file__).resolve().parent


def check(path):
    # Smith 1981 的低位异或散列。把 CBP 记录中的字节 PC 作为输入。
    stream = islice((r for r in records(path) if r[1] in BRANCH),4096)
    bank = [0]*16
    same_pc = {}
    misses = Counter()
    rows = []
    for event,(pc, kind, taken, *_) in enumerate(stream):
        if kind != 3:
            continue
        index = (pc ^ (pc >> 4)) & 15
        before = bank[index]
        own = same_pc.get(pc,0)
        change = 2*taken-1
        bank[index] = min(1,max(-2,before+change))
        same_pc[pc] = min(1,max(-2,own+change))
        misses.update(total=1,shared=int((before>=0)!=taken),separate=int((own>=0)!=taken))
        if index==12:
            rows.append((event,hex(pc),before,int(before>=0),taken,bank[index],own))
    print("direction misses",misses, "PCs",len(same_pc))
    print("slot 12: saturated/total",sum(x[2]==x[5] for x in rows),len(rows))
    segment = [x for x in rows if 1130<=x[0]<=1172]
    for row in segment:
        print(row)
    assert misses['total']==2899 and len(rows)==252
    assert sum(x[2]==x[5] for x in rows)==72
    assert [x[0] for x in segment]==[1130,1133,1169,1172]
    assert [x[2] for x in segment]==[-1,0,-1,0]
    assert [x[5] for x in segment]==[0,-1,0,1]
    assert len(same_pc)==301 and misses['shared']==1192 and misses['separate']==174
    assert [x[6] for x in segment]==[0,0,1,-1]
    assert [x[4] for x in segment]==[1,0,1,1]


def check_index(path):
    result = replay(path, 4096)
    expected = json.loads((HERE/'tage-folded.json').read_text(encoding='utf-8'))
    # The JSON record uses string keys for the type histogram.
    assert json.loads(json.dumps(result)) == expected
    pair = result['same_pc_opposite_results']
    for item in (pair['a'],pair['b']):
        pc = int(item['pc'],16) >> 2
        h = int(item['past130_directions_newest_right'],2) & 31
        path_term = path_mix(int(item['path16'],16),1,5)
        assert ((pc & 511),((pc >> 9) & 511),h,path_term)==(146,367,4,18)
        assert ((pc ^ (pc >> 9) ^ h ^ path_term) & 511)==491==item['slot'][0]
        assert ((pc ^ h ^ (h<<1)) & 511)==158==item['tag'][0]
        print('TAGE event/slots/tags',item['event'],item['slot'],item['tag'])
    print('checked history updates',result['verified_updates'])


def check_forwarding():
    data=json.loads((HERE/'native-forwarding.json').read_text(encoding='utf-8'))
    assert data['control_pairs']==524288
    for run in data['runs']:
        by_name=run['probe_raw_ns']
        assert len(by_name)==9 and all(len(samples)==31 for samples in by_name.values())
        costs={k:median(v)/data['control_pairs'] for k,v in by_name.items()}
        assert costs == run['probe_median_ns_per_pair']
        print('recorded cpu',run['logical_cpu'],{k:round(v,3) for k,v in costs.items()})


if __name__=='__main__':
    default = (_exp / "shared/datasets/cbp/sample_int_trace.gz")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('trace',type=Path,nargs='?',default=default)
    trace=ap.parse_args().trace
    check(trace)
    check_index(trace)
    check_forwarding()
