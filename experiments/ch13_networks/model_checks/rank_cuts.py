"""Compare total and peak-direction traffic on balanced cuts of NPB IS."""
from pathlib import Path
import json
from itertools import combinations


EXP = Path(__file__).resolve().parents[2]

def read(name):
    return json.loads((EXP / name).read_text(encoding="utf-8-sig"))


d = read('ch12_runtimes/runtimes/npb-is.json')
for label,rows in d['native_pmpi_first_timed'].items():
    p = int(label)
    ranks = range(p)
    matrix = [[r['sendcount'] for r in row] for row in rows]
    for i in ranks:
        send = recv = 0
        for j in ranks:
            entry = rows[i][j]
            assert entry['peer']==j and entry['recvcount']==matrix[j][i]
            assert (send,recv)==(entry['sdispl'],entry['rdispl'])
            send += matrix[i][j]
            recv += matrix[j][i]
    assert sum(map(sum,matrix))==d['num_keys']
    nonlocal_keys = [matrix[i][j] for i in ranks for j in ranks if i!=j]
    print(f'p={p}: off-rank bytes={sum(nonlocal_keys)*d["bytes_per_key"]}, '
          f'largest pair={max(nonlocal_keys)} keys')
    cuts = []
    for rest in combinations(range(1,p),p//2-1):
        left = (0,)+rest
        right = set(ranks)-set(left)
        lr = sum(matrix[i][j] for i in left for j in right)
        rl = sum(matrix[j][i] for i in left for j in right)
        cuts.append((lr+rl,max(lr,rl),left,lr,rl))
    print('balanced cuts:',len(cuts),'units: keys')
    print('total, peak, left, left->right, right->left')
    print('minimum total:',min(cuts))
    print('minimum peak: ',min(cuts,key=lambda x:(x[1],x[0])))
    print('maximum total:',max(cuts))
