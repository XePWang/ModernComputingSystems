"""Disjoint wall-clock-second windows of public Azure traces. Count
the work associated with requests arriving in a window, not actual service."""

from pathlib import Path as _Path
_src = _Path(__file__).resolve().parent
_exp = _src.parents[1]
_book = _exp.parent
_out = _book / ".work/experiments" / _src.relative_to(_exp) / _Path(__file__).stem
_out.mkdir(parents=True, exist_ok=True)

import csv,hashlib,json,sys
from collections import defaultdict
from pathlib import Path
here=Path(__file__).resolve().parent
root=_book
p=Path(sys.argv[1]) if len(sys.argv)>1 else (_exp / "shared/datasets/azure")
def analyze(file):
    rows=defaultdict(list)
    with file.open() as f:
        for idx,r in enumerate(csv.DictReader(f),1):
            assert int(r['GeneratedTokens'])>=1
            rows[r['TIMESTAMP'][:19]].append((idx,int(r['ContextTokens']),int(r['GeneratedTokens'])))
    def summarize(when):
        a=rows[when];prompt=sum(x[1] for x in a);out=sum(x[2] for x in a)
        return dict(timestamp=when,first=a[0][0],last=a[-1][0],requests=len(a),prompt=prompt,output=out,decode=out-len(a))
    by_req=max(rows,key=lambda t:len(rows[t]))
    by_in=max(rows,key=lambda t:sum(x[1] for x in rows[t]))
    by_out=max(rows,key=lambda t:sum(x[2] for x in rows[t]))
    return dict(sha256=hashlib.sha256(file.read_bytes()).hexdigest(),peak_count=summarize(by_req),peak_in=summarize(by_in),peak_out=summarize(by_out))
res={k:analyze(p/(k+'.csv')) for k in ['conv','code']}
print(res)
(_out/'windows.json').write_text(json.dumps(res,indent=2)+'\n',encoding='utf8')
