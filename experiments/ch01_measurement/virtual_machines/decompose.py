"""Split the actual sum of squares into within-launch and between-launch terms."""
from pathlib import Path
import bz2, json, math, statistics, hashlib
import sys
file=Path(sys.argv[1])
raw=file.read_bytes()
assert hashlib.sha256(raw).hexdigest()=='1650301f6700ec7f17327ec922bdf57dbfd3c52264edf6c54c8f5fd3f26b0186'
data=json.loads(bz2.decompress(raw))['wallclock_times']['richards:Hotspot:default-java']
assert len(data)==30 and all(len(row)==2000 for row in data)
for cut in [0,1500]:
    rows=[[1000*t for t in row[cut:]] for row in data]
    mean=statistics.fmean
    avgs=list(map(mean,rows))
    grand=mean(avgs)
    b,r=len(rows),len(rows[0])
    within=math.fsum((x-u)**2 for row,u in zip(rows,avgs) for x in row)
    between=r*math.fsum((u-grand)**2 for u in avgs)
    total=math.fsum((x-grand)**2 for row in rows for x in row)
    assert math.isclose(total,within+between)
    print(r,grand,within,between,between/total,math.sqrt(total/(b*r-1)/(b*r)),statistics.stdev(avgs)/math.sqrt(b))

for program in ('richards','fannkuch_redux'):
    rows=json.loads(bz2.decompress(raw))['wallclock_times'][program+':Hotspot:default-java']
    assert len(rows)==30 and all(len(row)==2000 for row in rows)
    diff=[1000*(mean(row[1500:])-mean(row)) for row in rows]
    se=statistics.stdev(diff)/math.sqrt(len(rows))
    half=2.04523*se
    print(program, sum(x>0 for x in diff),mean(diff),se,mean(diff)-half,mean(diff)+half)
