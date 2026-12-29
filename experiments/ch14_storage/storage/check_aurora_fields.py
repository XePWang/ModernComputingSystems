"""Verify IO500 SC23 Aurora 688 timing columns against all four rank files.

Usage: python check_aurora_fields.py --inputs /dir/with/9/files --output result.json
All
counts refer to the archived run. No benchmark is launched.
"""
import argparse, csv, hashlib, io, json, re, shlex, urllib.parse
from pathlib import Path

VERSION = 'f610b34751780cc00af19525c8785b8e81c99f83'
LOCATION = 'Argonne National Laboratory/Aurora/DAOS/2023/submission-688/results/2023.11.07-03.43.32/'
BASE = f'https://raw.githubusercontent.com/IO500/submission-data/{VERSION}/' + urllib.parse.quote(LOCATION)
DRIVER = 'bb08c873af21fad889838c5a4470868cb1294653'
IOR = '06fc08e147600f4e5896a5b9b2bf8f1c4a79121f'

def size(arg):
    return int(arg[:-1])*2**20 if arg.endswith('m') else int(arg)

def display(x):
    # ior-output.c, PPDouble (lines 760-782)
    return format(x, '.6f' if x<1 else '.2f' if x<3600 else '.0f')

def audit(text):
    summary = text('result_summary.txt')
    assert 'io500-sc23_v1' in summary
    result = {}
    for load in ('easy','hard'):
        for op in ('write','read'):
            phase=f'ior-{load}-{op}'
            raw=text(phase+'.txt')
            args=shlex.split(re.search(r'^Command line\s+: (.+)$',raw,re.M)[1])
            block, xfer = [size(args[args.index(k)+1]) for k in ('-b','-t')]
            n=int(re.search(r'^tasks\s+: (\d+)',raw,re.M)[1])
            assert block % xfer == 0
            moved=int(re.search(r'Using actual aggregate bytes moved = (\d+)',raw)[1])
            count,rem=divmod(moved,n*xfer)
            assert rem==0 and n==62400
            if op=='write':
                assert count==int(re.search(r'stonewalling pairs accessed min: \d+ max: (\d+)',raw)[1])
            rows=list(csv.DictReader(io.StringIO(text(phase+'.csv'))))
            assert len(rows)==n and all(int(r['rank'])==i and r['access']==op for i,r in enumerate(rows))
            access=[float(r['runtime']) for r in rows]
            incl=[float(r['runtime-with-openclose']) for r in rows]
            assert all(a<=b for a,b in zip(access,incl))
            # PrintReducedResult receives local latency at rank 0, not the reduced minlatency.
            # ior.c lines 791-799. Denominator uses configured transfers per block.
            denominator=block//xfer
            rank0_field=access[0]/denominator
            rank0_mean=access[0]/count
            out=raw.strip().splitlines()[-1].split()
            assert out[0]==op and display(rank0_field)==out[3], (phase,rank0_field,out)
            score,phase_s=map(float,re.search(r'\[RESULT\]\s+'+phase+r'\s+(\S+) GiB/s : time (\S+)',summary).groups())
            ior_s=moved/2**30/score
            assert display(ior_s)==out[9] and max(incl)<=ior_s<=phase_s
            # ior.c lines 769-784. IOPS has a different denominator than bandwidth.
            iops=int(out[2])
            xfer_s=n*count/iops
            assert display(xfer_s)==out[7]
            if load=='easy' and op=='write':
                print('465,60587: transfer interval, enclosing interval, difference',
                      [(access[i],incl[i],incl[i]-access[i])for i in (465,60587)])
            result[phase]=dict(tasks=n,configured_transfers_per_block=denominator,actual_transfers_per_task=count,
                               transfer_bytes=xfer,rank0_access_s=access[0],rank0_access_per_actual_transfer_s=rank0_mean,
                               min_rank_access_s=min(access),min_rank=access.index(min(access)),
                               printed_latency_s=out[3],rank0_field_before_rounding_s=rank0_field,
                               min_rank_field_before_rounding_s=min(access)/denominator,
                               ior_transfer_s_derived=xfer_s,ior_open_to_close_s_derived=ior_s,
                               max_rank_incl_s=max(incl),slowest_incl_rank=incl.index(max(incl)),
                               phase_s=phase_s,IOPS=iops,bytes_transferred=moved)
    return result

def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--inputs',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    srcs={}
    def text(name):
        p=args.inputs/name
        b=p.read_bytes()
        srcs[name]=hashlib.sha256(b).hexdigest()
        return b.decode('utf8')
    result=audit(text)
    report=dict(archive=BASE,io500=DRIVER,ior=IOR,sha256=srcs,results=result)
    args.output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    for k,q in result.items():
        print(k,q['printed_latency_s'],q['rank0_field_before_rounding_s'],q['rank0_access_per_actual_transfer_s'])
if __name__=='__main__':
    run()
