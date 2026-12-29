"""Reproduce documented offline experiments. Each script runs in a fresh interpreter."""
import argparse
import concurrent.futures
from pathlib import Path
import json
import math
import os
import re
import subprocess
import sys
import hashlib
import tempfile
import time

ROOT = Path(__file__).resolve().parent
BOOK = ROOT.parent
RUNS = BOOK / '.work' / 'experiments'
CONFIG = ROOT / 'replays.json'

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def compare(old, new, where=''):
    if isinstance(old, dict) and isinstance(new, dict):
        if old.keys()!=new.keys():
            raise ValueError(f"{where}: keys {list(old.keys() ^ new.keys())[:2]}")
        for k,v in old.items():
            compare(v, new[k], where+'/'+k)
    elif isinstance(old,list) and isinstance(new,list):
        if len(old)!=len(new): raise ValueError(f"{where}: lengths {len(old)} != {len(new)}")
        for n,(a,b) in enumerate(zip(old,new)):compare(a,b,where+'/'+str(n))
    elif type(old) is float and type(new) in (float,int):
        if not math.isclose(old,new,rel_tol=1e-10,abs_tol=1e-12):
            raise ValueError(f"{where}: {old} != {new}")
    elif old!=new or type(old)!=type(new):
        raise ValueError(f"{where}: {str(old)[:45]} != {str(new)[:45]}")

def run(key, item, cfg, destination):
    script = ROOT/key
    if not script.is_file() or not script.resolve().is_relative_to(ROOT):
        raise ValueError(key)
    runpath=destination/Path(key).with_suffix('')
    runpath.mkdir(parents=True,exist_ok=True)
    outdir=RUNS/Path(key).with_suffix('')
    reference=item['reference']
    outfile=outdir/(reference or 'output.json')
    outdir.mkdir(parents=True,exist_ok=True)
    def expand(token):
        if token=='$':return str(outfile)
        if token.startswith('data:'):return str(cfg.data/token[5:])
        if token.startswith('$/'):return str(outdir/token[2:])
        if token.startswith('@/'):return str(script.parent/token[2:])
        if token.startswith('~'):return str(ROOT/token[1:])
        return token
    args=[expand(k) for k in item['args']]
    python=cfg.scientific if item['environment']=='scientific' else sys.executable
    local = script.parent if cfg.cwd=='script' else BOOK
    child=dict(os.environ, PYTHONDONTWRITEBYTECODE='1',PYTHONHASHSEED='0',
               OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
               HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',BOOK_OFFLINE='1')
    child.pop('PYTHONPATH',None)
    child.pop('PYTHONOPTIMIZE',None)
    child['BOOK_INPUT_LOG']=str(runpath/'inputs.json')
    for k in ('TEMP','TMP','TMPDIR','TORCH_HOME','HF_HOME','MPLCONFIGDIR','XDG_CACHE_HOME'):
        child[k]=str(runpath)
    tag={'script':key,'cwd':cfg.cwd,'status':'error'}
    t0=time.time_ns()
    try:
        command=[python,'-X','utf8','-B',str(ROOT/'shared/common/offline.py'),str(script),*args]
        job=subprocess.run(command,cwd=local,env=child,stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT,timeout=cfg.timeout)
        (runpath/'output.txt').write_bytes(job.stdout)
        if job.returncode:
            raise ValueError(job.stdout.decode('utf8',errors='replace').strip().splitlines()[-1][:260])
        tag['status']='executed'
        if reference:
            tag['status']='mismatch'
            if not outfile.is_file() or outfile.stat().st_mtime_ns < t0-100000000:
                raise ValueError('No fresh output: '+outfile.name)
            expected=script.parent/reference
            if expected.suffix=='.npz':
                # Compare every member byte-for-byte, independently of ZIP metadata.
                from zipfile import ZipFile
                with ZipFile(expected) as a, ZipFile(outfile) as b:
                    if sorted(a.namelist())!=sorted(b.namelist()):
                        raise ValueError('NPZ members')
                    for name in a.namelist():
                        if a.read(name)!=b.read(name): raise ValueError('NPZ array: '+name)
                tag['status']='verified'
            else:
                validate_json(expected,outfile,item,tag)
                tag['status']='verified'
    except Exception as err:
        tag['detail']=str(err)[:370]
    (runpath/'status.json').write_text(json.dumps(tag,ensure_ascii=False,indent=2),encoding='utf8')
    print(tag['status'],key,tag.get('detail',''),flush=True)
    return tag

def validate_json(expected,outfile,item,tag):
    old=json.loads(expected.read_text('utf-8-sig'))
    new=json.loads(outfile.read_text('utf-8-sig'))
    for k in item.get('path_manifests', []):
        # Legacy keys include machine-dependent locations. Preserve name, hash and count.
        before=old[k]
        names={p.replace(chr(92),'/').rsplit('/',1)[-1]:v for p,v in before.items()}
        if len(names)!=len(before): raise ValueError('Ambiguous legacy filenames')
        old[k]=names
    for k in item.get('excluded_reference_fields', []):
        old.pop(k)
        tag['unchecked']=item['excluded_reference_fields']
    for k in item.get('environment_fields', []):
        env_old,env_new=old.pop(k),new.pop(k)
        if env_old!=env_new:
            tag.setdefault('versions',{})[k]=[env_old,env_new]
    compare(old,new)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--match',default='.',help='regular expression on the relative script path')
    parser.add_argument('--scientific',default=sys.executable,help='interpreter for jobs requiring NumPy and optional scientific packages')
    parser.add_argument('--list',action='store_true')
    parser.add_argument('--jobs',type=int,default=1)
    parser.add_argument('--timeout',type=int,default=300)
    parser.add_argument('--cwd',choices=['root','script'],default='root')
    parser.add_argument('--optional',action='store_true',help='use optional.json instead of the self-contained suite')
    parser.add_argument('--data',type=Path,default=BOOK/'.work'/'inputs',help='root of locally supplied input files')
    cfg=parser.parse_args()
    if cfg.jobs < 1 or cfg.timeout < 1:
        parser.error('Both --jobs and --timeout must be positive')
    cfg.data=cfg.data.resolve()
    settings=json.loads(((ROOT/'optional.json') if cfg.optional else CONFIG).read_text('utf-8'))
    active={k:v for k,v in settings.items() if re.search(cfg.match,k)}
    if not active:parser.error('No matching scripts')
    if cfg.list:
        for key in active:print(key)
        return
    if cfg.optional:
        groups=json.loads((ROOT/'inputs.json').read_text('utf8'))
        pending={name:sha for item in active.values() if 'inputs' in item
                 for name,sha in groups[item['inputs']].items()}
        wrong=[]
        for name,expected in sorted(pending.items()):
            path=cfg.data/name
            if not path.is_file():
                wrong.append('Missing: '+name)
            elif digest(path)!=expected:
                wrong.append('SHA-256 mismatch: '+name)
        if wrong:
            parser.error('Check --data and experiments/inputs.json\n'+'\n'.join(wrong))
    RUNS.mkdir(exist_ok=True,parents=True)
    destination=Path(tempfile.mkdtemp(prefix='logs-',dir=RUNS))
    print(destination,flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=cfg.jobs) as executor:
        results=list(executor.map(lambda k:run(k,active[k],cfg,destination),active))
    (destination/'summary.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
    print('Results:',destination)
    if any(r['status'] not in ('executed','verified') for r in results):sys.exit(1)
if __name__=='__main__':main()
