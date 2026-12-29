"""Local replay checks. Python audit hooks are a guardrail, not a security sandbox."""
import sys
from pathlib import Path
import runpy
import os

def main():
    base=Path(__file__).resolve().parents[3]
    script=Path(sys.argv[1]).resolve()
    if not script.is_relative_to(base/'experiments'):
        raise ValueError(script)
    seen=set()
    prefix=os.path.normcase(str(base/'experiments')+os.sep)
    def check(event,args):
        if event in ('socket.connect','socket.getaddrinfo'):
            raise RuntimeError('Local replay only')
        if event=='open':
            path,mode,flags=args
            if isinstance(path,(str,bytes)):
                name=os.path.abspath(os.fsdecode(path))
                if os.path.normcase(name).startswith(prefix):
                    seen.add(name[len(prefix):].replace(chr(92),'/'))
            if isinstance(path,(str,bytes)) and flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC):
                if os.fsdecode(path)==os.devnull:return
                dest=Path(os.fsdecode(path)).resolve()
                if not dest.is_relative_to(base/'.work'/'experiments'):
                    raise RuntimeError(f'Write outside experiment work area: {dest}')
    sys.addaudithook(check)
    sys.path[0]=str(script.parent)
    sys.argv=sys.argv[1:]
    try:
        runpy.run_path(str(script),run_name='__main__')
    finally:
        if 'BOOK_INPUT_LOG' in os.environ:
            import json
            Path(os.environ['BOOK_INPUT_LOG']).write_text(json.dumps(sorted(seen),indent=2),encoding='utf8')
if __name__=='__main__':main()
