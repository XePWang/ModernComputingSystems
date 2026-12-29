"""Read the official CBP 2025 integer sample, using its documented binary record format."""
import argparse
from collections import Counter
import gzip
import hashlib
from pathlib import Path
import struct

TRACE_SHA256="b0f1389085ff737b813b58e03950e45060df29e58cf1433b07f9556800edd810"
BRANCH={3,4,5,9,10,11}
U64=struct.Struct("<Q")


def records(path):
    compressed=path.read_bytes()
    assert hashlib.sha256(compressed).hexdigest()==TRACE_SHA256
    buf=gzip.decompress(compressed)
    pos=0
    while pos<len(buf):
        pc=U64.unpack_from(buf,pos)[0]
        kind=buf[pos+8]
        assert kind in set(range(8))|{9,10,11}
        pos+=9
        addr,size,taken,target=None,None,None,pc+4
        if kind in (1,2):
            addr=U64.unpack_from(buf,pos)[0]
            size=buf[pos+8]
            pos+=10+(kind==2)
        if kind in BRANCH:
            taken=buf[pos]
            pos+=1
            assert taken in (0,1) and (kind==3 or taken==1)
            if taken:
                target=U64.unpack_from(buf,pos)[0]
                pos+=8
        pos+=1+buf[pos]
        num_out=buf[pos]
        pos+=1
        out_regs=buf[pos:pos+num_out]
        assert all(reg<66 for reg in out_regs)
        pos+=num_out+sum(16 if 32<=reg<64 else 8 for reg in out_regs)
        yield pc,kind,taken,target,addr,size
    assert pos==len(buf)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace",type=Path)
    bins=Counter(row[1] for row in records(ap.parse_args().trace))
    print("Source macro-instructions:",sum(bins.values()),"per class:",sorted(bins.items()))
