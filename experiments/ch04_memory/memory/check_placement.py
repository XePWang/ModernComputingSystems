"""Recompute §8.1–8.7 from the cited figures and the original BCSSTK14 file.
Run from ModernComputingSystems. An optional argument points at the archive in
Matrix Market format. All other inputs are transcribed, not machine timings.
"""

from pathlib import Path as _Path
_src = _Path(__file__).resolve().parent
_exp = _src.parents[1]

from collections import Counter
import gzip
import hashlib
from math import ceil, gcd
from pathlib import Path
from statistics import median
import sys


def roof(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == "9ec9a34b7df5c84a819ded555a2ef2cb398127b593d24bcd88f5e407b1eaa1aa"
    rows = Counter()
    pairs = set()
    with gzip.open(path, "rt", encoding="latin1") as data:
        header = next(line for line in data if not line.startswith("%"))
        assert tuple(map(int, header.split())) == (1806, 1806, 32630)
        for line in data:
            i, j, value = line.split()
            i, j = int(i), int(j)
            assert 1 <= j <= i <= 1806 and float(value) and (i, j) not in pairs
            pairs.add((i, j))
            rows[i] += 1
            if i != j:
                rows[j] += 1
    assert len(pairs) == 32630 and len(rows) == 1806
    assert median(rows.values()) == 37 and Counter(rows.values())[1] == 40
    rounds = Counter(ceil(n / 32) for n in rows.values())
    assert rounds == {1: 526, 2: 1280}
    nnz = sum(rows.values())
    slots = sum(32 * k * v for k, v in rounds.items())
    padded = len(rows) * max(rows.values())
    assert (nnz, slots, padded) == (63454, 98752, 86688)
    print("BCSSTK14", digest, rounds, "ELL unused", 1-nnz/padded,
          "vector CSR unused", 1-nnz/slots)
    print("CSR, COO bytes", 12*nnz+4*(len(rows)+1), 16*nnz)
    print("Hamm/scircuit vector CSR upper bound", 958936/(32*170998))


def tiles():
    # CUDA §5.2.3, Harris, Böhm kernel 6.
    assert [(65536//(512*n))*16 for n in (64, 65)] == [32, 16]
    for stride in (32, 33):
        banks = {(8+i*stride) % 32 for i in range(32)}
        assert len(banks) == 32//gcd(32, stride)
    print("SGEMM FLOP/request byte", 2*128**2*4096/(2*128*4096*4+2*128**2*4))
    print("TPU weight 64 KiB us", [2**16*1e6/x for x in (30*2**30, 34e9)], 256/700)
    print("LSTM1 packing", [600**2/(ceil(600/d)*d)**2 for d in (256, 512)])
    # Eyeriss JSSC Tables II, III, V and FINN Table 3.
    assert 4*64*13**2*4*9*64*6 == 4*384*13**2*256*9 == 598081536
    print("Eyeriss GMAC/s, GMAC/J, time saved", 2.66/.1153,
          2.66/.1153/.278, (115.3-103.5)/115.3)
    print("FINN SFC-max, SFC-fix J/frame", 21.2/12361e3, 8.1/12.2e3)
    assert 18*2*28**2 == 28224 and 64*512 == 32768
    print("CNV bound per second", 200e6/32768)


def attention():
    ops = 4*8448**2*16*128*4
    print("FA3 table 2", ops, [ops/(t*1e9) for t in (3.538, 4.021, 4.105)])
    r = n = d = 128
    assert 5*2*r*n*d//8192 == 2560
    # FA4 Fig 3. The two blocks divide the output rows and combine the keys.
    for blocks, inputs, exchange, total in [(1, 2048, 0, 3328), (2, 1536, 384, 2688)]:
        own = r//blocks
        assert own*(blocks*n)*d == r*n*d
        write_read = own*d*4*2//128
        assert inputs + 256 + exchange + write_read == total
        print(blocks, "CTA", own, blocks*n, d, "dQ cycles", write_read, "total", total)
    print("FA4 Fig 4, 32k full/cuDNN and Triton, causal/cuDNN",
          1613/1517, 1613/703, 1576/1266)


if __name__ == "__main__":
    tiles()
    attention()
    roof(Path(sys.argv[1]) if len(sys.argv)>1 else _src/"inputs/bcsstk14.mtx.gz")
