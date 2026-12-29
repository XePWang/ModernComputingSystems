"""Count ELL slots and COO entries for the archived symmetric roof matrix."""
import gzip
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]

import sys
path = Path(sys.argv[1])
with gzip.open(path, "rt", encoding="ascii") as f:
    assert "symmetric" in next(f)
    rows = (line for line in f if line.strip() and not line.startswith("%"))
    n, m, nnz = map(int, next(rows).split())
    lengths = [0] * n
    count = 0
    for line in rows:
        row, col, _ = line.split()
        i, j = int(row) - 1, int(col) - 1
        lengths[i] += 1
        if i != j:
            lengths[j] += 1
        count += 1
assert count == nnz and n == m == 1806 and sum(lengths) == 63454


def payload(k):
    tail = sum(max(length - k, 0) for length in lengths)
    return 12 * k * n + 16 * tail, tail, sum(length > k for length in lengths)


opt = min(range(max(lengths) + 1), key=lambda k: payload(k)[0])
assert opt == 30 and payload(opt) == (859968, 13113, 1320)
print("width bytes tail_entries rows_with_tail")
for k in sorted({0, opt - 1, opt, opt + 1, max(lengths)}):
    print(k, *payload(k))
print("CSR", 12 * sum(lengths) + 4 * (n + 1))
