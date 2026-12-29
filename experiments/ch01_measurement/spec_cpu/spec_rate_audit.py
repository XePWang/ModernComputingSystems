"""Recompute Dell's SPECrate2017_int scores from SPEC submission 35592."""
import csv
import hashlib
import io
import math
from pathlib import Path
import statistics
import sys

URL = "https://www.spec.org/cpu2017/results/res2023q2/cpu2017-20230409-35592.csv"
DIGEST = "cf1bab5884c4612cd50ac2366fcde32dc3b725638db22c01a177e1d3cd2026e9"


def audit(source):
    if hashlib.sha256(source).hexdigest() != DIGEST:
        raise ValueError("Expected the pinned SPEC result 35592.")
    rows = list(csv.reader(io.StringIO(source.decode("utf-8-sig"))))
    full_start = rows.index(["Full Results Table"])
    selection_start = rows.index(["Selected Results Table"])
    raw = [row for row in rows[full_start:selection_start] if row and row[0][:3].isdigit()]
    chosen = [row for row in rows[selection_start + 1:] if len(row) >= 12 and row[0][:3].isdigit() and row[11].startswith("SelectedIteration")]
    assert len(chosen) == 10 and len(raw) == 20
    for mode, seconds, score, flag in (("base", 2, 3, 4), ("peak", 7, 8, 9)):
        rates = []
        for row in chosen:
            runs = [r for r in raw if r[0] == row[0]]
            assert len(runs) == 2
            pick, = [r for r in runs if r[flag] == "1"]
            assert pick[seconds] == row[seconds] and pick[score] == row[score]
            assert float(pick[seconds]) == max(float(r[seconds]) for r in runs)
            rates.append(float(pick[score]))
        aggregate = statistics.geometric_mean(rates)
        published, = [float(r[1]) for r in rows if r and r[0] == "SPECrate2017_int_" + mode]
        assert math.isclose(aggregate, published, abs_tol=0.00001)
        print(f"{mode}: {len(rates)} selected benchmarks, geometric mean {aggregate:.6f}, displayed {aggregate:.0f}")
    print("Changed component scores:", ", ".join(r[0] for r in chosen if r[3] != r[8]))


if __name__ == "__main__":
    data = Path(sys.argv[1]).read_bytes()
    audit(data)

