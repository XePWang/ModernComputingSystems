"""Reconstruct SC23 submission 688's write totals from the raw IOR outputs."""
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from statistics import median
import argparse
from urllib.parse import quote

BASE = "https://raw.githubusercontent.com/IO500/submission-data/f610b34751780cc00af19525c8785b8e81c99f83/"
DIR = "Argonne National Laboratory/Aurora/DAOS/2023/submission-688/results/2023.11.07-03.43.32/"
HASH = {"easy": ["b6a6d649485187607c9341fd693e9da467fec6c5001e1d71d069aad7739de19a",
                 "2bbd4840f8096bed5d714574f88bfbaa7628b74511760819d516627c7d74f770"],
        "hard": ["ed5185c7359e7c1b1d8c9681fb4182deba593f79ad418f75c21c27b7580fee86",
                 "66c739ee544b033675eea4f738d3f499e2166c8d0b43cfd302e358d1c7fd76cd"]}


def read(phase, ext, folder):
    name = f"ior-{phase}-write.{ext}"
    b = (folder/name).read_bytes()
    assert hashlib.sha256(b).hexdigest() == HASH[phase][0 if ext == "txt" else 1]
    return b.decode()


def inspect(phase, folder):
    log = read(phase, "txt", folder)
    rows = list(csv.DictReader(io.StringIO(read(phase, "csv", folder))))
    n = int(re.search(r"tasks\s*:\s*(\d+)", log)[1])
    size, unit = re.search(r"xfersize\s*:\s*(\d+) (\w+)", log).groups()
    size = int(size) * {"bytes": 1, "MiB": 2**20}[unit]
    lo, hi = map(int, re.search(r"pairs accessed min: (\d+) max: (\d+)", log).groups())
    actual = int(re.search(r"actual aggregate bytes moved = (\d+)", log)[1])
    assert n == len(rows) == len({row["rank"] for row in rows})
    assert hi * n * size == actual
    order = sorted(rows, key=lambda r: float(r["runtime"]))
    return {"ranks": n, "xfer_bytes": size, "pairs_min_max": [lo,hi],
            "slowest_rank_additional_bytes": (hi-lo)*size, "total_bytes": actual,
            "shortest_transfer": order[0], "longest_transfer": order[-1],
            "median_transfer_s": median(float(r["runtime"]) for r in rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {p: inspect(p,args.folder) for p in HASH}
    args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
