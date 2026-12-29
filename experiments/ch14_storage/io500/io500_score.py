"""Recalculate the three IO500 scores from the immutable Aurora SC23 summary."""
import argparse
import hashlib
import math
import re
from pathlib import Path
from urllib.parse import quote

REVISION = "f610b34751780cc00af19525c8785b8e81c99f83"
SUBMISSION = ("Argonne National Laboratory/Aurora/DAOS/2023/submission-688/"
              "results/2023.11.07-03.43.32/result_summary.txt")
URL = "https://raw.githubusercontent.com/IO500/submission-data/" + REVISION + "/" + quote(SUBMISSION)
DIGEST = "116d1fd88acbb3e610a58f88caf2efca5f189ee05e51f7b749054553b0621846"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="local copy of the official summary")
    args = parser.parse_args()
    data = args.summary.read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("summary hash differs from the pinned official input")
    rows = re.findall(r"^\[RESULT\]\s+(\S+)\s+([\d.]+)\s+(GiB/s|kIOPS)", data.decode(), re.M)
    bandwidth = [float(v) for _, v, unit in rows if unit == "GiB/s"]
    metadata = [float(v) for _, v, unit in rows if unit == "kIOPS"]
    if (len(bandwidth), len(metadata)) != (4, 8):
        raise ValueError("expected four IOR and eight metadata rates")
    b, m = [math.exp(sum(map(math.log, rates)) / len(rates)) for rates in [bandwidth, metadata]]
    score = math.sqrt(b*m)
    reported = re.search(r"\[SCORE\s*\]\s+Bandwidth ([\d.]+) GiB/s : IOPS ([\d.]+) kiops : TOTAL ([\d.]+)", data.decode())
    if not reported or any(abs(value - float(ref)) > 0.000002 for value, ref in zip((b,m,score), reported.groups())):
        raise ValueError("recomputation differs from official rounded scores")
    print(f"{len(bandwidth)} bandwidth phases: {b:.6f} GiB/s")
    print(f"{len(metadata)} metadata phases: {m:.6f} kIOPS")
    print(f"composite score: {score:.6f}")


if __name__ == "__main__":
    main()
