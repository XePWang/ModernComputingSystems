"""Recalculate the timed windows for the STMicroelectronics Tiny v1.2 KWS submission."""
from pathlib import Path
from statistics import median
import argparse
import hashlib
import json
import re

REV = "cadb362343f559d459e7cdb8748685ba76b9eb23"
ROOT = "https://raw.githubusercontent.com/mlcommons/tiny_results_v1.2/" + REV + "/closed/STMicroelectronics/"
BOARDS = {"NUCLEO_H7A3ZI_Q": (1000, 88.356, 1375.599), "NUCLEO_U575ZI_Q": (400, 34.416, 656.163), "NUCLEO_L4R5ZI": (300, 23.155, 1820.454)}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--local", type=Path, required=True, help="Local directory with the four unmodified published data files.")
    ap.add_argument("--board", choices=BOARDS, default="NUCLEO_H7A3ZI_Q")
    args = ap.parse_args()
    target = args.board
    count, expected_rate, expected_energy = BOARDS[target]
    inputs = {"system.json":f"systems/{target}.json",
              **{kind+".txt":f"results/{target}/kws/{kind}/results.txt"
                 for kind in ("performance","accuracy","energy")}}
    texts = {}
    for name, path in inputs.items():
        raw = (args.local/name).read_bytes()
        print(name,hashlib.sha256(raw).hexdigest())
        texts[name] = raw.decode("utf8")
    board = json.loads(texts["system.json"])
    perf = texts["performance.txt"]
    counts = [int(x) for x in re.findall(r"# Inferences\s*:\s*(\d+)",perf)]
    seconds = [float(x) for x in re.findall(r"Runtime\s*:\s*([\d.]+) sec",perf)]
    rates = [float(x) for x in re.findall(r"Throughput\s*:\s*([\d.]+) inf",perf)]
    reported = float(re.search(r"Median throughput is ([\d.]+) inf",perf).group(1))
    top1 = float(re.search(r"Top-1:\s*([\d.]+)%",texts["accuracy.txt"]).group(1))
    energy = float(re.search(r"Median energy cost is ([\d.]+) uJ",texts["energy.txt"]).group(1))
    assert counts == [count]*5 and len(seconds) == len(rates) == 5
    assert all(abs(c/t-r)<.006 for c,t,r in zip(counts,seconds,rates)), "Rounding exceeds the logged precision"
    assert reported == median(rates) == expected_rate and top1 == 90.2 and energy == expected_energy
    print(board["Board Name"], "windows", list(zip(counts,seconds,rates)))
    print(f"median {reported:.3f} inf/s, amortized {1000/reported:.4f} ms/inf, top-1 {top1}%, energy {energy} uJ/inf")
if __name__ == "__main__":
    main()
