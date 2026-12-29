"""Reconstruct the LibriSpeech/V100 energy-time frontier from the Zeus authors' CSVs."""
import argparse
import csv
import math
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean


def rows(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected source file: {path}")
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_dir", type=Path)
    directory = parser.parse_args().trace_dir
    train = rows(directory / "summary_train.csv",
                 "076b35615349ee624403006e5ad67fd9ebda92af690c7750f8bb0c2ab92c0cf4")
    power = rows(directory / "summary_power_v100.csv",
                 "f0b066dd1a451bd78f730e001ac3a7c411979bc7f0846f12c1a9fb604aa90628")
    epochs = defaultdict(list)
    for row in train:
        if row["dataset"] == "librispeech" and row["target_metric"] == "40":
            epochs[int(row["batch_size"])].append(float(row["target_epoch"]))
    points = []
    for row in power:
        if row["dataset"] != "librispeech":
            continue
        batch = int(row["batch_size"])
        observed = epochs[batch]
        if not observed or not all(math.isfinite(value) for value in observed):
            continue
        seconds = mean(observed) * float(row["time_per_epoch"])
        joules = seconds * float(row["average_power"])
        points.append((seconds, joules, batch, int(row["power_limit"]), len(observed)))
    print(f"{len(points)} eligible batch/power configurations")
    print("seconds joules batch power_limit_W runs")
    best_energy = math.inf
    for seconds, joules, batch, limit, count in sorted(points):
        if joules < best_energy:
            print(f"{seconds:.2f} {joules:.1f} {batch} {limit} {count}")
            best_energy = joules


if __name__ == "__main__":
    main()
