"""Resample whole VM launches in the archived OOPSLA'17 Richards experiment."""
import argparse
import bz2
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t


URL = (
    "https://archive.org/download/softdev_warmup_experiment_artefacts/v0.8/"
    "warmup/openbsd1_i7_4790/main/warmup_results_0_8_openbsd1_i7_4790.json.bz2"
)
DIGEST = "1650301f6700ec7f17327ec922bdf57dbfd3c52264edf6c54c8f5fd3f26b0186"
KEY = "richards:Hotspot:default-java"


def summarize(times, draw):
    rows, columns = times.shape
    means = times.mean(axis=1)
    average = float(means.mean())
    cluster_se = means.std(ddof=1) / np.sqrt(rows)
    iid_se = times.std(ddof=1) / np.sqrt(times.size)
    bootstrap = means[draw].mean(axis=1)
    return {
        "rows": rows, "columns": columns,
        "mean_s": average,
        "process_means_s": means.tolist(),
        "bootstrap_process_percentile_95_s": np.quantile(bootstrap, [.025, .975]).tolist(),
        "process_se_s": float(cluster_se),
        "process_t_95_s": [average - t.ppf(.975, rows - 1) * cluster_se,
                           average + t.ppf(.975, rows - 1) * cluster_se],
        "pooled_iid_se_s": float(iid_se),
        "pooled_iid_t_95_s": [average - t.ppf(.975, times.size - 1) * iid_se,
                              average + t.ppf(.975, times.size - 1) * iid_se],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.cache / "warmup.json.bz2"
    raw = source.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DIGEST
    archive = json.loads(bz2.decompress(raw))
    times = np.asarray(archive["wallclock_times"][KEY])
    assert not archive["error_flag"] and times.shape == (30, 2000)
    assert np.all(np.isfinite(times)) and np.min(times) > 0
    rng = np.random.Generator(np.random.PCG64(20261211))
    draws = rng.integers(0, len(times), size=(100_000, len(times)))
    summary = {
        "archive_sha256": DIGEST, "url": URL, "key": KEY, "generator": "PCG64",
        "seed": 20261211, "bootstrap_samples": len(draws),
        "full_1_to_2000": summarize(times, draws),
        "suffix_1501_to_2000": summarize(times[:, 1500:], draws),
        "first_10_s_of_execution_1": times[0, :10].tolist(),
        "bin_size": 20,
        "per_process_bin_means_s": times.reshape(30, 100, 20).mean(axis=2).tolist(),
    }
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
