"""Apply LAPACK's DGESVX expert driver to the NIST Longley normal equations.

Input: the original Longley.dat. Print diagnostics for the same already-formed
binary64 Gram matrix with and without the driver's equilibration decision.
"""
import argparse
import hashlib
import json
import re
from io import StringIO
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg.lapack import dgesvx


def diagnose(data_path):
    raw = data_path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "fc4b0c824f8f0b834eb8e7d1c4c7e0b3cebdd7987bcb085e8f5e1007582480ea"
    text = raw.decode("ascii")
    rows = text.split("Data:     y", 1)[1].splitlines()[1:]
    observed = np.loadtxt(StringIO("\n".join(rows)))
    a = np.column_stack((np.ones(len(observed)), observed[:, 1:]))
    y = observed[:, 0]
    gram, rhs = a.T @ a, (a.T @ y)[:, None]
    certified = np.array([float(s) for s in re.findall(r"^\s*B\d\s+(\S+)", text, flags=re.M)])
    records = {}
    for fact in ("N", "E"):
        _, _, _, equed, _, _, _, x, rcond, ferr, berr, info = dgesvx(gram.copy(), rhs.copy(), fact=fact)
        estimate = x[:, 0]
        records[fact] = {
            "equed": equed.decode("ascii"),
            "info": int(info),
            "rcond": float(rcond),
            "ferr": float(ferr[0]),
            "berr": float(berr[0]),
            "max_abs_coefficient_difference_from_nist": float(np.max(np.abs(estimate - certified))),
            "l2_squared_residual_original_regression": float(np.sum((a @ estimate - y) ** 2)),
        }
    return {"numpy": np.__version__, "scipy": scipy.__version__, "shape": list(a.shape), "cases": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    print(json.dumps(diagnose(parser.parse_args().data), indent=2))
