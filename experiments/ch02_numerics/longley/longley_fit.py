"""Compare binary64 fits on the original NIST Longley observations."""
import argparse
from hashlib import sha256
from io import StringIO
from pathlib import Path
import re

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="NIST StRD ASCII file Longley.dat")
    raw = parser.parse_args().dataset.read_bytes()
    if sha256(raw).hexdigest() != "fc4b0c824f8f0b834eb8e7d1c4c7e0b3cebdd7987bcb085e8f5e1007582480ea":
        raise ValueError("Download the NIST ASCII data file in its original byte encoding.")
    text = raw.decode("ascii")
    data_block = text[text.index("Data:     y"):].splitlines()[1:]
    data = np.loadtxt(StringIO("\n".join(data_block)), dtype=np.float64)
    certified = np.array([float(row) for row in re.findall(r"^\s*B\d\s+(\S+)", text, flags=re.M)])
    design = np.column_stack((np.ones(data.shape[0]), data[:, 1:]))
    response = data[:, 0]
    q, r = np.linalg.qr(design, mode="reduced")
    fits = {
        "normal equations": np.linalg.solve(design.T @ design, design.T @ response),
        "reduced QR": np.linalg.solve(r, q.T @ response),
        "lstsq": np.linalg.lstsq(design, response, rcond=None)[0],
    }
    print(f"numpy={np.__version__}, rows={len(response)}, columns={design.shape[1]}, "
          f"cond2(A)={np.linalg.cond(design):.6e}")
    for name, x in fits.items():
        residual = response - design @ x
        print(f"{name}: intercept={x[0]:.10f}, "
              f"max_abs_coefficient_error={np.max(abs(x - certified)):.6e}, "
              f"sum_squared_residual={residual @ residual:.9f}")
    singular_values = np.linalg.svd(design, compute_uv=False)
    prediction_change = design @ (fits["normal equations"] - fits["reduced QR"])
    certified_first = design[0] @ certified
    print(f"extreme_singular_values={singular_values[0]:.9e}, {singular_values[-1]:.9e}, "
          f"cond2_exact_gram=(smax/smin)^2={(singular_values[0]/singular_values[-1])**2:.9e}")
    print(f"max_abs_prediction_change_normal_vs_qr={np.max(abs(prediction_change)):.9e}, "
          f"first_certified_prediction={certified_first:.9f}, "
          f"first_certified_residual={response[0] - certified_first:.9f}")
    unit_columns = design / np.linalg.norm(design, axis=0)
    print(f"cond2_after_unit_column_scaling={np.linalg.cond(unit_columns):.9e}")


if __name__ == "__main__":
    main()
