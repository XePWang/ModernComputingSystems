"""Trace restarted GMRES on the original SPARSKIT CAVITY05 matrix and RHS."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
import scipy.linalg as la
from scipy.io import mmread
from scipy.sparse.linalg import LinearOperator, gmres, norm as sparse_norm, spilu


BASE = "https://math.nist.gov/pub/MatrixMarket2/SPARSKIT/drivcav_old/"
FILES = {
    "cavity05.mtx.gz": "7504ec05ad1405bfbd6789aa6ebcd9eb91601d969f4200ae5e4432519cf10f69",
    "cavity05_rhs1.mtx.gz": "d8e66114a4ae0d8cbfb047d7375871227725aaa54e94898ccbfd45771d317f05",
}


def read_input(cache, name):
    path = cache / name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == FILES[name]
    return mmread(path)


def trace(original, rhs, ilu, restart, dtype, limit=100, target=1e-9):
    """Use a fixed right preconditioner. Diagnostics recompute the physical residual."""
    matrix = original.astype(dtype)
    b = rhs.astype(dtype)
    norm_b = la.norm(rhs)
    n = b.size
    x = np.zeros_like(b)
    basis = np.empty((restart + 1, n), dtype)
    hess = np.zeros((restart + 1, restart), dtype)
    result = []
    while len(result) < limit:
        residual = b - matrix @ x
        beta = la.norm(residual)
        if beta == 0:
            break
        basis[0] = residual / beta
        hess.fill(0)
        cycle_start = x.copy()
        small_rhs = np.zeros(restart + 1, dtype)
        small_rhs[0] = beta
        for j in range(min(restart, limit - len(result))):
            z = ilu.solve(basis[j].astype(np.float64)).astype(dtype)
            w = matrix @ z
            for i in range(j + 1):
                hess[i, j] = np.dot(basis[i], w)
                w -= hess[i, j] * basis[i]
            hess[j + 1, j] = la.norm(w)
            if hess[j + 1, j] > 0:
                basis[j + 1] = w / hess[j + 1, j]
            h = hess[:j + 2, :j + 1]
            c = small_rhs[:j + 2]
            y = np.linalg.lstsq(h, c, rcond=None)[0]
            correction = ilu.solve((y @ basis[:j + 1]).astype(np.float64)).astype(dtype)
            x = cycle_start + correction
            physical = float(la.norm(rhs - original @ x.astype(np.float64)) / norm_b)
            # Evaluate the displayed small residual with extra precision on stored H, y.
            projected = float(la.norm(c.astype(np.float64) - h.astype(np.float64) @ y) / norm_b)
            result.append(dict(step=len(result) + 1, inner=j + 1,
                               true_relative=physical, small_relative=projected))
            if physical <= target or hess[j + 1, j] == 0:
                return result
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    a = read_input(args.cache, "cavity05.mtx.gz").tocsr()
    b = read_input(args.cache, "cavity05_rhs1.mtx.gz").ravel()
    # Preserve stored zeros so the input graph for incomplete factorization is fixed.
    ilu = spilu(a.tocsc(), drop_tol=.01, fill_factor=5, drop_rule="basic,area",
                permc_spec="COLAMD", diag_pivot_thresh=1.)
    operator = LinearOperator(a.shape, dtype=np.float64, matvec=lambda y: a @ ilu.solve(y))
    summary = dict(
        source_files=FILES, scipy=scipy.__version__, numpy=np.__version__,
        matrix_size=a.shape[0], entries=int(a.nnz), nonzeros=int(np.count_nonzero(a.data)),
        norm_b=la.norm(b), target=1e-9, limit=100,
        departure_commutator=float(sparse_norm(a.T @ a - a @ a.T) / sparse_norm(a)**2),
        factor_nnz=int(ilu.L.nnz + ilu.U.nnz), runs={})
    for dtype, restart in [(np.float64, 5), (np.float64, 20), (np.float64, 40),
                           (np.float32, 20), (np.float32, 40)]:
        observed = trace(a, b, ilu, restart, dtype)
        data = dict(steps=observed, basis_bytes=(restart + 1) * a.shape[0] * dtype().itemsize,
                    mgs_dot_products=sum(r["inner"] for r in observed))
        if dtype == np.float64:
            history = []
            y, info = gmres(operator, b, restart=restart, maxiter=100, atol=0, rtol=1e-9,
                            callback=history.append, callback_type="pr_norm")
            reference = la.norm(b - a @ ilu.solve(y)) / la.norm(b)
            assert info == 0 and reference < 1e-9 and len(history) == len(observed)
            np.testing.assert_allclose(history, [row["small_relative"] for row in observed],
                                       rtol=.015, atol=2e-12)
            data["scipy_final_true"] = float(reference)
        summary["runs"][f"{dtype.__name__}-m{restart}"] = data
    args.output.write_text(json.dumps(summary, indent=2, default=np.generic.item) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
