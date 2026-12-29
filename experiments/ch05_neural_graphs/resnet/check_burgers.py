"""Independent P2 finite-element forward, tangent and adjoint checks for Burgers.

Case: https://www.dolfin-adjoint.org/en/latest/documentation/verification.html
Run: python check_burgers.py --json observation.json --figure observation.pdf
Dependencies: numpy 2.1.2, scipy 1.15.3, scikit-fem 11.0.0, matplotlib 3.9.4.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import scipy
import scipy.sparse as sp
from scipy.sparse.linalg import splu
import skfem
from skfem import Basis, BilinearForm, ElementTriP2, MeshTri, asm
from skfem.models.poisson import laplace, mass


DT = 0.01
NU = 0.0001


@BilinearForm
def transport(trial, test, w):
    return (w.vx * trial.grad[0] + w.vy * trial.grad[1]) * test


@BilinearForm
def weighted_mass(trial, test, w):
    return w.coefficient * trial * test


class Burgers:
    def __init__(self):
        xs = np.linspace(0., 1., 31)
        self.mesh = MeshTri.init_tensor(xs, xs)
        self.basis = Basis(self.mesh, ElementTriP2(), intorder=6)
        self.n = self.basis.N
        self.mass = asm(mass, self.basis).tocsr()
        self.stiffness = asm(laplace, self.basis).tocsr()
        free = self.basis.complement_dofs(self.basis.get_dofs().all())
        self.free = np.concatenate((free, self.n + free))
        self.full_mass = sp.block_diag((self.mass, self.mass), format="csr")
        self.full_stiffness = sp.block_diag((self.stiffness, self.stiffness), format="csr")
        # L2 projection without an essential boundary condition on the initial field:
        # the homogeneous Dirichlet condition first applies to the new state.
        self.initial = np.concatenate((
            self.basis.project(lambda x: np.sin(2.*np.pi*x[0])),
            self.basis.project(lambda x: np.cos(2.*np.pi*x[1]))))

    def linearize(self, u, old, nu):
        ux, uy = np.split(u, 2)
        vx, vy = self.basis.interpolate(ux), self.basis.interpolate(uy)
        convection = asm(transport, self.basis, vx=vx, vy=vy)
        op = self.mass / DT + nu * self.stiffness + convection
        residual = np.concatenate((op @ ux, op @ uy)) - self.full_mass @ old / DT
        # d(u dot grad u_i) = u dot grad(du_i) + sum_j du_j partial_j u_i.
        jacobian = sp.bmat([
            [op + asm(weighted_mass, self.basis, coefficient=vx.grad[0]),
             asm(weighted_mass, self.basis, coefficient=vx.grad[1])],
            [asm(weighted_mass, self.basis, coefficient=vy.grad[0]),
             op + asm(weighted_mass, self.basis, coefficient=vy.grad[1])]], format="csr")
        return residual[self.free], jacobian[self.free][:, self.free].tocsc()

    def solve(self, nu, differentiate=False):
        time = 0.
        u = self.initial.copy()
        states = [u]
        max_final_residual = 0.
        iterations = []
        while time <= 0.1:  # same clock condition as the source, including its endpoint
            old = u
            u = np.zeros_like(old)
            u[self.free] = old[self.free]
            for iteration in range(16):
                residual, jacobian = self.linearize(u, old, nu)
                norm = np.linalg.norm(residual, np.inf)
                if norm < 1.e-13:
                    max_final_residual = max(max_final_residual, float(norm))
                    break
                u[self.free] -= splu(jacobian).solve(residual)
            else:
                raise RuntimeError(f"Newton failed at t={time} with residual {norm}")
            iterations.append(iteration)
            states.append(u)
            time += DT
        objective = float(u @ (self.full_mass @ u))
        if not differentiate:
            return objective
        # Jacobians in the following two solves are both formed at converged states.
        mf = self.full_mass[self.free][:, self.free].tocsc()
        seed = (2. * (self.full_mass @ u))[self.free]
        tangent = np.zeros(len(self.free))
        factors = []
        nu_terms = []
        for old, state in zip(states, states[1:]):
            _, jacobian = self.linearize(state, old, nu)
            factors.append(splu(jacobian))
            r_nu = (self.full_stiffness @ state)[self.free]
            nu_terms.append(r_nu)
            tangent = factors[-1].solve((mf @ tangent) / DT - r_nu)
        tangent_gradient = float(seed @ tangent)
        rhs = seed
        terms = []
        for factor, r_nu in zip(reversed(factors), reversed(nu_terms)):
            adjoint = factor.solve(rhs, trans="T")
            terms.append(float(-adjoint @ r_nu))
            rhs = (mf.T @ adjoint) / DT
        gradient = math.fsum(terms)
        assert abs(tangent_gradient-gradient) < 5.e-11 * abs(gradient)
        return dict(objective=objective, dJ_dnu=gradient, tangent_dJ_dnu=tangent_gradient,
                    contribution_per_step=list(reversed(terms)), steps=len(iterations),
                    newton_updates=iterations, max_converged_residual=max_final_residual), u


def draw(problem, final, checks, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as tri
    from matplotlib.ticker import FixedLocator, NullLocator
    from matplotlib import rcParams
    rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 9})
    points = problem.basis.doflocs
    a,b,c,ab,bc,ca = problem.basis.element_dofs
    cells = np.vstack([np.stack(ids, axis=1) for ids in [
        (a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca)]])
    grid = tri.Triangulation(points[0], points[1], cells)
    speeds = [np.hypot(*np.split(state, 2)) for state in (problem.initial, final)]
    vmax = max(float(s.max()) for s in speeds)
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.65), layout="constrained")
    for s, title, ax in zip(speeds, ["(a) Initial speed", "(b) Speed after 11 steps"], axes[:2]):
        field = ax.tripcolor(grid, s, shading="gouraud", vmin=0, vmax=vmax, rasterized=True)
        ax.set(aspect="equal", xlim=(0, 1), ylim=(0, 1), xlabel="x", ylabel="y", title=title)
        ax.set_xticks([0,.5,1]); ax.set_yticks([0,.5,1])
    fig.colorbar(field, ax=axes[:2], label="Speed", shrink=.72)
    h = 1.e6 * np.array([c["delta_nu"] for c in checks])
    y1 = np.array([abs(c["change_in_J"]) for c in checks])
    y2 = np.array([c["abs_corrected_remainder"] for c in checks])
    ax=axes[2]
    ax.loglog(h, y1, "o-", color="#006c83", label="Raw change", markersize=4)
    ax.loglog(h, y2, "s-", color="#ac591c", label="Taylor remainder", markersize=4)
    ax.set(title="(c) Viscosity perturbation", xlabel=r"$|\Delta\nu|/10^{-6}$", ylabel="Absolute change")
    ax.xaxis.set_major_locator(FixedLocator(h[::-1]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels(["1/8", "1/4", "1/2", "1"])
    ax.legend(loc="center left", fontsize=7)
    ax.grid(axis="both", alpha=.3)
    fig.savefig(target, dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    opts = parser.parse_args()
    case = Burgers()
    print("Solving the tutorial's 30 by 30 grid", flush=True)
    result, state = case.solve(NU, differentiate=True)
    ratios = [0.01 * 0.5**i for i in range(4)]
    checks = []
    for t in ratios:
        delta = NU * t
        value = case.solve(NU + delta)
        change = value - result["objective"]
        rem = abs(change - delta*result["dJ_dnu"])
        checks.append(dict(step_scale=t, delta_nu=delta, objective=value,
                           change_in_J=change, abs_corrected_remainder=rem))
        print(f"delta_nu={delta:g} corrected remainder={rem:.8e}", flush=True)
    orders = [math.log2(a["abs_corrected_remainder"]/b["abs_corrected_remainder"])
              for a,b in zip(checks, checks[1:])]
    small = checks[-1]
    minus = case.solve(NU-small["delta_nu"])
    central = (small["objective"]-minus)/(2*small["delta_nu"])
    discrepancy = abs(central - result["dJ_dnu"]) / abs(result["dJ_dnu"])
    assert 1.97 < min(orders) <= max(orders) < 2.03
    assert discrepancy < 1.e-5
    result.update(numpy=np.__version__, scipy=scipy.__version__, skfem=skfem.__version__,
                  mesh_cells=int(case.mesh.nelements), vector_dofs=int(case.n)*2,
                  free_dofs=len(case.free), nu=NU, dt=DT, quadrature_degree=6,
                  initial_energy=float(case.initial @ (case.full_mass @ case.initial)),
                  positive_perturbations=checks, taylor_orders=orders,
                  central_delta_nu=small["delta_nu"], central_dJ_dnu=central,
                  central_relative_error=discrepancy)
    opts.json.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    if opts.figure:
        draw(case, state, checks, opts.figure)


if __name__ == "__main__":
    main()
