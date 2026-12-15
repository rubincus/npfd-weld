"""Obstacle majorant (Theorem 6): guaranteed containment of the true error and
exactness at the optimum."""
import numpy as np

from npfd.damage import DamageQP, m_norm2, majorant_T5b, pdas_solve
from npfd.fem import FemModel
from npfd.materials import WeldModel
from npfd.mesh import RectMesh
from npfd.nonlocal_op import build_nonlocal


def _qp_at_load(eps_scale=0.5):
    mesh = RectMesh(1.2, 0.4, 36, 12)
    n_nodes = len(mesh.nodes)
    weld = WeldModel(weld_x=0.6, r_G_haz=0.6)
    Gc = weld.Gc_hat(mesh.nodes)
    fem = FemModel(mesh, E_hat_nodal=np.ones(n_nodes), nu=0.3)
    gamma = 0.08
    nl = build_nonlocal(mesh.nodes, fem.m_lumped, Gc, gamma * 1.5,
                        mesh.interior_mask(gamma * 1.5))
    # loaded state (uniform-ish stretch)
    u = np.zeros(2 * n_nodes)
    u[0::2] = eps_scale * mesh.nodes[:, 0]
    left = mesh.node_sets["left"]
    right = mesh.node_sets["right"]
    fixed = np.sort(np.concatenate([2 * left, 2 * right, [2 * left[0] + 1]]))
    u_sol = fem.solve(np.zeros(n_nodes), fixed, u[fixed])
    W = fem.W_nodal(u_sol)
    psi = np.zeros(n_nodes)
    qp = DamageQP.build(fem.m_lumped, W, Gc, nl.N, gamma, psi)
    return qp, mesh, fem


def test_majorant_contains_true_error_and_is_exact_at_optimum():
    qp, mesh, fem = _qp_at_load()
    d_star, mu, iters, ok = pdas_solve(qp.A, qp.f, qp.psi)
    assert ok

    # exactness at the optimum (both terms vanish with mu = r_+)
    M0 = majorant_T5b(d_star, qp.A, qp.f, qp.psi, qp.m, qp.Gc_hat)
    scale = m_norm2(d_star, qp.m) + 1e-30
    assert M0 <= 1e-14 * max(1.0, scale)   # zero at machine precision

    # containment for admissible perturbations
    rng = np.random.default_rng(0)
    for amp in (0.02, 0.05, 0.1):
        pert = amp * np.sin(7 * mesh.nodes[:, 0]) * np.cos(3 * mesh.nodes[:, 1])
        pert += amp * 0.5 * rng.standard_normal(len(d_star))
        d_tilde = np.maximum(qp.psi, d_star + pert)
        err2 = m_norm2(d_tilde - d_star, qp.m)
        M = majorant_T5b(d_tilde, qp.A, qp.f, qp.psi, qp.m, qp.Gc_hat)
        assert M >= err2 * (1 - 1e-10), f"majorant {M} < true {err2}"
