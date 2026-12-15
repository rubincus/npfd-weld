"""Homogeneous AT2 reference: the discrete damage step
reproduces d = chi/(1+chi) exactly for uniform strain, any BBM kernel."""
import numpy as np
import pytest

from npfd.analytic import at2_homogeneous_d
from npfd.damage import DamageQP, pdas_solve
from npfd.fem import FemModel, dmat_plane_strain
from npfd.mesh import RectMesh
from npfd.nonlocal_op import build_nonlocal


def _uniform_strain_state(eps_bar, mesh, fem):
    u = np.zeros(2 * len(mesh.nodes))
    u[0::2] = eps_bar * mesh.nodes[:, 0]
    bnd = np.unique(np.concatenate([mesh.node_sets[k]
                                    for k in ("left", "right", "top", "bottom")]))
    fixed = np.sort(np.concatenate([2 * bnd, 2 * bnd + 1]))
    return fem.solve(np.zeros(len(mesh.nodes)), fixed, u[fixed])


@pytest.mark.parametrize("family", ["singular", "bounded"])
def test_homogeneous_at2_exact(family):
    mesh = RectMesh(1.0, 1.0, 12, 12)
    n_nodes = len(mesh.nodes)
    fem = FemModel(mesh, E_hat_nodal=np.ones(n_nodes), nu=0.3, eta=1e-3)
    Gc = np.ones(n_nodes)
    gamma = 0.06
    nl = build_nonlocal(mesh.nodes, fem.m_lumped, Gc, delta=0.2,
                        interior=mesh.interior_mask(0.2), family=family, s=0.25)

    # constant vector lies in the kernel of N
    ones = np.ones(n_nodes)
    assert abs(ones @ (nl.N @ ones)) < 1e-10 * abs(nl.N).sum()

    eps_bar = 0.35
    u = _uniform_strain_state(eps_bar, mesh, fem)
    W = fem.W_nodal(u)
    D = dmat_plane_strain(1.0, 0.3)
    W_exact = 0.5 * D[0, 0] * eps_bar ** 2
    assert np.max(np.abs(W - W_exact)) < 1e-10

    qp = DamageQP.build(fem.m_lumped, W, Gc, nl.N, gamma, psi=np.zeros(n_nodes))
    d, mu, iters, ok = pdas_solve(qp.A, qp.f, qp.psi)
    assert ok
    d_exact = at2_homogeneous_d(W_exact, 1.0)
    assert np.max(np.abs(d - d_exact)) < 1e-9


def test_stress_strain_curve_matches_analytic():
    mesh = RectMesh(1.0, 1.0, 8, 8)
    n_nodes = len(mesh.nodes)
    fem = FemModel(mesh, E_hat_nodal=np.ones(n_nodes), nu=0.3, eta=1e-3)
    Gc = np.ones(n_nodes)
    nl = build_nonlocal(mesh.nodes, fem.m_lumped, Gc, delta=0.3,
                        interior=mesh.interior_mask(0.3))
    D = dmat_plane_strain(1.0, 0.3)
    for eps_bar in (0.1, 0.3, 0.5, 0.8):
        u = _uniform_strain_state(eps_bar, mesh, fem)
        W = fem.W_nodal(u)
        qp = DamageQP.build(fem.m_lumped, W, Gc, nl.N, 0.06,
                            psi=np.zeros(n_nodes))
        d, _, _, ok = pdas_solve(qp.A, qp.f, qp.psi)
        assert ok
        W_exact = 0.5 * D[0, 0] * eps_bar ** 2
        d_exact = at2_homogeneous_d(W_exact, 1.0)
        sigma = ((1 - d) ** 2 + fem.eta) * D[0, 0] * eps_bar
        sigma_exact = ((1 - d_exact) ** 2 + fem.eta) * D[0, 0] * eps_bar
        assert np.max(np.abs(sigma - sigma_exact)) < 1e-8
