"""Step sensitivities of Proposition 2: adjoint consistency, agreement of the
linearized full step with a finite-difference re-solve, the lower bound
||P|| >= 1 of the obstacle channel when irreversibility is active, and
equivalence of the iterative and direct PDAS solvers."""
import numpy as np

from npfd.damage import DamageQP, pdas_solve, pdas_solve_iterative
from npfd.fem import FemModel
from npfd.materials import WeldModel, gaussian_defect
from npfd.mesh import RectMesh
from npfd.nonlocal_op import build_nonlocal
from npfd.sensitivity import linearize_step
from npfd.staggered import run_staggered


def _run(n_steps=14, t_max=0.9):
    mesh = RectMesh(1.6, 0.4, 40, 10)
    weld = WeldModel(weld_x=0.8, r_G_haz=0.6, r_G_wm=1.1)
    Gc = weld.Gc_hat(mesh.nodes)
    fem = FemModel(mesh, E_hat_nodal=weld.E_hat(mesh.nodes), nu=0.3, eta=1e-3)
    gamma, delta = 0.08, 0.12
    nl = build_nonlocal(mesh.nodes, fem.m_lumped, Gc, delta,
                        mesh.interior_mask(delta))
    left, right = mesh.node_sets["left"], mesh.node_sets["right"]
    fixed = np.sort(np.concatenate([2 * left, 2 * right, [2 * left[0] + 1]]))
    lift = np.zeros(2 * len(mesh.nodes))
    lift[0::2] = mesh.nodes[:, 0] / 1.6
    d0 = gaussian_defect(mesh.nodes, (0.85, 0.2), 0.055)
    res = run_staggered(fem, nl, Gc, gamma, d0=d0, fixed_dofs=fixed, lift=lift,
                        t_values=np.linspace(0, t_max, n_steps),
                        reaction_dofs=2 * right, record_states=True)
    return mesh, fem, nl, Gc, gamma, fixed, lift, res


def test_adjoints_and_fd_agreement():
    mesh, fem, nl, Gc, gamma, fixed, lift, res = _run()
    rng = np.random.default_rng(3)
    k = 6                                    # pre-peak state
    st = res.states[k]
    lin = linearize_step(fem, Gc, nl.N, gamma, st["d_prev"], st["u"], st["d"],
                         st["active"], fixed)
    n, s = lin.n_nodes, lin.n_strain
    for (mv, rmv), nin in ((lin.J_ud, n), (lin.J_du, s), (lin.C, n),
                           (lin.P, n), (lin.Phi, n)):
        x = rng.standard_normal(nin)
        y0 = mv(x)
        y = rng.standard_normal(len(y0))
        assert abs(y0 @ y - x @ rmv(y)) <= 1e-8 * (abs(y0 @ y) + 1.0)

    # finite-difference re-solve of the full step with a smooth perturbation
    m = fem.m_lumped
    v = np.sin(np.pi * mesh.nodes[:, 0] / 1.6) * np.cos(np.pi * mesh.nodes[:, 1])
    eps = 1e-7
    t = st["t"]
    d_prev2 = st["d_prev"] + eps * v
    u2 = fem.solve(d_prev2, fixed, t * lift[fixed])
    qp = DamageQP.build(m, fem.W_nodal(u2), Gc, nl.N, gamma, psi=d_prev2)
    d2, _, _, ok = pdas_solve(qp.A, qp.f, qp.psi)
    assert ok
    fd = (d2 - st["d"]) / eps
    lin_v = lin.Phi[0](np.sqrt(m) * v) / np.sqrt(m)
    rel = np.linalg.norm(np.sqrt(m) * (fd - lin_v)) / np.linalg.norm(np.sqrt(m) * fd)
    assert rel < 1e-4, rel


def test_obstacle_channel_lower_bound_after_peak():
    mesh, fem, nl, Gc, gamma, fixed, lift, res = _run()
    st = res.states[-1]                      # post-peak: unloading outside band
    assert st["active"].sum() > 0
    lin = linearize_step(fem, Gc, nl.N, gamma, st["d_prev"], st["u"], st["d"],
                         st["active"], fixed)
    assert lin.norms()["P"] >= 1.0 - 1e-6


def test_iterative_pdas_matches_direct():
    mesh, fem, nl, Gc, gamma, fixed, lift, res = _run()
    st = res.states[8]
    m = fem.m_lumped
    qp = DamageQP.build(m, fem.W_nodal(st["u"]), Gc, nl.N, gamma, psi=st["d_prev"])
    d1, mu1, _, ok1 = pdas_solve(qp.A, qp.f, qp.psi)
    d2, mu2, _, ok2 = pdas_solve_iterative(qp.A, qp.f, qp.psi)
    assert ok1 and ok2
    assert np.max(np.abs(d1 - d2)) < 1e-9
