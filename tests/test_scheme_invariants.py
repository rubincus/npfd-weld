"""Scheme invariants on a small welded bar: discrete energy inequality
(Proposition 4), irreversibility, d < 1, and P1-prediction smoke (localization in
the weakened HAZ)."""
import numpy as np

from npfd.fem import FemModel
from npfd.materials import WeldModel
from npfd.mesh import RectMesh
from npfd.nonlocal_op import build_nonlocal
from npfd.staggered import run_staggered


def _setup(nx=48, ny=12, lx=1.6, ly=0.4, gamma=0.08, theta_h=1.5):
    mesh = RectMesh(lx, ly, nx, ny)
    n_nodes = len(mesh.nodes)
    weld = WeldModel(weld_x=0.8, r_G_haz=0.55, r_G_wm=1.1)
    Gc = weld.Gc_hat(mesh.nodes)
    fem = FemModel(mesh, E_hat_nodal=weld.E_hat(mesh.nodes), nu=0.3, eta=1e-3)
    delta = gamma * theta_h
    nl = build_nonlocal(mesh.nodes, fem.m_lumped, Gc, delta,
                        mesh.interior_mask(delta))
    left, right = mesh.node_sets["left"], mesh.node_sets["right"]
    fixed = np.sort(np.concatenate([2 * left, 2 * right, [2 * left[0] + 1]]))
    lift = np.zeros(2 * n_nodes)
    lift[0::2] = mesh.nodes[:, 0] / lx          # linear ramp lift, u_x = t*x/lx
    return mesh, fem, nl, Gc, gamma, fixed, lift, right


def test_energy_inequality_and_invariants():
    mesh, fem, nl, Gc, gamma, fixed, lift, right = _setup()
    t_vals = np.linspace(0.0, 1.0, 26)
    res = run_staggered(fem, nl, Gc, gamma, d0=np.zeros(len(mesh.nodes)),
                        fixed_dofs=fixed, lift=lift, t_values=t_vals,
                        n_inner=1, reaction_dofs=2 * right)
    led = res.ledger
    assert all(row["ineq_ok"] for row in led), "discrete energy inequality violated"
    assert all(row["pdas_ok"] for row in led)
    assert res.d.max() < 1.0
    assert res.d.min() >= 0.0
    # damage actually developed and localized inside the HAZ band
    assert res.d.max() > 0.5
    x_peak = mesh.nodes[np.argmax(res.d), 0]
    assert abs(x_peak - 0.8) < 0.25, f"localization at x={x_peak}, expected near weld"
    # reaction curve shows a peak (softening happened)
    reac = np.array([row["reaction"] for row in led])
    assert reac.max() > reac[-1]


def test_inner_iterations_preserve_inequality():
    mesh, fem, nl, Gc, gamma, fixed, lift, right = _setup(nx=32, ny=8)
    t_vals = np.linspace(0.0, 0.9, 14)
    res = run_staggered(fem, nl, Gc, gamma, d0=np.zeros(len(mesh.nodes)),
                        fixed_dofs=fixed, lift=lift, t_values=t_vals,
                        n_inner=3, reaction_dofs=2 * right)
    assert all(row["ineq_ok"] for row in res.ledger)


def test_both_steps_share_one_discrete_energy():
    """Vertex quadrature of the degradation: the elastic energy assembled by
    elements equals the lumped coupling term of the damage functional, so the
    two staggered steps minimize the same discrete energy."""
    mesh, fem, nl, Gc, gamma, fixed, lift, right = _setup(nx=24, ny=6)
    rng = np.random.default_rng(1)
    d = rng.uniform(0.0, 0.95, len(mesh.nodes))
    u = fem.solve(d, fixed, 0.7 * lift[fixed])
    lumped = float(np.sum(fem.m_lumped * ((1 - d) ** 2 + fem.eta) * fem.W_nodal(u)))
    assert abs(fem.elastic_energy(u, d) - lumped) <= 1e-12 * abs(lumped)


def test_energy_inequality_with_small_steps():
    """Discrete energy inequality to round-off on a fine load ramp through
    complete separation (horizon wider than half the bar width)."""
    mesh, fem, nl, Gc, gamma, fixed, lift, right = _setup(nx=48, ny=12, theta_h=3.0)
    t_vals = np.linspace(0.0, 1.0, 81)
    res = run_staggered(fem, nl, Gc, gamma, d0=np.zeros(len(mesh.nodes)),
                        fixed_dofs=fixed, lift=lift, t_values=t_vals,
                        reaction_dofs=2 * right)
    assert all(row["ineq_ok"] for row in res.ledger)
