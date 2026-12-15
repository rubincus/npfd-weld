"""One-pass semi-implicit staggered scheme (S-Delta) with energy ledger.

Mirrors the scheme analyzed in Section 4 of the paper: per load step,
(1) elastic solve with g(d_{k-1});  (2) damage QP with obstacle d_{k-1}.
The ledger records the discrete energy inequality of Proposition 4:
  E_k <= E_{k-1} + P_k + r_k,
  P_k = u_{k-1}^T K(d_{k-1}) dw_k,  r_k = 1/2 dw_k^T K(d_{k-1}) dw_k.
Optional inner staggered sweeps only decrease the energy further, so the
inequality is preserved.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .damage import DamageQP, pdas_solve
from .fem import FemModel
from .nonlocal_op import NonlocalOperator


@dataclass
class StaggeredResult:
    times: np.ndarray
    ledger: list
    d: np.ndarray
    u: np.ndarray
    d_history: list = field(default_factory=list)
    states: list = field(default_factory=list)   # per-step (d_prev, u, d, active)


def damage_energy(d, m, Gc_hat, nl: NonlocalOperator, gamma) -> float:
    return 0.5 * float(np.sum(m * Gc_hat * d ** 2)) + nl.energy(d, gamma)


def run_staggered(fem: FemModel, nl: NonlocalOperator, Gc_hat: np.ndarray,
                  gamma: float, d0: np.ndarray,
                  fixed_dofs: np.ndarray, lift: np.ndarray,
                  t_values: np.ndarray, n_inner: int = 1,
                  reaction_dofs: np.ndarray | None = None,
                  store_every: int = 0, damage_solver=pdas_solve,
                  record_states: bool = False):
    """Displacement-controlled ramp: constrained dofs get t * lift[fixed_dofs].

    lift: full-size dof vector; the Dirichlet increment field is dw = dt * lift.
    damage_solver: `pdas_solve` (sparse LU, default) or `pdas_solve_iterative`
    (CG, for large nonlocal operators); both solve the same KKT system.
    record_states: keep (d_{k-1}, u_k, d_k, active set) of every step, used by
    the step-sensitivity analysis of Proposition 2.
    """
    m = fem.m_lumped
    d = d0.copy()
    ndof = 2 * len(fem.mesh.nodes)
    u = np.zeros(ndof)
    ledger = []
    active = None
    E_prev = None
    d_hist = []
    states = []

    for k, t in enumerate(t_values):
        d_prev = d.copy()
        u_prev = u.copy()
        # (1) elastic step with coefficient g(d_prev)
        u = fem.solve(d_prev, fixed_dofs, t * lift[fixed_dofs])
        # (2) damage step(s)
        W = fem.W_nodal(u)
        qp = DamageQP.build(m, W, Gc_hat, nl.N, gamma, psi=d_prev)
        d, mu, iters, ok = damage_solver(qp.A, qp.f, qp.psi, active0=active)
        active = (np.abs(d - d_prev) <= 1e-14) & (mu > 0)
        for _ in range(max(0, n_inner - 1)):
            u = fem.solve(d, fixed_dofs, t * lift[fixed_dofs])
            W = fem.W_nodal(u)
            qp = DamageQP.build(m, W, Gc_hat, nl.N, gamma, psi=d_prev)
            d, mu, iters, ok = damage_solver(qp.A, qp.f, qp.psi, active0=active)
        if record_states:
            states.append(dict(t=float(t), d_prev=d_prev, u=u.copy(), d=d.copy(),
                               active=((np.abs(d - d_prev) <= 1e-14) & (mu > 0))))

        # ledger: energies and discrete inequality terms
        E_el = fem.elastic_energy(u, d)
        S_d = damage_energy(d, m, Gc_hat, nl, gamma)
        E_tot = E_el + S_d
        if k == 0 or E_prev is None:
            P_k = r_k = 0.0
            ineq_ok = True
        else:
            dt = t - t_values[k - 1]
            dw = dt * lift
            K_prev = fem.stiffness(d_prev)
            P_k = float(u_prev @ (K_prev @ dw))
            r_k = 0.5 * float(dw @ (K_prev @ dw))
            ineq_ok = E_tot <= E_prev + P_k + r_k + 1e-9 * max(1.0, abs(E_prev))
        reac = (fem.reaction(u, d, reaction_dofs)
                if reaction_dofs is not None else np.nan)
        ledger.append(dict(step=k, t=float(t), E_el=E_el, S_d=S_d, E_tot=E_tot,
                           P_k=P_k, r_k=r_k, ineq_ok=bool(ineq_ok),
                           reaction=reac, max_d=float(d.max()),
                           pdas_iters=iters, pdas_ok=bool(ok)))
        E_prev = E_tot
        if store_every and (k % store_every == 0 or k == len(t_values) - 1):
            d_hist.append((float(t), d.copy()))

        # invariants that must hold by construction (fail fast)
        if np.any(d < d_prev - 1e-12):
            raise RuntimeError(f"irreversibility violated at step {k}")
        if float(d.max()) > 1.0 + 1e-12:
            raise RuntimeError(f"upper bound d<=1 violated at step {k}")

    return StaggeredResult(times=t_values, ledger=ledger, d=d, u=u,
                           d_history=d_hist, states=states)
