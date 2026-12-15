"""Linearized sensitivities of one staggered step (Proposition 2).

For the one-pass scheme  u_k = U(d_{k-1}),  d_k = D(W(u_k); psi = d_{k-1}),
the propagation of a damage error through one step has two channels:

  coupling channel   delta d_{k-1} -> delta u_k -> delta W_k -> delta d_k
  obstacle channel   delta d_{k-1} = delta psi  ->  delta d_k

This module builds, at a computed state (d_{k-1}, u_k, d_k, active set), the
linearized maps

  J_ud : delta d_{k-1} -> eps(delta u_k)               elastic step
  J_du : delta eps     -> delta d_k                    damage step, obstacle frozen
  C    : delta d_{k-1} -> delta d_k  (coupling channel = J_dW J_Wu J_ud)
  P    : delta psi     -> delta d_k  (obstacle channel)
  Phi  = P + C         one full step

and evaluates their operator norms: mass-weighted L2 for damage fields and the
L2 tensor norm for strains (the norms of the majorant of Theorem 6 and of Proposition 2).
The damage-step derivative is exact where strict complementarity holds
(active nodes with mu > 0, inactive nodes with d > psi); at degenerate nodes it
is the one-sided (conical) derivative obtained with the recorded active set.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .damage import DamageQP
from .fem import FemModel

# engineering strain vector (exx, eyy, gxy) -> coordinates whose Euclidean norm
# is the tensor norm |eps| (gxy = 2 exy, |eps|^2 = exx^2 + eyy^2 + gxy^2/2)
W_TENSOR = np.array([1.0, 1.0, 1.0 / np.sqrt(2.0)])


def _elem_dofs(tris: np.ndarray) -> np.ndarray:
    dofs = np.empty((len(tris), 6), dtype=np.int64)
    dofs[:, 0::2] = 2 * tris
    dofs[:, 1::2] = 2 * tris + 1
    return dofs


def power_norm(matvec, rmatvec, n: int, iters: int = 200, tol: float = 1e-7,
               seed: int = 0) -> tuple[float, np.ndarray]:
    """Largest singular value by power iteration on J^T J (deterministic)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    x /= np.linalg.norm(x)
    sig_old = 0.0
    for _ in range(iters):
        y = rmatvec(matvec(x))
        ny = np.linalg.norm(y)
        if ny == 0.0:
            return 0.0, x
        x = y / ny
        sig = np.sqrt(ny)
        if abs(sig - sig_old) <= tol * max(sig, 1e-300):
            break
        sig_old = sig
    return float(np.linalg.norm(matvec(x))), x


@dataclass
class StepLinearization:
    n_nodes: int
    n_strain: int
    n_active: int
    J_ud: tuple
    J_du: tuple
    C: tuple
    P: tuple
    Phi: tuple

    def norms(self, iters: int = 200) -> dict:
        n, s = self.n_nodes, self.n_strain
        out = {}
        out["L_ud"] = power_norm(*self.J_ud, n, iters)[0]
        out["L_du"] = power_norm(*self.J_du, s, iters)[0]
        out["q_paper"] = out["L_ud"] * out["L_du"]
        out["C"] = power_norm(*self.C, n, iters)[0]
        out["P"] = power_norm(*self.P, n, iters)[0] if self.n_active else 0.0
        out["Phi"] = power_norm(*self.Phi, n, iters)[0]
        out["n_active"] = int(self.n_active)
        return out


def linearize_step(fem: FemModel, Gc_hat: np.ndarray, N_op: sp.csr_matrix,
                   gamma: float, d_prev: np.ndarray, u: np.ndarray,
                   d: np.ndarray, active: np.ndarray,
                   fixed_dofs: np.ndarray) -> StepLinearization:
    mesh = fem.mesh
    tris = mesh.tris
    M, Nn = len(tris), len(mesh.nodes)
    ndof = 2 * Nn
    m = fem.m_lumped
    sqm = np.sqrt(m)
    dofs = _elem_dofs(tris)
    area = fem.area

    # ---- elastic step: K(d_prev) u = 0 (free dofs), sensitivity to d_prev ----
    eps = np.einsum("eij,ej->ei", fem.B, u[dofs])            # (M,3) engineering
    sig0 = np.einsum("eij,ej->ei", fem.D_e, eps)             # undegraded stress
    r_e = area[:, None] * np.einsum("eji,ej->ei", fem.B, sig0)   # B^T sig0 |e|
    # vertex quadrature of the degradation: g_e = mean_i g(d_i)  (fem.g_elem)
    gprime_nodal = -2.0 * (1.0 - d_prev)
    vals = (r_e[:, :, None] / 3.0) * gprime_nodal[tris][:, None, :]   # (M,6,3)
    rows = np.broadcast_to(dofs[:, :, None], (M, 6, 3))
    cols = np.broadcast_to(tris[:, None, :], (M, 6, 3))
    R = sp.coo_matrix((vals.ravel(), (rows.ravel(), cols.ravel())),
                      shape=(ndof, Nn)).tocsr()                # dK(d)[dd] u

    free = np.setdiff1d(np.arange(ndof), fixed_dofs)
    K = fem.stiffness(d_prev)
    lu_K = spla.splu(K[free][:, free].tocsc())
    R_f = R[free]

    # strain map S: u -> sqrt(|e|) W_TENSOR * B u   (3M x ndof)
    svals = (np.sqrt(area)[:, None, None] * W_TENSOR[None, :, None]) * fem.B
    srows = np.broadcast_to((3 * np.arange(M))[:, None, None]
                            + np.arange(3)[None, :, None], (M, 3, 6))
    scols = np.broadcast_to(dofs[:, None, :], (M, 3, 6))
    S = sp.coo_matrix((svals.ravel(), (srows.ravel(), scols.ravel())),
                      shape=(3 * M, ndof)).tocsr()
    S_f = S[:, free]

    def du_of(x):              # x: mass-normalized damage perturbation
        return lu_K.solve(-(R_f @ (x / sqm)))

    def du_T(z_f):             # adjoint of du_of
        return -(R_f.T @ lu_K.solve(z_f)) / sqm

    # ---- damage step at the recorded active set ----
    W = fem.W_nodal(u)
    qp = DamageQP.build(m, W, Gc_hat, N_op, gamma, psi=d_prev)
    A = qp.A.tocsr()
    act = active.astype(bool)
    ina = ~act
    A_ii = A[ina][:, ina].tocsc()
    lu_A = spla.splu(A_ii) if ina.any() else None
    A_ia = A[ina][:, act]
    w2 = 2.0 * (1.0 - d)

    # m * dW from a strain perturbation z (tensor coords, L2-normalized)
    tv = (np.sqrt(area)[:, None] / 3.0) * (sig0 / W_TENSOR[None, :])     # (M,3)
    trows = np.broadcast_to(tris[:, None, :], (M, 3, 3))
    tcols = np.broadcast_to((3 * np.arange(M))[:, None, None]
                            + np.arange(3)[None, :, None], (M, 3, 3))
    tvals = np.broadcast_to(tv[:, :, None], (M, 3, 3))
    Tm = sp.coo_matrix((tvals.ravel(), (trows.ravel(), tcols.ravel())),
                       shape=(Nn, 3 * M)).tocsr()

    # m * dW from a displacement perturbation (free dofs)
    gvals = np.broadcast_to((r_e / 3.0)[:, None, :], (M, 3, 6))
    grows = np.broadcast_to(tris[:, :, None], (M, 3, 6))
    gcols = np.broadcast_to(dofs[:, None, :], (M, 3, 6))
    Gm = sp.coo_matrix((gvals.ravel(), (grows.ravel(), gcols.ravel())),
                       shape=(Nn, ndof)).tocsr()[:, free]

    def solve_ii(b):
        return lu_A.solve(b) if lu_A is not None else np.zeros(0)

    def dd_from_mdW(mdW):      # inactive response, obstacle frozen
        out = np.zeros(Nn)
        if ina.any():
            out[ina] = solve_ii((w2 * mdW)[ina])
        return out

    def dd_from_mdW_T(y):      # adjoint (A symmetric)
        v = np.zeros(Nn)
        if ina.any():
            v[ina] = solve_ii(y[ina])
        return w2 * v

    # J_ud
    J_ud = (lambda x: S_f @ du_of(x),
            lambda y: du_T(S_f.T @ y))
    # J_du (arbitrary strain perturbation)
    J_du = (lambda z: sqm * dd_from_mdW(Tm @ z),
            lambda x: Tm.T @ dd_from_mdW_T(sqm * x))
    # coupling channel C
    C = (lambda x: sqm * dd_from_mdW(Gm @ du_of(x)),
         lambda y: du_T(Gm.T @ dd_from_mdW_T(sqm * y)))

    # obstacle channel P (mass-normalized)
    def P_mv(x):
        dpsi = x / sqm
        out = np.zeros(Nn)
        out[act] = dpsi[act]
        if ina.any() and act.any():
            out[ina] = -solve_ii(A_ia @ dpsi[act])
        return sqm * out

    def P_rmv(y):
        yp = sqm * y
        out = np.zeros(Nn)
        out[act] = yp[act]
        if ina.any() and act.any():
            out[act] -= A_ia.T @ solve_ii(yp[ina])
        return out / sqm

    P = (P_mv, P_rmv)
    Phi = (lambda x: P_mv(x) + C[0](x),
           lambda y: P_rmv(y) + C[1](y))
    return StepLinearization(n_nodes=Nn, n_strain=3 * M, n_active=int(act.sum()),
                             J_ud=J_ud, J_du=J_du, C=C, P=P, Phi=Phi)
