"""Damage step: bound-constrained QP solved by primal-dual active set (PDAS),
plus the guaranteed obstacle majorant of the damage step (Theorem 6 of the paper).

Discrete incremental functional (nondimensional, mass-lumped):
  J(d) = sum_i m_i [ (1-d_i)^2 + eta ] W_i + 1/2 sum_i m_i Gc_i d_i^2
         + (gamma^2/2) d^T N d
  =>  A = diag(m*(2W + Gc)) + gamma^2 N ,  f = 2 m W ,  constraint d >= psi.

A is a strictly diagonally dominant Z-matrix (off-diagonals of N are <= 0),
hence an M-matrix: PDAS converges globally and finitely.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass
class DamageQP:
    A: sp.csr_matrix
    f: np.ndarray
    psi: np.ndarray
    m: np.ndarray
    Gc_hat: np.ndarray

    @classmethod
    def build(cls, m, W_nodal, Gc_hat, N, gamma, psi):
        diag = m * (2.0 * W_nodal + Gc_hat)
        A = (sp.diags(diag) + gamma ** 2 * N).tocsr()
        f = 2.0 * m * W_nodal
        return cls(A=A, f=f, psi=psi, m=m, Gc_hat=Gc_hat)

    def value(self, d, W_nodal, eta, gamma, N) -> float:
        el = float(np.sum(self.m * ((1 - d) ** 2 + eta) * W_nodal))
        loc = 0.5 * float(np.sum(self.m * self.Gc_hat * d ** 2))
        nl = 0.5 * gamma ** 2 * float(d @ (N @ d))
        return el + loc + nl


def pdas_solve(A: sp.csr_matrix, f: np.ndarray, psi: np.ndarray,
               active0: np.ndarray | None = None, max_iter: int = 60,
               tol: float = 1.0e-12):
    """Solve min 1/2 d^T A d - f^T d  s.t. d >= psi.

    KKT: mu = A d - f >= 0, d >= psi, mu*(d - psi) = 0.
    Returns (d, mu, iters, converged).
    """
    n = len(f)
    act = np.zeros(n, dtype=bool) if active0 is None else active0.copy()
    d = np.maximum(psi, 0.0)
    scale = max(1.0, float(np.abs(f).max()))
    for it in range(1, max_iter + 1):
        ina = ~act
        d = np.empty(n)
        d[act] = psi[act]
        if ina.any():
            Aii = A[ina][:, ina].tocsc()
            rhs = f[ina] - A[ina][:, act] @ psi[act]
            d[ina] = spla.spsolve(Aii, rhs)
        mu = A @ d - f
        mu[ina] = 0.0
        new_act = (mu + (psi - d)) > 0.0
        if np.array_equal(new_act, act):
            feas = float(np.max(psi - d, initial=0.0))
            comp = float(np.abs(mu[ina]).max()) if ina.any() else 0.0
            ok = feas <= 1e3 * tol * scale and comp <= 1e3 * tol * scale
            return d, mu, it, ok
        act = new_act
    return d, mu, max_iter, False


def pdas_solve_iterative(A: sp.csr_matrix, f: np.ndarray, psi: np.ndarray,
                         active0: np.ndarray | None = None, max_iter: int = 60,
                         tol: float = 1.0e-12, cg_rtol: float = 1.0e-12,
                         x0: np.ndarray | None = None):
    """PDAS with the inactive block solved by Jacobi-preconditioned CG.

    Same KKT system, active-set update and stopping test as `pdas_solve`. Used
    for large nonlocal operators (hundreds of pairs per node), where the fill-in
    of a sparse LU factorization dominates the cost. A is a strictly diagonally
    dominant symmetric M-matrix, so preconditioned CG converges in a few tens of
    iterations independently of the mesh size.
    Returns (d, mu, iters, converged).
    """
    n = len(f)
    act = np.zeros(n, dtype=bool) if active0 is None else active0.copy()
    diagA = A.diagonal()
    d = np.maximum(psi, 0.0) if x0 is None else np.maximum(x0, psi)
    scale = max(1.0, float(np.abs(f).max()))
    for it in range(1, max_iter + 1):
        ina = ~act
        d_new = np.empty(n)
        d_new[act] = psi[act]
        if ina.any():
            Aii = A[ina][:, ina]
            rhs = f[ina] - A[ina][:, act] @ psi[act]
            dinv = 1.0 / diagA[ina]
            prec = spla.LinearOperator(Aii.shape, matvec=lambda v: dinv * v)
            sol, info = spla.cg(Aii, rhs, x0=d[ina], rtol=cg_rtol, atol=0.0,
                                M=prec, maxiter=20000)
            if info != 0:
                raise RuntimeError(f"CG did not converge (info={info})")
            d_new[ina] = sol
        d = d_new
        mu = A @ d - f
        mu[ina] = 0.0
        new_act = (mu + (psi - d)) > 0.0
        if np.array_equal(new_act, act):
            feas = float(np.max(psi - d, initial=0.0))
            ok = feas <= 1e3 * tol * scale
            return d, mu, it, ok
        act = new_act
    return d, mu, max_iter, False


def majorant_T5b(d_tilde: np.ndarray, A: sp.csr_matrix, f: np.ndarray,
                 psi: np.ndarray, m: np.ndarray, Gc_hat: np.ndarray,
                 mu: np.ndarray | None = None) -> float:
    """Guaranteed bound on ||d_tilde - d*||_m^2 (mass-weighted L2), Theorem 6.

    ||Delta||_m^2 <= alpha0^-2 ||r - mu||_{m^-1}^2 + 2 alpha0^-1 <mu, d_tilde - psi>
    with alpha0 = min Gc_hat (nondimensional), r = A d_tilde - f, mu >= 0 free
    (default choice mu = max(r, 0)).
    Requires d_tilde >= psi (admissible).
    """
    if np.any(d_tilde < psi - 1e-12):
        raise ValueError("majorant requires an admissible d_tilde >= psi")
    r = A @ d_tilde - f
    if mu is None:
        mu = np.maximum(r, 0.0)
    alpha0 = float(Gc_hat.min())
    term1 = float(np.sum((r - mu) ** 2 / m)) / alpha0 ** 2
    term2 = 2.0 / alpha0 * float(np.sum(mu * (d_tilde - psi)))
    return term1 + term2


def m_norm2(v: np.ndarray, m: np.ndarray) -> float:
    return float(np.sum(m * v ** 2))
