"""Levenberg-Marquardt with Marquardt scaling and Morozov stopping (Theorem 4).

Minimizes ||r(z)||^2 for a whitened residual r (Sigma^{-1/2} (O(theta) - y),
z = log theta) with forward-difference Jacobians. The damping is scaled by
diag(J^T J) (Marquardt), which makes the step invariant to the scaling of
the parameters and of the channels; the iteration stops at the discrepancy
level ||r||^2 <= tau^2 m (Morozov), at stagnation, or at `maxit`.
"""
from __future__ import annotations

import numpy as np


def levenberg_marquardt(residual, z0, tau2: float = 1.1, maxit: int = 30,
                        fd_step: float = 5e-3, max_step: float = 0.5,
                        lam0: float = 1e-3, max_tries: int = 25):
    z = np.asarray(z0, float).copy()
    r = residual(z)
    m = len(r)
    lam = lam0
    n_eval = 1
    it = 0
    history = [float(r @ r / m)]
    for it in range(1, maxit + 1):
        if float(r @ r) <= tau2 * m:
            it -= 1
            break
        J = np.zeros((m, len(z)))
        for j in range(len(z)):
            zp = z.copy(); zp[j] += fd_step
            J[:, j] = (residual(zp) - r) / fd_step
        n_eval += len(z)
        JTJ, g = J.T @ J, J.T @ r
        D = np.diag(np.maximum(np.diag(JTJ), 1e-12))
        improved = False
        for _ in range(max_tries):
            dz = np.linalg.solve(JTJ + lam * D, -g)
            z_new = z + np.clip(dz, -max_step, max_step)
            r_new = residual(z_new)
            n_eval += 1
            if r_new @ r_new < r @ r:
                z, r = z_new, r_new
                lam = max(lam / 3.0, 1e-12)
                improved = True
                break
            lam *= 4.0
        history.append(float(r @ r / m))
        if not improved:
            break
    return dict(z=z, r=r, iters=it, n_eval=n_eval,
                discrepancy=float(np.sqrt(r @ r / m)),
                morozov=bool(float(r @ r) <= tau2 * m), history=history)
