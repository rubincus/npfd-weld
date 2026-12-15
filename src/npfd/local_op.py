"""Local AT2 gradient operator on the same P1 mesh (reference for the delta -> 0
limit and the standard staggered phase-field baseline).

d^T L d = int Gc |grad d|^2 with Gc taken as the element mean, i.e. the same
convention as the nonlocal form d^T N d ~ b_G(d, d), so the damage steps of the
local and nonlocal models are interchangeable in `run_staggered`.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .nonlocal_op import NonlocalOperator


def build_local_gradient(nodes: np.ndarray, tris: np.ndarray,
                         Gc_hat: np.ndarray) -> NonlocalOperator:
    xi, xj, xk = nodes[tris[:, 0]], nodes[tris[:, 1]], nodes[tris[:, 2]]
    det = (xj[:, 0] - xi[:, 0]) * (xk[:, 1] - xi[:, 1]) \
        - (xk[:, 0] - xi[:, 0]) * (xj[:, 1] - xi[:, 1])
    area = 0.5 * det
    b = np.stack([xj[:, 1] - xk[:, 1], xk[:, 1] - xi[:, 1], xi[:, 1] - xj[:, 1]], 1) / det[:, None]
    c = np.stack([xk[:, 0] - xj[:, 0], xi[:, 0] - xk[:, 0], xj[:, 0] - xi[:, 0]], 1) / det[:, None]
    Gc_e = Gc_hat[tris].mean(axis=1)
    Ke = (Gc_e * area)[:, None, None] * (b[:, :, None] * b[:, None, :]
                                         + c[:, :, None] * c[:, None, :])
    rows = np.repeat(tris, 3, axis=1).ravel()
    cols = np.tile(tris, (1, 3)).ravel()
    L = sp.coo_matrix((Ke.ravel(), (rows, cols)), shape=(len(nodes),) * 2).tocsr()
    return NonlocalOperator(N=L, correction=1.0, raw_moment_mean=float("nan"),
                            n_pairs=0, delta=0.0)
