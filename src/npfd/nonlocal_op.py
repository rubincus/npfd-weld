"""Nodal quadrature of the nonlocal form b_G.

Discrete form:  b_G(d, d) ~ d^T N d = sum_{unordered pairs} c_ij (d_i - d_j)^2,
c_ij = m_i m_j * Gbar_ij * K_delta(|x_i - x_j|),  Gbar = (Gc_i + Gc_j)/2.

Discrete second-moment renormalization (Remark 3 of the paper) — the kernel values are
rescaled by a single factor so that the *discrete* interior moment
sum_j m_j K_ij |z_ij|^2 equals the BBM target 2n (peridynamics-style quadrature
correction; raw error is reported).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from .kernels import kernel_values, lattice_second_moment


@dataclass
class NonlocalOperator:
    N: sp.csr_matrix            # d^T N d = discrete b_G(d,d)
    correction: float           # moment renormalization factor applied
    raw_moment_mean: float      # mean interior discrete moment before correction
    n_pairs: int
    delta: float

    def energy(self, d: np.ndarray, gamma: float) -> float:
        """Nonlocal damage energy  (gamma^2/2) * b_G(d,d)."""
        return 0.5 * gamma ** 2 * float(d @ (self.N @ d))

    def grad(self, d: np.ndarray, gamma: float) -> np.ndarray:
        return gamma ** 2 * (self.N @ d)


def build_nonlocal(nodes: np.ndarray, m: np.ndarray, Gc_hat: np.ndarray,
                   delta: float, interior: np.ndarray,
                   family: str = "singular", s: float = 0.25,
                   n_dim: int = 2, moment_correct: bool = True) -> NonlocalOperator:
    tree = cKDTree(nodes)
    pairs = tree.query_pairs(r=delta, output_type="ndarray")
    if len(pairs) == 0:
        raise ValueError("horizon delta smaller than mesh spacing: no pairs")
    i, j = pairs[:, 0], pairs[:, 1]
    z = nodes[i] - nodes[j]
    r = np.sqrt(np.sum(z * z, axis=1))
    Kv = kernel_values(r, delta, n_dim, family, s)

    # discrete second moment per node (both pair directions)
    M2 = np.zeros(len(nodes))
    np.add.at(M2, i, m[j] * Kv * r ** 2)
    np.add.at(M2, j, m[i] * Kv * r ** 2)
    if interior.any():
        raw_mean = float(M2[interior].mean())
    else:
        # no node has its whole horizon inside the domain (delta larger than
        # half the specimen width): use the interior value of the uniform
        # lattice with the mesh spacing (nearest-neighbour distance)
        h_nn = float(np.median(cKDTree(nodes).query(nodes, k=2)[0][:, 1]))
        raw_mean = lattice_second_moment(h_nn, delta, n_dim, family, s)
    corr = (2.0 * n_dim) / raw_mean if moment_correct else 1.0
    Kv = Kv * corr

    Gbar = 0.5 * (Gc_hat[i] + Gc_hat[j])
    c = m[i] * m[j] * Gbar * Kv

    rows = np.concatenate([i, j, i, j])
    cols = np.concatenate([i, j, j, i])
    vals = np.concatenate([c, c, -c, -c])
    N = sp.coo_matrix((vals, (rows, cols)),
                      shape=(len(nodes),) * 2).tocsr()
    return NonlocalOperator(N=N, correction=corr, raw_moment_mean=raw_mean,
                            n_pairs=len(pairs), delta=delta)
