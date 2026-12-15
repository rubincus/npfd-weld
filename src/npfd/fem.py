"""P1 (CST) plane-strain elasticity with damage degradation g(d) = (1-d)^2 + eta.

Nondimensional throughout (scales eps0, sigma0, L0 of the paper): E_hat, W_hat, sigma_hat are O(1).
Engineering shear convention: strain vector (exx, eyy, gxy), gxy = 2 exy.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .mesh import RectMesh


def dmat_plane_strain(E_hat: float, nu: float) -> np.ndarray:
    lam = E_hat * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E_hat / (2.0 * (1.0 + nu))
    return np.array([[lam + 2 * mu, lam, 0.0],
                     [lam, lam + 2 * mu, 0.0],
                     [0.0, 0.0, mu]])


@dataclass
class FemModel:
    mesh: RectMesh
    E_hat_nodal: np.ndarray          # (N,) nondimensional Young modulus field
    nu: float = 0.3
    eta: float = 1.0e-3              # residual stiffness (A3)
    # precomputed per element:
    B: np.ndarray = field(init=False)        # (M, 3, 6)
    area: np.ndarray = field(init=False)     # (M,)
    D_e: np.ndarray = field(init=False)      # (M, 3, 3) undegraded
    m_lumped: np.ndarray = field(init=False)  # (N,) nodal lumped areas

    def __post_init__(self):
        nodes, tris = self.mesh.nodes, self.mesh.tris
        M = len(tris)
        self.B = np.zeros((M, 3, 6))
        self.area = np.zeros(M)
        self.D_e = np.zeros((M, 3, 3))
        E_elem = self.E_hat_nodal[tris].mean(axis=1)
        for e, (i, j, k) in enumerate(tris):
            xi, xj, xk = nodes[i], nodes[j], nodes[k]
            det = (xj[0] - xi[0]) * (xk[1] - xi[1]) - (xk[0] - xi[0]) * (xj[1] - xi[1])
            A = 0.5 * det
            if A <= 0:
                raise ValueError("negative element area (orientation)")
            self.area[e] = A
            b = np.array([xj[1] - xk[1], xk[1] - xi[1], xi[1] - xj[1]]) / det
            c = np.array([xk[0] - xj[0], xi[0] - xk[0], xj[0] - xi[0]]) / det
            Bm = np.zeros((3, 6))
            Bm[0, 0::2] = b
            Bm[1, 1::2] = c
            Bm[2, 0::2] = c
            Bm[2, 1::2] = b
            self.B[e] = Bm
            self.D_e[e] = dmat_plane_strain(E_elem[e], self.nu)
        self.m_lumped = np.zeros(len(nodes))
        np.add.at(self.m_lumped, tris.ravel(),
                  np.repeat(self.area / 3.0, 3))

    # ---- degradation ----
    def g_elem(self, d: np.ndarray) -> np.ndarray:
        """Vertex (mass-lumped) quadrature of the degradation on each element,
        g_e = mean_{i in e} g(d_i). With it the elastic energy
        sum_e g_e |e| W_e(u) equals sum_i m_i g(d_i) W_i(u), the coupling term
        of the lumped damage functional (damage.py): the elastic and damage
        steps minimize the same discrete energy, and the discrete energy
        inequality of the staggered scheme holds exactly."""
        g_nodal = (1.0 - d) ** 2 + self.eta
        return g_nodal[self.mesh.tris].mean(axis=1)

    # ---- assembly ----
    def stiffness(self, d: np.ndarray) -> sp.csr_matrix:
        g = self.g_elem(d)
        tris = self.mesh.tris
        M = len(tris)
        dofs = np.empty((M, 6), dtype=np.int64)
        dofs[:, 0::2] = 2 * tris
        dofs[:, 1::2] = 2 * tris + 1
        Ke = np.einsum("e,eji,ejk,ekl->eil", g * self.area, self.B, self.D_e, self.B)
        rows = np.repeat(dofs, 6, axis=1).ravel()
        cols = np.tile(dofs, (1, 6)).ravel()
        K = sp.coo_matrix((Ke.ravel(), (rows, cols)),
                          shape=(2 * len(self.mesh.nodes),) * 2)
        return K.tocsr()

    # ---- solve with Dirichlet data ----
    def solve(self, d: np.ndarray, fixed_dofs: np.ndarray,
              fixed_vals: np.ndarray) -> np.ndarray:
        K = self.stiffness(d)
        ndof = K.shape[0]
        free = np.setdiff1d(np.arange(ndof), fixed_dofs)
        u = np.zeros(ndof)
        u[fixed_dofs] = fixed_vals
        rhs = -K[free][:, fixed_dofs] @ fixed_vals
        u[free] = spla.spsolve(K[free][:, free].tocsc(), rhs)
        return u

    # ---- postprocessing ----
    def element_strain(self, u: np.ndarray) -> np.ndarray:
        tris = self.mesh.tris
        ue = np.empty((len(tris), 6))
        ue[:, 0::2] = u[2 * tris]
        ue[:, 1::2] = u[2 * tris + 1]
        return np.einsum("eij,ej->ei", self.B, ue)

    def W_elem(self, u: np.ndarray) -> np.ndarray:
        """Undegraded elastic energy density W_hat per element."""
        eps = self.element_strain(u)
        return 0.5 * np.einsum("ei,eij,ej->e", eps, self.D_e, eps)

    def W_nodal(self, u: np.ndarray) -> np.ndarray:
        """Mass-lumped nodal projection of W_hat (damage-step data)."""
        W_e = self.W_elem(u)
        Wn = np.zeros(len(self.mesh.nodes))
        np.add.at(Wn, self.mesh.tris.ravel(),
                  np.repeat(self.area * W_e / 3.0, 3))
        return Wn / self.m_lumped

    def elastic_energy(self, u: np.ndarray, d: np.ndarray) -> float:
        return float(np.sum(self.g_elem(d) * self.area * self.W_elem(u)))

    def reaction(self, u: np.ndarray, d: np.ndarray, dof_list: np.ndarray) -> float:
        K = self.stiffness(d)
        return float((K @ u)[dof_list].sum())
