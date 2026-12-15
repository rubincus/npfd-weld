"""Nonlocal kernel families (assumption (A4') of the paper, BBM normalization).

Both families share the cutoff rho_tilde(u) = (1-u^2)^2 on [0,1] and the BBM
normalization  int_{R^n} K_delta(z) |z|^2 dz = 2n,  which pins the local limit
(gamma^2/2) int Gc |grad d|^2  (Theorem 3).

- family='singular' (A4', default s=0.25):  K = c * delta^-(n+2) * rho_t(u) * u^-(n+2s)
  with  c = 2n / (omega_{n-1} * m_s),  m_s = int_0^1 rho_t(u) u^(1-2s) du  (n-independent).
- family='bounded'  (A4, quartic):          K = c * delta^-(n+2) * rho_t(u)
  with  c = 2n / (omega_{n-1} * m_n),  m_n = int_0^1 rho_t(u) u^(n+1) du.
"""
from __future__ import annotations

import numpy as np

OMEGA = {1: 2.0, 2: 2.0 * np.pi, 3: 4.0 * np.pi}


def m_singular(s: float) -> float:
    """m_s = int_0^1 (1-u^2)^2 u^(1-2s) du, closed form."""
    return 1.0 / (2 - 2 * s) - 2.0 / (4 - 2 * s) + 1.0 / (6 - 2 * s)


def m_bounded(n: int) -> float:
    """m_n = int_0^1 (1-u^2)^2 u^(n+1) du, closed form."""
    return 1.0 / (n + 2) - 2.0 / (n + 4) + 1.0 / (n + 6)


def normalization_constant(n: int, family: str = "singular", s: float = 0.25) -> float:
    if family == "singular":
        if not 0.0 < s < 0.5:
            raise ValueError("singular family requires s in (0, 1/2)")
        return 2.0 * n / (OMEGA[n] * m_singular(s))
    if family == "bounded":
        return 2.0 * n / (OMEGA[n] * m_bounded(n))
    raise ValueError(f"unknown kernel family '{family}'")


def kernel_values(r: np.ndarray, delta: float, n: int,
                  family: str = "singular", s: float = 0.25) -> np.ndarray:
    """K_delta(|z|) for an array of pair distances r (r > 0 required)."""
    r = np.asarray(r, dtype=float)
    if np.any(r <= 0.0):
        raise ValueError("kernel_values expects strictly positive distances")
    u = r / delta
    out = np.zeros_like(u)
    mask = u <= 1.0
    um = u[mask]
    c = normalization_constant(n, family, s)
    val = c * delta ** (-(n + 2)) * (1.0 - um ** 2) ** 2
    if family == "singular":
        val = val * um ** (-(n + 2.0 * s))
    out[mask] = val
    return out


def lattice_second_moment(h: float, delta: float, n: int = 2,
                          family: str = "singular", s: float = 0.25) -> float:
    """Discrete second moment  sum_{j != 0} h^n K_delta(|z_j|) |z_j|^2  of a node
    of the unbounded uniform lattice of spacing h (lumped nodal mass h^n): the
    value seen by every interior node of a uniform P1 mesh. Used for the
    renormalization factor when no node of the mesh has its whole horizon
    inside the domain."""
    R = int(np.ceil(delta / h))
    g = np.arange(-R, R + 1) * h
    grids = np.meshgrid(*([g] * n), indexing="ij")
    r = np.sqrt(sum(G ** 2 for G in grids)).ravel()
    r = r[(r > 0.0) & (r <= delta)]
    return float(np.sum(h ** n * kernel_values(r, delta, n, family, s) * r ** 2))


def second_moment_quad(delta: float, n: int, family: str = "singular",
                       s: float = 0.25) -> float:
    """Continuum second moment  int K_delta(z)|z|^2 dz  (target: 2n). Uses quad."""
    from scipy.integrate import quad

    def integrand(r):
        return kernel_values(np.array([r]), delta, n, family, s)[0] * r ** 2 * r ** (n - 1)

    val, _ = quad(integrand, 0.0, delta, limit=200)
    return OMEGA[n] * val
