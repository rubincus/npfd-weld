"""Closed-form AT2 references used by the test suite."""
from __future__ import annotations

import numpy as np


def at2_homogeneous_d(W_hat: float | np.ndarray, Gc_hat: float | np.ndarray):
    """Homogeneous AT2 response: d = chi/(1+chi), chi = 2 W_hat / Gc_hat."""
    chi = 2.0 * np.asarray(W_hat) / np.asarray(Gc_hat)
    return chi / (1.0 + chi)


def at2_1d_critical(E_hat: float = 1.0, Gc_hat: float = 1.0):
    """1D AT2 (eta -> 0): eps_c = sqrt(Gc/(3E)), d_c = 1/4,
    sigma_c = (3 sqrt(3)/16) sqrt(E Gc)."""
    eps_c = np.sqrt(Gc_hat / (3.0 * E_hat))
    sigma_c = 3.0 * np.sqrt(3.0) / 16.0 * np.sqrt(E_hat * Gc_hat)
    return eps_c, 0.25, sigma_c
