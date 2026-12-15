"""Nondimensional heterogeneous weld fields (graded profiles of the paper) and physical scales.

Graded BM-HAZ-WM profiles via smooth tanh plateaus of the signed distance xi to
the weld centerline; initial damage as a Gaussian patch.
All fields are nondimensional: Gc_hat = Gc/Gc0, E_hat = E/E0.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def plateau(xi: np.ndarray, half_width: float, ramp: float) -> np.ndarray:
    """Smooth indicator ~1 for |xi| < half_width, ~0 outside (C-infinity)."""
    return 0.5 * (1.0 - np.tanh((np.abs(xi) - half_width) / ramp))


@dataclass
class WeldModel:
    """Parameter container mirroring the parameter vector theta + geometry."""
    r_G_haz: float = 0.6     # Gc^HAZ / Gc^BM
    r_G_wm: float = 1.1      # Gc^WM / Gc^BM
    r_E_haz: float = 1.0     # E^HAZ / E^BM  (physically ~1 +- 0.1)
    a_wm: float = 0.06       # WM half-width (nondimensional)
    w_haz: float = 0.08      # HAZ band width
    ramp: float = 0.02       # transition ramp tau
    weld_x: float = 1.0      # centerline position

    def xi(self, nodes: np.ndarray) -> np.ndarray:
        return nodes[:, 0] - self.weld_x

    def Gc_hat(self, nodes: np.ndarray) -> np.ndarray:
        xi = self.xi(nodes)
        Hw = plateau(xi, self.a_wm, self.ramp)
        Hh = plateau(xi, self.a_wm + self.w_haz, self.ramp)
        return 1.0 + (self.r_G_wm - 1.0) * Hw + (self.r_G_haz - 1.0) * (Hh - Hw)

    def E_hat(self, nodes: np.ndarray) -> np.ndarray:
        xi = self.xi(nodes)
        Hw = plateau(xi, self.a_wm, self.ramp)
        Hh = plateau(xi, self.a_wm + self.w_haz, self.ramp)
        return 1.0 + (self.r_E_haz - 1.0) * (Hh - Hw)


def gaussian_defect(nodes: np.ndarray, x0, a0: float, d_star: float = 0.9) -> np.ndarray:
    """Initial damage patch d0 (amplitude fixed; theta carries x0 and a0)."""
    r2 = np.sum((nodes - np.asarray(x0)) ** 2, axis=1)
    return d_star * np.exp(-r2 / (2.0 * a0 ** 2))


@dataclass
class Scales:
    """Physical scales for I/O (Table 2 of the paper): S355 structural
    steel, lower-shelf toughness, plate thickness as length scale."""
    E0_MPa: float = 210000.0
    Gc0_N_mm: float = 3.4
    ell_mm: float = 0.8
    L0_mm: float = 10.0
    nu: float = 0.3

    @property
    def eps0(self) -> float:
        return float(np.sqrt(self.Gc0_N_mm / (self.E0_MPa * self.ell_mm)))

    @property
    def sigma0_MPa(self) -> float:
        return self.E0_MPa * self.eps0

    @property
    def gamma(self) -> float:
        return self.ell_mm / self.L0_mm
