"""Single-V butt-welded joint: plane-strain cross-section (case study E4).

All lengths are nondimensional with L0 = plate thickness. The weld metal (WM)
fills a single-V groove (bevel angle from the vertical, root half-width b0)
and forms a cap reinforcement on the top surface and a root bead on the bottom
surface. The fusion boundary is the WM/base-metal interface: the two groove
faces plus the overlaps of cap and root bead on the plate surfaces. Each face
may carry a sinusoidal waviness with its own phase (irregular, asymmetric
fusion lines); `straight=True` replaces the faces by vertical lines at the
mean half-width (the idealization of the bar studies).

Zone fields follow the graded description of Eq. (1) with the signed
distance s(x) to the fusion boundary (s < 0 in the WM):
  H_w = (1 - tanh(s/tau))/2,  H_h = (1 - tanh((s - w_haz)/tau))/2,
  Gc = Gc_BM [1 + (r_wm - 1) H_w + (r_haz - 1)(H_h - H_w)].
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree


def _softplus(p, eps):
    return eps * np.logaddexp(0.0, p / eps)


@dataclass
class ButtWeldGeometry:
    half_length: float = 2.0
    b0: float = 0.15                 # WM half-width at the root face
    bevel_deg: float = 30.0          # 60 deg included angle
    cap_half_width: float = 0.85
    cap_height: float = 0.20
    root_half_width: float = 0.25
    root_height: float = 0.10
    toe_blend: float = 0.01          # softplus length of the toe transition
    wave_amp: float = 0.0
    wave_len: float = 0.35
    wave_phase: tuple = (0.0, 1.9)   # (left, right)
    straight: bool = False

    # ---- fusion faces ----
    def face(self, y, side):
        """WM half-width at height y on side 0 (left) or 1 (right)."""
        y = np.asarray(y, float)
        tb = np.tan(np.radians(self.bevel_deg))
        if self.straight:
            base = np.full_like(y, self.b0 + 0.5 * tb)
        else:
            base = self.b0 + np.clip(y, 0.0, 1.0) * tb
        return base + self.wave_amp * np.sin(2 * np.pi * y / self.wave_len
                                             + self.wave_phase[side])

    # ---- outer surfaces ----
    def y_top(self, x):
        p = self.cap_height * (1.0 - (np.asarray(x) / self.cap_half_width) ** 2)
        return 1.0 + _softplus(p, self.toe_blend) - _softplus(-self.cap_height,
                                                              self.toe_blend)

    def y_bot(self, x):
        p = self.root_height * (1.0 - (np.asarray(x) / self.root_half_width) ** 2)
        return -(_softplus(p, self.toe_blend) - _softplus(-self.root_height,
                                                          self.toe_blend))

    # ---- WM indicator and fusion boundary ----
    def in_wm(self, pts):
        x, y = pts[:, 0], pts[:, 1]
        inside = np.zeros(len(pts), bool)
        mid = (y >= 0.0) & (y <= 1.0)
        bl, br = self.face(y, 0), self.face(y, 1)
        inside |= mid & (x > -bl) & (x < br)
        inside |= (y > 1.0) & (np.abs(x) < self.cap_half_width)
        inside |= (y < 0.0) & (np.abs(x) < self.root_half_width)
        return inside

    def fusion_polyline(self, n: int = 6000) -> np.ndarray:
        ys = np.linspace(0.0, 1.0, n)
        segs = []
        for side, sgn in ((0, -1.0), (1, 1.0)):
            xf = sgn * self.face(ys, side)
            segs.append(np.column_stack([xf, ys]))
            # cap / root-bead overlaps on the plate surfaces are WM-BM interfaces
            # only where the reinforcement extends beyond the groove face
            f1, f0 = float(self.face(1.0, side)), float(self.face(0.0, side))
            if self.cap_half_width > f1:
                x_top = sgn * np.linspace(f1, self.cap_half_width, n // 4)
                segs.append(np.column_stack([x_top, np.ones_like(x_top)]))
            if self.root_half_width > f0:
                x_bot = sgn * np.linspace(f0, self.root_half_width, n // 4)
                segs.append(np.column_stack([x_bot, np.zeros_like(x_bot)]))
        return np.vstack(segs)

    def signed_distance(self, pts):
        tree = cKDTree(self.fusion_polyline())
        dist = tree.query(pts)[0]
        return np.where(self.in_wm(pts), -dist, dist)


@dataclass
class WeldZones:
    r_haz: float = 0.6
    r_wm: float = 1.1
    w_haz: float = 0.25
    tau: float = 0.03

    def fields(self, s):
        Hw = 0.5 * (1.0 - np.tanh(s / self.tau))
        Hh = 0.5 * (1.0 - np.tanh((s - self.w_haz) / self.tau))
        Gc = 1.0 + (self.r_wm - 1.0) * Hw + (self.r_haz - 1.0) * (Hh - Hw)
        zone = np.where(s < 0.0, 2, np.where(s <= self.w_haz, 1, 0))   # 0 BM,1 HAZ,2 WM
        return Gc, zone


@dataclass
class MappedMesh:
    """Structured P1 mesh of the joint: columns mapped between y_bot and y_top.

    ``diagonal`` sets how each mapped cell is split into two triangles:
    "/" (default, every cell along the same diagonal), "\\" (the mirror image)
    or "sym" (mirror-symmetric about the weld centerline x = 0: "/" for x > 0,
    "\\" for x < 0).
    """
    geom: ButtWeldGeometry
    nx: int
    ny: int
    diagonal: str = "/"
    nodes: np.ndarray = field(init=False)
    tris: np.ndarray = field(init=False)
    node_sets: dict = field(init=False)

    def __post_init__(self):
        L = self.geom.half_length
        xs = np.linspace(-L, L, self.nx + 1)
        eta = np.linspace(0.0, 1.0, self.ny + 1)
        X, E = np.meshgrid(xs, eta, indexing="xy")
        yb, yt = self.geom.y_bot(X), self.geom.y_top(X)
        Y = yb + E * (yt - yb)
        self.nodes = np.column_stack([X.ravel(), Y.ravel()])

        def nid(ix, iy):
            return iy * (self.nx + 1) + ix

        ix, iy = np.meshgrid(np.arange(self.nx), np.arange(self.ny), indexing="xy")
        ix, iy = ix.ravel(), iy.ravel()
        n00, n10 = nid(ix, iy), nid(ix + 1, iy)
        n11, n01 = nid(ix + 1, iy + 1), nid(ix, iy + 1)
        if self.diagonal not in ("/", "\\", "sym"):
            raise ValueError("diagonal must be '/', '\\' or 'sym'")
        slash = np.ones(len(ix), bool) if self.diagonal == "/" else (
            np.zeros(len(ix), bool) if self.diagonal == "\\" else (ix + 0.5) >= self.nx / 2)
        t1 = np.where(slash[:, None], np.column_stack([n00, n10, n11]),
                      np.column_stack([n00, n10, n01]))
        t2 = np.where(slash[:, None], np.column_stack([n00, n11, n01]),
                      np.column_stack([n10, n11, n01]))
        self.tris = np.vstack([t1, t2]).astype(np.int64)
        ia = np.tile(np.arange(self.nx + 1), self.ny + 1)
        ja = np.repeat(np.arange(self.ny + 1), self.nx + 1)
        self.node_sets = {"left": np.where(ia == 0)[0], "right": np.where(ia == self.nx)[0],
                          "bottom": np.where(ja == 0)[0], "top": np.where(ja == self.ny)[0],
                          "left_mid": np.array([nid(0, self.ny // 2)])}

    @property
    def h(self) -> float:
        return max(2 * self.geom.half_length / self.nx, 1.0 / self.ny)
