"""Structured triangular mesh on a rectangle (P1, right-triangle split)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RectMesh:
    lx: float
    ly: float
    nx: int
    ny: int
    nodes: np.ndarray = field(init=False)      # (N, 2)
    tris: np.ndarray = field(init=False)       # (M, 3) CCW
    node_sets: dict = field(init=False)

    def __post_init__(self):
        xs = np.linspace(0.0, self.lx, self.nx + 1)
        ys = np.linspace(0.0, self.ly, self.ny + 1)
        X, Y = np.meshgrid(xs, ys, indexing="xy")     # shape (ny+1, nx+1)
        self.nodes = np.column_stack([X.ravel(), Y.ravel()])

        def nid(ix, iy):
            return iy * (self.nx + 1) + ix

        tris = []
        for iy in range(self.ny):
            for ix in range(self.nx):
                n00, n10 = nid(ix, iy), nid(ix + 1, iy)
                n11, n01 = nid(ix + 1, iy + 1), nid(ix, iy + 1)
                tris.append((n00, n10, n11))
                tris.append((n00, n11, n01))
        self.tris = np.array(tris, dtype=np.int64)

        ix_all = np.tile(np.arange(self.nx + 1), self.ny + 1)
        iy_all = np.repeat(np.arange(self.ny + 1), self.nx + 1)
        self.node_sets = {
            "left": np.where(ix_all == 0)[0],
            "right": np.where(ix_all == self.nx)[0],
            "bottom": np.where(iy_all == 0)[0],
            "top": np.where(iy_all == self.ny)[0],
        }

    @property
    def h(self) -> float:
        return max(self.lx / self.nx, self.ly / self.ny)

    def interior_mask(self, margin: float) -> np.ndarray:
        """Nodes at distance > margin from the bounding rectangle boundary."""
        x, y = self.nodes[:, 0], self.nodes[:, 1]
        return ((x > margin) & (x < self.lx - margin)
                & (y > margin) & (y < self.ly - margin))
