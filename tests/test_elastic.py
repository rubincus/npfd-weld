"""Elastic FEM: patch test (exact affine reproduction) and objectivity."""
import numpy as np

from npfd.fem import FemModel
from npfd.mesh import RectMesh


def _boundary_nodes(mesh):
    return np.unique(np.concatenate([mesh.node_sets[k]
                                     for k in ("left", "right", "top", "bottom")]))


def test_patch_affine():
    mesh = RectMesh(1.0, 1.0, 9, 9)
    fem = FemModel(mesh, E_hat_nodal=np.ones(len(mesh.nodes)), nu=0.3)
    a, b, c, e = 0.3, -0.1, 0.2, 0.05
    u_exact = np.zeros(2 * len(mesh.nodes))
    u_exact[0::2] = a * mesh.nodes[:, 0] + b * mesh.nodes[:, 1]
    u_exact[1::2] = c * mesh.nodes[:, 0] + e * mesh.nodes[:, 1]
    bnd = _boundary_nodes(mesh)
    fixed = np.sort(np.concatenate([2 * bnd, 2 * bnd + 1]))
    d0 = np.zeros(len(mesh.nodes))
    u = fem.solve(d0, fixed, u_exact[fixed])
    assert np.max(np.abs(u - u_exact)) < 1e-10
    eps = fem.element_strain(u)
    assert np.max(np.abs(eps[:, 0] - a)) < 1e-10
    assert np.max(np.abs(eps[:, 1] - e)) < 1e-10
    assert np.max(np.abs(eps[:, 2] - (b + c))) < 1e-10


def test_objectivity_rigid_modes():
    mesh = RectMesh(2.0, 1.0, 12, 6)
    fem = FemModel(mesh, E_hat_nodal=np.ones(len(mesh.nodes)), nu=0.3)
    K = fem.stiffness(np.zeros(len(mesh.nodes)))
    alpha, beta, omega = 0.7, -0.4, 0.25
    u_rig = np.zeros(2 * len(mesh.nodes))
    u_rig[0::2] = alpha - omega * mesh.nodes[:, 1]
    u_rig[1::2] = beta + omega * mesh.nodes[:, 0]
    resid = K @ u_rig
    scale = np.abs(K.diagonal()).max() * np.abs(u_rig).max()
    assert np.max(np.abs(resid)) < 1e-10 * scale
