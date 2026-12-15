"""Triangulation options of the mapped butt-weld mesh."""
import numpy as np
import pytest

from npfd.geometry import ButtWeldGeometry, MappedMesh


def _tri_set(tris):
    return {frozenset(t) for t in tris.tolist()}


def _mirror(mesh):
    """Node permutation of the reflection x -> -x on the structured grid."""
    nx, ny = mesh.nx, mesh.ny
    iy, ix = np.divmod(np.arange((nx + 1) * (ny + 1)), nx + 1)
    return iy * (nx + 1) + (nx - ix)


@pytest.mark.parametrize("diagonal", ["/", "\\", "sym"])
def test_triangles_positive_and_complete(diagonal):
    g = ButtWeldGeometry()                       # symmetric geometry (no waviness)
    m = MappedMesh(g, 12, 4, diagonal=diagonal)
    p = m.nodes[m.tris]
    area = 0.5 * ((p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1])
                  - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1]))
    assert np.all(area > 0)
    assert len(m.tris) == 2 * 12 * 4


def test_mirror_symmetry_of_triangulations():
    g = ButtWeldGeometry()
    slash, back, sym = (MappedMesh(g, 12, 4, diagonal=d) for d in ("/", "\\", "sym"))
    perm = _mirror(slash)
    assert np.allclose(slash.nodes[perm][:, 0], -slash.nodes[:, 0])
    assert np.allclose(slash.nodes[perm][:, 1], slash.nodes[:, 1])
    # "\" is the mirror image of "/", and "sym" is invariant under the reflection
    assert _tri_set(perm[slash.tris]) == _tri_set(back.tris)
    assert _tri_set(perm[sym.tris]) == _tri_set(sym.tris)
    assert _tri_set(perm[slash.tris]) != _tri_set(slash.tris)
