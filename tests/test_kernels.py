"""Kernel normalization: closed forms vs quadrature; BBM second moment = 2n."""
import numpy as np
import pytest
from scipy.integrate import quad

from npfd.kernels import m_bounded, m_singular, second_moment_quad


def test_m_singular_closed_form():
    s = 0.25
    val, _ = quad(lambda u: (1 - u**2) ** 2 * u ** (1 - 2 * s), 0, 1)
    assert abs(m_singular(s) - val) < 1e-12
    assert abs(m_singular(0.25) - (2 / 3 - 4 / 7 + 2 / 11)) < 1e-14


def test_m_bounded_closed_form():
    for n in (1, 2, 3):
        val, _ = quad(lambda u: (1 - u**2) ** 2 * u ** (n + 1), 0, 1)
        assert abs(m_bounded(n) - val) < 1e-12


@pytest.mark.parametrize("family,s", [("singular", 0.25), ("bounded", 0.25)])
@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("delta", [0.3, 1.0])
def test_second_moment_is_2n(family, s, n, delta):
    M2 = second_moment_quad(delta, n, family, s)
    assert abs(M2 - 2 * n) < 1e-6 * 2 * n


@pytest.mark.parametrize("family", ["singular", "bounded"])
def test_lattice_moment_equals_interior_node_moment(family):
    """The lattice value used when a mesh has no interior node coincides with
    the moment of interior nodes of a uniform mesh with the same spacing."""
    import numpy as np
    from npfd.fem import FemModel
    from npfd.kernels import lattice_second_moment
    from npfd.mesh import RectMesh
    from npfd.nonlocal_op import build_nonlocal
    mesh = RectMesh(1.0, 1.0, 40, 40)
    fem = FemModel(mesh, E_hat_nodal=np.ones(len(mesh.nodes)))
    delta = 0.15
    nl = build_nonlocal(mesh.nodes, fem.m_lumped, np.ones(len(mesh.nodes)), delta,
                        mesh.interior_mask(delta), family=family, s=0.25)
    lat = lattice_second_moment(mesh.h, delta, 2, family, 0.25)
    assert abs(nl.raw_moment_mean - lat) < 1e-10 * lat
