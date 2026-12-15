"""Nonlocal quadrature consistency: for a linear field d = a*x the discrete
b_G(d,d) must bracket between a^2 * (interior mass) and a^2 * (total mass)
(regional model with boundary truncation; BBM normalization gives a^2 per
unit mass in the bulk)."""
import numpy as np
import pytest

from npfd.fem import FemModel
from npfd.mesh import RectMesh
from npfd.nonlocal_op import build_nonlocal


@pytest.mark.parametrize("family", ["singular", "bounded"])
def test_linear_field_energy_bracket(family):
    mesh = RectMesh(1.0, 1.0, 24, 24)
    n_nodes = len(mesh.nodes)
    fem = FemModel(mesh, E_hat_nodal=np.ones(n_nodes))
    delta = 0.15
    interior = mesh.interior_mask(delta)
    nl = build_nonlocal(mesh.nodes, fem.m_lumped, np.ones(n_nodes), delta,
                        interior, family=family, s=0.25)
    # moment correction should be a modest adjustment
    assert 0.7 < nl.correction < 1.3

    a = 2.0
    d = a * mesh.nodes[:, 0]
    bG = float(d @ (nl.N @ d))
    m_tot = float(fem.m_lumped.sum())
    m_int = float(fem.m_lumped[interior].sum())
    assert bG <= a ** 2 * m_tot * 1.02
    assert bG >= a ** 2 * m_int * 0.98
