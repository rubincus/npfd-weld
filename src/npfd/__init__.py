"""NPFD-WELD computational core.

Nondimensional nonlocal phase-field damage in heterogeneous welded plates:
P1 plane-strain FEM, BBM-normalized nonlocal operator (bounded / weakly
singular kernels), one-pass semi-implicit staggered scheme with energy ledger,
PDAS obstacle solver, and the guaranteed obstacle majorant (Theorem 6).
"""
__version__ = "0.1.0"

from .analytic import at2_1d_critical, at2_homogeneous_d
from .damage import DamageQP, majorant_T5b, m_norm2, pdas_solve
from .fem import FemModel
from .kernels import kernel_values, normalization_constant, second_moment_quad
from .materials import Scales, WeldModel, gaussian_defect
from .mesh import RectMesh
from .nonlocal_op import NonlocalOperator, build_nonlocal
from .staggered import run_staggered

__all__ = [
    "FemModel", "RectMesh", "WeldModel", "Scales", "gaussian_defect",
    "NonlocalOperator", "build_nonlocal", "DamageQP", "pdas_solve",
    "majorant_T5b", "m_norm2", "run_staggered", "at2_homogeneous_d",
    "at2_1d_critical", "kernel_values", "normalization_constant",
    "second_moment_quad",
]
