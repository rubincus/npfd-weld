"""Symmetry check of the demonstration bar: the two HAZ localization bands of
the symmetric bar are the symmetric branch of the response; a toughness
asymmetry or a sufficiently strong defect selects one band.

Cases (demonstration bar of experiments/demo_bar.py: 120x30, gamma = 0.06,
theta_h = 2, 40 steps to t = 1.4):
  sym      as in the paper (no imperfection)
  tough2   right HAZ 2% tougher (r_G^HAZ = 0.612 for x > weld)
  defect   small Gaussian defect (d* = 0.3, a0 = 0.02) at the centre of the left HAZ
and the E1 bar (defect at x0 = 0.85 next to the right fusion line, 112x28).
Reported: fully damaged (d >= 0.95) lumped mass in the left and right HAZ at the
end of the ramp, and the peak load.
Run from the repository root:  python experiments/check_twin_band_symmetry.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from npfd.fem import FemModel
from npfd.materials import WeldModel, gaussian_defect, plateau
from npfd.mesh import RectMesh
from npfd.nonlocal_op import build_nonlocal
from npfd.staggered import run_staggered


def run(lx, ly, nx, ny, weld_x, gamma, theta_h, t_max, n_steps, r_haz_right=None, defect=None):
    mesh = RectMesh(lx, ly, nx, ny)
    weld = WeldModel(weld_x=weld_x, r_G_haz=0.6, r_G_wm=1.1)
    xi = weld.xi(mesh.nodes)
    Hw = plateau(xi, weld.a_wm, weld.ramp)
    Hh = plateau(xi, weld.a_wm + weld.w_haz, weld.ramp)
    r_haz = np.full(len(mesh.nodes), weld.r_G_haz)
    if r_haz_right is not None:
        r_haz[xi > 0] = r_haz_right
    Gc = 1.0 + (weld.r_G_wm - 1.0) * Hw + (r_haz - 1.0) * (Hh - Hw)
    fem = FemModel(mesh, E_hat_nodal=weld.E_hat(mesh.nodes), nu=0.3, eta=1e-3)
    delta = gamma * theta_h
    nl = build_nonlocal(mesh.nodes, fem.m_lumped, Gc, delta, mesh.interior_mask(delta))
    d0 = np.zeros(len(mesh.nodes)) if defect is None else gaussian_defect(mesh.nodes, defect[0], defect[2], defect[1])
    left, right = mesh.node_sets["left"], mesh.node_sets["right"]
    fixed = np.sort(np.concatenate([2 * left, 2 * right, [2 * left[0] + 1]]))
    lift = np.zeros(2 * len(mesh.nodes)); lift[0::2] = mesh.nodes[:, 0] / lx
    res = run_staggered(fem, nl, Gc, gamma, d0=d0, fixed_dofs=fixed, lift=lift,
                        t_values=np.linspace(0, t_max, n_steps), reaction_dofs=2 * right)
    R = np.array([r["reaction"] for r in res.ledger])
    haz = (np.abs(xi) > weld.a_wm) & (np.abs(xi) < weld.a_wm + weld.w_haz)
    cr = res.d >= 0.95
    m = fem.m_lumped
    mL = float(m[cr & haz & (xi < 0)].sum()); mR = float(m[cr & haz & (xi > 0)].sum())
    return dict(Pc=float(R.max()), cracked_mass_left_HAZ=mL, cracked_mass_right_HAZ=mR,
                viol=int(sum(0 if r["ineq_ok"] else 1 for r in res.ledger)))


demo = dict(lx=2.0, ly=0.5, nx=120, ny=30, weld_x=1.0, gamma=0.06, theta_h=2.0, t_max=1.4, n_steps=40)
out = {
    "sym": run(**demo),
    "tough2": run(**demo, r_haz_right=0.612),
    "defect": run(**demo, defect=((0.90, 0.25), 0.3, 0.02)),
    "E1_bar": run(1.6, 0.4, 112, 28, 0.8, 0.08, 1.5, 1.0, 20, defect=((0.85, 0.2), 0.9, 0.05)),
}
for k, v in out.items():
    print(f"{k:7s} Pc={v['Pc']:.4f} cracked HAZ mass left={v['cracked_mass_left_HAZ']:.4f} "
          f"right={v['cracked_mass_right_HAZ']:.4f} viol={v['viol']}")
(ROOT / "data" / "processed" / "check_twin_band.json").write_text(json.dumps(out, indent=1))
