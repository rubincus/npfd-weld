"""Case study (Section 9.2): do the computed stresses reach the yield stress?

The base case is rerun with the damage field of every step stored; at each
load step k the elastic step of the scheme, u_k = U_k(d_{k-1}), is evaluated
and its von Mises stress (plane strain, sigma_zz = nu (sigma_xx + sigma_yy),
MPa through the stress scale sigma_0 of Table 2) is compared with f_y. For
reference the undamaged elastic solution at the peak displacement is also
reported. Output: data/processed/e4_yield.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import e4_butt_weld as e4  # noqa: E402

phys = e4.CFG["physical"]
spec = dict(name="base", nx=200, ny=50, delta=0.12)
geom, mesh, s, Gc, zone, fem, op, fixed, lift, right = e4.build(spec)
run = json.loads((e4.SNAP / "base.json").read_text())
snap = np.load(e4.SNAP / "base.npz")
sigma0 = float(np.sqrt(phys["E_MPa"] * phys["Gc_BM_N_per_mm"] / phys["ell_mm"]))
nu = e4.CFG["model"]["nu"]
L0 = phys["t_mm"]
tris = mesh.tris
xc = mesh.nodes[tris].mean(axis=1)
zone_e = np.round(zone[tris].mean(axis=1)).astype(int)
area = fem.area * L0 ** 2                                    # mm^2 per element


from npfd.damage import pdas_solve_iterative  # noqa: E402
from npfd.staggered import run_staggered  # noqa: E402

tv = e4.t_grid(spec)
res = run_staggered(fem, op, Gc, e4.CFG["model"]["gamma"], d0=np.zeros(len(mesh.nodes)),
                    fixed_dofs=fixed, lift=lift, t_values=tv, reaction_dofs=2 * right,
                    damage_solver=pdas_solve_iterative, store_every=1)
hist = np.array([d for _, d in res.d_history])
R = np.array([r["reaction"] for r in res.ledger])
kp = int(np.argmax(R))
assert abs(R[kp] - run["Pc"]) < 1e-9 * max(1.0, run["Pc"]), "rerun differs from the stored base case"


def vm_at(k, d):
    u = fem.solve(d, fixed, tv[k] * lift[fixed])
    eps = fem.element_strain(u)
    sig = np.einsum("e,eij,ej->ei", fem.g_elem(d), fem.D_e, eps) * sigma0
    sxx, syy, txy = sig[:, 0], sig[:, 1], sig[:, 2]
    szz = nu * (sxx + syy)
    return np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3 * txy ** 2)


steps = []
for k in range(1, kp + 1):
    vm = vm_at(k, hist[k - 1])
    yld = vm > phys["fy_MPa"]
    e = int(np.argmax(vm))
    steps.append(dict(k=k, t=float(tv[k]), load_frac=float(R[k] / R[kp]), max_vm_MPa=float(vm.max()),
                      yielded_area_mm2=float(area[yld].sum()),
                      x_max_mm=float(xc[e, 0] * L0), y_max_mm=float(xc[e, 1] * L0),
                      zone_max=("BM", "HAZ", "WM")[zone_e[e]]))
kmax = max(steps, key=lambda r: r["max_vm_MPa"])
vm0 = vm_at(kp, np.zeros(len(mesh.nodes)))
out = dict(t_peak=float(tv[kp]), fy_MPa=phys["fy_MPa"], sigma0_MPa=sigma0,
           cross_section_mm2=float(area.sum()), steps=steps,
           max_vm_up_to_peak_MPa=kmax["max_vm_MPa"], max_vm_step=kmax["k"],
           max_vm_load_frac=kmax["load_frac"], max_vm_at_peak_MPa=steps[-1]["max_vm_MPa"],
           max_vm_location_mm=[kmax["x_max_mm"], kmax["y_max_mm"]], max_vm_zone=kmax["zone_max"],
           yielded_area_up_to_peak_mm2=max(r["yielded_area_mm2"] for r in steps),
           undamaged_at_peak_displacement=dict(max_vm_MPa=float(vm0.max()),
                                               yielded_fraction=float(area[vm0 > phys["fy_MPa"]].sum() / area.sum())))
print({k: v for k, v in out.items() if k != "steps"})
(ROOT / "data" / "processed" / "e4_yield.json").write_text(json.dumps(out, indent=1))
print("-> data/processed/e4_yield.json")
