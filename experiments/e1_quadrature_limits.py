"""E1e-E1g — discrete second-moment renormalization and the local limit.

(e) Lattice study of the renormalization factor c_h = 2n / (raw discrete
    second moment) as a function of delta/h, for the weakly singular kernels
    s in {0.10, 0.25, 0.40} and the bounded quartic kernel; fitted exponent
    against the near-origin quadrature deficit (h/delta)^(2-2s).
(f) c_h at the five horizons of the fixed-mesh study E1c (Table 2).
(g) delta -> 0 at fixed delta/h (asymptotically compatible path), with and
    without renormalization, against the local AT2 solution on the same mesh;
    the discrete energy inequality is checked at every step of every run.

Same welded bar as E1 (defect at x0=0.85, gamma=0.08, 20 steps to t=1.0).
Outputs: data/processed/e1_quadrature.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from npfd.fem import FemModel
from npfd.local_op import build_local_gradient
from npfd.materials import WeldModel, gaussian_defect
from npfd.mesh import RectMesh
from npfd.nonlocal_op import build_nonlocal
from npfd.staggered import run_staggered

CFG = json.loads((ROOT / "configs" / "default.json").read_text())
OUT = ROOT / "data" / "processed"
t_start = time.perf_counter()
GAMMA, LX, LY = 0.08, 1.6, 0.4

# ---------------- (e) lattice factor vs delta/h ----------------
print("== E1e: renormalization factor on a uniform lattice ==")
lattice = {}
delta_l = 0.12
ratios = [3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20]
for fam, s in (("singular", 0.10), ("singular", 0.25), ("singular", 0.40),
               ("bounded", 0.25)):
    key = f"{fam}_s{s:.2f}" if fam == "singular" else "bounded"
    rows = []
    for r in ratios:
        h = delta_l / r
        n = int(round(1.0 / h))
        mesh = RectMesh(1.0, 1.0, n, n)
        fem = FemModel(mesh, E_hat_nodal=np.ones(len(mesh.nodes)))
        nl = build_nonlocal(mesh.nodes, fem.m_lumped, np.ones(len(mesh.nodes)),
                            delta_l, mesh.interior_mask(delta_l), family=fam, s=s)
        rows.append(dict(ratio=r, h=1.0 / n, factor=nl.correction,
                         raw_moment=nl.raw_moment_mean))
    if fam == "singular":
        rr = np.array([x["ratio"] for x in rows], float)
        ee = np.array([x["factor"] - 1.0 for x in rows])
        sel = rr >= 8
        slope = -np.polyfit(np.log(rr[sel]), np.log(ee[sel]), 1)[0]
        pref = float(np.mean(ee[sel] * rr[sel] ** (2 - 2 * s)))
    else:
        slope, pref = float("nan"), float("nan")
    lattice[key] = dict(s=s if fam == "singular" else 0.0, rows=rows,
                        fitted_exponent=float(slope), predicted_exponent=(2 - 2 * s)
                        if fam == "singular" else None, prefactor=pref)
    print(f"  {key:16s} factors: " + " ".join(f"{x['factor']:.4f}" for x in rows)
          + f" | fitted exponent {slope:.3f} (pred {2-2*s if fam=='singular' else float('nan'):.2f})")


# ---------------- welded bar setup (same as E1) ----------------
def setup(nx, ny, delta=None, local=False, moment_correct=True, family="singular"):
    mesh = RectMesh(LX, LY, nx, ny)
    weld = WeldModel(weld_x=0.8, r_G_haz=0.6, r_G_wm=1.1)
    Gc = weld.Gc_hat(mesh.nodes)
    fem = FemModel(mesh, E_hat_nodal=weld.E_hat(mesh.nodes), nu=CFG["nu"],
                   eta=CFG["eta"])
    if local:
        op = build_local_gradient(mesh.nodes, mesh.tris, Gc)
    else:
        op = build_nonlocal(mesh.nodes, fem.m_lumped, Gc, delta,
                            mesh.interior_mask(delta), family=family, s=0.25,
                            moment_correct=moment_correct)
    d0 = gaussian_defect(mesh.nodes, (0.85, LY / 2), 0.05)
    left, right = mesh.node_sets["left"], mesh.node_sets["right"]
    fixed = np.sort(np.concatenate([2 * left, 2 * right, [2 * left[0] + 1]]))
    lift = np.zeros(2 * len(mesh.nodes))
    lift[0::2] = mesh.nodes[:, 0] / LX
    return mesh, fem, op, Gc, fixed, lift, right, d0


def run(nx, ny, **kw):
    mesh, fem, op, Gc, fixed, lift, right, d0 = setup(nx, ny, **kw)
    res = run_staggered(fem, op, Gc, GAMMA, d0=d0, fixed_dofs=fixed, lift=lift,
                        t_values=np.linspace(0, 1.0, 20), reaction_dofs=2 * right)
    reac = np.array([r["reaction"] for r in res.ledger])
    viol = sum(0 if r["ineq_ok"] else 1 for r in res.ledger)
    return fem.m_lumped, res.d, reac, viol, op


def iou(d1, d2, tau=0.5):
    a, b = d1 >= tau, d2 >= tau
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


def compare(m, d, reac, d_loc, reac_loc):
    return dict(err_d=float(np.sqrt(np.sum(m * (d - d_loc) ** 2))),
                err_P=float(np.max(np.abs(reac - reac_loc))),
                err_Pc=float(abs(reac.max() - reac_loc.max())),
                iou=iou(d, d_loc))


# ---------------- (f) factors of the fixed-mesh study E1c ----------------
print("== E1f: c_h at the E1c horizons (mesh 112 x 28) ==")
e1c_factors = []
for delta in (0.24, 0.16, 0.12, 0.08, 0.06):
    mesh, fem, op, *_ = setup(112, 28, delta=delta)
    e1c_factors.append(dict(delta=delta, ratio=delta / mesh.h, factor=op.correction,
                            n_pairs=op.n_pairs))
    print(f"  delta={delta:.2f}  delta/h={delta/mesh.h:5.2f}  c_h={op.correction:.4f}")

# ---------------- (g) asymptotically compatible delta -> 0 ----------------
print("== E1g: delta -> 0 at fixed delta/h, renormalized vs raw ==")
nxs = [40, 60, 80, 120, 160]
ac = {}
total_viol = 0
for r in (4, 6):
    ac[str(r)] = []
    for nx in nxs:
        ny = nx // 4
        h = LX / nx
        delta = r * h
        m, d_loc, reac_loc, v_loc, _ = run(nx, ny, local=True)
        row = dict(nx=nx, h=h, delta=delta, Pc_loc=float(reac_loc.max()))
        for tag, mc in (("renorm", True), ("raw", False)):
            m, d, reac, viol, op = run(nx, ny, delta=delta, moment_correct=mc)
            row[tag] = compare(m, d, reac, d_loc, reac_loc)
            row[tag]["factor_applied"] = op.correction
            row[tag]["raw_moment_ratio"] = op.raw_moment_mean / 4.0
            row[tag]["Pc"] = float(reac.max())
            total_viol += viol + v_loc
        ac[str(r)].append(row)
        print(f"  r={r} nx={nx:3d} delta={delta:.4f} | renorm: err_d={row['renorm']['err_d']:.3e} "
              f"dPc={row['renorm']['err_Pc']:.3e} IoU={row['renorm']['iou']:.3f} | raw: "
              f"err_d={row['raw']['err_d']:.3e} dPc={row['raw']['err_Pc']:.3e} "
              f"IoU={row['raw']['iou']:.3f} (c_h={row['renorm']['factor_applied']:.4f})"
              f" [{time.perf_counter()-t_start:.0f}s]")


def rate(rows, key, field):
    dl = np.array([x["delta"] for x in rows])
    ee = np.array([x[key][field] for x in rows])
    return float(np.polyfit(np.log(dl), np.log(ee), 1)[0])


rates = {r: {k: {f: rate(ac[r], k, f) for f in ("err_d", "err_Pc")}
             for k in ("renorm", "raw")} for r in ac}
print("  fitted rates in delta:", json.dumps(rates))
print(f"  energy-inequality violations over all runs: {total_viol}")

out = dict(lattice=lattice, e1c_factors=e1c_factors, ac_study=ac, ac_rates=rates,
           energy_violations=int(total_viol), gamma=GAMMA,
           wall_s=time.perf_counter() - t_start)
(OUT / "e1_quadrature.json").write_text(json.dumps(out, indent=1))
print(f"E1e-g done in {time.perf_counter()-t_start:.0f}s -> e1_quadrature.json")
