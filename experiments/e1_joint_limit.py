"""E1h — joint limit tau -> 0, delta -> 0 of the staggered evolution.

Welded bar of E1 on the fixed mesh 112 x 28 (defect at x0 = 0.85, gamma = 0.08),
load ramp to t = 1.0 (beyond complete separation). Grid of horizons
delta in {0.24, 0.12, 0.06} and step counts N in {10, 20, 40, 80}
(tau = 1/N), against the local AT2 evolution with N = 160 on the same mesh.
Metrics at the final time: dissipated (damage) energy S_d(T), damage field
in the mass norm, IoU of {d >= 0.5}; and the peak of the discrete load curve.
Local AT2 runs at every N separate the time-discretization error.

Outputs: data/processed/e1_joint_limit.json
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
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
GAMMA, LX, LY, NX, NY = 0.08, 1.6, 0.4, 112, 28


def one_run(args):
    delta, n_steps = args
    mesh = RectMesh(LX, LY, NX, NY)
    weld = WeldModel(weld_x=0.8, r_G_haz=0.6, r_G_wm=1.1)
    Gc = weld.Gc_hat(mesh.nodes)
    fem = FemModel(mesh, E_hat_nodal=weld.E_hat(mesh.nodes), nu=CFG["nu"], eta=CFG["eta"])
    if delta == 0.0:
        op = build_local_gradient(mesh.nodes, mesh.tris, Gc)
    else:
        op = build_nonlocal(mesh.nodes, fem.m_lumped, Gc, delta, mesh.interior_mask(delta))
    d0 = gaussian_defect(mesh.nodes, (0.85, LY / 2), 0.05)
    left, right = mesh.node_sets["left"], mesh.node_sets["right"]
    fixed = np.sort(np.concatenate([2 * left, 2 * right, [2 * left[0] + 1]]))
    lift = np.zeros(2 * len(mesh.nodes)); lift[0::2] = mesh.nodes[:, 0] / LX
    t0 = time.perf_counter()
    res = run_staggered(fem, op, Gc, GAMMA, d0=d0, fixed_dofs=fixed, lift=lift,
                        t_values=np.linspace(0, 1.0, n_steps + 1),
                        reaction_dofs=2 * right)
    reac = np.array([r["reaction"] for r in res.ledger])
    return dict(delta=delta, n_steps=n_steps, d=res.d, m=fem.m_lumped,
                S_d=float(res.ledger[-1]["S_d"]), Pc=float(reac.max()),
                t_peak=float(np.linspace(0, 1.0, n_steps + 1)[np.argmax(reac)]),
                viol=int(sum(0 if r["ineq_ok"] else 1 for r in res.ledger)),
                wall=time.perf_counter() - t0)


def iou(d1, d2, tau=0.5):
    a, b = d1 >= tau, d2 >= tau
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


if __name__ == "__main__":
    t0 = time.perf_counter()
    deltas = [0.24, 0.12, 0.06, 0.0]
    steps = [10, 20, 40, 80]
    jobs = [(dl, n) for dl in deltas for n in steps] + [(0.0, 160)]
    with ProcessPoolExecutor(max_workers=12) as ex:
        runs = list(ex.map(one_run, jobs))
    ref = [r for r in runs if r["delta"] == 0.0 and r["n_steps"] == 160][0]
    m = ref["m"]
    table = []
    for r in runs:
        if r is ref:
            continue
        row = dict(delta=r["delta"], n_steps=r["n_steps"],
                   err_Sd=abs(r["S_d"] - ref["S_d"]) / ref["S_d"],
                   err_d=float(np.sqrt(np.sum(m * (r["d"] - ref["d"]) ** 2))),
                   iou=iou(r["d"], ref["d"]),
                   err_Pc=abs(r["Pc"] - ref["Pc"]) / ref["Pc"],
                   t_peak=r["t_peak"], viol=r["viol"], wall=r["wall"])
        table.append(row)
        print(f"  delta={r['delta']:.2f} N={r['n_steps']:3d} | rel S_d err={row['err_Sd']:.3e} "
              f"||d-d_ref||={row['err_d']:.3e} IoU={row['iou']:.3f} rel Pc err={row['err_Pc']:.3e} "
              f"(viol={r['viol']}, {r['wall']:.0f}s)")
    out = dict(reference=dict(n_steps=160, S_d=ref["S_d"], Pc=ref["Pc"], t_peak=ref["t_peak"]),
               table=table, energy_violations=int(sum(r["viol"] for r in runs)),
               wall_s=time.perf_counter() - t0)
    (OUT / "e1_joint_limit.json").write_text(json.dumps(out, indent=1))
    print(f"E1h done in {time.perf_counter()-t0:.0f}s -> e1_joint_limit.json")
