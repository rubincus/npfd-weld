"""E1 — Verification experiment (experiment E1 of the paper).

(a) Elastic self-convergence on smooth Dirichlet data (P1: expect ~2 in L2).
(b) Damage-step self-convergence at fixed load (mesh sequence vs fine ref).
(c) delta -> 0 study vs LOCAL AT2 gradient-damage on the same mesh
    (numerical contrast of Theorem 3 and of the evolutionary conjecture).
(d) Kernel-exponent ablation s=0.25 vs s=0 (Remark 1).

Outputs: data/processed/e1_*.csv, figures/e1_*.png (assets F4, F5).
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

import os
LANG_FIG = os.environ.get("LANG_FIG", "en")      # "es": Spanish labels, figures/es/


def T(en, es):
    return en if LANG_FIG == "en" else es

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from npfd.plotstyle import apply_style
apply_style()
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from matplotlib.tri import LinearTriInterpolator, Triangulation
import scipy.sparse as sp

from npfd.fem import FemModel
from npfd.materials import WeldModel, gaussian_defect
from npfd.mesh import RectMesh
from npfd.nonlocal_op import NonlocalOperator, build_nonlocal
from npfd.staggered import run_staggered

CFG = json.loads((ROOT / "configs" / "default.json").read_text())
np.random.seed(CFG["seed"])
OUT = ROOT / "data" / "processed"
FIG = ROOT / "figures" if LANG_FIG == "en" else ROOT / "figures" / "es"
FIG.mkdir(exist_ok=True)
t_start = time.perf_counter()


def eval_p1(mesh, vals, pts):
    tri = Triangulation(mesh.nodes[:, 0], mesh.nodes[:, 1], mesh.tris)
    f = LinearTriInterpolator(tri, vals)
    eps = 1e-10
    px = np.clip(pts[:, 0], eps, mesh.lx - eps)
    py = np.clip(pts[:, 1], eps, mesh.ly - eps)
    out = f(px, py)
    return np.asarray(out.filled(np.nan))


def build_local_gradient(mesh, fem, Gc_hat) -> NonlocalOperator:
    """Scalar P1 stiffness weighted by Gc:  d^T L d = int Gc |grad d|^2."""
    tris = mesh.tris
    Gc_e = Gc_hat[tris].mean(axis=1)
    rows, cols, vals = [], [], []
    for e, (i, j, k) in enumerate(tris):
        xi, xj, xk = mesh.nodes[i], mesh.nodes[j], mesh.nodes[k]
        det = (xj[0] - xi[0]) * (xk[1] - xi[1]) - (xk[0] - xi[0]) * (xj[1] - xi[1])
        A = 0.5 * det
        b = np.array([xj[1] - xk[1], xk[1] - xi[1], xi[1] - xj[1]]) / det
        c = np.array([xk[0] - xj[0], xi[0] - xk[0], xj[0] - xi[0]]) / det
        Ke = Gc_e[e] * A * (np.outer(b, b) + np.outer(c, c))
        for a_ in range(3):
            for b_ in range(3):
                rows.append(tris[e][a_]); cols.append(tris[e][b_]); vals.append(Ke[a_, b_])
    L = sp.coo_matrix((vals, (rows, cols)), shape=(len(mesh.nodes),) * 2).tocsr()
    return NonlocalOperator(N=L, correction=1.0, raw_moment_mean=np.nan,
                            n_pairs=0, delta=0.0)


def welded_setup(nx, ny, lx=1.6, ly=0.4, family="singular", s=0.25,
                 delta=0.12, local=False, defect=True):
    mesh = RectMesh(lx, ly, nx, ny)
    weld = WeldModel(weld_x=0.8, r_G_haz=0.6, r_G_wm=1.1)
    Gc = weld.Gc_hat(mesh.nodes)
    fem = FemModel(mesh, E_hat_nodal=weld.E_hat(mesh.nodes), nu=CFG["nu"],
                   eta=CFG["eta"])
    if local:
        op = build_local_gradient(mesh, fem, Gc)
    else:
        op = build_nonlocal(mesh.nodes, fem.m_lumped, Gc, delta,
                            mesh.interior_mask(delta), family=family, s=s)
    d0 = gaussian_defect(mesh.nodes, (0.85, ly / 2), 0.05) if defect \
        else np.zeros(len(mesh.nodes))
    left, right = mesh.node_sets["left"], mesh.node_sets["right"]
    fixed = np.sort(np.concatenate([2 * left, 2 * right, [2 * left[0] + 1]]))
    lift = np.zeros(2 * len(mesh.nodes))
    lift[0::2] = mesh.nodes[:, 0] / lx
    return mesh, fem, op, Gc, fixed, lift, right, d0


LEDGER = []          # energy-inequality violations of every staggered run


def run_ramp(nx, ny, t_max=1.0, n_steps=20, **kw):
    mesh, fem, op, Gc, fixed, lift, right, d0 = welded_setup(nx, ny, **kw)
    t_vals = np.linspace(0, t_max, n_steps)
    res = run_staggered(fem, op, Gc, CFG["gamma"] if False else 0.08, d0=d0,
                        fixed_dofs=fixed, lift=lift, t_values=t_vals,
                        reaction_dofs=2 * right)
    reac = np.array([r["reaction"] for r in res.ledger])
    viol = sum(0 if r["ineq_ok"] else 1 for r in res.ledger)
    LEDGER.append(dict(nx=nx, ny=ny, t_max=t_max, n_steps=n_steps, steps=len(res.ledger),
                       viol=int(viol), **{k: v for k, v in kw.items() if isinstance(v, (int, float, str, bool))}))
    return mesh, res, reac, viol


def iou(d1, d2, tau=0.5):
    a, b = d1 >= tau, d2 >= tau
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0


rows_out = []

# ---------- (a) elastic self-convergence ----------
print("== E1a: elastic self-convergence ==")
ref_n = 128
mesh_r = RectMesh(1.0, 1.0, ref_n, ref_n)
fem_r = FemModel(mesh_r, E_hat_nodal=np.ones(len(mesh_r.nodes)), nu=0.3)
bnd_r = np.unique(np.concatenate([mesh_r.node_sets[k] for k in
                                  ("left", "right", "top", "bottom")]))


def smooth_bc(nodes):
    x, y = nodes[:, 0], nodes[:, 1]
    ux = 0.3 * np.sin(np.pi * x) * np.sin(np.pi * y) + 0.1 * x
    uy = 0.2 * np.cos(np.pi * x) * y ** 2
    return ux, uy


uxr, uyr = smooth_bc(mesh_r.nodes)
ur_full = np.zeros(2 * len(mesh_r.nodes)); ur_full[0::2], ur_full[1::2] = uxr, uyr
fixed_r = np.sort(np.concatenate([2 * bnd_r, 2 * bnd_r + 1]))
u_ref = fem_r.solve(np.zeros(len(mesh_r.nodes)), fixed_r, ur_full[fixed_r])
m_ref = fem_r.m_lumped

e1a = []
for n in (8, 16, 32, 64):
    mesh = RectMesh(1.0, 1.0, n, n)
    fem = FemModel(mesh, E_hat_nodal=np.ones(len(mesh.nodes)), nu=0.3)
    bnd = np.unique(np.concatenate([mesh.node_sets[k] for k in
                                    ("left", "right", "top", "bottom")]))
    ux, uy = smooth_bc(mesh.nodes)
    uf = np.zeros(2 * len(mesh.nodes)); uf[0::2], uf[1::2] = ux, uy
    fx = np.sort(np.concatenate([2 * bnd, 2 * bnd + 1]))
    u = fem.solve(np.zeros(len(mesh.nodes)), fx, uf[fx])
    ex = eval_p1(mesh, u[0::2], mesh_r.nodes) - u_ref[0::2]
    ey = eval_p1(mesh, u[1::2], mesh_r.nodes) - u_ref[1::2]
    errL2 = np.sqrt(np.nansum(m_ref * (ex ** 2 + ey ** 2)))
    e1a.append((1.0 / n, errL2))
    print(f"  n={n:3d} h={1/n:.4f}  L2err={errL2:.3e}")
rates_a = [np.log(e1a[i][1] / e1a[i + 1][1]) / np.log(2) for i in range(len(e1a) - 1)]
print(f"  observed L2 orders: {['%.2f' % r for r in rates_a]}")
rows_out += [dict(test="e1a_elastic", h=h, err=e) for h, e in e1a]

# ---------- (b) damage-step self-convergence ----------
print("== E1b: damage-field self-convergence (fixed ramp, delta fixed) ==")
# before the peak (load still increasing), against a reference twice as fine
ref_nx, ref_ny = 160, 40
T_B, N_B = 0.66, 12
mesh_ref, res_ref, reac_ref, viol_ref = run_ramp(ref_nx, ref_ny, t_max=T_B, n_steps=N_B)
E1B_PREPEAK = bool(np.all(np.diff(reac_ref) > 0))
print(f"  reference {ref_nx}x{ref_ny}: load increasing up to t={T_B}: {E1B_PREPEAK}")
d_ref = res_ref.d
m_ref_b = FemModel(mesh_ref, E_hat_nodal=np.ones(len(mesh_ref.nodes))).m_lumped
e1b = []
for nx in (40, 56, 80):
    ny = nx // 4
    mesh, res, _, viol = run_ramp(nx, ny, t_max=T_B, n_steps=N_B)
    dh = eval_p1(mesh, res.d, mesh_ref.nodes)
    err = np.sqrt(np.nansum(m_ref_b * (dh - d_ref) ** 2))
    e1b.append((mesh.h, err))
    print(f"  nx={nx:3d} h={mesh.h:.4f}  ||d_h - d_ref||_L2={err:.3e}  (viol={viol})")
rates_b = [np.log(e1b[i][1] / e1b[i + 1][1]) / np.log(e1b[i][0] / e1b[i + 1][0])
           for i in range(len(e1b) - 1)]
print(f"  observed orders: {['%.2f' % r for r in rates_b]}")
rows_out += [dict(test="e1b_damage", h=h, err=e) for h, e in e1b]

# ---------- (c) delta -> 0 vs local AT2 ----------
print("== E1c: delta -> 0 vs local AT2 gradient damage (same mesh) ==")
nx_c, ny_c = 112, 28
mesh_loc, res_loc, reac_loc, viol_loc = run_ramp(nx_c, ny_c, t_max=1.0,
                                                 n_steps=20, local=True)
m_c = FemModel(mesh_loc, E_hat_nodal=np.ones(len(mesh_loc.nodes))).m_lumped
e1c = []
for delta in (0.24, 0.16, 0.12, 0.08, 0.06):
    mesh, res, reac, viol = run_ramp(nx_c, ny_c, t_max=1.0, n_steps=20,
                                     delta=delta)
    errd = np.sqrt(np.sum(m_c * (res.d - res_loc.d) ** 2))
    errP = float(np.max(np.abs(reac - reac_loc)))
    Pc_err = abs(reac.max() - reac_loc.max())
    e1c.append((delta, errd, errP, Pc_err, iou(res.d, res_loc.d)))
    print(f"  delta={delta:.2f}  ||d-d_loc||={errd:.3e}  max|P-P_loc|={errP:.3e} "
          f" |Pc-Pc_loc|={Pc_err:.3e}  IoU={e1c[-1][4]:.3f}  (viol={viol})")
rows_out += [dict(test="e1c_delta", delta=d_, err_d=ed, err_P=ep, err_Pc=pc,
                  iou=io) for d_, ed, ep, pc, io in e1c]

# ---------- (d) s ablation ----------
print("== E1d: kernel exponent ablation s=0.25 vs s=0 (bounded) ==")
mesh_s1, res_s1, reac_s1, _ = run_ramp(nx_c, ny_c, t_max=1.0, n_steps=20,
                                       family="singular", s=0.25)
mesh_s0, res_s0, reac_s0, _ = run_ramp(nx_c, ny_c, t_max=1.0, n_steps=20,
                                       family="bounded", s=0.25)
dd = np.sqrt(np.sum(m_c * (res_s1.d - res_s0.d) ** 2)) / \
     np.sqrt(np.sum(m_c * res_s1.d ** 2))
dP = abs(reac_s1.max() - reac_s0.max()) / reac_s1.max()
print(f"  rel ||d_s - d_0||_L2 = {dd:.3e} | rel |Pc_s - Pc_0| = {dP:.3e} | "
      f"IoU = {iou(res_s1.d, res_s0.d):.3f}")
rows_out.append(dict(test="e1d_s_ablation", rel_d=float(dd), rel_Pc=float(dP),
                     iou=iou(res_s1.d, res_s0.d)))

# ---------- outputs (the Spanish run only redraws the figure) ----------
if LANG_FIG == "en":
    with open(OUT / "e1_results.csv", "w", newline="") as fh:
        keys = sorted({k for r in rows_out for k in r})
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader(); w.writerows(rows_out)
    (OUT / "e1_ledger.json").write_text(json.dumps(dict(
        e1b=dict(t_max=T_B, n_steps=N_B, reference=[ref_nx, ref_ny], load_increasing=E1B_PREPEAK),
        runs=LEDGER, total_runs=len(LEDGER),
        total_violations=int(sum(r["viol"] for r in LEDGER))), indent=1))

fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
h_a, e_a = zip(*e1a)
ax[0].loglog(h_a, e_a, "o-", label=T("elastic, $L^2$ error", "elástico, error $L^2$"))
ax[0].loglog(h_a, [e_a[-1] * (h / h_a[-1]) ** 2 for h in h_a], "k--",
             lw=0.8, label=r"$O(h^2)$")
h_b, e_b = zip(*e1b)
ax[0].loglog(h_b, e_b, "s-", label=T("damage field, before the peak", "campo de daño, antes del máximo"))
ax[0].loglog(h_b, [e_b[-1] * (h / h_b[-1]) for h in h_b], "k:",
             lw=0.8, label=r"$O(h)$")
ax[0].set_xlabel("h"); ax[0].set_ylabel("error"); ax[0].legend(fontsize=8)
ax[0].set_title(T("Self-convergence", "Autoconvergencia"))
dl, ed_, ep_, pc_, io_ = zip(*e1c)
ax[1].loglog(dl, ed_, "o-", label=r"$\|d_\delta-d_{loc}\|_{L^2}$")
ax[1].loglog(dl, pc_, "s-", label=r"$|\hat P_c(\delta)-\hat P_c^{loc}|$")
ax[1].set_xlabel(r"$\hat\delta$"); ax[1].legend(fontsize=8)
ax[1].set_title(T(r"$\delta\to0$ against the local AT2 model", r"$\delta\to0$ frente al modelo AT2 local"))
for a_, ticks in ((ax[0], [0.02, 0.05, 0.1]), (ax[1], [0.06, 0.1, 0.2])):
    a_.xaxis.set_minor_formatter(NullFormatter())
    a_.xaxis.set_major_locator(FixedLocator(ticks))
    a_.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
fig.tight_layout(); fig.savefig(FIG / "e1_convergence.png", dpi=150)

print(f"E1 done in {time.perf_counter()-t_start:.1f}s -> e1_results.csv, e1_convergence.png")
