"""E3 (reduced) — surrogate transfer out of distribution + coverage.

The three-dimensional cruciform version (operator surrogate) is specified in
configs/e3_full_hpc.json and is not run here. This reduced study demonstrates
the transfer protocol and the conformal caveat: coverage holds in-distribution
and degrades OOD (scope of Proposition 3).

Design: quadratic ridge surrogate for Pc(theta), theta=(r_G_haz, a0):
train box [0.5,0.7]x[0.04,0.07]; OOD box [0.38,0.48]x[0.08,0.10].
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from npfd.damage import DamageQP, pdas_solve
from npfd.fem import FemModel
from npfd.materials import WeldModel, gaussian_defect
from npfd.mesh import RectMesh
from npfd.nonlocal_op import build_nonlocal

CFG = json.loads((ROOT / "configs" / "default.json").read_text())
rng = np.random.default_rng(CFG["seed"] + 3)
OUT = ROOT / "data" / "processed"; FIG = ROOT / "figures"
t0 = time.perf_counter()

LX, LY, NX, NY = 1.6, 0.4, 40, 10
MESH = RectMesh(LX, LY, NX, NY)
NN = len(MESH.nodes)
LEFT, RIGHT = MESH.node_sets["left"], MESH.node_sets["right"]
FIXED = np.sort(np.concatenate([2 * LEFT, 2 * RIGHT, [2 * LEFT[0] + 1]]))
LIFT = np.zeros(2 * NN); LIFT[0::2] = MESH.nodes[:, 0] / LX
TV = np.linspace(0, 0.9, 12)
GAMMA = 0.08


def Pc_of(r_haz, a0):
    weld = WeldModel(weld_x=0.8, r_G_haz=r_haz, r_G_wm=1.1, w_haz=0.10)
    Gc = weld.Gc_hat(MESH.nodes)
    fem = FemModel(MESH, E_hat_nodal=weld.E_hat(MESH.nodes), nu=CFG["nu"],
                   eta=CFG["eta"])
    nl = build_nonlocal(MESH.nodes, fem.m_lumped, Gc, GAMMA * 1.5,
                        MESH.interior_mask(GAMMA * 1.5))
    d = gaussian_defect(MESH.nodes, (0.85, LY / 2), a0)
    P = []
    for t in TV:
        d_prev = d.copy()
        u = fem.solve(d_prev, FIXED, t * LIFT[FIXED])
        W = fem.W_nodal(u)
        qp = DamageQP.build(fem.m_lumped, W, Gc, nl.N, GAMMA, psi=d_prev)
        d, _, _, _ = pdas_solve(qp.A, qp.f, qp.psi)
        P.append(fem.reaction(u, d, 2 * RIGHT))
    return max(P)


def sample(box, n):
    lo = np.array([box[0][0], box[1][0]]); hi = np.array([box[0][1], box[1][1]])
    return lo + (hi - lo) * rng.random((n, 2))


BOX_ID = [(0.50, 0.70), (0.040, 0.070)]
BOX_OOD = [(0.38, 0.48), (0.080, 0.100)]

print("== E3-dev: FEM sampling ==")
TH_tr, TH_cal, TH_te = sample(BOX_ID, 40), sample(BOX_ID, 25), sample(BOX_ID, 40)
TH_ood = sample(BOX_OOD, 25)
t_eval = time.perf_counter()
Pc_tr = np.array([Pc_of(*t) for t in TH_tr])
Pc_cal = np.array([Pc_of(*t) for t in TH_cal])
Pc_te = np.array([Pc_of(*t) for t in TH_te])
Pc_ood = np.array([Pc_of(*t) for t in TH_ood])
fem_time = (time.perf_counter() - t_eval) / (40 + 45)
print(f"  85 forward runs, {fem_time*1e3:.0f} ms each "
      f"({time.perf_counter()-t0:.0f}s)")


def feats(TH):
    z = np.log(TH)
    return np.column_stack([np.ones(len(TH)), z, z ** 2, z[:, :1] * z[:, 1:]])


Phi = feats(TH_tr)
w = np.linalg.lstsq(Phi.T @ Phi + 1e-8 * np.eye(Phi.shape[1]),
                    Phi.T @ Pc_tr, rcond=None)[0]

t_s = time.perf_counter()
for _ in range(1000):
    feats(TH_te) @ w
sur_time = (time.perf_counter() - t_s) / (1000 * len(TH_te))
speedup = fem_time / sur_time

alpha = 0.1
scores = np.abs(feats(TH_cal) @ w - Pc_cal)
qhat = np.sort(scores)[int(np.ceil((len(scores) + 1) * (1 - alpha))) - 1]
err_id = np.abs(feats(TH_te) @ w - Pc_te)
err_ood = np.abs(feats(TH_ood) @ w - Pc_ood)
cov_id = float(np.mean(err_id <= qhat))
cov_ood = float(np.mean(err_ood <= qhat))
rel_id = float(np.mean(err_id / Pc_te))
rel_ood = float(np.mean(err_ood / Pc_ood))

print(f"  in-distribution:  coverage {cov_id:.0%} (nominal 90%), "
      f"mean rel err {rel_id:.2%}")
print(f"  out-of-distribution: coverage {cov_ood:.0%}, mean rel err {rel_ood:.2%}"
      f"  <- outside the sampled regime")
print(f"  surrogate speedup vs FEM forward: {speedup:.0f}x")

out = dict(box_id=BOX_ID, box_ood=BOX_OOD, qhat=float(qhat),
           coverage_id=cov_id, coverage_ood=cov_ood,
           rel_err_id=rel_id, rel_err_ood=rel_ood,
           fem_ms=fem_time * 1e3, surrogate_us=sur_time * 1e6,
           speedup=float(speedup), n_train=40, n_cal=15, n_test=15, n_ood=15,
           wall_s=time.perf_counter() - t0)
(OUT / "e3_ood.json").write_text(json.dumps(out, indent=1))

fig, ax = plt.subplots(figsize=(5.2, 4.2))
ax.plot([Pc_tr.min(), Pc_tr.max()], [Pc_tr.min(), Pc_tr.max()], "k-", lw=0.8)
ax.fill_between([Pc_tr.min(), Pc_tr.max()],
                [Pc_tr.min() - qhat, Pc_tr.max() - qhat],
                [Pc_tr.min() + qhat, Pc_tr.max() + qhat],
                alpha=0.15, label=f"conformal band (90%)")
ax.plot(Pc_te, feats(TH_te) @ w, "o", label=f"ID test (cov {cov_id:.0%})")
ax.plot(Pc_ood, feats(TH_ood) @ w, "s", label=f"OOD test (cov {cov_ood:.0%})")
ax.set_xlabel(r"FEM $\hat P_c$"); ax.set_ylabel(r"surrogate $\hat P_c$")
ax.legend(fontsize=8); ax.set_title("E3-dev: OOD transfer (Synthetic)")
fig.tight_layout(); fig.savefig(FIG / "e3_ood_transfer.png", dpi=150)
print(f"E3-dev done in {time.perf_counter()-t0:.0f}s -> e3_ood.json")
