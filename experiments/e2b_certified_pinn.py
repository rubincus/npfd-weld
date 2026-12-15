"""E2b — Certified damage network vs penalty control (experiment E2b of the paper).

At a fixed load state of the welded bar (pre-peak, defect active):
1. Train a damage network with HARD irreversibility:
       d_NN(x) = d_prev(x) + (1 - d_prev(x)) * sigmoid(N(x)),
   minimizing the *discrete* incremental functional J (same QP as the solver).
2. Certify it with the guaranteed obstacle majorant of Theorem 6 (no reference needed),
   then compare against the exact PDAS minimizer: containment + efficiency.
3. Penalty control: same net WITHOUT the hard structure (soft penalty),
   projected to feasibility, certified and compared.

The elastic step is solved by finite elements; the elastic certificate
(Theorem 5) needs an equilibrated stress field and is not evaluated here.
"""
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
import torch

from npfd.damage import DamageQP, m_norm2, majorant_T5b, pdas_solve
from npfd.fem import FemModel
from npfd.materials import WeldModel, gaussian_defect
from npfd.mesh import RectMesh
from npfd.nonlocal_op import build_nonlocal
from npfd.staggered import run_staggered

CFG = json.loads((ROOT / "configs" / "default.json").read_text())
torch.manual_seed(CFG["seed"]); np.random.seed(CFG["seed"])
OUT = ROOT / "data" / "processed"; FIG = ROOT / "figures" if LANG_FIG == "en" else ROOT / "figures" / "es"
t0 = time.perf_counter()

# ---- fixed state from the reference scheme ----
LX, LY, NX, NY = 1.6, 0.4, 48, 12
mesh = RectMesh(LX, LY, NX, NY)
NN_ = len(mesh.nodes)
weld = WeldModel(weld_x=0.8, r_G_haz=0.6, r_G_wm=1.1, w_haz=0.10)
Gc = weld.Gc_hat(mesh.nodes)
fem = FemModel(mesh, E_hat_nodal=weld.E_hat(mesh.nodes), nu=CFG["nu"], eta=CFG["eta"])
GAMMA = 0.08
nl = build_nonlocal(mesh.nodes, fem.m_lumped, Gc, GAMMA * 1.5,
                    mesh.interior_mask(GAMMA * 1.5))
left, right = mesh.node_sets["left"], mesh.node_sets["right"]
fixed = np.sort(np.concatenate([2 * left, 2 * right, [2 * left[0] + 1]]))
lift = np.zeros(2 * NN_); lift[0::2] = mesh.nodes[:, 0] / LX
d0 = gaussian_defect(mesh.nodes, (0.85, LY / 2), 0.055)

T_STAR, NSTEP = 0.75, 13
tv = np.linspace(0, T_STAR, NSTEP)
res = run_staggered(fem, nl, Gc, GAMMA, d0=d0, fixed_dofs=fixed, lift=lift,
                    t_values=tv, reaction_dofs=2 * right, store_every=NSTEP)
d_prev = res.d_history[-1][1] if len(res.d_history) else res.d      # state at T*
# regenerate the exact incremental problem at T*: elastic with d_prev, QP
u_star = fem.solve(d_prev, fixed, T_STAR * lift[fixed])
W = fem.W_nodal(u_star)
qp = DamageQP.build(fem.m_lumped, W, Gc, nl.N, GAMMA, psi=d_prev)
d_star, mu_star, _, ok = pdas_solve(qp.A, qp.f, qp.psi)
assert ok
print(f"state at t*={T_STAR}: max d_prev={d_prev.max():.3f} -> d*={d_star.max():.3f} "
      f"({time.perf_counter()-t0:.0f}s)")

# ---- torch pieces ----
A_t = torch.sparse_coo_tensor(
    np.array(qp.A.tocoo().nonzero()), qp.A.tocoo().data, qp.A.shape).coalesce()
f_t = torch.tensor(qp.f)
psi_t = torch.tensor(qp.psi)
X = torch.tensor(np.column_stack([mesh.nodes[:, 0] / LX,
                                  mesh.nodes[:, 1] / LY]), dtype=torch.float64)


def make_mlp():
    net = torch.nn.Sequential(
        torch.nn.Linear(2, 48), torch.nn.Tanh(),
        torch.nn.Linear(48, 48), torch.nn.Tanh(),
        torch.nn.Linear(48, 1)).double()
    with torch.no_grad():
        net[-1].bias.fill_(-3.0)     # start from low damage increment
    return net


def J_disc(d):
    return 0.5 * d @ torch.sparse.mm(A_t, d[:, None])[:, 0] - f_t @ d


def train(net, param, iters=2500, lr=2e-2):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    hist = []
    for it in range(iters):
        opt.zero_grad()
        d = param(net)
        loss = J_disc(d)
        if param is param_vanilla:
            loss = loss + 10.0 * torch.sum(torch.relu(psi_t - d) ** 2)
        loss.backward(); opt.step(); sch.step()
        if it % 250 == 0 or it == iters - 1:
            hist.append((it, float(loss)))
    return hist


def param_hard(net):
    return psi_t + (1.0 - psi_t) * torch.sigmoid(net(X)[:, 0])


def param_vanilla(net):
    return torch.sigmoid(net(X)[:, 0])


print("== training hard-constrained damage net ==")
net_h = make_mlp(); hist_h = train(net_h, param_hard)
d_h = param_hard(net_h).detach().numpy()
print("== training vanilla control ==")
net_v = make_mlp(); hist_v = train(net_v, param_vanilla)
d_v_raw = param_vanilla(net_v).detach().numpy()
d_v = np.maximum(qp.psi, d_v_raw)                      # projection to feasibility

J_star = 0.5 * d_star @ (qp.A @ d_star) - qp.f @ d_star


def report(name, d_ap):
    err2 = m_norm2(d_ap - d_star, qp.m)
    M = majorant_T5b(d_ap, qp.A, qp.f, qp.psi, qp.m, qp.Gc_hat)
    eff = np.sqrt(M / err2) if err2 > 0 else np.inf
    Jgap = (0.5 * d_ap @ (qp.A @ d_ap) - qp.f @ d_ap) - J_star
    tau = 0.5
    a, b = d_ap >= tau, d_star >= tau
    un = np.logical_or(a, b).sum()
    iou = float(np.logical_and(a, b).sum() / un) if un else 1.0
    print(f"  {name:18s} err_m={np.sqrt(err2):.3e}  majorant={np.sqrt(M):.3e} "
          f" eff={eff:.2f}  J-gap={Jgap:.3e}  IoU@0.5={iou:.3f}")
    return dict(err_m=float(np.sqrt(err2)), majorant=float(np.sqrt(M)),
                efficiency=float(eff), J_gap=float(Jgap), iou=iou)


print("== certification vs exact minimizer ==")
r_h = report("hard (certified)", d_h)
r_v = report("penalty+project", d_v)
feas_viol = float(np.max(qp.psi - d_v_raw, initial=0.0))
print(f"  vanilla raw feasibility violation: {feas_viol:.3e}")

out = dict(t_star=T_STAR, hard=r_h, vanilla=r_v,
           vanilla_raw_feas_violation=feas_viol,
           train_hist_hard=hist_h, train_hist_vanilla=hist_v,
           wall_s=time.perf_counter() - t0)
if LANG_FIG == "en":                              # the Spanish run only redraws the figure
    (OUT / "e2b_certified_pinn.json").write_text(json.dumps(out, indent=1))

# midline profile figure
mid = np.abs(mesh.nodes[:, 1] - LY / 2) < 1e-9
xs = mesh.nodes[mid, 0]; order = np.argsort(xs)
fig, ax = plt.subplots(figsize=(6.2, 3.4))
ax.plot(xs[order], d_prev[mid][order], "k:", label=T(r"$d_{prev}$ (obstacle)", r"$d_{prev}$ (obstáculo)"))
ax.plot(xs[order], d_star[mid][order], "k-", lw=2, label=T(r"$d^*$ (exact, active set)", r"$d^*$ (exacto, conjunto activo)"))
ax.plot(xs[order], d_h[mid][order], "C1--", label=T("hard net (certified)", "red dura (certificada)"))
ax.plot(xs[order], d_v[mid][order], "C2-.", label=T("penalty net (projected)", "red con penalización (proyectada)"))
ax.set_xlabel("x"); ax.set_ylabel("d"); ax.legend(fontsize=8)
ax.set_title(T(f"Damage step at the peak load ($t^*={T_STAR}$)", f"Paso de daño en la carga máxima ($t^*={T_STAR}$)"))
fig.tight_layout(); fig.savefig(FIG / "e2b_certified_net.png", dpi=150)
print(f"E2b done in {time.perf_counter()-t0:.0f}s -> e2b_certified_pinn.json")
