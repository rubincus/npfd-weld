"""E2e — certified staggered SciML solver along the whole load path.

Welded bar of E2b/E2c (48x12 mesh, gamma = 0.08, delta = 0.12, Gaussian
defect), load ramp t in [0, 1.2] with 31 steps: elastic regime, peak and
post-peak separation. At every step the elastic subproblem is solved by the FE
scheme with the current damage of each solver, and the damage step by
  (i)   the hard-constrained network of Eq. (12) (this work),
  (ii)  the same architecture representing the full damage state, with a
        penalty on irreversibility violations and projection onto
        {d >= d_prev} after training (penalty baseline),
  (iii) the PDAS solver of the FE scheme (reference trajectory).
Networks are warm-started from the previous step. Per step: local error
against the exact damage step with the same inputs, the T5-b majorant (valid
for every admissible iterate), the true trajectory error against the FE
scheme, and the coupled bound of Proposition 2 built from the per-step
majorants and the composed-propagator norms of E2c. Single process, one
thread, excluded from power throttling.

Outputs: data/processed/e2e_sciml_path.json
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from npfd.bench import high_performance_process
from npfd.damage import DamageQP, majorant_T5b, pdas_solve
from npfd.fem import FemModel
from npfd.materials import WeldModel, gaussian_defect
from npfd.mesh import RectMesh
from npfd.nonlocal_op import build_nonlocal
from npfd.staggered import run_staggered

CFG = json.loads((ROOT / "configs" / "default.json").read_text())
OUT = ROOT / "data" / "processed"
EXCLUDED = high_performance_process()
torch.set_num_threads(1)
torch.manual_seed(CFG["seed"]); np.random.seed(CFG["seed"])
t_start = time.perf_counter()

LX, LY, NX, NY, GAMMA = 1.6, 0.4, 48, 12, 0.08
T_VALS = np.linspace(0.0, 1.2, 31)
mesh = RectMesh(LX, LY, NX, NY)
NN = len(mesh.nodes)
weld = WeldModel(weld_x=0.8, r_G_haz=0.6, r_G_wm=1.1, w_haz=0.10)
Gc = weld.Gc_hat(mesh.nodes)
fem = FemModel(mesh, E_hat_nodal=weld.E_hat(mesh.nodes), nu=CFG["nu"], eta=CFG["eta"])
nl = build_nonlocal(mesh.nodes, fem.m_lumped, Gc, GAMMA * 1.5, mesh.interior_mask(GAMMA * 1.5))
left, right = mesh.node_sets["left"], mesh.node_sets["right"]
fixed = np.sort(np.concatenate([2 * left, 2 * right, [2 * left[0] + 1]]))
lift = np.zeros(2 * NN); lift[0::2] = mesh.nodes[:, 0] / LX
d0 = gaussian_defect(mesh.nodes, (0.85, LY / 2), 0.055)
m = fem.m_lumped
X = torch.tensor(np.column_stack([mesh.nodes[:, 0] / LX, mesh.nodes[:, 1] / LY]),
                 dtype=torch.float64)


def mnorm(v):
    return float(np.sqrt(np.sum(m * v * v)))


# ---- (iii) FE reference trajectory, timed ----
tf = time.perf_counter()
ref = run_staggered(fem, nl, Gc, GAMMA, d0=d0, fixed_dofs=fixed, lift=lift,
                    t_values=T_VALS, reaction_dofs=2 * right, record_states=True)
t_fe = time.perf_counter() - tf
R_ref = np.array([r["reaction"] for r in ref.ledger])
print(f"FE reference: Pc={R_ref.max():.4f}, {t_fe:.2f}s ({1e3*t_fe/len(T_VALS):.1f} ms/step)")


def make_mlp():
    net = torch.nn.Sequential(torch.nn.Linear(2, 48), torch.nn.Tanh(),
                              torch.nn.Linear(48, 48), torch.nn.Tanh(),
                              torch.nn.Linear(48, 1)).double()
    with torch.no_grad():
        net[-1].bias.fill_(-3.0)
    return net


def param_hard(net, psi_t):
    return psi_t + (1.0 - psi_t) * torch.sigmoid(net(X)[:, 0])


def param_pen(net, psi_t):
    return torch.sigmoid(net(X)[:, 0])


def train(net, param, A_t, f_t, psi_t, iters, lr, penalty):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    for _ in range(iters):
        opt.zero_grad()
        d = param(net, psi_t)
        loss = 0.5 * d @ torch.sparse.mm(A_t, d[:, None])[:, 0] - f_t @ d
        if penalty:
            loss = loss + 10.0 * torch.sum(torch.relu(psi_t - d) ** 2)
        loss.backward(); opt.step(); sch.step()


def trajectory(kind):
    net = make_mlp()
    param = param_hard if kind == "hard" else param_pen
    d = d0.copy()
    rows = []
    t_train = 0.0
    for k, t in enumerate(T_VALS):
        psi = d.copy()
        u = fem.solve(psi, fixed, t * lift[fixed])
        qp = DamageQP.build(m, fem.W_nodal(u), Gc, nl.N, GAMMA, psi=psi)
        d_ex, _, _, _ = pdas_solve(qp.A, qp.f, psi)
        coo = qp.A.tocoo()
        A_t = torch.sparse_coo_tensor(np.vstack([coo.row, coo.col]), coo.data, coo.shape).coalesce()
        f_t, psi_t = torch.tensor(qp.f), torch.tensor(psi)
        iters, lr = (2500, 2e-2) if k == 0 else (600, 5e-3)
        t1 = time.perf_counter()
        train(net, param, A_t, f_t, psi_t, iters, lr, penalty=(kind == "penalty"))
        t_train += time.perf_counter() - t1
        d_raw = param(net, psi_t).detach().numpy()
        feas = float(np.max(psi - d_raw, initial=0.0))
        d = np.maximum(d_raw, psi)            # identity for the hard network
        maj = majorant_T5b(d, qp.A, qp.f, psi, m, Gc)
        rows.append(dict(step=k, t=float(t), local_err=mnorm(d - d_ex),
                         sqrt_majorant=float(np.sqrt(maj)),
                         e_true=mnorm(d - ref.states[k]["d"]),
                         raw_feas_violation=feas,
                         reaction=float(fem.reaction(u, d, 2 * right))))
    R = np.array([r["reaction"] for r in rows])
    a, b = d >= 0.5, ref.d >= 0.5
    iou = float(np.logical_and(a, b).sum() / max(1, np.logical_or(a, b).sum()))
    n_par = sum(p.numel() for p in net.parameters())
    return dict(rows=rows, Pc=float(R.max()), Pc_rel_err=float(abs(R.max() - R_ref.max()) / R_ref.max()),
                iou_final=iou, t_train_s=t_train, t_step_ms=1e3 * t_train / len(T_VALS),
                n_params=int(n_par))


results = {}
for kind in ("hard", "penalty"):
    r = trajectory(kind)
    loc = np.array([x["local_err"] for x in r["rows"]])
    sm = np.array([x["sqrt_majorant"] for x in r["rows"]])
    pos = loc > 1e-14
    r["majorant_contains_local"] = float(np.mean(sm[pos] >= loc[pos]))
    r["majorant_eff_median"] = float(np.median(sm[pos] / loc[pos]))
    results[kind] = r
    print(f"{kind:8s}: Pc={r['Pc']:.4f} (rel err {r['Pc_rel_err']:.2%}), IoU_final={r['iou_final']:.3f}, "
          f"max raw infeasibility={max(x['raw_feas_violation'] for x in r['rows']):.2e}, "
          f"majorant contains local error in {r['majorant_contains_local']:.0%} of steps "
          f"(median eff {r['majorant_eff_median']:.2f}), {r['t_step_ms']:.0f} ms/step")

# coupled bound of Proposition 2 with the composed propagators of E2c
e2c = json.loads((OUT / "e2c_coupled.json").read_text())["results"]["48x12"]
G = np.array(e2c["G_norms"])
for kind, r in results.items():
    sm = np.array([x["sqrt_majorant"] for x in r["rows"]])
    e = np.array([x["e_true"] for x in r["rows"]])
    B = np.array([np.sum(G[n, :n + 1] * sm[:n + 1]) for n in range(len(sm))])
    pos = e > 1e-14
    r["coupled"] = dict(B=B.tolist(), contained=float(np.mean(B[pos] >= e[pos])),
                        eff_median=float(np.median(B[pos] / e[pos])),
                        eff_final=float(B[-1] / e[-1]))
    print(f"{kind:8s}: coupled bound contains the trajectory error in "
          f"{r['coupled']['contained']:.0%} of steps (median eff {r['coupled']['eff_median']:.1f})")

out = dict(fe=dict(Pc=float(R_ref.max()), t_total_s=t_fe, t_step_ms=1e3 * t_fe / len(T_VALS),
                   R=R_ref.tolist(), op_nnz=int(nl.N.nnz)),
           t_values=T_VALS.tolist(), results=results, throttling_excluded=EXCLUDED,
           wall_s=time.perf_counter() - t_start)
(OUT / "e2e_sciml_path.json").write_text(json.dumps(out, indent=1))
print(f"E2e done in {time.perf_counter()-t_start:.0f}s -> e2e_sciml_path.json")
