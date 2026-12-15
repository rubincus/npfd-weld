"""E2 — Inverse identification + optimal sensing (experiment E2 of the paper).

theta = (r_G_haz, r_G_wm, w_haz, x0, a0): HAZ/WM toughness ratios, HAZ width,
defect position and size. Forward = one-pass staggered on a welded bar with a
Gaussian initial defect; observations = patch-average displacement channels
(candidate grid) + load, time-resolved.

Pipeline: FD Jacobian at truth -> Fisher -> greedy-D vs random vs uniform
(Proposition 1) with a posteriori lambda_min certificates -> Tikhonov/LM inversion
in log-theta with Morozov (Theorem 4) -> extended (gamma, theta_h) Fisher spectrum
(l-delta-Gc degeneracy probe) -> split-conformal coverage of P_c surrogate
(Proposition 3).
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

from npfd.fem import FemModel
from npfd.materials import WeldModel, gaussian_defect
from npfd.mesh import RectMesh
from npfd.nonlocal_op import build_nonlocal
from npfd.staggered import run_staggered

CFG = json.loads((ROOT / "configs" / "default.json").read_text())
rng = np.random.default_rng(CFG["seed"])
OUT = ROOT / "data" / "processed"
FIG = ROOT / "figures" if LANG_FIG == "en" else ROOT / "figures" / "es"
t0 = time.perf_counter()

# ---------------- forward model ----------------
LX, LY, NX, NY = 1.6, 0.4, 40, 10
GAMMA, THETA_H = 0.08, 1.5
NSTEP, TMAX = 12, 0.9
MESH = RectMesh(LX, LY, NX, NY)
NN = len(MESH.nodes)
LEFT, RIGHT = MESH.node_sets["left"], MESH.node_sets["right"]
FIXED = np.sort(np.concatenate([2 * LEFT, 2 * RIGHT, [2 * LEFT[0] + 1]]))
LIFT = np.zeros(2 * NN); LIFT[0::2] = MESH.nodes[:, 0] / LX
TVALS = np.linspace(0.0, TMAX, NSTEP)

# candidate sensor patches: 7 x 3 grid, radius 2h
cx = np.linspace(0.15, 1.45, 7)
cy = np.linspace(0.08, 0.32, 3)
CENTERS = np.array([(a, b) for a in cx for b in cy])
RADIUS = 2.2 * MESH.h
PATCH = [np.where(np.linalg.norm(MESH.nodes - c, axis=1) <= RADIUS)[0]
         for c in CENTERS]
N_CAND = 2 * len(CENTERS)          # x and y component per patch

THETA_NAMES = ["r_G_haz", "r_G_wm", "w_haz", "x0", "a0"]
THETA_TRUE = np.array([0.60, 1.10, 0.10, 0.85, 0.055])


def forward(theta, gamma=GAMMA, theta_h=THETA_H):
    r_haz, r_wm, w_haz, x0, a0 = theta
    weld = WeldModel(weld_x=0.8, r_G_haz=r_haz, r_G_wm=r_wm, w_haz=w_haz)
    Gc = weld.Gc_hat(MESH.nodes)
    fem = FemModel(MESH, E_hat_nodal=weld.E_hat(MESH.nodes), nu=CFG["nu"],
                   eta=CFG["eta"])
    delta = gamma * theta_h
    nl = build_nonlocal(MESH.nodes, fem.m_lumped, Gc, delta,
                        MESH.interior_mask(delta))
    d0 = gaussian_defect(MESH.nodes, (x0, LY / 2), a0)
    res = run_staggered(fem, nl, Gc, gamma, d0=d0, fixed_dofs=FIXED,
                        lift=LIFT, t_values=TVALS, reaction_dofs=2 * RIGHT)
    # observation channels: per candidate (patch mean ux, uy) time series + load
    # we store the full state history via re-solve per step? ledger holds reaction;
    # displacement channels from final-step only would lose info -> record per step.
    return res


def observe_history(theta, **kw):
    """Time-resolved observations: candidate channels (N_CAND) x steps + load."""
    r_haz, r_wm, w_haz, x0, a0 = theta
    weld = WeldModel(weld_x=0.8, r_G_haz=r_haz, r_G_wm=r_wm, w_haz=w_haz)
    Gc = weld.Gc_hat(MESH.nodes)
    fem = FemModel(MESH, E_hat_nodal=weld.E_hat(MESH.nodes), nu=CFG["nu"],
                   eta=CFG["eta"])
    delta = kw.get("gamma", GAMMA) * kw.get("theta_h", THETA_H)
    nl = build_nonlocal(MESH.nodes, fem.m_lumped, Gc, delta,
                        MESH.interior_mask(delta))
    d = gaussian_defect(MESH.nodes, (x0, LY / 2), a0)
    gamma = kw.get("gamma", GAMMA)
    chans = np.zeros((N_CAND, NSTEP))
    load = np.zeros(NSTEP)
    from npfd.damage import DamageQP, pdas_solve
    for k, t in enumerate(TVALS):
        d_prev = d.copy()
        u = fem.solve(d_prev, FIXED, t * LIFT[FIXED])
        W = fem.W_nodal(u)
        qp = DamageQP.build(fem.m_lumped, W, Gc, nl.N, gamma, psi=d_prev)
        d, _, _, _ = pdas_solve(qp.A, qp.f, qp.psi)
        for p, idx in enumerate(PATCH):
            chans[2 * p, k] = u[2 * idx].mean()
            chans[2 * p + 1, k] = u[2 * idx + 1].mean()
        load[k] = fem.reaction(u, d, 2 * RIGHT)
    return chans, load


print("== E2: generating truth data ==")
chans_true, load_true = observe_history(THETA_TRUE)
Pc_true = load_true.max()
rms = np.sqrt((chans_true ** 2).mean(axis=1)) + 1e-12
rms_load = np.sqrt((load_true ** 2).mean())
print(f"  truth generated ({time.perf_counter()-t0:.0f}s), Pc={Pc_true:.4f}")

# ---------------- FD Jacobian at truth (log-theta) ----------------
print("== E2: FD Jacobian (central, log-theta) ==")
REL = 5e-3
J_ch = np.zeros((N_CAND, NSTEP, 5))
J_ld = np.zeros((NSTEP, 5))
for j in range(5):
    tp, tm = THETA_TRUE.copy(), THETA_TRUE.copy()
    tp[j] *= np.exp(REL); tm[j] *= np.exp(-REL)
    cp, lp = observe_history(tp)
    cm, lm = observe_history(tm)
    J_ch[:, :, j] = (cp - cm) / (2 * REL)
    J_ld[:, j] = (lp - lm) / (2 * REL)
print(f"  jacobian done ({time.perf_counter()-t0:.0f}s)")

NOISE = 0.02


def fisher_of(channel_ids, noise=NOISE):
    """F = sum over selected channels (+load) of J^T Sigma^-1 J."""
    F = np.zeros((5, 5))
    for c in channel_ids:
        Jc = J_ch[c] / (noise * rms[c])          # (steps, 5)
        F += Jc.T @ Jc
    Jl = J_ld / (noise * rms_load)
    F += Jl.T @ Jl
    return F


def logdet_gain(F):
    eps_r = 1e-8
    return float(np.linalg.slogdet(F + eps_r * np.eye(5))[1])


# ---------------- OED: greedy-D vs random vs uniform ----------------
print("== E2: OED designs ==")
designs = {}
for k in (4, 8, 16):
    sel = []
    for _ in range(k):
        gains = []
        for c in range(N_CAND):
            if c in sel:
                gains.append(-np.inf); continue
            gains.append(logdet_gain(fisher_of(sel + [c])))
        sel.append(int(np.argmax(gains)))
    F = fisher_of(sel)
    designs[("greedy", k)] = (sel, np.linalg.eigvalsh(F).min(), logdet_gain(F))
    lam_rand = []
    for rep in range(10):
        s = list(rng.choice(N_CAND, size=k, replace=False))
        lam_rand.append(np.linalg.eigvalsh(fisher_of(s)).min())
    designs[("random", k)] = (None, float(np.median(lam_rand)), np.nan)
    step = max(1, N_CAND // k)
    s_uni = list(range(0, N_CAND, step))[:k]
    designs[("uniform", k)] = (s_uni, np.linalg.eigvalsh(fisher_of(s_uni)).min(),
                               logdet_gain(fisher_of(s_uni)))
for (name, k), (sel, lmin, ld) in sorted(designs.items(), key=lambda x: x[0][1]):
    print(f"  {name:8s} k={k:2d}: lambda_min={lmin:.3e}  logdet={ld if ld==ld else float('nan'):.2f}")

# ---------------- extended Fisher: l-delta degeneracy ----------------
print("== E2: extended Fisher (gamma, theta_h appended) ==")
J_ext = np.zeros((N_CAND, NSTEP, 7))
J_ext[:, :, :5] = J_ch
J_ld_ext = np.zeros((NSTEP, 7)); J_ld_ext[:, :5] = J_ld
for jj, (nm, base) in enumerate([("gamma", GAMMA), ("theta_h", THETA_H)]):
    kwp = {nm: base * np.exp(REL)}; kwm = {nm: base * np.exp(-REL)}
    cp, lp = observe_history(THETA_TRUE, **kwp)
    cm, lm = observe_history(THETA_TRUE, **kwm)
    J_ext[:, :, 5 + jj] = (cp - cm) / (2 * REL)
    J_ld_ext[:, 5 + jj] = (lp - lm) / (2 * REL)
sel8 = designs[("greedy", 8)][0]
F7 = np.zeros((7, 7))
for c in sel8:
    Jc = J_ext[c] / (NOISE * rms[c]); F7 += Jc.T @ Jc
Jl = J_ld_ext / (NOISE * rms_load); F7 += Jl.T @ Jl
ev, V = np.linalg.eigh(F7)
print("  extended Fisher spectrum:", " ".join(f"{e:.2e}" for e in ev))
vmin = V[:, 0]
names7 = THETA_NAMES + ["gamma", "theta_h"]
print("  weakest direction:", {n: f"{v:+.2f}" for n, v in zip(names7, vmin)})

# ---------------- inversion (LM in log-theta, Morozov) ----------------
def make_data(noise, seed):
    r = np.random.default_rng(seed)
    y_ch = chans_true + noise * rms[:, None] * r.standard_normal(chans_true.shape)
    y_ld = load_true + noise * rms_load * r.standard_normal(NSTEP)
    return y_ch, y_ld


def residual(theta, y_ch, y_ld, sel, noise):
    ch, ld = observe_history(theta)
    parts = [ (ch[c] - y_ch[c]) / (noise * rms[c]) for c in sel ]
    parts.append((ld - y_ld) / (noise * rms_load))
    return np.concatenate(parts)


def invert(sel, noise=NOISE, seed=1, z0_pert=0.25, maxit=30):
    """Levenberg-Marquardt in log-theta (Marquardt scaling) with Morozov
    stopping ||r||^2 <= 1.1 m (src/npfd/inverse.py)."""
    from npfd.inverse import levenberg_marquardt
    y_ch, y_ld = make_data(noise, seed)
    z0 = np.log(THETA_TRUE) + z0_pert * rng.standard_normal(5)
    out = levenberg_marquardt(lambda z: residual(np.exp(z), y_ch, y_ld, sel, noise),
                              z0, tau2=1.1, maxit=maxit, fd_step=REL)
    return np.exp(out["z"]), out["discrepancy"], out["iters"]


print("== E2: inversions ==")
results_inv = {}
for label, sel, noise, seed in [("greedy8_n2", designs[("greedy", 8)][0], 0.02, 11),
                                ("uniform8_n2", designs[("uniform", 8)][0], 0.02, 11),
                                ("greedy8_n5", designs[("greedy", 8)][0], 0.05, 12)]:
    th, res_norm, iters = invert(sel, noise=noise, seed=seed)
    rel_err = np.abs(th - THETA_TRUE) / THETA_TRUE
    results_inv[label] = dict(theta_hat=th.tolist(),
                              rel_err=rel_err.tolist(),
                              res_norm=res_norm, iters=iters)
    print(f"  {label}: iters={iters} resid={res_norm:.2f} "
          f"rel.err={['%.1f%%' % (100*e) for e in rel_err]} "
          f"({time.perf_counter()-t0:.0f}s)")

# ---------------- conformal coverage of Pc surrogate ----------------
print("== E2: split-conformal coverage of Pc (ridge surrogate) ==")
NS = 60
Z = np.log(THETA_TRUE)[None, :] + 0.20 * rng.standard_normal((NS, 5))
Pc = np.zeros(NS)
for i in range(NS):
    _, ld = observe_history(np.exp(Z[i]))
    Pc[i] = ld.max()
Phi = np.column_stack([np.ones(NS), Z, Z ** 2])
idx = rng.permutation(NS)
tr, cal, te = idx[:24], idx[24:44], idx[44:]
w = np.linalg.lstsq(Phi[tr].T @ Phi[tr] + 1e-6 * np.eye(Phi.shape[1]),
                    Phi[tr].T @ Pc[tr], rcond=None)[0]
scores = np.abs(Phi[cal] @ w - Pc[cal])
alpha = 0.1
qhat = np.sort(scores)[int(np.ceil((len(cal) + 1) * (1 - alpha))) - 1]
cover = float(np.mean(np.abs(Phi[te] @ w - Pc[te]) <= qhat))
print(f"  nominal {1-alpha:.0%} -> empirical coverage {cover:.0%} "
      f"on {len(te)} test scenarios (qhat={qhat:.4f})")

# ---------------- outputs ----------------
out = dict(
    theta_true=dict(zip(THETA_NAMES, THETA_TRUE.tolist())),
    designs={f"{n}_k{k}": dict(sel=None if s is None else list(map(int, s)),
                               lambda_min=float(l), logdet=(None if ld != ld else float(ld)))
             for (n, k), (s, l, ld) in designs.items()},
    extended_fisher=dict(eigenvalues=ev.tolist(),
                         weakest_direction=dict(zip(names7, vmin.tolist()))),
    inversions=results_inv,
    conformal=dict(nominal=1 - alpha, empirical=cover, n_test=int(len(te)),
                   qhat=float(qhat)),
    wall_s=time.perf_counter() - t0,
)
if LANG_FIG == "en":                              # the Spanish run only redraws the figure
    (OUT / "e2_results.json").write_text(json.dumps(out, indent=1))

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ks = [4, 8, 16]
for name, mk in (("greedy", "o-"), ("uniform", "s--"), ("random", "^:")):
    ax[0].semilogy(ks, [designs[(name, k)][1] for k in ks], mk, label=T(name, {"greedy": "voraz", "uniform": "uniforme", "random": "aleatorio"}[name]))
ax[0].set_xlabel(T("k sensors", "k sensores")); ax[0].set_ylabel(r"$\lambda_{\min}(F)$")
ax[0].legend(); ax[0].set_title(T("Sensor designs", "Diseños de sensores"))
labels = list(results_inv)
X = np.arange(5)
for i, lab in enumerate(labels):
    design = "greedy" if lab.startswith("greedy") else "uniform"
    noise = lab.split("_n")[-1]
    nice = T(f"{design}, $k=8$, {noise}% noise",
             f"{dict(greedy='voraz', uniform='uniforme')[design]}, $k=8$, ruido {noise}%")
    ax[1].bar(X + 0.25 * i, 100 * np.array(results_inv[lab]["rel_err"]),
              width=0.24, label=nice)
TEX_NAMES = [r"$r_G^{HAZ}$", r"$r_G^{WM}$", r"$w_{HAZ}$", r"$x_0$", r"$a_0$"]
ax[1].set_xticks(X + 0.25); ax[1].set_xticklabels(TEX_NAMES)
ax[1].set_ylabel(T("rel. error [%]", "error rel. [%]")); ax[1].legend(fontsize=7)
ax[1].set_title(T("Identification errors", "Errores de identificación"))
fig.tight_layout(); fig.savefig(FIG / "e2_identification.png", dpi=150)
print(f"E2 done in {time.perf_counter()-t0:.0f}s -> e2_results.json, e2_identification.png")
