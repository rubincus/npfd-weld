"""Physical check of Section 7 (E1): welded bar under tension until localization.

Runs the one-pass staggered scheme on a 2D bar with a weakened HAZ band,
records the energy ledger (Proposition 4 inequality checked at every step), and
writes P-w curve + damage field figures and a CSV ledger.

Writes data/processed/demo_bar.json (wall time, steps, violations, maximum
damage) and the full ledger to data/processed/demo_bar_ledger.csv.

Usage:  python experiments/demo_bar.py
"""
import csv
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

from npfd.bench import high_performance_process
from npfd.fem import FemModel
from npfd.materials import WeldModel
from npfd.mesh import RectMesh
from npfd.nonlocal_op import build_nonlocal
from npfd.staggered import run_staggered

CFG = json.loads((ROOT / "configs" / "default.json").read_text())
SEED = CFG["seed"]
np.random.seed(SEED)

EXCLUDED = high_performance_process()
t0 = time.perf_counter()

# --- geometry / fields (nondimensional) ---
lx, ly, nx, ny = 2.0, 0.5, 120, 30
mesh = RectMesh(lx, ly, nx, ny)
n_nodes = len(mesh.nodes)
weld = WeldModel(weld_x=1.0, r_G_haz=CFG["weld"]["r_G_haz"],
                 r_G_wm=CFG["weld"]["r_G_wm"], r_E_haz=CFG["weld"]["r_E_haz"])
Gc = weld.Gc_hat(mesh.nodes)
fem = FemModel(mesh, E_hat_nodal=weld.E_hat(mesh.nodes),
               nu=CFG["nu"], eta=CFG["eta"])

gamma = CFG["gamma"]
delta = gamma * CFG["theta_horizon"]
nl = build_nonlocal(mesh.nodes, fem.m_lumped, Gc, delta,
                    mesh.interior_mask(delta),
                    family=CFG["kernel"]["family"], s=CFG["kernel"]["s"])
print(f"mesh: {n_nodes} nodes, {len(mesh.tris)} tris, h={mesh.h:.4f}, "
      f"delta={delta:.3f} ({nl.n_pairs} pairs, moment corr {nl.correction:.4f})")

# --- BCs: left clamped in x, right pulled, one node pins uy ---
left, right = mesh.node_sets["left"], mesh.node_sets["right"]
fixed = np.sort(np.concatenate([2 * left, 2 * right, [2 * left[0] + 1]]))
lift = np.zeros(2 * n_nodes)
lift[0::2] = mesh.nodes[:, 0] / lx

t_vals = np.linspace(0.0, CFG["demo"]["t_max"], CFG["demo"]["n_steps"])
res = run_staggered(fem, nl, Gc, gamma, d0=np.zeros(n_nodes),
                    fixed_dofs=fixed, lift=lift, t_values=t_vals,
                    n_inner=CFG["demo"]["n_inner"], reaction_dofs=2 * right,
                    store_every=5)

wall = time.perf_counter() - t0
viol = sum(0 if r["ineq_ok"] else 1 for r in res.ledger)
reac = np.array([r["reaction"] for r in res.ledger])
print(f"steps: {len(t_vals)} | energy-inequality violations: {viol} | "
      f"max d = {res.d.max():.4f} | peak load {reac.max():.4f} at "
      f"t={t_vals[int(np.argmax(reac))]:.3f} | wall {wall:.1f}s")
x_peak = mesh.nodes[np.argmax(res.d), 0]
print(f"localization at x = {x_peak:.3f} (weld at 1.0, HAZ band ~ [0.86, 1.14])")

# --- outputs ---
outdir = ROOT / "figures" / "dev"
outdir.mkdir(parents=True, exist_ok=True)

with open(ROOT / "data" / "processed" / "demo_bar_ledger.csv", "w", newline="") as fh:
    wcsv = csv.DictWriter(fh, fieldnames=list(res.ledger[0].keys()))
    wcsv.writeheader()
    wcsv.writerows(res.ledger)
(ROOT / "data" / "processed" / "demo_bar.json").write_text(json.dumps(dict(
    n_nodes=int(n_nodes), steps=len(t_vals), wall_s=wall, violations=int(viol),
    max_d=float(res.d.max()), peak_load=float(reac.max()),
    t_peak=float(t_vals[int(np.argmax(reac))]), x_localization=float(x_peak),
    throttling_excluded=EXCLUDED), indent=1))

fig, ax = plt.subplots(figsize=(5.5, 3.4))
ax.plot(t_vals, reac, "-o", ms=3)
ax.set_xlabel(r"imposed displacement $\hat w$ [-]")
ax.set_ylabel(r"reaction $\hat P$ [-]")
ax.set_title("Welded bar, nonlocal AT2")
fig.tight_layout()
fig.savefig(outdir / "demo_bar_P_curve.png", dpi=150)

fig, ax = plt.subplots(figsize=(7.5, 2.6))
sc = ax.tripcolor(mesh.nodes[:, 0], mesh.nodes[:, 1], mesh.tris, res.d,
                  shading="gouraud", cmap="inferno", vmin=0, vmax=1)
fig.colorbar(sc, ax=ax, label=r"$d$")
ax.set_aspect("equal")
ax.set_title(f"Damage field at t={t_vals[-1]:.2f}")
fig.tight_layout()
fig.savefig(outdir / "demo_bar_damage.png", dpi=150)

fig, ax = plt.subplots(figsize=(5.5, 3.4))
E = np.array([r["E_tot"] for r in res.ledger])
rhs = np.array([r["E_tot"] for r in res.ledger])
P = np.array([r["P_k"] for r in res.ledger])
rk = np.array([r["r_k"] for r in res.ledger])
ax.plot(t_vals, E, label=r"$E_k$")
ax.plot(t_vals[1:], E[:-1] + P[1:] + rk[1:], "--",
        label=r"$E_{k-1}+P_k+r_k$ (Prop. 4 bound)")
ax.set_xlabel(r"$\hat w$")
ax.set_ylabel("energy [-]")
ax.legend()
fig.tight_layout()
fig.savefig(outdir / "demo_bar_energy.png", dpi=150)
print(f"figures -> {outdir}")
