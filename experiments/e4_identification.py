"""E4b — identification of HAZ and WM properties on the butt-welded joint from
surface sensors (pre-peak monitoring).

Joint of e4_butt_weld.py (irregular V groove, LC1) on the mesh h = 0.03
(delta/h = 4), load ramp to 0.9 of the peak displacement (pre-peak record).
Parameters theta = (r_G^HAZ, w_HAZ, r_G^WM). Candidate channels: virtual DIC
windows (radius 0.06, mean u_x and u_y) on the free top surface outside the cap
and on the bottom surface outside the root bead, plus the load.
Pipeline: central FD Jacobian at the truth (log-parameters) -> Fisher ->
greedy D-optimal designs vs uniform and random designs with a posteriori
lambda_min certificates -> weakest Fisher direction -> Levenberg-Marquardt inversion
at 2% noise from three starts per design.

Outputs: data/processed/e4_identification.json
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from npfd.damage import DamageQP, pdas_solve_iterative
from npfd.fem import FemModel
from npfd.geometry import ButtWeldGeometry, MappedMesh, WeldZones
from npfd.nonlocal_op import build_nonlocal

CFG = json.loads((ROOT / "configs" / "e4_butt_weld.json").read_text())
OUT = ROOT / "data" / "processed"
GK = dict(CFG["geometry"]); GK["wave_phase"] = tuple(GK["wave_phase"])
GEOM = ButtWeldGeometry(**GK)
MESH = MappedMesh(GEOM, 132, 33)
NN = len(MESH.nodes)
S_DIST = GEOM.signed_distance(MESH.nodes)
L = GEOM.half_length
LEFT, RIGHT = MESH.node_sets["left"], MESH.node_sets["right"]
FIXED = np.sort(np.concatenate([2 * LEFT, 2 * RIGHT, 2 * MESH.node_sets["left_mid"] + 1]))
LIFT = np.zeros(2 * NN); LIFT[0::2] = (MESH.nodes[:, 0] + L) / (2 * L)
E4 = json.loads((OUT / "e4" / "base.json").read_text()) if (OUT / "e4" / "base.json").exists() else None
T_PEAK = E4["t_peak"] if E4 else 1.65
TVALS = np.linspace(0.0, 0.9 * T_PEAK, 16)
NAMES = ["r_G_haz", "w_haz", "r_G_wm"]
THETA_TRUE = np.array([CFG["zones"]["r_haz"], CFG["zones"]["w_haz"], CFG["zones"]["r_wm"]])

# candidate DIC windows on the free surfaces
top = MESH.node_sets["top"]; bot = MESH.node_sets["bottom"]
cands = []
for idx, lo in ((top, GEOM.cap_half_width + 0.1), (bot, GEOM.root_half_width + 0.1)):
    xs = MESH.nodes[idx, 0]
    for xc in np.concatenate([-np.linspace(lo, 1.8, 6), np.linspace(lo, 1.8, 6)]):
        c = MESH.nodes[idx[np.argmin(np.abs(xs - xc))]]
        cands.append(np.where(np.linalg.norm(MESH.nodes - c, axis=1) <= 0.06)[0])
PATCH = cands
N_CAND = 2 * len(PATCH)


def observe(theta):
    r_haz, w_haz, r_wm = theta
    zones = dict(CFG["zones"]); zones.update(r_haz=r_haz, w_haz=w_haz, r_wm=r_wm)
    Gc, _ = WeldZones(**zones).fields(S_DIST)
    fem = FemModel(MESH, E_hat_nodal=np.ones(NN), nu=CFG["model"]["nu"], eta=CFG["model"]["eta"])
    nl = build_nonlocal(MESH.nodes, fem.m_lumped, Gc, 0.12, np.zeros(NN, bool))
    d = np.zeros(NN)
    ch = np.zeros((N_CAND, len(TVALS)))
    ld = np.zeros(len(TVALS))
    for k, t in enumerate(TVALS):
        psi = d.copy()
        u = fem.solve(psi, FIXED, t * LIFT[FIXED])
        qp = DamageQP.build(fem.m_lumped, fem.W_nodal(u), Gc, nl.N, CFG["model"]["gamma"], psi=psi)
        d, _, _, _ = pdas_solve_iterative(qp.A, qp.f, psi)
        for p, idx in enumerate(PATCH):
            ch[2 * p, k] = u[2 * idx].mean()
            ch[2 * p + 1, k] = u[2 * idx + 1].mean()
        ld[k] = fem.reaction(u, d, 2 * RIGHT)
    return ch, ld


def fd_column(args):
    j, sign = args
    th = THETA_TRUE.copy(); th[j] *= np.exp(sign * 5e-3)
    return j, sign, observe(th)


NOISE = 0.02


def solve_inverse(args):
    """Levenberg-Marquardt of E2 (Marquardt scaling, Morozov stopping)."""
    from npfd.inverse import levenberg_marquardt
    sel, z0, seed, rms, rms_l, ch_t, ld_t = args
    r = np.random.default_rng(seed)
    y_ch = ch_t + NOISE * rms[:, None] * r.standard_normal(ch_t.shape)
    y_ld = ld_t + NOISE * rms_l * r.standard_normal(ld_t.shape)

    def res(z):
        ch, ld = observe(np.exp(z))
        parts = [(ch[c] - y_ch[c]) / (NOISE * rms[c]) for c in sel]
        parts.append((ld - y_ld) / (NOISE * rms_l))
        return np.concatenate(parts)
    out = levenberg_marquardt(res, z0, tau2=1.1, maxit=30, fd_step=5e-3)
    th = np.exp(out["z"])
    return dict(theta_hat=th.tolist(), rel_err=(np.abs(th - THETA_TRUE) / THETA_TRUE).tolist(),
                discrepancy=out["discrepancy"], morozov=out["morozov"],
                iters=int(out["iters"]), nfev=int(out["n_eval"]))


if __name__ == "__main__":
    t0 = time.perf_counter()
    ch_t, ld_t = observe(THETA_TRUE)
    t_fwd = time.perf_counter() - t0
    rms = np.sqrt((ch_t ** 2).mean(axis=1)) + 1e-12
    rms_l = float(np.sqrt((ld_t ** 2).mean()))
    print(f"forward {t_fwd:.2f}s, {N_CAND} candidate channels, Pc-ratio of last load "
          f"{ld_t[-1]:.4f}")
    with ProcessPoolExecutor(max_workers=6) as ex:
        cols = list(ex.map(fd_column, [(j, s) for j in range(3) for s in (1, -1)]))
    J_ch = np.zeros((N_CAND, len(TVALS), 3)); J_ld = np.zeros((len(TVALS), 3))
    store = {(j, s): v for j, s, v in cols}
    for j in range(3):
        (cp, lp), (cm, lm) = store[(j, 1)], store[(j, -1)]
        J_ch[:, :, j] = (cp - cm) / 1e-2
        J_ld[:, j] = (lp - lm) / 1e-2

    def fisher(sel):
        F = np.zeros((3, 3))
        for c in sel:
            Jc = J_ch[c] / (NOISE * rms[c]); F += Jc.T @ Jc
        Jl = J_ld / (NOISE * rms_l); F += Jl.T @ Jl
        return F

    def logdet(F):
        return float(np.linalg.slogdet(F + 1e-8 * np.eye(3))[1])

    rng = np.random.default_rng(CFG["seed"])
    designs = {}
    for k in (2, 4, 8):
        sel = []
        for _ in range(k):
            g = [(-np.inf if c in sel else logdet(fisher(sel + [c]))) for c in range(N_CAND)]
            sel.append(int(np.argmax(g)))
        designs[f"greedy_k{k}"] = dict(sel=sel, lambda_min=float(np.linalg.eigvalsh(fisher(sel)).min()))
        uni = list(np.linspace(0, N_CAND - 1, k).round().astype(int))
        designs[f"uniform_k{k}"] = dict(sel=[int(c) for c in uni],
                                        lambda_min=float(np.linalg.eigvalsh(fisher(uni)).min()))
        rnd = [float(np.linalg.eigvalsh(fisher(list(rng.choice(N_CAND, k, replace=False)))).min())
               for _ in range(20)]
        designs[f"random_k{k}"] = dict(lambda_min_median=float(np.median(rnd)))
        print(f"  k={k}: greedy {designs[f'greedy_k{k}']['lambda_min']:.2f} | uniform "
              f"{designs[f'uniform_k{k}']['lambda_min']:.2f} | random median {np.median(rnd):.2f}")
    ev, V = np.linalg.eigh(fisher(designs["greedy_k8"]["sel"]))
    weakest = dict(zip(NAMES, V[:, 0].tolist()))
    print("  Fisher spectrum (greedy-8):", ev, "weakest:", weakest)
    # 20 noise realizations per design (same seeds for both designs); the
    # empirical spread of log-parameter errors is compared with the Fisher
    # (Cramer-Rao) prediction sqrt(diag F^-1)
    NREP = 20
    jobs = []
    rs = np.random.default_rng(CFG["seed"] + 1)
    for dname in ("greedy_k8", "uniform_k8"):
        for rep in range(NREP):
            z0 = np.log(THETA_TRUE) + 0.25 * rs.standard_normal(3)
            jobs.append((designs[dname]["sel"], z0, 100 + rep, rms, rms_l, ch_t, ld_t))
    with ProcessPoolExecutor(max_workers=12) as ex:
        inv = list(ex.map(solve_inverse, jobs))
    summary = {}
    for i, r in enumerate(inv):
        r["design"] = "greedy_k8" if i < NREP else "uniform_k8"
    for dname in ("greedy_k8", "uniform_k8"):
        rr = [r for r in inv if r["design"] == dname]
        logerr = np.array([np.log(np.array(r["theta_hat"]) / THETA_TRUE) for r in rr])
        crb = np.sqrt(np.diag(np.linalg.inv(fisher(designs[dname]["sel"]))))
        summary[dname] = dict(rms_log_error=np.sqrt((logerr ** 2).mean(axis=0)).tolist(),
                              crb_std=crb.tolist(),
                              median_rel_err=np.median([r["rel_err"] for r in rr], axis=0).tolist(),
                              max_rel_err=np.max([r["rel_err"] for r in rr], axis=0).tolist(),
                              morozov_rate=float(np.mean([r["morozov"] for r in rr])))   # ||r||^2 <= tau2 m
        print(f"  {dname}: RMS log-error " + " ".join(f"{100*v:.1f}%" for v in summary[dname]["rms_log_error"])
              + " | CRB " + " ".join(f"{100*v:.1f}%" for v in crb)
              + f" | Morozov level reached in {summary[dname]['morozov_rate']:.0%}")
    out = dict(theta_true=dict(zip(NAMES, THETA_TRUE.tolist())), t_forward_s=t_fwd,
               n_candidates=N_CAND, t_values=TVALS.tolist(), designs=designs,
               fisher_eigenvalues=ev.tolist(), weakest_direction=weakest, inversions=inv,
               summary=summary, wall_s=time.perf_counter() - t0)
    (OUT / "e4_identification.json").write_text(json.dumps(out, indent=1))
    print(f"E4b done in {time.perf_counter()-t0:.0f}s -> e4_identification.json")
