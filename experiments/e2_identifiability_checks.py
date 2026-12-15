"""E2d — numerical monitoring of (H-dif) and of local minima for Theorem 4.

Forward model, candidate channels, truth, noise model and greedy-8 design are
those of e2_inverse.py (welded bar 40x10, 12 load steps to t=0.9, which crosses
the peak load).

(a) One-sided finite-difference Jacobians J+ and J- of the observation map at
    the truth for step sizes h = 4e-2 ... 1.25e-3 (log-parameters): asymmetry
    a_j(h) = ||J+_j - J-_j|| / ||(J+_j + J-_j)/2|| per parameter, the Fisher
    lambda_min computed from J+, J- and the central difference, and the number
    of (node, step) pairs whose active set (irreversibility) switches between
    theta and theta +- h e_j.
(b) Multi-start Levenberg-Marquardt of E2 (greedy-8 design, 2% noise, data
    seed of E2): 24 starts at log-perturbation 0.25 and 0.5; the discrepancy at
    termination is compared with the Morozov level.

Outputs: data/processed/e2_identifiability.json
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

from npfd.damage import DamageQP, pdas_solve
from npfd.fem import FemModel
from npfd.materials import WeldModel, gaussian_defect
from npfd.mesh import RectMesh
from npfd.nonlocal_op import build_nonlocal

CFG = json.loads((ROOT / "configs" / "default.json").read_text())
OUT = ROOT / "data" / "processed"

# ---- forward model: identical to e2_inverse.py ----
LX, LY, NX, NY = 1.6, 0.4, 40, 10
GAMMA, THETA_H = 0.08, 1.5
NSTEP, TMAX = 12, 0.9
MESH = RectMesh(LX, LY, NX, NY)
NN = len(MESH.nodes)
LEFT, RIGHT = MESH.node_sets["left"], MESH.node_sets["right"]
FIXED = np.sort(np.concatenate([2 * LEFT, 2 * RIGHT, [2 * LEFT[0] + 1]]))
LIFT = np.zeros(2 * NN); LIFT[0::2] = MESH.nodes[:, 0] / LX
TVALS = np.linspace(0.0, TMAX, NSTEP)
cx = np.linspace(0.15, 1.45, 7)
cy = np.linspace(0.08, 0.32, 3)
CENTERS = np.array([(a, b) for a in cx for b in cy])
RADIUS = 2.2 * MESH.h
PATCH = [np.where(np.linalg.norm(MESH.nodes - c, axis=1) <= RADIUS)[0] for c in CENTERS]
N_CAND = 2 * len(CENTERS)
THETA_NAMES = ["r_G_haz", "r_G_wm", "w_haz", "x0", "a0"]
THETA_TRUE = np.array([0.60, 1.10, 0.10, 0.85, 0.055])
E2 = json.loads((OUT / "e2_results.json").read_text())
SEL8 = E2["designs"]["greedy_k8"]["sel"]


def observe_history(theta, record_active=False):
    r_haz, r_wm, w_haz, x0, a0 = theta
    weld = WeldModel(weld_x=0.8, r_G_haz=r_haz, r_G_wm=r_wm, w_haz=w_haz)
    Gc = weld.Gc_hat(MESH.nodes)
    fem = FemModel(MESH, E_hat_nodal=weld.E_hat(MESH.nodes), nu=CFG["nu"], eta=CFG["eta"])
    delta = GAMMA * THETA_H
    nl = build_nonlocal(MESH.nodes, fem.m_lumped, Gc, delta, MESH.interior_mask(delta))
    d = gaussian_defect(MESH.nodes, (x0, LY / 2), a0)
    chans = np.zeros((N_CAND, NSTEP))
    load = np.zeros(NSTEP)
    actives = np.zeros((NSTEP, NN), dtype=bool)
    for k, t in enumerate(TVALS):
        d_prev = d.copy()
        u = fem.solve(d_prev, FIXED, t * LIFT[FIXED])
        W = fem.W_nodal(u)
        qp = DamageQP.build(fem.m_lumped, W, Gc, nl.N, GAMMA, psi=d_prev)
        d, mu, _, _ = pdas_solve(qp.A, qp.f, qp.psi)
        actives[k] = (np.abs(d - d_prev) <= 1e-14) & (mu > 0)
        for p, idx in enumerate(PATCH):
            chans[2 * p, k] = u[2 * idx].mean()
            chans[2 * p + 1, k] = u[2 * idx + 1].mean()
        load[k] = fem.reaction(u, d, 2 * RIGHT)
    if record_active:
        return chans, load, actives
    return chans, load


CH_T, LD_T, ACT_T = observe_history(THETA_TRUE, record_active=True)
RMS = np.sqrt((CH_T ** 2).mean(axis=1)) + 1e-12
RMS_LOAD = np.sqrt((LD_T ** 2).mean())
NOISE = 0.02


def whitened(ch, ld, sel):
    parts = [ch[c] / (NOISE * RMS[c]) for c in sel]
    parts.append(ld / (NOISE * RMS_LOAD))
    return np.concatenate(parts)


def perturbed(args):
    j, h, sign = args
    th = THETA_TRUE.copy()
    th[j] *= np.exp(sign * h)
    ch, ld, act = observe_history(th, record_active=True)
    return j, h, sign, ch, ld, act


# ---- inversion (same LM + Morozov as e2_inverse.py) ----
REL = 5e-3


def make_data(noise, seed):
    r = np.random.default_rng(seed)
    y_ch = CH_T + noise * RMS[:, None] * r.standard_normal(CH_T.shape)
    y_ld = LD_T + noise * RMS_LOAD * r.standard_normal(NSTEP)
    return y_ch, y_ld


def residual(theta, y_ch, y_ld, sel, noise):
    ch, ld = observe_history(theta)
    parts = [(ch[c] - y_ch[c]) / (noise * RMS[c]) for c in sel]
    parts.append((ld - y_ld) / (noise * RMS_LOAD))
    return np.concatenate(parts)


def invert_from(args):
    """Levenberg-Marquardt of E2 (Marquardt scaling, Morozov stopping)."""
    from npfd.inverse import levenberg_marquardt
    z0, noise, seed, maxit = args
    y_ch, y_ld = make_data(noise, seed)
    out = levenberg_marquardt(lambda z: residual(np.exp(z), y_ch, y_ld, SEL8, noise),
                              z0, tau2=1.1, maxit=maxit, fd_step=REL)
    th = np.exp(out["z"])
    return dict(theta0=np.exp(z0).tolist(), theta_hat=th.tolist(),
                rel_err=(np.abs(th - THETA_TRUE) / THETA_TRUE).tolist(),
                discrepancy=out["discrepancy"], nfev=int(out["n_eval"]),
                iters=int(out["iters"]), morozov=out["morozov"])


if __name__ == "__main__":
    t0 = time.perf_counter()
    tf = time.perf_counter(); observe_history(THETA_TRUE); t_fwd = time.perf_counter() - tf
    print(f"forward model: {t_fwd:.3f} s per evaluation; truth active-set "
          f"size per step: {ACT_T.sum(axis=1).tolist()}")
    y0 = whitened(CH_T, LD_T, SEL8)
    y0_all = whitened(CH_T, LD_T, range(N_CAND))
    HS = [4e-2, 2e-2, 1e-2, 5e-3, 2.5e-3, 1.25e-3]
    jobs = [(j, h, s) for j in range(5) for h in HS for s in (+1, -1)]
    with ProcessPoolExecutor(max_workers=12) as ex:
        out = list(ex.map(perturbed, jobs))
    store = {(j, h, s): (ch, ld, act) for j, h, s, ch, ld, act in out}
    hdif = []
    for h in HS:
        Jp = np.zeros((len(y0), 5)); Jm = np.zeros((len(y0), 5))
        Jp_all = np.zeros((len(y0_all), 5)); Jm_all = np.zeros((len(y0_all), 5))
        switches = []
        for j in range(5):
            chp, ldp, actp = store[(j, h, +1)]
            chm, ldm, actm = store[(j, h, -1)]
            Jp[:, j] = (whitened(chp, ldp, SEL8) - y0) / h
            Jm[:, j] = (y0 - whitened(chm, ldm, SEL8)) / h
            Jp_all[:, j] = (whitened(chp, ldp, range(N_CAND)) - y0_all) / h
            Jm_all[:, j] = (y0_all - whitened(chm, ldm, range(N_CAND))) / h
            switches.append(int((actp != ACT_T).sum() + (actm != ACT_T).sum()))
        asym = [float(np.linalg.norm(Jp_all[:, j] - Jm_all[:, j])
                      / np.linalg.norm(0.5 * (Jp_all[:, j] + Jm_all[:, j])))
                for j in range(5)]
        Jc = 0.5 * (Jp + Jm)
        lam = {k: float(np.linalg.eigvalsh(J.T @ J).min())
               for k, J in (("plus", Jp), ("minus", Jm), ("central", Jc))}
        hdif.append(dict(h=h, asymmetry=dict(zip(THETA_NAMES, asym)),
                         active_switches=dict(zip(THETA_NAMES, switches)),
                         lambda_min=lam))
        print(f"  h={h:.2e} asym=" + " ".join(f"{a:.2e}" for a in asym)
              + f" | switches={switches} | lam_min +/-/c = {lam['plus']:.1f}/"
              f"{lam['minus']:.1f}/{lam['central']:.1f}")

    rng = np.random.default_rng(CFG["seed"] + 7)
    starts = []
    for sigma in (0.25, 0.5):
        for _ in range(12):
            starts.append((np.log(THETA_TRUE) + sigma * rng.standard_normal(5), 0.02, 11, 40))
    with ProcessPoolExecutor(max_workers=12) as ex:
        inv = list(ex.map(invert_from, starts))
    for i, r in enumerate(inv):
        r["sigma"] = 0.25 if i < 12 else 0.5
    finals = np.array([r["theta_hat"] for r in inv])
    spread = (finals.max(axis=0) - finals.min(axis=0)) / THETA_TRUE
    print("  multi-start: Morozov reached in "
          f"{sum(r['morozov'] for r in inv)}/{len(inv)}; spread of final estimates "
          + " ".join(f"{s:.2%}" for s in spread))
    for r in inv:
        print(f"   sigma={r['sigma']} nfev={r['nfev']:3d} disc={r['discrepancy']:.3f} err="
              + " ".join(f"{100*e:.1f}%" for e in r["rel_err"]))
    res = dict(t_forward_s=t_fwd, active_set_sizes=ACT_T.sum(axis=1).tolist(),
               hdif=hdif, multistart=inv, final_spread=spread.tolist(),
               wall_s=time.perf_counter() - t0)
    (OUT / "e2_identifiability.json").write_text(json.dumps(res, indent=1))
    print(f"E2d done in {time.perf_counter()-t0:.0f}s -> e2_identifiability.json")
