"""E2c — coupled certification along the whole load path (Proposition 2).

(a) Step sensitivities of the exact one-pass scheme on the welded bar of E2b,
    from the elastic regime through the peak and the post-peak failure:
    L_ud, L_du, their product (coupling-only factor),
    the coupling channel ||C_k||, the obstacle channel ||P_k|| and the full-step
    factor q_k = ||Phi_k||, together with the size of the active set
    (irreversibility) at every step. Two meshes (48x12, 96x24).
(b) Finite-perturbation check of the linearized factor at selected steps.
(c) Containment of the coupled bound B_k = q_k B_{k-1} + m_k^(1/2) for an
    inexact staggered solver (projected Jacobi damage steps, 3 and 10 sweeps;
    every iterate admissible), against the true trajectory error e_k; the bound
    with the coupling-only factor L_ud*L_du is evaluated alongside.

Outputs: data/processed/e2c_coupled.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from npfd.damage import DamageQP, majorant_T5b, pdas_solve
from npfd.fem import FemModel
from npfd.materials import WeldModel, gaussian_defect
from npfd.mesh import RectMesh
from npfd.nonlocal_op import build_nonlocal
from npfd.sensitivity import linearize_step, power_norm
from npfd.staggered import run_staggered

CFG = json.loads((ROOT / "configs" / "default.json").read_text())
OUT = ROOT / "data" / "processed"
t0 = time.perf_counter()
LX, LY, GAMMA = 1.6, 0.4, 0.08
T_VALS = np.linspace(0.0, 1.2, 31)


def setup(nx, ny):
    mesh = RectMesh(LX, LY, nx, ny)
    weld = WeldModel(weld_x=0.8, r_G_haz=0.6, r_G_wm=1.1, w_haz=0.10)
    Gc = weld.Gc_hat(mesh.nodes)
    fem = FemModel(mesh, E_hat_nodal=weld.E_hat(mesh.nodes), nu=CFG["nu"],
                   eta=CFG["eta"])
    nl = build_nonlocal(mesh.nodes, fem.m_lumped, Gc, GAMMA * 1.5,
                        mesh.interior_mask(GAMMA * 1.5))
    left, right = mesh.node_sets["left"], mesh.node_sets["right"]
    fixed = np.sort(np.concatenate([2 * left, 2 * right, [2 * left[0] + 1]]))
    lift = np.zeros(2 * len(mesh.nodes))
    lift[0::2] = mesh.nodes[:, 0] / LX
    d0 = gaussian_defect(mesh.nodes, (0.85, LY / 2), 0.055)
    return mesh, fem, nl, Gc, fixed, lift, right, d0


def mnorm(v, m):
    return float(np.sqrt(np.sum(m * v * v)))


def projected_jacobi(A, f, psi, sweeps):
    """Admissible inexact damage step: every iterate satisfies d >= psi."""
    D = A.diagonal()
    d = psi.copy()
    for _ in range(sweeps):
        d = np.maximum(psi, d + (f - A @ d) / D)
    return d


results = {}
for nx, ny in ((48, 12), (96, 24)):
    tag = f"{nx}x{ny}"
    mesh, fem, nl, Gc, fixed, lift, right, d0 = setup(nx, ny)
    m = fem.m_lumped
    res = run_staggered(fem, nl, Gc, GAMMA, d0=d0, fixed_dofs=fixed, lift=lift,
                        t_values=T_VALS, reaction_dofs=2 * right,
                        record_states=True)
    reac = np.array([r["reaction"] for r in res.ledger])
    k_peak = int(np.argmax(reac))
    print(f"== {tag}: peak at step {k_peak} (t={T_VALS[k_peak]:.2f}), "
          f"Pc={reac.max():.4f} [{time.perf_counter()-t0:.0f}s]")

    steps = []
    lins = {}
    for k in range(1, len(T_VALS)):
        st = res.states[k]
        lin = linearize_step(fem, Gc, nl.N, GAMMA, st["d_prev"], st["u"], st["d"],
                             st["active"], fixed)
        nrm = lin.norms()
        nrm.update(step=k, t=float(T_VALS[k]), reaction=float(reac[k]),
                   max_d=float(st["d"].max()),
                   frac_active=float(st["active"].mean()))
        steps.append(nrm)
        lins[k] = lin
        print(f"  k={k:2d} t={T_VALS[k]:.2f} P={reac[k]:.4f} |A|={nrm['n_active']:4d} "
              f"L_ud={nrm['L_ud']:.3e} L_du={nrm['L_du']:.3e} q_pap={nrm['q_paper']:.3e} "
              f"C={nrm['C']:.3e} P={nrm['P']:.3f} Phi={nrm['Phi']:.3f}")

    # (b) finite-perturbation checks along the dominant direction of Phi_k
    fd_checks = []
    for k in sorted({max(1, k_peak - 6), k_peak, min(len(T_VALS) - 1, k_peak + 2),
                     len(T_VALS) - 1}):
        st = res.states[k]
        lin = lins[k]
        sig, x = power_norm(*lin.Phi, lin.n_nodes)
        v = x / np.sqrt(m)                       # physical direction, ||v||_m = 1
        for eps in (1e-6, 1e-3):
            dp = np.maximum(st["d_prev"] + eps * v, 0.0)
            dp = np.minimum(dp, 1.0 - 1e-9)
            u2 = fem.solve(dp, fixed, st["t"] * lift[fixed])
            qp = DamageQP.build(m, fem.W_nodal(u2), Gc, nl.N, GAMMA, psi=dp)
            d2, _, _, _ = pdas_solve(qp.A, qp.f, qp.psi)
            ratio = mnorm(d2 - st["d"], m) / mnorm(dp - st["d_prev"], m)
            fd_checks.append(dict(step=k, eps=eps, Phi_norm=sig, fd_ratio=ratio))
            print(f"  FD k={k} eps={eps:.0e}: ||Phi||={sig:.4f} vs ratio={ratio:.4f}")

    # (c) containment of the coupled bound for an inexact admissible solver
    containment = {}
    q_phi = np.array([1.0] + [s["Phi"] for s in steps])     # index by k
    q_pap = np.array([1.0] + [s["q_paper"] for s in steps])
    for sweeps in (3, 10):
        d_t = d0.copy()
        B_phi = B_pap = 0.0
        rows = []
        for k, t in enumerate(T_VALS):
            psi = d_t.copy()
            u_t = fem.solve(psi, fixed, t * lift[fixed])
            qp = DamageQP.build(m, fem.W_nodal(u_t), Gc, nl.N, GAMMA, psi=psi)
            d_t = projected_jacobi(qp.A, qp.f, psi, sweeps)
            maj = majorant_T5b(d_t, qp.A, qp.f, psi, m, Gc)
            d_ex, _, _, _ = pdas_solve(qp.A, qp.f, psi)       # exact step, same inputs
            local_err = mnorm(d_t - d_ex, m)
            if k == 0:
                B_phi = B_pap = np.sqrt(maj)
            else:
                B_phi = q_phi[k] * B_phi + np.sqrt(maj)
                B_pap = q_pap[k] * B_pap + np.sqrt(maj)
            e_true = mnorm(d_t - res.states[k]["d"], m)
            rows.append(dict(step=k, t=float(t), e_true=e_true, sqrt_majorant=float(np.sqrt(maj)),
                             local_err=local_err, B_phi=float(B_phi), B_paper=float(B_pap)))
        e = np.array([r["e_true"] for r in rows])
        bp = np.array([r["B_phi"] for r in rows])
        bq = np.array([r["B_paper"] for r in rows])
        pos = e > 1e-14
        containment[str(sweeps)] = dict(
            rows=rows,
            contained_phi=float(np.mean(bp[pos] >= e[pos])),
            contained_paper=float(np.mean(bq[pos] >= e[pos])),
            eff_phi_median=float(np.median(bp[pos] / e[pos])),
            eff_phi_final=float(bp[-1] / e[-1]),
            e_final=float(e[-1]))
        print(f"  sweeps={sweeps}: containment Phi={containment[str(sweeps)]['contained_phi']:.2f} "
              f"paper={containment[str(sweeps)]['contained_paper']:.2f} "
              f"median eff={containment[str(sweeps)]['eff_phi_median']:.2f}")

    # (d) sharper accumulation: norms of the composed propagators
    #     G_{n,k} = Phi_n ... Phi_{k+1},  e_n <= sum_k ||G_{n,k}|| m_k^(1/2)
    K = len(T_VALS) - 1
    Nn = len(mesh.nodes)
    Gnorm = np.zeros((K + 1, K + 1))
    for n in range(0, K + 1):
        Gnorm[n, n] = 1.0
        for k in range(0, n):
            def g_mv(x, n=n, k=k):
                for j in range(k + 1, n + 1):
                    x = lins[j].Phi[0](x)
                return x

            def g_rmv(y, n=n, k=k):
                for j in range(n, k, -1):
                    y = lins[j].Phi[1](y)
                return y
            Gnorm[n, k] = power_norm(g_mv, g_rmv, Nn, iters=60, tol=1e-5)[0]
    print(f"  composed propagators done [{time.perf_counter()-t0:.0f}s]; "
          f"||G_(K,0)||={Gnorm[K,0]:.3f} vs product {np.prod(q_phi[1:]):.3e}")
    for sweeps in containment:
        rows = containment[sweeps]["rows"]
        sm = np.array([r["sqrt_majorant"] for r in rows])
        e = np.array([r["e_true"] for r in rows])
        BG = np.array([np.sum(Gnorm[n, :n + 1] * sm[:n + 1]) for n in range(K + 1)])
        for r, b in zip(rows, BG):
            r["B_G"] = float(b)
        pos = e > 1e-14
        containment[sweeps].update(contained_G=float(np.mean(BG[pos] >= e[pos])),
                                   eff_G_median=float(np.median(BG[pos] / e[pos])),
                                   eff_G_final=float(BG[-1] / e[-1]))
        print(f"  sweeps={sweeps}: composed-propagator bound containment "
              f"{containment[sweeps]['contained_G']:.2f}, median eff "
              f"{containment[sweeps]['eff_G_median']:.2f}, final eff "
              f"{containment[sweeps]['eff_G_final']:.2f}")

    results[tag] = dict(k_peak=k_peak, Pc=float(reac.max()), steps=steps,
                        fd_checks=fd_checks, containment=containment,
                        G_norms=Gnorm.tolist(),
                        n_nodes=len(mesh.nodes))

(OUT / "e2c_coupled.json").write_text(json.dumps(dict(results=results,
                                                       t_values=T_VALS.tolist(),
                                                       wall_s=time.perf_counter() - t0),
                                                  indent=1))
print(f"E2c done in {time.perf_counter()-t0:.0f}s -> e2c_coupled.json")
