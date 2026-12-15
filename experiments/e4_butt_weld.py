"""E4 — representative case study: single-V butt-welded joint (plane strain).

Cross-section of a butt-welded structural-steel plate (thickness t = L0) with
a 60-degree single-V groove, cap reinforcement and root bead, irregular and
asymmetric fusion lines, and a HAZ band that follows the fusion boundary
(configs/e4_butt_weld.json). Remote tension (LC1) and tension with secondary
bending (LC2), displacement control through complete separation.

(a) base case: V groove with irregular fusion lines, LC1, h = 0.02, delta = 0.12
(b) mesh refinement at delta = 0.12: h = 0.04 ... 0.01 (delta/h = 3 ... 12)
(c) horizon refinement at h = 0.015: delta = 0.16, 0.12, 0.08, 0.06, local AT2
(d) fusion-line geometry: straight vertical lines, smooth V, irregular V
(e) load case LC2
(f) baselines at h = 0.02, each in a fresh process excluded from power
    throttling and run one after another: this work (renormalized singular
    kernel), the same kernel without renormalization, the bounded kernel s = 0,
    and the local AT2 phase-field model; CG and direct-LU damage solvers.

Outputs: data/processed/e4_butt_weld.json, data/processed/e4/<run>.npz
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from npfd.bench import high_performance_process
from npfd.damage import pdas_solve, pdas_solve_iterative
from npfd.fem import FemModel
from npfd.geometry import ButtWeldGeometry, MappedMesh, WeldZones
from npfd.local_op import build_local_gradient
from npfd.nonlocal_op import build_nonlocal
from npfd.staggered import run_staggered

CFG = json.loads((ROOT / "configs" / "e4_butt_weld.json").read_text())
OUT = ROOT / "data" / "processed"
SNAP = OUT / "e4"
ZONES = ("BM", "HAZ", "WM")


def t_grid(spec=None):
    """Load ramp: coarse steps in the elastic regime, fine steps through the
    peak and the separation (per-run override for the bending case)."""
    spec = spec or {}
    b = spec.get("t_breaks", CFG["load"]["t_breaks"])
    dts = spec.get("dt", CFG["load"]["dt"])
    pts = [0.0]
    for a, c, dt in zip(b[:-1], b[1:], dts):
        n = int(round((c - a) / dt))
        pts += list(np.linspace(a, c, n + 1)[1:])
    return np.array(pts)


def build(spec):
    gk = dict(CFG["geometry"])
    gk["wave_phase"] = tuple(gk["wave_phase"])
    gk.update(spec.get("geom", {}))
    geom = ButtWeldGeometry(**gk)
    mesh = MappedMesh(geom, spec["nx"], spec["ny"], diagonal=spec.get("diagonal", "/"))
    s = geom.signed_distance(mesh.nodes)
    Gc, zone = WeldZones(**CFG["zones"]).fields(s)
    mdl = CFG["model"]
    fem = FemModel(mesh, E_hat_nodal=np.ones(len(mesh.nodes)), nu=mdl["nu"], eta=mdl["eta"])
    delta = spec.get("delta")
    if delta is None:
        op = build_local_gradient(mesh.nodes, mesh.tris, Gc)
    else:
        op = build_nonlocal(mesh.nodes, fem.m_lumped, Gc, delta,
                            np.zeros(len(mesh.nodes), bool),
                            family=spec.get("family", "singular"), s=mdl["s"],
                            moment_correct=spec.get("renorm", True))
    L = geom.half_length
    left, right = mesh.node_sets["left"], mesh.node_sets["right"]
    fixed = np.sort(np.concatenate([2 * left, 2 * right, 2 * mesh.node_sets["left_mid"] + 1]))
    lift = np.zeros(2 * len(mesh.nodes))
    xi = (mesh.nodes[:, 0] + L) / (2 * L)
    if spec.get("load", "LC1") == "LC2":
        beta = CFG["load"]["bending_beta_LC2"]
        lift[0::2] = xi * (1.0 + beta * (2.0 * np.clip(mesh.nodes[:, 1], 0.0, 1.0) - 1.0))
    else:
        lift[0::2] = xi
    return geom, mesh, s, Gc, zone, fem, op, fixed, lift, right


def crack_metrics(nodes, d, zone, m, s, thr=0.95):
    cr = d >= thr
    tot = float(m[cr].sum())
    frac = {z: (float(m[cr & (zone == k)].sum()) / tot if tot > 0 else 0.0)
            for k, z in enumerate(ZONES)}
    sides = {}
    edges = np.linspace(0.0, 1.0, 21)
    for side, mask in (("left", nodes[:, 0] < 0.0), ("right", nodes[:, 0] > 0.0)):
        c = cr & mask
        if c.sum() < 3:
            sides[side] = dict(through=False, coverage=0.0, angle_deg=float("nan"),
                               mean_s=float("nan"), mass=0.0)
            continue
        yc = nodes[c, 1]
        cov = float(np.mean([np.any((yc >= a) & (yc < b)) for a, b in zip(edges[:-1], edges[1:])]))
        inner = c & (nodes[:, 1] > 0.1) & (nodes[:, 1] < 0.9)
        ang = float("nan")
        if inner.sum() > 5:
            coef = np.polyfit(nodes[inner, 1], nodes[inner, 0], 1, w=np.sqrt(m[inner]))
            ang = float(np.degrees(np.arctan(abs(coef[0]))))
        sides[side] = dict(through=bool(cov >= 0.95), coverage=cov, angle_deg=ang,
                           mean_s=float(np.average(s[c], weights=m[c])), mass=float(m[c].sum()))
    return dict(zone_fraction=frac, sides=sides)


def initiation(geom, nodes, hist, zone, s, tv, thr=0.95):
    feats = {"cap_toe_left": (-geom.cap_half_width, 1.0), "cap_toe_right": (geom.cap_half_width, 1.0),
             "root_toe_left": (-geom.root_half_width, 0.0), "root_toe_right": (geom.root_half_width, 0.0)}
    for k in range(len(hist)):
        if hist[k].max() >= thr:
            i = int(np.argmax(hist[k]))
            x, y = nodes[i]
            dist = {f: float(np.hypot(x - a, y - b)) for f, (a, b) in feats.items()}
            near = min(dist, key=dist.get)
            return dict(step=k, t=float(tv[k]), x=float(x), y=float(y), zone=ZONES[zone[i]],
                        s=float(s[i]), nearest_feature=near, feature_distance=dist[near])
    return None


def run_spec(spec):
    excluded = high_performance_process() if spec.get("timed") else False
    import psutil
    t0 = time.perf_counter()
    geom, mesh, s, Gc, zone, fem, op, fixed, lift, right = build(spec)
    t_build = time.perf_counter() - t0
    tv = t_grid(spec)
    solver = pdas_solve if spec.get("direct") else pdas_solve_iterative
    t1 = time.perf_counter()
    res = run_staggered(fem, op, Gc, CFG["model"]["gamma"], d0=np.zeros(len(mesh.nodes)),
                        fixed_dofs=fixed, lift=lift, t_values=tv, reaction_dofs=2 * right,
                        damage_solver=solver, store_every=1)
    t_run = time.perf_counter() - t1
    R = np.array([r["reaction"] for r in res.ledger])
    Sd = np.array([r["S_d"] for r in res.ledger])
    hist = np.array([d for _, d in res.d_history])
    m = fem.m_lumped
    kp = int(np.argmax(R))
    pre = [k for k in range(kp) if R[k] <= 0.9 * R[kp]]
    k_pre = pre[-1] if pre else 0
    post = [k for k in range(kp + 1, len(R)) if R[k] <= 0.5 * R[kp]]
    k_post = post[0] if post else len(R) - 1
    op_bytes = int(op.N.data.nbytes + op.N.indices.nbytes + op.N.indptr.nbytes)
    out = dict(name=spec["name"], nx=spec["nx"], ny=spec["ny"], h=float(mesh.h),
               delta=spec.get("delta"), family=spec.get("family", "singular"),
               renorm=spec.get("renorm", True), load=spec.get("load", "LC1"),
               geom=spec.get("geom", {}), direct=bool(spec.get("direct", False)),
               n_nodes=int(len(mesh.nodes)), n_pairs=int(op.n_pairs), nnz_op=int(op.N.nnz),
               op_MB=op_bytes / 2 ** 20, correction=float(op.correction),
               Pc=float(R[kp]), t_peak=float(tv[kp]), k_peak=kp, k_pre=k_pre, k_post=k_post,
               S_d_final=float(Sd[-1]), R=R.tolist(), S_d=Sd.tolist(), t=tv.tolist(),
               viol=int(sum(0 if r["ineq_ok"] else 1 for r in res.ledger)),
               pdas_iters=int(sum(r["pdas_iters"] for r in res.ledger)),
               all_pdas_ok=bool(all(r["pdas_ok"] for r in res.ledger)),
               t_build_s=t_build, t_run_s=t_run, t_step_s=t_run / len(tv),
               peak_mem_MB=psutil.Process().memory_info().peak_wset / 2 ** 20
               if hasattr(psutil.Process().memory_info(), "peak_wset") else float("nan"),
               throttling_excluded=excluded,
               crack=crack_metrics(mesh.nodes, hist[-1], zone, m, s),
               crack_at_post=crack_metrics(mesh.nodes, hist[k_post], zone, m, s),
               initiation=initiation(geom, mesh.nodes, hist, zone, s, tv),
               x_maxd_peak=mesh.nodes[int(np.argmax(hist[kp]))].tolist())
    SNAP.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SNAP / f"{spec['name']}.npz", nodes=mesh.nodes, tris=mesh.tris, Gc=Gc,
                        zone=zone, s=s, m=m, t=tv, R=R, d_pre=hist[k_pre], d_peak=hist[kp],
                        d_post=hist[k_post], d_final=hist[-1])
    print(f"  {spec['name']:24s} N={len(mesh.nodes):6d} pairs={op.n_pairs:9d} Pc={R[kp]:.4f} "
          f"t_pk={tv[kp]:.4f} viol={out['viol']} run={t_run:7.1f}s mem={out['peak_mem_MB']:.0f}MB "
          f"init={out['initiation']['nearest_feature'] if out['initiation'] else None} "
          f"HAZ={out['crack']['zone_fraction']['HAZ']:.2f}", flush=True)
    return out


def interp_iou(src, ref, thr=0.5):
    """IoU of {d >= thr} after interpolating the src final damage to ref nodes."""
    from matplotlib.tri import LinearTriInterpolator, Triangulation
    a = np.load(SNAP / f"{src}.npz")
    b = np.load(SNAP / f"{ref}.npz")
    f = LinearTriInterpolator(Triangulation(a["nodes"][:, 0], a["nodes"][:, 1], a["tris"]), a["d_final"])
    di = np.asarray(f(b["nodes"][:, 0], b["nodes"][:, 1]).filled(np.nan))
    ok = np.isfinite(di)
    x, y = di[ok] >= thr, b["d_final"][ok] >= thr
    u = np.logical_or(x, y).sum()
    return float(np.logical_and(x, y).sum() / u) if u else 1.0


def spec_lists():
    base = dict(nx=200, ny=50, delta=0.12)
    specs = [
        dict(name="base", **base),
        dict(name="h040", nx=100, ny=25, delta=0.12),
        dict(name="h030", nx=132, ny=33, delta=0.12),
        dict(name="h015_d120", nx=266, ny=66, delta=0.12),
        dict(name="h010", nx=400, ny=100, delta=0.12),
        dict(name="h015_d160", nx=266, ny=66, delta=0.16),
        dict(name="h015_d080", nx=266, ny=66, delta=0.08),
        dict(name="h015_d060", nx=266, ny=66, delta=0.06),
        dict(name="h015_local", nx=266, ny=66, delta=None),
        dict(name="geom_Vsmooth", geom=dict(wave_amp=0.0), **base),
        dict(name="geom_straight", geom=dict(wave_amp=0.0, straight=True), **base),
        dict(name="LC2", load="LC2", t_breaks=[0.0, 1.0, 1.7, 2.2], **base),
    ]
    timed = [
        dict(name="T_nonlocal_renorm", timed=True, **base),
        dict(name="T_nonlocal_raw", timed=True, renorm=False, **base),
        dict(name="T_bounded_s0", timed=True, family="bounded", **base),
        dict(name="T_local_cg", timed=True, nx=200, ny=50, delta=None),
        dict(name="T_local_lu", timed=True, direct=True, nx=200, ny=50, delta=None),
        dict(name="T_nonlocal_lu", timed=True, direct=True, **base),
    ]
    return specs, timed


def save_run(r):
    (SNAP / f"{r['name']}.json").write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    t0 = time.perf_counter()
    specs, timed = spec_lists()
    ctx = mp.get_context("spawn")
    SNAP.mkdir(parents=True, exist_ok=True)
    if part in ("runs", "all"):
        print("== E4 campaign (parallel, fresh process per run) ==", flush=True)
        order = sorted(specs, key=lambda sp: -sp["nx"])          # heaviest first
        with ctx.Pool(8, maxtasksperchild=1) as pool:
            for r in pool.imap_unordered(run_spec, order, chunksize=1):
                save_run(r)
        print(f"   parallel block done [{time.perf_counter()-t0:.0f}s]", flush=True)
    if part in ("timed", "all"):
        print("== E4 baselines (sequential, throttling excluded) ==", flush=True)
        with ctx.Pool(1, maxtasksperchild=1) as pool:
            for r in pool.imap(run_spec, timed, chunksize=1):
                save_run(r)
    if part in ("post", "all"):
        runs = {sp["name"]: json.loads((SNAP / f"{sp['name']}.json").read_text())
                for sp in specs + timed}
        comp = {}
        for nm in ("h040", "h030", "base", "h015_d120"):
            comp[f"iou_{nm}_vs_h010"] = interp_iou(nm, "h010")
        for nm in ("h015_d160", "h015_d120", "h015_d080", "h015_d060"):
            comp[f"iou_{nm}_vs_local"] = interp_iou(nm, "h015_local")
        for nm in ("T_nonlocal_raw", "T_bounded_s0", "T_local_cg", "T_local_lu", "T_nonlocal_lu"):
            comp[f"iou_{nm}_vs_renorm"] = interp_iou(nm, "T_nonlocal_renorm")
        for nm in ("geom_Vsmooth", "geom_straight", "LC2"):
            comp[f"iou_{nm}_vs_base"] = interp_iou(nm, "base")
        print(json.dumps(comp, indent=1))
        phys = CFG["physical"]
        sigma0 = float(np.sqrt(phys["E_MPa"] * phys["Gc_BM_N_per_mm"] / phys["ell_mm"]))
        eps0 = float(np.sqrt(phys["Gc_BM_N_per_mm"] / (phys["E_MPa"] * phys["ell_mm"])))
        out = dict(runs=runs, comparisons=comp, sigma0_MPa=sigma0, eps0=eps0)
        (OUT / "e4_butt_weld.json").write_text(json.dumps(out, indent=1))
        print(f"E4 post done -> e4_butt_weld.json (sigma0 = {sigma0:.1f} MPa)")
