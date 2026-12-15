"""E2e resources: complete load paths of the three damage solvers in fresh processes.

Profile complementary to E2e (Table 5). For each method -- finite elements with
the primal-dual active-set damage step, the hard-constrained network and the
penalty network -- the complete load path of the welded bar of E2e (48x12 mesh,
31 load levels) runs in a new process with one thread. At every level the
elastic step is solved, the damage problem assembled, the damage updated, and
the reaction and the local majorant computed. Imports, set-up, the error
against the reference solution and file output are outside the timer. Three
repetitions per method in rotating order. The peak working set of each process
(psutil, libraries included) is recorded after set-up and at the end; the
finite-element process does not import PyTorch.

Two checks accompany the profile: the reactions of the one-thread network runs
are compared with the archived E2e output (data/processed/e2e_sciml_path.json),
and one further run of the hard-constrained network with four threads measures
the sensitivity of the trained network to the floating-point reduction order.
The library versions of the run are stored with the results.

Usage:  python experiments/e2e_resources.py
Output: data/processed/e2e_resources.json
"""
import os
import sys

THREADS = int(sys.argv[sys.argv.index("--threads") + 1]) if "--threads" in sys.argv else 1
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = str(THREADS)

import json
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "data" / "processed"
CFG = json.loads((ROOT / "configs" / "default.json").read_text())
MiB = 2 ** 20


def peak_working_set():
    import psutil
    info = psutil.Process().memory_info()
    if hasattr(info, "peak_wset"):                      # Windows
        return info.peak_wset / MiB
    import resource                                      # Linux reports KiB, macOS bytes
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (MiB if sys.platform == "darwin" else 1024)


def worker(method, out_path):
    from npfd.bench import high_performance_process
    from npfd.damage import DamageQP, majorant_T5b, pdas_solve
    from npfd.fem import FemModel
    from npfd.materials import WeldModel, gaussian_defect
    from npfd.mesh import RectMesh
    from npfd.nonlocal_op import build_nonlocal
    import scipy

    excluded = high_performance_process()
    np.random.seed(CFG["seed"])
    versions = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__)
    if method != "fe":
        import torch
        torch.set_num_threads(THREADS)
        torch.manual_seed(CFG["seed"])
        versions["torch"] = torch.__version__

    # set-up identical to experiments/e2e_sciml_path.py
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

    if method != "fe":
        X = torch.tensor(np.column_stack([mesh.nodes[:, 0] / LX, mesh.nodes[:, 1] / LY]), dtype=torch.float64)
        net = torch.nn.Sequential(torch.nn.Linear(2, 48), torch.nn.Tanh(),
                                  torch.nn.Linear(48, 48), torch.nn.Tanh(),
                                  torch.nn.Linear(48, 1)).double()
        with torch.no_grad():
            net[-1].bias.fill_(-3.0)
        if method == "hard":
            def param(psi_t):
                return psi_t + (1.0 - psi_t) * torch.sigmoid(net(X)[:, 0])
        else:
            def param(psi_t):
                return torch.sigmoid(net(X)[:, 0])

        def train(A_t, f_t, psi_t, iters, lr):
            opt = torch.optim.Adam(net.parameters(), lr=lr)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
            for _ in range(iters):
                opt.zero_grad()
                dd = param(psi_t)
                loss = 0.5 * dd @ torch.sparse.mm(A_t, dd[:, None])[:, 0] - f_t @ dd
                if method == "penalty":
                    loss = loss + 10.0 * torch.sum(torch.relu(psi_t - dd) ** 2)
                loss.backward(); opt.step(); sch.step()

    peak_setup = peak_working_set()
    d = d0.copy()
    reactions, t_train = [], 0.0
    t0 = time.perf_counter()
    for k, t in enumerate(T_VALS):
        psi = d.copy()
        u = fem.solve(psi, fixed, t * lift[fixed])
        qp = DamageQP.build(m, fem.W_nodal(u), Gc, nl.N, GAMMA, psi=psi)
        if method == "fe":
            d, _, _, _ = pdas_solve(qp.A, qp.f, psi)
        else:
            coo = qp.A.tocoo()
            A_t = torch.sparse_coo_tensor(np.vstack([coo.row, coo.col]), coo.data, coo.shape).coalesce()
            f_t, psi_t = torch.tensor(qp.f), torch.tensor(psi)
            iters, lr = (2500, 2e-2) if k == 0 else (600, 5e-3)
            t1 = time.perf_counter()
            train(A_t, f_t, psi_t, iters, lr)
            t_train += time.perf_counter() - t1
            d = np.maximum(param(psi_t).detach().numpy(), psi)
        majorant_T5b(d, qp.A, qp.f, psi, m, Gc)
        reactions.append(float(fem.reaction(u, d, 2 * right)))
    t_path = time.perf_counter() - t0
    Path(out_path).write_text(json.dumps(dict(
        method=method, threads=THREADS, n_levels=len(T_VALS), t_path_s=t_path, t_train_s=t_train,
        peak_setup_MiB=peak_setup, peak_MiB=peak_working_set(), reactions=reactions,
        d_final=d.tolist(), throttling_excluded=excluded, versions=versions)))


def run(method, threads, out_dir, tag):
    out = Path(out_dir) / f"{tag}.json"
    subprocess.run([sys.executable, __file__, "--method", method, "--threads", str(threads), "--out", str(out)],
                   check=True)
    return json.loads(out.read_text())


def driver():
    order = [("fe", "hard", "penalty"), ("hard", "penalty", "fe"), ("penalty", "fe", "hard")]
    runs = {k: [] for k in ("fe", "hard", "penalty")}
    with tempfile.TemporaryDirectory() as tmp:
        for rep, seq in enumerate(order):
            for meth in seq:
                r = run(meth, 1, tmp, f"{meth}_{rep}")
                runs[meth].append(r)
                print(f"  {meth:8s} rep {rep}: {r['t_path_s']:7.2f} s, peak {r['peak_MiB']:6.1f} MiB", flush=True)
        r4 = run("hard", 4, tmp, "hard_4threads")
    arch = json.loads((OUT / "e2e_sciml_path.json").read_text())
    n = runs["fe"][0]["n_levels"]

    def stats(vals):
        return dict(median=float(np.median(vals)), min=float(np.min(vals)), max=float(np.max(vals)))

    summary = {}
    for meth, rs in runs.items():
        summary[meth] = dict(
            t_path_s=stats([r["t_path_s"] for r in rs]),
            t_level_ms=stats([1e3 * r["t_path_s"] / n for r in rs]),
            t_train_level_ms=stats([1e3 * r["t_train_s"] / n for r in rs]),
            peak_MiB=stats([r["peak_MiB"] for r in rs]),
            peak_setup_MiB=stats([r["peak_setup_MiB"] for r in rs]),
            throttling_excluded=all(r["throttling_excluded"] for r in rs))
    # reproducibility of the archived E2e networks in this environment
    repro = {}
    for meth, key in (("hard", "hard"), ("penalty", "penalty")):
        ra = np.array([x["reaction"] for x in arch["results"][key]["rows"]])
        repro[meth] = float(max(np.max(np.abs(np.array(r["reactions"]) - ra)) for r in runs[meth]))
    # sensitivity of the trained network to the reduction order (four threads)
    R_ref = max(arch["fe"]["R"])
    d_ref = np.array(runs["fe"][0]["d_final"])
    d4 = np.array(r4["d_final"])
    a, b = d4 >= 0.5, d_ref >= 0.5
    sens = dict(threads=4, Pc_rel_err=float(abs(max(r4["reactions"]) - R_ref) / R_ref),
                iou_final=float(np.logical_and(a, b).sum() / max(1, np.logical_or(a, b).sum())),
                max_reaction_diff_vs_archive=float(np.max(np.abs(
                    np.array(r4["reactions"]) - np.array([x["reaction"] for x in arch["results"]["hard"]["rows"]])))))
    out = dict(n_levels=n, repetitions=len(order), order=order, summary=summary,
               reproduces_archive_max_reaction_diff=repro, four_threads_hard=sens,
               versions=runs["hard"][0]["versions"], platform=platform.platform(),
               processor=platform.processor())
    (OUT / "e2e_resources.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(dict(summary={k: {q: v[q]["median"] for q in ("t_level_ms", "t_train_level_ms", "peak_MiB")}
                                   for k, v in summary.items()},
                          reproduces_archive=repro, four_threads_hard=sens), indent=1))
    print("-> data/processed/e2e_resources.json")


if __name__ == "__main__":
    if "--method" in sys.argv:
        worker(sys.argv[sys.argv.index("--method") + 1], sys.argv[sys.argv.index("--out") + 1])
    else:
        driver()
