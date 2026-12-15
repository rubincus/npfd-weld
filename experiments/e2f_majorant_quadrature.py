"""E2f — sensitivity of the T5-b majorant to the quadrature of the nonlocal
residual.

The hard-constrained damage network of E2b is trained once on the 48x12 mesh
at the E2b state (t* = 0.75). The trained network is a function of x, so the
same approximation d~(x) = psi(x) + (1 - psi(x)) sigmoid(N(x)) is evaluated on
the nested meshes 48x12, 96x24 and 192x48 (psi = the 48x12 obstacle, exactly
represented on the nested meshes). On every mesh the discrete incremental
problem is assembled (elastic solve, nodal quadrature of the nonlocal form with
its renormalization factor), its exact minimizer is computed, and the majorant
of d~ is compared with the exact error. The majorant is guaranteed on every
quadrature; the comparison measures how much the certificate moves when the
quadrature is refined.

Outputs: data/processed/e2f_majorant_quadrature.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
from matplotlib.tri import LinearTriInterpolator, Triangulation

from npfd.damage import DamageQP, m_norm2, majorant_T5b, pdas_solve
from npfd.fem import FemModel
from npfd.materials import WeldModel, gaussian_defect
from npfd.mesh import RectMesh
from npfd.nonlocal_op import build_nonlocal
from npfd.staggered import run_staggered

CFG = json.loads((ROOT / "configs" / "default.json").read_text())
OUT = ROOT / "data" / "processed"
torch.manual_seed(CFG["seed"]); np.random.seed(CFG["seed"])
t0 = time.perf_counter()
LX, LY, GAMMA, T_STAR = 1.6, 0.4, 0.08, 0.75
weld = WeldModel(weld_x=0.8, r_G_haz=0.6, r_G_wm=1.1, w_haz=0.10)


def setup(nx, ny):
    mesh = RectMesh(LX, LY, nx, ny)
    Gc = weld.Gc_hat(mesh.nodes)
    fem = FemModel(mesh, E_hat_nodal=weld.E_hat(mesh.nodes), nu=CFG["nu"], eta=CFG["eta"])
    nl = build_nonlocal(mesh.nodes, fem.m_lumped, Gc, GAMMA * 1.5, mesh.interior_mask(GAMMA * 1.5))
    left, right = mesh.node_sets["left"], mesh.node_sets["right"]
    fixed = np.sort(np.concatenate([2 * left, 2 * right, [2 * left[0] + 1]]))
    lift = np.zeros(2 * len(mesh.nodes)); lift[0::2] = mesh.nodes[:, 0] / LX
    return mesh, Gc, fem, nl, fixed, lift


# ---- coarse state (E2b) and training ----
mesh, Gc, fem, nl, fixed, lift = setup(48, 12)
d0 = gaussian_defect(mesh.nodes, (0.85, LY / 2), 0.055)
res = run_staggered(fem, nl, Gc, GAMMA, d0=d0, fixed_dofs=fixed, lift=lift,
                    t_values=np.linspace(0, T_STAR, 13), store_every=13)
psi_c = res.d_history[-1][1]
u = fem.solve(psi_c, fixed, T_STAR * lift[fixed])
qp = DamageQP.build(fem.m_lumped, fem.W_nodal(u), Gc, nl.N, GAMMA, psi=psi_c)
coo = qp.A.tocoo()
A_t = torch.sparse_coo_tensor(np.vstack([coo.row, coo.col]), coo.data, coo.shape).coalesce()
f_t, psi_t = torch.tensor(qp.f), torch.tensor(psi_c)


def coords(nodes):
    return torch.tensor(np.column_stack([nodes[:, 0] / LX, nodes[:, 1] / LY]), dtype=torch.float64)


net = torch.nn.Sequential(torch.nn.Linear(2, 48), torch.nn.Tanh(), torch.nn.Linear(48, 48),
                          torch.nn.Tanh(), torch.nn.Linear(48, 1)).double()
with torch.no_grad():
    net[-1].bias.fill_(-3.0)
Xc = coords(mesh.nodes)
opt = torch.optim.Adam(net.parameters(), lr=2e-2)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 2500)
for _ in range(2500):
    opt.zero_grad()
    d = psi_t + (1 - psi_t) * torch.sigmoid(net(Xc)[:, 0])
    loss = 0.5 * d @ torch.sparse.mm(A_t, d[:, None])[:, 0] - f_t @ d
    loss.backward(); opt.step(); sch.step()
psi_interp = LinearTriInterpolator(Triangulation(mesh.nodes[:, 0], mesh.nodes[:, 1], mesh.tris), psi_c)

rows = []
for nx, ny in ((48, 12), (96, 24), (192, 48)):
    mM, GcM, femM, nlM, fixM, liftM = setup(nx, ny)
    psiM = np.asarray(psi_interp(mM.nodes[:, 0], mM.nodes[:, 1]).filled(np.nan))
    assert np.all(np.isfinite(psiM))
    uM = femM.solve(psiM, fixM, T_STAR * liftM[fixM])
    qpM = DamageQP.build(femM.m_lumped, femM.W_nodal(uM), GcM, nlM.N, GAMMA, psi=psiM)
    d_star, _, _, ok = pdas_solve(qpM.A, qpM.f, psiM)
    with torch.no_grad():
        d_net = (torch.tensor(psiM) + (1 - torch.tensor(psiM))
                 * torch.sigmoid(net(coords(mM.nodes))[:, 0])).numpy()
    maj = majorant_T5b(d_net, qpM.A, qpM.f, psiM, femM.m_lumped, GcM)
    err = np.sqrt(m_norm2(d_net - d_star, femM.m_lumped))
    rows.append(dict(nx=nx, ny=ny, h=mM.h, delta_over_h=GAMMA * 1.5 / mM.h, c_h=nlM.correction,
                     majorant=float(np.sqrt(maj)), error=float(err), efficiency=float(np.sqrt(maj) / err),
                     pdas_ok=bool(ok)))
    print(f"  mesh {nx}x{ny}: delta/h={GAMMA*1.5/mM.h:.1f} c_h={nlM.correction:.4f} "
          f"error={err:.4e} majorant={np.sqrt(maj):.4e} eff={np.sqrt(maj)/err:.2f}")
out = dict(t_star=T_STAR, rows=rows, wall_s=time.perf_counter() - t0)
(OUT / "e2f_majorant_quadrature.json").write_text(json.dumps(out, indent=1))
print(f"E2f done in {time.perf_counter()-t0:.0f}s -> e2f_majorant_quadrature.json")
