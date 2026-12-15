"""Figures of the revised manuscript built from the stored results
(data/processed/*.json, data/processed/e4/*.npz). English labels; the Spanish
version passes LANG=es.

  fig_quadrature.png   renormalization factor vs delta/h; delta -> 0 at fixed delta/h
  fig_coupled.png      step factors along the path; containment of coupled bounds
  fig_hdif.png         one-sided Jacobian asymmetry; multi-start discrepancies
  fig_joint_limit.png  joint tau, delta limit
  fig_e4_setup.png     joint geometry and zones
  fig_e4_fracture.png  damage at pre-peak, peak, post-peak, final (base case)
  fig_e4_curves.png    nominal stress vs end displacement; refinement in h and delta
  fig_e4_variants.png  fusion-line geometry and secondary bending
  fig_e2e.png          certified network along the path vs penalty baseline and FE
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

LANG = os.environ.get("LANG_FIG", "en")
DATA = ROOT / "data" / "processed"
FIG = ROOT / "figures" if LANG == "en" else ROOT / "figures" / "es"
FIG.mkdir(parents=True, exist_ok=True)

# reference categorical palette (fixed order) and text inks
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
    "lines.markersize": 4.5, "legend.frameon": False, "mathtext.fontset": "cm"})


def T(en, es):
    return en if LANG == "en" else es


def load(name):
    p = DATA / name
    return json.loads(p.read_text()) if p.exists() else None


def save(fig, name):
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", FIG / name)


# ---------------------------------------------------------------- quadrature
q = load("e1_quadrature.json")
if q:
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for i, key in enumerate(("singular_s0.10", "singular_s0.25", "singular_s0.40")):
        L = q["lattice"][key]
        r = np.array([x["ratio"] for x in L["rows"]], float)
        e = np.array([x["factor"] - 1.0 for x in L["rows"]])
        ax[0].loglog(1 / r, e, "o", color=C[i], label=fr"$s={L['s']:.2f}$: slope {L['fitted_exponent']:.2f}"
                     f" ({T('pred.', 'pred.')} {L['predicted_exponent']:.2f})")
        ax[0].loglog(1 / r, L["prefactor"] * (1 / r) ** L["predicted_exponent"], "-", color=C[i], lw=1)
    ax[0].set_xlabel(r"$h/\delta$")
    ax[0].set_ylabel(r"$c_h-1$")
    ax[0].set_title(T("(a) renormalization factor", "(a) factor de renormalización"))
    ax[0].legend(loc="upper left")
    from matplotlib.lines import Line2D
    for j, (r, mk) in enumerate((("4", "o"), ("6", "s"))):
        rows = q["ac_study"][r]
        dl = [x["delta"] for x in rows]
        ax[1].loglog(dl, [x["renorm"]["err_d"] for x in rows], mk + "-", color=C[0])
        ax[1].loglog(dl, [x["raw"]["err_d"] for x in rows], mk + "--", color=C[1])
    handles = [Line2D([], [], color=C[0], ls="-", label=T("renormalized", "renormalizado")),
               Line2D([], [], color=C[1], ls="--", label=T("raw", "sin corregir")),
               Line2D([], [], color=INK2, ls="", marker="o", label=r"$\delta/h=4$"),
               Line2D([], [], color=INK2, ls="", marker="s", label=r"$\delta/h=6$")]
    ax[1].set_xlabel(r"$\hat\delta$")
    ax[1].set_ylabel(r"$\|d_\delta-d_{\rm loc}\|_{L^2}$")
    ax[1].set_title(T(r"(b) $\delta\to0$ at fixed $\delta/h$", r"(b) $\delta\to0$ con $\delta/h$ fijo"))
    ax[1].legend(handles=handles, loc="lower right", fontsize=7)
    fig.tight_layout()
    save(fig, "fig_quadrature.png")

# ---------------------------------------------------------------- coupled
cc = load("e2c_coupled.json")
if cc:
    r = cc["results"]["48x12"]
    st = r["steps"]
    t = np.array([s["t"] for s in st])
    fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.7), gridspec_kw=dict(width_ratios=[1, 1.15, 1.15]))
    tt = np.array(cc["t_values"])
    R = [s["reaction"] for s in st]
    ax[0].plot(t, R, "-", color=INK2)
    ax[0].axvline(tt[r["k_peak"]], color=GRID, lw=1)
    ax[0].set_xlabel(r"$\hat w$"); ax[0].set_ylabel(r"$\hat P$")
    ax[0].set_title(T("(a) load path", "(a) trayectoria de carga"))
    ax[1].semilogy(t, [s["q_paper"] for s in st], "o-", color=C[1], label=r"$L_{ud}L_{du}$")
    ax[1].semilogy(t, [s["C"] for s in st], "s-", color=C[2], label=r"$\|C_k\|$")
    ax[1].semilogy(t, [s["P"] for s in st], "^-", color=C[3], label=r"$\|P_k\|$")
    ax[1].semilogy(t, [s["Phi"] for s in st], "D-", color=C[0], label=r"$q_k=\|\Phi_k\|$")
    ax[1].axhline(1.0, color=INK2, lw=0.8, ls=":")
    ax[1].axvline(tt[r["k_peak"]], color=GRID, lw=1)
    ax[1].set_xlabel(r"$\hat w$")
    ax[1].set_title(T("(b) step factors", "(b) factores por paso"))
    ax[1].legend(loc="lower right", fontsize=7, ncol=2)
    rows = r["containment"]["3"]["rows"]
    t2 = [x["t"] for x in rows]
    ax[2].semilogy(t2, [x["e_true"] for x in rows], "-", color=INK, label=T("true error $e_k$", "error real $e_k$"))
    ax[2].semilogy(t2, [x["B_G"] for x in rows], "-", color=C[0], label=T("composed propagators", "propagadores compuestos"))
    ax[2].semilogy(t2, [x["B_phi"] for x in rows], "--", color=C[1], label=r"$\prod_j q_j$")
    ax[2].set_xlabel(r"$\hat w$")
    ax[2].set_title(T("(c) coupled bound", "(c) cota acoplada"))
    ax[2].legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    save(fig, "fig_coupled.png")

# ---------------------------------------------------------------- H-dif
hd = load("e2_identifiability.json")
if hd:
    names = {"r_G_haz": r"$r_G^{HAZ}$", "r_G_wm": r"$r_G^{WM}$", "w_haz": r"$w_{HAZ}$",
             "x0": r"$x_0$", "a0": r"$a_0$"}
    hs = np.array([x["h"] for x in hd["hdif"]])
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for i, (k, lab) in enumerate(names.items()):
        ax[0].loglog(hs, [x["asymmetry"][k] for x in hd["hdif"]], "o-", color=C[i], label=lab)
    ax[0].loglog(hs, 1.5 * hs, ":", color=INK2, lw=1, label=r"$O(h)$")
    ax[0].set_xlabel(T(r"step $h$ (log-parameter)", r"paso $h$ (log-parámetro)"))
    ax[0].set_ylabel(r"$\|J^+_j-J^-_j\|/\|\bar J_j\|$")
    ax[0].set_title(T("(a) one-sided Jacobians", "(a) Jacobianos unilaterales"))
    ax[0].legend(ncol=2, fontsize=7, loc="lower right")
    ms = hd["multistart"]
    for j, sig in enumerate((0.25, 0.5)):
        dd = [x["discrepancy"] for x in ms if x["sigma"] == sig]
        xs = j + 0.12 * (np.arange(len(dd)) - len(dd) / 2) / len(dd)
        ax[1].semilogy(xs, dd, "o", color=C[j])
    ax[1].axhline(np.sqrt(1.1), color=INK2, lw=1, ls="--")
    ax[1].text(1.45, np.sqrt(1.1) * 1.08, T("Morozov level", "nivel de Morozov"), ha="right", color=INK2, fontsize=7)
    ax[1].set_xticks([0, 1]); ax[1].set_xticklabels([r"$\sigma_0=0.25$", r"$\sigma_0=0.5$"])
    ax[1].set_xlim(-0.6, 1.6)
    ax[1].set_ylabel(T("final discrepancy", "discrepancia final"))
    ax[1].set_title(T("(b) multi-start inversion", "(b) inversión multi-arranque"))
    fig.tight_layout()
    save(fig, "fig_hdif.png")

# ---------------------------------------------------------------- joint limit
jl = load("e1_joint_limit.json")
if jl:
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for i, dl in enumerate((0.24, 0.12, 0.06, 0.0)):
        rows = sorted([x for x in jl["table"] if x["delta"] == dl], key=lambda x: x["n_steps"])
        tau = [1.0 / x["n_steps"] for x in rows]
        lab = fr"$\hat\delta={dl}$" if dl > 0 else T("local AT2", "AT2 local")
        ax[0].loglog(tau, [x["err_Pc"] for x in rows], "o-", color=C[i], label=lab)
        ax[1].loglog(tau, [x["err_d"] for x in rows], "o-", color=C[i], label=lab)
    for a in ax:
        a.set_xticks([1 / 80, 1 / 40, 1 / 20, 1 / 10])
        a.set_xticklabels(["1/80", "1/40", "1/20", "1/10"])
        a.minorticks_off()
    ax[0].set_xlabel(r"$\tau$"); ax[0].set_ylabel(T(r"rel. error of $\hat P_c$", r"error rel. de $\hat P_c$"))
    ax[1].set_xlabel(r"$\tau$"); ax[1].set_ylabel(r"$\|d(T)-d_{\rm ref}(T)\|_{L^2}$")
    ax[0].set_title(T("(a) peak load", "(a) carga máxima")); ax[1].set_title(T("(b) final damage", "(b) daño final"))
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "fig_joint_limit.png")

# ---------------------------------------------------------------- case study
E4 = load("e4_butt_weld.json")
if E4:
    runs = E4["runs"]
    cfg = json.loads((ROOT / "configs" / "e4_butt_weld.json").read_text())
    L0 = cfg["physical"]["t_mm"]
    s0, e0 = E4["sigma0_MPa"], E4["eps0"]

    def npz(n):
        return np.load(DATA / "e4" / f"{n}.npz")

    def field(ax, z, val, cmap, vmin, vmax, xlim=(-1.6, 1.6)):
        tpc = ax.tripcolor(z["nodes"][:, 0] * L0, z["nodes"][:, 1] * L0, z["tris"], val,
                           shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax, rasterized=True)
        ax.set_aspect("equal"); ax.set_xlim(xlim[0] * L0, xlim[1] * L0)
        ax.grid(False)
        return tpc

    b = npz("base")
    zone_cmap = ListedColormap(["#efefef", C[1], C[0]])
    fig, ax = plt.subplots(figsize=(7.0, 2.2))
    w_haz = cfg["zones"]["w_haz"]
    ax.tricontourf(b["nodes"][:, 0] * L0, b["nodes"][:, 1] * L0, b["tris"], b["s"],
                   levels=[-10.0, 0.0, w_haz, 10.0], colors=[C[0], C[1], "#efefef"])
    ax.set_aspect("equal"); ax.set_xlim(-16, 16); ax.grid(False)
    for txt, (x, y) in (("BM", (-11.5, 5)), ("HAZ", (-7.3, 3.2)), ("WM", (0, 7)), ("BM", (11.5, 5))):
        ax.text(x, y, txt, ha="center", va="center", fontsize=8, color=INK)
    for txt, xy, xt in ((T("cap toe", "pie de sobremonta"), (8.5, 10.0), (11.5, 11.8)),
                        (T("root toe", "pie de raíz"), (2.5, 0.0), (6.5, 1.6))):
        ax.annotate(txt, xy=xy, xytext=xt, fontsize=7, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]")
    save(fig, "fig_e4_setup.png")

    rb = runs["base"]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 3.6))
    labels = [("d_pre", T("pre-peak", "pre-pico"), rb["k_pre"]), ("d_peak", T("peak", "pico"), rb["k_peak"]),
              ("d_post", T("post-peak", "post-pico"), rb["k_post"]), ("d_final", T("separation", "separación"), len(rb["t"]) - 1)]
    for a, (key, lab, k) in zip(axs.ravel(), labels):
        tpc = field(a, b, b[key], SEQ, 0.0, 1.0)
        a.set_title(fr"{lab}: $\sigma_{{nom}}$ = {s0 * rb['R'][k]:.0f} MPa", fontsize=8)
        a.set_xticks([]); a.set_yticks([])
    fig.colorbar(tpc, ax=axs, shrink=0.8, label="d")
    save(fig, "fig_e4_fracture.png")

    fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.7), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    for i, (n, lab) in enumerate((("base", T("irregular V (base)", "V irregular (base)")),
                                  ("geom_Vsmooth", T("smooth V", "V regular")),
                                  ("geom_straight", T("straight lines", "líneas rectas")),
                                  ("LC2", T("secondary bending", "flexión secundaria")))):
        rr = runs[n]
        ax[0].plot(np.array(rr["t"]) * e0 * L0, np.array(rr["R"]) * s0, "-", color=C[i], label=lab)
    ax[0].axhline(cfg["physical"]["fy_MPa"], color=INK2, ls=":", lw=1)
    ax[0].text(0.002, cfg["physical"]["fy_MPa"] + 6, r"$f_y$", color=INK2, fontsize=7)
    ax[0].set_xlabel(T("end displacement [mm]", "desplazamiento del extremo [mm]"))
    ax[0].set_ylabel(r"$\sigma_{nom}$ [MPa]")
    ax[0].set_title(T("(a) response", "(a) respuesta"))
    ax[0].legend(fontsize=7, loc="lower center")
    hn = ["h040", "h030", "base", "h015_d120", "h010"]
    ax[1].plot([runs[n]["h"] * L0 for n in hn], [runs[n]["Pc"] * s0 for n in hn], "o-", color=C[0])
    ax[1].set_xlabel("h [mm]"); ax[1].set_ylabel(r"$\sigma_{nom,c}$ [MPa]")
    ax[1].set_title(T(r"(b) mesh, $\delta=1.2$ mm", r"(b) malla, $\delta=1.2$ mm"))
    dn = ["h015_d160", "h015_d120", "h015_d080", "h015_d060"]
    ax[2].plot([runs[n]["delta"] * L0 for n in dn], [runs[n]["Pc"] * s0 for n in dn], "o-", color=C[0],
               label=T("nonlocal", "no local"))
    ax[2].axhline(runs["h015_local"]["Pc"] * s0, color=C[1], ls="--", lw=1.2, label=T("local AT2", "AT2 local"))
    ax[2].set_xlabel(r"$\delta$ [mm]")
    ax[2].set_title(T("(c) horizon, h = 0.15 mm", "(c) horizonte, h = 0.15 mm"))
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "fig_e4_curves.png")

    fig, axs = plt.subplots(2, 2, figsize=(7.2, 3.6))
    for a, (n, lab) in zip(axs.ravel(), (("geom_straight", T("straight fusion lines", "líneas de fusión rectas")),
                                         ("geom_Vsmooth", T("smooth V", "V regular")),
                                         ("base", T("irregular V (base)", "V irregular (base)")),
                                         ("LC2", T("irregular V, secondary bending", "V irregular, flexión secundaria")))):
        z = npz(n)
        tpc = field(a, z, z["d_final"], SEQ, 0.0, 1.0)
        a.tricontour(z["nodes"][:, 0] * L0, z["nodes"][:, 1] * L0, z["tris"], z["s"], levels=[0.0],
                     colors=[C[1]], linewidths=0.6)
        a.set_title(lab, fontsize=8); a.set_xticks([]); a.set_yticks([])
    fig.colorbar(tpc, ax=axs, shrink=0.8, label="d")
    save(fig, "fig_e4_variants.png")

# ---------------------------------------------------------------- SciML path
pe = load("e2e_sciml_path.json")
if pe:
    t = np.array(pe["t_values"])
    fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.7))
    ax[0].plot(t, pe["fe"]["R"], "-", color=INK, label="FE")
    for i, (k, lab) in enumerate((("hard", T("hard net", "red dura")),
                                  ("penalty", T("penalty net", "red penal.")))):
        rr = pe["results"][k]
        ax[0].plot(t, [x["reaction"] for x in rr["rows"]], "--" if i else "-", color=C[i], label=lab)
        nz = lambda v: [x if x > 0 else np.nan for x in v]
        ax[1].semilogy(t, nz([x["local_err"] for x in rr["rows"]]), "o", color=C[i], ms=3.5,
                       label=T("error", "error") + f" ({T('hard', 'dura') if i == 0 else T('penalty', 'penal.')})")
        ax[1].semilogy(t, nz([x["sqrt_majorant"] for x in rr["rows"]]), "-", color=C[i], lw=1.2,
                       label=T("majorant", "mayorante") if i == 0 else None)
        ax[2].semilogy(t, [x["e_true"] for x in rr["rows"]], "o", color=C[i], ms=3.5)
        ax[2].semilogy(t, rr["coupled"]["B"], "-", color=C[i], lw=1.2)
    ax[0].set_xlabel(r"$\hat w$"); ax[0].set_ylabel(r"$\hat P$"); ax[0].legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.52, 0.06))
    ax[0].set_title(T("(a) load path", "(a) trayectoria de carga"))
    ax[1].set_xlabel(r"$\hat w$"); ax[1].set_title(T("(b) per-step error", "(b) error por paso"))
    ax[1].legend(fontsize=6.5, loc="upper right")
    ax[2].set_xlabel(r"$\hat w$"); ax[2].set_title(T("(c) trajectory error and bound", "(c) error de trayectoria y cota"))
    from matplotlib.lines import Line2D
    ax[2].legend(handles=[Line2D([], [], color=C[0], lw=1.5, label=T("hard", "dura")),
                          Line2D([], [], color=C[1], lw=1.5, label=T("penalty", "penalización")),
                          Line2D([], [], color=INK2, ls="", marker="o", label=T("trajectory error", "error de trayectoria")),
                          Line2D([], [], color=INK2, lw=1.2, label=T("coupled bound", "cota acoplada"))],
                 fontsize=6.5, loc="center right")
    fig.tight_layout()
    save(fig, "fig_e2e.png")
print("figures done")
