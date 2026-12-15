"""Conceptual assets F1 (system schematic) and F2 (kernel/length scales).
Labeled Conceptual: no empirical content."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrow, Rectangle, Circle

from npfd.kernels import kernel_values
from npfd.materials import WeldModel

FIG = ROOT / "figures"

# ---------- F1: system schematic ----------
fig, ax = plt.subplots(figsize=(7.2, 2.9))
ax.add_patch(Rectangle((0, 0), 2.0, 0.5, fc="#dfe8f3", ec="k", lw=1.2))
weld = WeldModel(weld_x=1.0)
xs = np.linspace(0, 2, 400)
gc = weld.Gc_hat(np.column_stack([xs, np.full_like(xs, 0.25)]))
for x0, x1, color, lab in [(0.86, 0.94, "#f6c76f", "HAZ"),
                           (0.94, 1.06, "#e88b6a", "WM"),
                           (1.06, 1.14, "#f6c76f", None)]:
    ax.add_patch(Rectangle((x0, 0), x1 - x0, 0.5, fc=color, ec="none", alpha=0.85))
ax.text(0.35, 0.24, "BM", fontsize=11)
ax.text(0.965, 0.24, "WM", fontsize=10)
ax.text(0.855, 0.53, "HAZ", fontsize=9)
ax.text(1.075, 0.53, "HAZ", fontsize=9)
ax.add_patch(Circle((0.85, 0.25), 0.045, fc="none", ec="crimson", lw=1.5, ls="--"))
ax.annotate("initial defect $(x_0,a_0)$", (0.85, 0.21), (0.42, -0.16),
            fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
for sx, sy in [(0.3, 0.1), (0.3, 0.4), (0.7, 0.25), (1.3, 0.25),
               (1.7, 0.1), (1.7, 0.4)]:
    ax.plot(sx, sy, "ks", ms=5, mfc="lime")
ax.annotate("patch sensors $\\omega_s$", (1.3, 0.27), (1.35, 0.62), fontsize=8,
            arrowprops=dict(arrowstyle="->", lw=0.8))
for y in (0.12, 0.25, 0.38):
    ax.add_patch(FancyArrow(2.02, y, 0.12, 0, width=0.012, head_width=0.05,
                            head_length=0.05, fc="k"))
ax.text(2.18, 0.23, r"$\hat w(t)$", fontsize=11)
ax2 = ax.twinx()
ax2.plot(xs, gc, "b-", lw=1.4)
ax2.set_ylabel(r"$\hat G_c(x)$", color="b", fontsize=9)
ax2.tick_params(axis="y", colors="b", labelsize=8)
ax2.set_ylim(0.4, 1.6)
ax.set_xlim(-0.05, 2.45); ax.set_ylim(-0.25, 0.75)
ax.set_aspect("equal"); ax.axis("off")
ax.set_title("Heterogeneous welded specimen: zones, defect, sensing, loading "
             "(Conceptual)", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "f1_system_schematic.png", dpi=170)

# ---------- F2: kernels and length scales ----------
fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.0))
r = np.linspace(1e-3, 1.0, 400)
for fam, s, lab, st in [("singular", 0.25, r"singular $s=1/4$ (A4$'$)", "-"),
                        ("bounded", 0.25, "bounded quartic (A4)", "--")]:
    K = kernel_values(r, 1.0, 2, fam, s)
    ax[0].semilogy(r, K, st, label=lab)
ax[0].set_xlabel(r"$|z|/\delta$"); ax[0].set_ylabel(r"$K_\delta$ (n=2, $\delta$=1)")
ax[0].legend(fontsize=8); ax[0].set_title("BBM-normalized kernels (Conceptual)",
                                          fontsize=9)
x = np.linspace(0, 1, 500)
d_prof = np.exp(-np.abs(x - 0.5) / 0.08)
ax[1].plot(x, d_prof, "k-", label=r"localized $d$ ($\sim\ell$)")
ax[1].annotate("", xy=(0.42, 0.55), xytext=(0.58, 0.55),
               arrowprops=dict(arrowstyle="<->"))
ax[1].text(0.465, 0.58, r"$2\ell$", fontsize=10)
ax[1].annotate("", xy=(0.34, 0.25), xytext=(0.66, 0.25),
               arrowprops=dict(arrowstyle="<->", color="C0"))
ax[1].text(0.455, 0.28, r"$2\delta=2\vartheta\ell$", color="C0", fontsize=10)
ax[1].set_xlabel("x"); ax[1].set_ylabel("d"); ax[1].set_ylim(0, 1.1)
ax[1].set_title("Regularization vs interaction lengths (Conceptual)", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "f2_kernel_scales.png", dpi=170)
print("conceptual figures written: f1_system_schematic.png, f2_kernel_scales.png")
