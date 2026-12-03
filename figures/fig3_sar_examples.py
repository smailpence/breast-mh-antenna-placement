# -*- coding: utf-8 -*-
"""Fig. 3 of the paper: two example targets (central and peripheral), each shown with the uniform array and with the
layout selected by TBR/HTQ.

Data: example_data.npz (written by example_data.py; the targets are chosen by a rule, not by hand). No new computation.
In each panel the SAR is divided by the mean SAR in the target and shown in dB. The color scale is shared by the four maps (-20 ... 6 dB).
The symbols are the same as in Figs. 1 and 2: candidate position = open circle, uniform array = filled black square,
selected layout = filled blue circle. Tissue colors come from the TIS dictionary in common.py.
Output: Fig3.pdf, Fig3.png and Fig3_values.csv.

"""
import csv
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Circle
import matplotlib.patheffects as pe
import cmcrameri.cm as cmc

sys.stdout.reconfigure(encoding="utf-8")
from common import ss, OUT, C, FS, TIS, frame, AX_, AY_, R_RING   # noqa: E402

z = np.load(OUT / "example_data.npz")
x, y = z["x"], z["y"]
ext = [x[0] - 0.5, x[-1] + 0.5, y[0] - 0.5, y[-1] + 0.5]
LIM, PAD = 76.0, 15.0
VMIN, VMAX = -20.0, 6.0                                  # color scale limits (dB)
INK, BLUE, RINGC = "#101010", C["selected"], "#9a9993"
AD = {1: "Adipose", 4: "Transitional", 2: "Fibroglandular", 3: "Skin"}
NAME = {"Y0": "Uniform array", "Y2": "TBR/HTQ-optimized layout"}
ROWS = {0: "Central target", 2: "Peripheral target"}
MS_C, MS_U, MS_S = 3.2, 6.2, 7.0                         # marker sizes: candidate, uniform array, selected layout
cm = cmc.lajolla
if sum(cm(0.0)[:3]) < sum(cm(1.0)[:3]):
    cm = cm.reversed()                                   # low values in a light color
tis_cmap = ListedColormap([(1, 1, 1, 0), TIS[1][1], TIS[2][1], TIS[3][1], TIS[4][1]])
tis_norm = BoundaryNorm(np.arange(-0.5, 5.5), 5)          # air is transparent: the ring line is not cut (as in Fig. 1)
rows_csv = []


def ring(ax, active=None, step=None):
    ax.add_patch(Circle((0, 0), R_RING, fill=False, ec=RINGC, lw=0.7, zorder=1))
    ax.plot(AX_, AY_, "o", ms=MS_C, mfc="white", mec=INK, mew=0.7, zorder=3, ls="none")
    if active is not None and step == "Y0":
        ax.plot(AX_[active], AY_[active], "s", ms=MS_U, mfc=INK, mec=INK, mew=0.8, zorder=6, ls="none")
    elif active is not None:
        ax.plot(AX_[active], AY_[active], "o", ms=MS_S, mfc=BLUE, mec=INK, mew=0.9, zorder=6, ls="none")


def target(ax, cx, cy):
    """Target boundary: white line with a black outline. It stays visible on both light and dark SAR colors and on tissue."""
    ax.add_patch(Circle((cx, cy), 5.0, fill=False, ec=INK, lw=2.7, zorder=7))
    ax.add_patch(Circle((cx, cy), 5.0, fill=False, ec="white", lw=1.2, zorder=8))


def tissue_panel(ax, r, scale=False):
    tis = z[f"t{r}_tissue"]; cx, cy = z[f"t{r}_meta"][2:4]
    frame(ax, LIM, PAD)
    ax.imshow(tis, origin="lower", extent=ext, cmap=tis_cmap, norm=tis_norm, interpolation="nearest", zorder=2)
    ring(ax)
    target(ax, cx, cy)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):   # short ticks pointing at the target
        ax.plot([cx + 6.6 * dx, cx + 10.0 * dx], [cy + 6.6 * dy, cy + 10.0 * dy], color=INK, lw=0.9, zorder=8)
    if scale:
        ax.plot([-LIM + 1, -LIM + 21], [-LIM + 3, -LIM + 3], color=INK, lw=1.6, solid_capstyle="butt")
        ax.text(-LIM + 11, -LIM + 5.5, "20 mm", ha="center", va="bottom", fontsize=FS)


def sar_panel(ax, r, step, ref=None):
    tis = z[f"t{r}_tissue"]; tum = z[f"t{r}_tumor"]; pid, tid, cx, cy, dist, _ = z[f"t{r}_meta"]
    sar = z[f"t{r}_{step}_sar"].astype(float)
    db = 10 * np.log10(sar / np.nanmean(sar[tum]))       # normalization by the mean SAR in the target
    S = np.flatnonzero(np.abs(z[f"t{r}_{step}_w"]) > 0)
    frame(ax, LIM, PAD)
    im = ax.imshow(db, origin="lower", extent=ext, cmap=cm, vmin=VMIN, vmax=VMAX, interpolation="bilinear", zorder=2, rasterized=True)
    ax.contour(x, y, (tis > 0).astype(float), levels=[0.5], colors=["#52514e"], linewidths=0.6, zorder=3)
    ring(ax, S, step)
    target(ax, cx, cy)
    tbr, htq = float(z[f"t{r}_{step}_tbr"]), float(z[f"t{r}_{step}_htq"])
    if ref is None:
        txt = f"TBR {tbr:.1f}     HTQ {htq:.2f}"
    else:
        txt = f"TBR {tbr:.1f} (×{tbr / ref[0]:.2f})     HTQ {htq:.2f} (×{htq / ref[1]:.2f})"
    ax.text(0, -LIM - 0.5 * PAD, txt, ha="center", va="center", fontsize=FS, color=BLUE if step == "Y2" else INK,
            fontweight="bold" if step == "Y2" else "normal", zorder=9)
    rows_csv.append([ROWS[r], int(pid), int(tid), f"{cx:g}", f"{cy:g}", f"{dist:.2f}", NAME[step], " ".join(str(k + 1) for k in S),
                     f"{tbr:.4f}", f"{htq:.4f}", "" if ref is None else f"{tbr / ref[0]:.4f}", "" if ref is None else f"{htq / ref[1]:.4f}",
                     f"{np.nanmin(db):.2f}", f"{np.nanmax(db):.2f}"])
    return im, (tbr, htq)


ss.use("elsevier")
plt.rcParams.update({"axes.grid": False})
fig = plt.figure(figsize=ss.figsize("double", 160))
gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.17], left=0.045, right=0.995, top=0.957, bottom=0.028, wspace=0.03, hspace=0.03)
axes = []; im = None
for row, r in enumerate((0, 2)):
    ax = fig.add_subplot(gs[row, 0]); tissue_panel(ax, r, scale=row == 1)
    ax.text(-0.035, 0.56, ROWS[r], transform=ax.transAxes, rotation=90, va="center", ha="center", fontsize=FS, fontweight="bold")
    a0 = fig.add_subplot(gs[row, 1]); im, v0 = sar_panel(a0, r, "Y0")
    a2 = fig.add_subplot(gs[row, 2]); im, v2 = sar_panel(a2, r, "Y2", v0)
    if row == 0:
        ax.set_title("Breast model and target", fontsize=FS, fontweight="bold", pad=3)
        a0.set_title(NAME["Y0"], fontsize=FS, fontweight="bold", pad=3)
        a2.set_title(NAME["Y2"], fontsize=FS, fontweight="bold", pad=3, color=BLUE)
    axes += [ax, a0, a2]
    print(ROWS[r], f"uniform TBR {v0[0]:.2f} HTQ {v0[1]:.2f}; optimized TBR {v2[0]:.2f} HTQ {v2[1]:.2f}")
ss.panel_labels(axes, x=0.0, y=0.925)

# ---- legend and shared color bar
sub = gs[2, :].subgridspec(1, 2, width_ratios=[2.62, 1], wspace=0.04)
lax = fig.add_subplot(sub[0, 0]); cax = fig.add_subplot(sub[0, 1]); lax.axis("off")
tgt = Line2D([], [], marker="o", ms=6.6, mfc="none", mec="white", mew=1.2, ls="none", label="Target boundary")
tgt.set_path_effects([pe.Stroke(linewidth=2.7, foreground=INK), pe.Normal()])
h = [Patch(fc=TIS[k][1], ec="#8a8880", lw=0.5, label=AD[k]) for k in (1, 4, 2, 3)]
h += [Line2D([], [], marker="o", ms=MS_C, mfc="white", mec=INK, mew=0.7, ls="none", label="Candidate position"), tgt,
      Line2D([], [], marker="s", ms=MS_U, mfc=INK, mec=INK, mew=0.8, ls="none", label="Uniform array antenna"),
      Line2D([], [], marker="o", ms=MS_S, mfc=BLUE, mec=INK, mew=0.9, ls="none", label="TBR/HTQ-optimized layout antenna")]
lax.legend(handles=h, loc="center left", ncol=4, fontsize=FS, handlelength=1.1, handleheight=0.9, columnspacing=0.9, handletextpad=0.4,
           borderpad=0, labelspacing=0.5, bbox_to_anchor=(0.0, 0.5))
pos = cax.get_position(); cax.set_position([pos.x0, pos.y0 + 0.60 * pos.height, pos.width * 0.96, 0.20 * pos.height])
cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
cb.set_label("SAR relative to mean target SAR (dB)", fontsize=FS, labelpad=2)
cb.set_ticks([-20, -15, -10, -5, 0, 5]); cb.ax.tick_params(labelsize=FS, length=2.5); cb.outline.set_linewidth(0.5)

with open(OUT / "Fig3_values.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["row", "pid", "tid", "target_x_mm", "target_y_mm", "distance_to_center_mm", "layout", "antenna_positions_1_based", "TBR", "HTQ",
                "TBR_ratio_to_uniform", "HTQ_ratio_to_uniform", "SAR_dB_min", "SAR_dB_max"])
    w.writerows(rows_csv)
    w.writerow([]); w.writerow(["color scale lower limit (dB)", VMIN]); w.writerow(["color scale upper limit (dB)", VMAX])
    w.writerow(["normalization", "10 log10(SAR / mean SAR in the target)"]); w.writerow(["source", "example_data.npz (results/E2c_2026-11-20)"])
ss.save(fig, OUT / "Fig3")
