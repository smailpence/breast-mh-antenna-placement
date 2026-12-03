# -*- coding: utf-8 -*-
"""Fig. 1: (a) computational domain, (b) antenna configuration.

There is no SAR map, selected layout or TBR/HTQ number in this figure. Slice: the example from the intermediate-distance
group in example_data.npz (pid 149). The tissue map is not modified. Geometry from the 24-antenna COMSOL model: tissue
region 63 mm, antenna ring 70 mm, air up to 130 mm, PML 130-160 mm, scattering boundary condition at the outer boundary
(README of the COMSOL export, section 2).
Output: Fig1.pdf, Fig1.png, Fig1_values.csv.
"""
import csv
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Circle, Wedge, Arc

sys.stdout.reconfigure(encoding="utf-8")
from common import ss, OUT, FS, TIS, AX_, AY_, ANT_DEG, R_RING   # noqa: E402

R_TIS, R_AIR, R_PML = 63.0, 130.0, 160.0
C_AIR, C_PML, INK, GREY = "#f1f5f8", "#c5d0da", "#101010", "#6f6e69"
R = 1                                                    # example slice from the intermediate-distance group

z = np.load(OUT / "example_data.npz")
x, y = z["x"], z["y"]
tis = z[f"t{R}_tissue"]
pid = int(z[f"t{R}_meta"][0])
uni = np.asarray(z["old_rows"], int)                     # the eight positions of the uniform array (every third candidate)
assert tis.shape == (128, 128) and set(np.unique(tis)) <= {0, 1, 2, 3, 4}
assert not np.any(np.abs(z[f"t{R}_eps"] - 59.98) < 0.01), "the slice contains a malignant tumor, it must be added to the legend"
assert np.allclose(np.diff(ANT_DEG), 15.0) and np.allclose(np.diff(ANT_DEG[uni]), 45.0)
XX, YY = np.meshgrid(x, y)
assert np.hypot(XX, YY)[tis > 0].max() <= R_TIS, "tissue extends beyond the 63 mm region"
ext = [x[0] - 0.5, x[-1] + 0.5, y[0] - 0.5, y[-1] + 0.5]
tis_cmap = ListedColormap([(1, 1, 1, 0), TIS[1][1], TIS[2][1], TIS[3][1], TIS[4][1]])   # air transparent
tis_norm = BoundaryNorm(np.arange(-0.5, 5.5), 5)


def pol(r, deg):
    a = np.deg2rad(deg)
    return r * np.cos(a), r * np.sin(a)


def clean(ax, lim):
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def tissue(ax):
    ax.imshow(tis, origin="lower", extent=ext, cmap=tis_cmap, norm=tis_norm, interpolation="nearest", zorder=3)


def callout(ax, text, xy_text, xy_tip, ha="center", va="center"):
    ax.annotate(text, xy=xy_tip, xytext=xy_text, ha=ha, va=va, fontsize=FS, color=INK, zorder=9,
                arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.38", lw=0.6, color=INK, shrinkA=1.5, shrinkB=0))


def panel_a(ax):
    lim = 172.0
    clean(ax, lim)
    ax.add_patch(Wedge((0, 0), R_PML, 0, 360, width=R_PML - R_AIR, fc=C_PML, ec="none", zorder=1))
    ax.add_patch(Circle((0, 0), R_AIR, fc=C_AIR, ec=GREY, lw=0.5, zorder=1))
    ax.add_patch(Circle((0, 0), R_PML, fill=False, ec=INK, lw=1.0, zorder=2))
    tissue(ax)
    ax.add_patch(Circle((0, 0), R_TIS, fill=False, ec=INK, lw=0.6, ls=(0, (3, 2)), zorder=4))
    ax.add_patch(Circle((0, 0), R_RING, fill=False, ec=INK, lw=0.6, zorder=4))
    ax.plot(AX_, AY_, "o", ms=1.9, mfc=INK, mec=INK, mew=0, zorder=5)
    ax.text(*pol(100, 150), "Air", ha="center", va="center", fontsize=FS, color=INK)
    ax.text(0, 145, "PML", ha="center", va="center", fontsize=FS, color=INK)
    callout(ax, "$r$ = 63 mm", (84, -62), pol(R_TIS, -40), ha="center")
    callout(ax, "$r$ = 70 mm", (-84, -62), pol(R_RING, 217.5), ha="center")
    callout(ax, "$r$ = 130 mm", (0, -104), (0, -R_AIR), va="center")
    callout(ax, "$r$ = 160 mm", (136, -160), pol(R_PML, -48), ha="center")
    p0, p1 = pol(R_AIR, 45), pol(R_PML, 45)              # PML thickness
    ax.annotate("", xy=p1, xytext=p0, zorder=9,
                arrowprops=dict(arrowstyle="<|-|>,head_width=0.16,head_length=0.32", lw=0.6, color=INK, shrinkA=0, shrinkB=0))
    ax.text(*pol(R_PML + 8, 45), "30 mm", ha="left", va="bottom", fontsize=FS, color=INK)
    ax.set_title("Computational domain", fontsize=FS, fontweight="bold", pad=3)


def panel_b(ax):
    lim = 93.0
    clean(ax, lim)
    tissue(ax)
    ax.add_patch(Circle((0, 0), R_RING, fill=False, ec="#9a9993", lw=0.7, zorder=2))
    ax.plot(AX_, AY_, "o", ms=4.4, mfc="white", mec=INK, mew=0.8, zorder=5)
    ax.plot(AX_[uni], AY_[uni], "s", ms=5.8, mfc=INK, mec=INK, mew=0.8, zorder=6)
    ax.plot(0, 0, "+", ms=7, mew=1.0, color=INK, zorder=8)
    for a0, a1, lab in ((45.0, 90.0, "45°"), (-30.0, -15.0, "15°")):          # angle marks, outside the ring
        ax.add_patch(Arc((0, 0), 2 * 79, 2 * 79, theta1=a0, theta2=a1, ec=INK, lw=0.7, zorder=7))
        for a in (a0, a1):
            ax.plot(*zip(pol(75.5, a), pol(82.5, a)), color=INK, lw=0.7, zorder=7)
        ax.text(*pol(87.5, 0.5 * (a0 + a1)), lab, ha="center", va="center", fontsize=FS, color=INK)
    tip = pol(R_RING, 202.5)                                                # ring radius
    ax.annotate("", xy=tip, xytext=(0, 0), zorder=7,
                arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.38", lw=0.6, color=INK, shrinkA=3.5, shrinkB=0))
    ax.text(*pol(84.5, 202.5), "70 mm", ha="center", va="center", fontsize=FS, color=INK)
    ax.plot([-lim + 3, -lim + 23], [-lim + 5, -lim + 5], color=INK, lw=1.6, solid_capstyle="butt")
    ax.text(-lim + 13, -lim + 8, "20 mm", ha="center", va="bottom", fontsize=FS, color=INK)
    ax.set_title("Antenna configuration", fontsize=FS, fontweight="bold", pad=3)


ss.use("elsevier")
plt.rcParams.update({"axes.grid": False})
fig = plt.figure(figsize=ss.figsize("double", 108))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.115], left=0.008, right=0.992, top=0.955, bottom=0.005, wspace=0.03, hspace=0.02)
axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
panel_a(axa); panel_b(axb)
ss.panel_labels([axa, axb], x=0.0, y=0.94)

kw = dict(fontsize=FS, handlelength=1.6, handleheight=0.9, columnspacing=1.3, handletextpad=0.5, borderpad=0, labelspacing=0.5, frameon=False)
la = fig.add_subplot(gs[1, 0]); la.axis("off")
ha1 = [Line2D([], [], color=INK, lw=0.6, ls=(0, (3, 2)), label="Breast model domain"),
       Line2D([], [], color=INK, lw=0.6, marker="o", ms=1.9, mfc=INK, mew=0, label="Antenna ring")]
ha2 = [Line2D([], [], color=INK, lw=1.0, label="Scattering boundary condition")]
lega = la.legend(handles=ha1, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), **kw)
la.add_artist(lega)
la.legend(handles=ha2, loc="lower center", ncol=1, bbox_to_anchor=(0.5, 0.0), **kw)
lb = fig.add_subplot(gs[1, 1]); lb.axis("off")
AD = {1: "Adipose", 4: "Transitional", 2: "Fibroglandular", 3: "Skin"}    # "Adipose" is used instead of the "Fat" label of TIS
h1 = [Patch(fc=TIS[k][1], ec="#8a8880", lw=0.5, label=AD[k]) for k in (1, 4, 2, 3)]
h2 = [Line2D([], [], marker="o", ms=4.4, mfc="white", mec=INK, mew=0.8, ls="none", label="Candidate position"),
      Line2D([], [], marker="s", ms=5.8, mfc=INK, mec=INK, mew=0.8, ls="none", label="Uniform array antenna"),
      Line2D([], [], marker="+", ms=7, mew=1.0, color=INK, ls="none", label="Breast center")]
kwb = dict(kw, handlelength=1.1, columnspacing=1.0)
leg1 = lb.legend(handles=h1, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), **kwb)
lb.add_artist(leg1)
lb.legend(handles=h2, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), **kwb)

with open(OUT / "Fig1_values.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["quantity", "value", "unit", "source"])
    for k, v in (("slice (pid)", pid), ("tissue region radius", R_TIS), ("antenna ring radius", R_RING),
                 ("air outer radius / PML inner radius", R_AIR), ("PML outer radius (scattering boundary condition)", R_PML),
                 ("PML thickness", R_PML - R_AIR), ("number of candidate positions", 24), ("candidate spacing (degrees)", 15),
                 ("uniform array antenna count", len(uni)), ("uniform array spacing (degrees)", 45),
                 ("largest distance of tissue from the center", round(float(np.hypot(XX, YY)[tis > 0].max()), 2))):
        w.writerow([k, v, "mm" if "radius" in k or "thickness" in k or "distance" in k else "", "COMSOL export README section 2 / example_data.npz"])
    for k, name in ((1, "Adipose"), (4, "Transitional"), (2, "Fibroglandular"), (3, "Skin")):
        w.writerow([f"pixel count, {name}", int((tis == k).sum()), "1 mm2 per pixel", "example_data.npz"])
    w.writerow([])
    w.writerow(["candidate", "angle_deg", "x_mm", "y_mm", "in_uniform_array"])
    for i in range(24):
        w.writerow([i + 1, ANT_DEG[i] % 360, round(float(AX_[i]), 2), round(float(AY_[i]), 2), int(i in uni)])
print("slice pid", pid, "| uniform array angles:", (ANT_DEG[uni] % 360).tolist())
ss.save(fig, OUT / "Fig1")
