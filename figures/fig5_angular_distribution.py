# -*- coding: utf-8 -*-
"""Fig. 5 of the paper: angular distribution of the antennas selected by TBR/HTQ, relative to the target direction.

Data and computation: results/E2c_2026-11-20/e2c_targets.csv (Y2_subset, cx, cy, dist), remaining 94 patients, 3868 targets.
Angle relative to the target direction = antenna angle - azimuth of the target, in [-180, 180). 24 bins of 15 degrees, centered at multiples of 15.
Bar = probability that the candidate position in that bin is selected (frequency over targets). No smoothing or interpolation.
Groups: d < 15, 15 <= d < 30, d >= 30 mm. No target lies exactly at 15 or 30 mm (the script checks this),
so the panel titles "15 <= d <= 30" and "d > 30" give the same sets.
Output: Fig5.pdf, Fig5.png and Fig5_values.csv.

"""
import csv
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.stdout.reconfigure(encoding="utf-8")
from common import ss, OUT, RES, C, FS, remaining, ANT_DEG   # noqa: E402

INK, MUTED, DASH = "#101010", "#52514e", (0, (4, 3))
BLUE = C["selected"]                                     # blue of the selected layout in Figs. 2 and 3
RMAX, RTICKS = 0.70, (0.2, 0.4, 0.6)                     # same in the three panels (0.70: the 0.6 label fits outside its ring)
ss.use("elsevier")
e2 = remaining(pd.read_csv(RES / "E2c_2026-11-20" / "e2c_targets.csv"))
azimuth = np.degrees(np.arctan2(e2.cy.to_numpy(), e2.cx.to_numpy()))
dist = e2.dist.to_numpy()
assert not np.any(np.isclose(dist, 15.0)) and not np.any(np.isclose(dist, 30.0)), "a target lies on a group boundary; the inequalities in the panel titles need review"
sub = np.array([list(map(int, s.split())) for s in e2.Y2_subset])
rel = (ANT_DEG[sub] - azimuth[:, None] + 180) % 360 - 180                  # angle relative to the target direction, [-180, 180)
binc = np.arange(-180, 180, 15)                                       # 24 bins, centered at multiples of 15
GROUPS = (((0, 15), "Central targets", r"$d$ < 15 mm"), ((15, 30), "Intermediate targets", r"15 $\leq$ $d$ $\leq$ 30 mm"),
          ((30, 100), "Peripheral targets", r"$d$ > 30 mm"))
rows = []

fig, axs = plt.subplots(1, 3, figsize=ss.figsize("double", 84), subplot_kw=dict(projection="polar"),
                        gridspec_kw=dict(left=0.045, right=0.965, top=0.775, bottom=0.165, wspace=0.30))
for ax, ((lo, hi), name, rng_txt) in zip(axs, GROUPS):
    s = (dist >= lo) & (dist < hi); n = int(s.sum())
    idx = np.floor((rel[s] + 187.5) / 15).astype(int) % 24
    occ = np.bincount(idx.ravel(), minlength=24) / n                  # probability that the position in the bin is selected
    assert abs(occ.sum() - 8) < 1e-9 and occ.max() < RMAX
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)       # 0 degrees at the top, angle increases clockwise
    ax.bar(np.deg2rad(binc), occ, width=np.deg2rad(13.0), color=BLUE, lw=0, zorder=3)
    th = np.linspace(0, 2 * np.pi, 361); ax.plot(th, np.full_like(th, 8 / 24), color=INK, lw=1.1, ls=DASH, zorder=4)
    ax.set_ylim(0, RMAX); ax.set_yticks(RTICKS); ax.set_yticklabels([])
    for rv in RTICKS:                                                 # radius labels, just outside the ring, along the 180-degree direction
        ax.text(np.pi, rv + 0.012, f"{rv:g}", fontsize=FS, color=MUTED, ha="center", va="top", zorder=6,
                bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.9 if rv < 0.5 else 0.0))   # the outermost box is transparent: it does not cut the outer circle
    ax.set_xticks(np.deg2rad([0, 45, 90, 135, 180, 225, 270, 315]))
    ax.set_xticklabels(["", "45°", "90°", "135°", "180°", "−135°", "−90°", "−45°"], fontsize=FS, color=MUTED)
    ax.tick_params(axis="x", pad=1); ax.grid(True, color="#d8d7cf", lw=0.5); ax.spines["polar"].set_color("#b9b8b0"); ax.spines["polar"].set_linewidth(0.7)
    ax.annotate("", xy=(0, RMAX + 0.085), xytext=(0, RMAX + 0.005), annotation_clip=False, zorder=7,
                arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.32", lw=0.8, color=INK, shrinkA=0, shrinkB=0))
    ax.text(0, RMAX + 0.105, "Target direction\n0°", fontsize=FS, color=INK, ha="center", va="bottom", linespacing=1.15, clip_on=False)
    ax.text(0.5, 1.345, name, transform=ax.transAxes, fontsize=FS, fontweight="bold", color=INK, ha="center", va="bottom")
    ax.text(0.5, 1.275, f"{rng_txt}, $n$ = {n}", transform=ax.transAxes, fontsize=FS, color=INK, ha="center", va="bottom")
    near = occ[np.abs(binc) < 90].sum(); far = occ[np.abs(binc) >= 135].mean()
    print(f"{name}: n = {n}; mean number of antennas on the target side (|angle| < 90°) {near:.2f} / 8; mean probability on the opposite side (|angle| ≥ 135°) {far:.2f}; "
          f"maximum probability {occ.max():.3f}")
    for c_, o_ in zip(binc, occ):
        rows.append([name, lo, hi, n, int(c_), f"{o_:.5f}"])
    rows.append([name, lo, hi, n, "summary: |angle| < 90 antenna count", f"{near:.4f}"]); rows.append([name, lo, hi, n, "summary: |angle| >= 135 mean probability", f"{far:.4f}"])

h = [Patch(fc=BLUE, ec="none", label="Probability that a candidate position is selected (15° bins)"),
     Line2D([], [], color=INK, lw=1.1, ls=DASH, label="Uniform selection probability (0.33)")]
fig.legend(handles=h, loc="lower center", ncol=2, fontsize=FS, handlelength=2.2, handletextpad=0.6, columnspacing=2.4, borderpad=0, bbox_to_anchor=(0.505, 0.012))
ss.panel_labels(axs, x=-0.12, y=1.325)

with open(OUT / "Fig5_values.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["group", "distance_lower_mm", "distance_upper_mm", "n_targets", "bin_center_deg (0 = target direction, positive clockwise)", "selection_probability"])
    w.writerows(rows); w.writerow([])
    w.writerow(["uniform probability (dashed circle)", f"{8 / 24:.5f}"]); w.writerow(["radial axis", f"0-{RMAX}", "ticks", " ".join(map(str, RTICKS))])
    w.writerow(["source", "results/E2c_2026-11-20/e2c_targets.csv; remaining 94 patients, 3868 targets"])
ss.save(fig, OUT / "Fig5")
