# -*- coding: utf-8 -*-
"""Fig. 7 of the paper: robustness to excitation error (a) and to antenna displacement (b).

Data and computation (remaining 94 patients, 3868 targets; confidence intervals from common.boot: patient-level bootstrap, 4000 resamples, seed 1):
  (a) results/E10A_2026-11-22/e10a_targets.csv. 50 error draws per target. Ratio = TBR of the layout / TBR of the uniform array
      at the same error level. Y2: TBR-optimal layout (spacing of at least 30 degrees). Y3: unconstrained 8 antennas. Y4: all 24 antennas.
      "nominal": layout selected with the error-free criterion and eigenvector excitation. "error-aware": criterion with diagonal loading
      for ±10%/±10° (r10); for the unconstrained layout the layout is also reselected with this criterion (Y3_r10), not only the excitation.
  (b) results/E8_2026-11-21/e8_targets.csv. One antenna displaced by one candidate position (15 degrees), 16 displacements.
      Ratio = TBR/HTQ after the displacement / TBR/HTQ without displacement. Mean and worst displacement, with the excitation kept
      or re-optimized.
Output: Fig7.pdf, Fig7.png and Fig7_values.csv.

"""
import csv
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerLine2D

sys.stdout.reconfigure(encoding="utf-8")
from common import ss, OUT, RES, C, MK, FS, remaining, boot   # noqa: E402

INK, DASH = "#101010", (0, (4, 3))
COL = {"selected": C["selected"], "unconstrained": C["unconstrained"], "full": "#b03a8c", "uniform": C["uniform"]}
# full: purple (#6250d6) is the color of the TBR/HTQ metric in Figs. 4 and 6, so the full 24-antenna array gets a different color to avoid confusion
ss.use("elsevier")
e5 = remaining(pd.read_csv(RES / "E10A_2026-11-22" / "e10a_targets.csv"))
e8 = remaining(pd.read_csv(RES / "E8_2026-11-21" / "e8_targets.csv"))
rows_csv = []

fig, (a, b) = plt.subplots(1, 2, figsize=ss.figsize("double", 80), gridspec_kw=dict(width_ratios=[1, 0.92], left=0.07, right=0.985,
                                                                                   top=0.905, bottom=0.165, wspace=0.66))
# ---------------------------------------------------------------- (a) excitation error
lev = ["nom", "a5_p5", "a10_p10"]; levlab = ["No error", "±5%, ±5°", "±10%, ±10°"]; xs = np.arange(3)
LINES = (("Y4", "full", False, "Full 24-antenna array, nominal", 0.0), ("Y3", "unconstrained", False, "Unconstrained layout, nominal", 0.0),
         ("Y4_r10", "full", True, "Full 24-antenna array, error-aware", 0.03), ("Y3_r10", "unconstrained", True, "Unconstrained layout, error-aware", -0.03),
         ("Y2", "selected", True, "TBR-optimal layout", 0.03))
ymin, ymax = np.inf, -np.inf
for step, key, solid, name, dy in LINES:
    m, lo, hi = [], [], []
    for l, ll in zip(lev, levlab):
        r = boot(e5[f"{step}_{l}_tbr"] / e5[f"Y0_{l}_tbr"], e5.patient); m.append(r[0]); lo.append(r[1]); hi.append(r[2])
        rows_csv.append(["a", name, ll, f"{r[0]:.4f}", f"{r[1]:.4f}", f"{r[2]:.4f}"])
    ymin, ymax = min(ymin, min(lo)), max(ymax, max(hi))
    a.fill_between(xs, lo, hi, color=COL[key], alpha=0.16 if solid else 0.09, lw=0)
    a.plot(xs, m, ls="-" if solid else DASH, marker=MK[key], color=COL[key], ms=5.2, mfc=COL[key] if solid else "white", mec="white" if solid else COL[key],
           mew=0.6 if solid else 1.1, lw=1.4, zorder=3 if solid else 2)
    a.text(xs[-1] + 0.08, m[-1] + dy, f"{m[-1]:.2f}", color=COL[key], fontsize=FS, va="center", ha="left", fontweight="bold")
    print(f"(a) {name}: " + ", ".join(f"{l} {v:.3f} [{a_:.3f}, {b_:.3f}]" for l, v, a_, b_ in zip(lev, m, lo, hi)))
a.axhline(1, color=INK, lw=0.7, ls=DASH, zorder=1)
a.set_xticks(xs); a.set_xticklabels(levlab); a.set_xlim(-0.3, 2.42); a.set_ylim(0.0, 2.62)
assert a.get_ylim()[0] < ymin and ymax < a.get_ylim()[1], "a confidence band lies outside the axis"
a.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
a.set_xlabel("Excitation error (amplitude, phase)"); a.set_ylabel("TBR relative to the uniform array"); a.grid(axis="x", visible=False)


def handle(key, solid, label):
    return Line2D([], [], marker=MK[key], color=COL[key], ms=5.2, mfc=COL[key] if solid else "white", mec="white" if solid else COL[key],
                  mew=0.6 if solid else 1.1, lw=1.4, ls="-" if solid else DASH, label=label)


h = [handle("selected", True, "TBR-optimal layout"), handle("unconstrained", True, "Unconstrained layout, error-aware"),
     handle("unconstrained", False, "Unconstrained layout, nominal"), handle("full", True, "Full 24-antenna array, error-aware"),
     handle("full", False, "Full 24-antenna array, nominal")]
a.legend(handles=h, loc="lower left", fontsize=FS, borderpad=0.3, handlelength=2.7, labelspacing=0.22, bbox_to_anchor=(0.0, 0.0),
         frameon=True, framealpha=1.0, facecolor="white", edgecolor="none")

# ---------------------------------------------------------------- (b) antenna displacement
ROWS = [("Mean over displacements,\noriginal excitation", "fix_mean"), ("Mean over displacements,\nre-optimized excitation", "reopt_mean"),
        ("Worst displacement,\noriginal excitation", "fix_min"), ("Worst displacement,\nre-optimized excitation", "reopt_min")]
NAMES = {"uniform": "Uniform array", "selected": "TBR/HTQ-optimized layout"}
xlo, xhi = np.inf, -np.inf
for j, (lab, col) in enumerate(ROWS):
    for step, key, dy in (("Y0", "uniform", -0.16), ("Y2", "selected", 0.16)):
        m, lo, hi = boot(e8[f"A2_{step}_{col}"] / e8[f"A2_{step}_nom_reward"], e8.patient)
        xlo, xhi = min(xlo, lo), max(xhi, hi)
        b.plot(m, j + dy, MK[key], color=COL[key], ms=5.6, mec="white", mew=0.5, zorder=3)
        b.errorbar(m, j + dy, xerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.9, capthick=0.8, zorder=4)
        left = m > 0.85                                               # for values close to the line at 1 the number is placed on the left
        b.text(lo - 0.022 if left else hi + 0.022, j + dy, f"{m:.2f}", color=COL[key] if key == "selected" else INK, fontsize=FS, va="center",
               ha="right" if left else "left")
        rows_csv.append(["b", NAMES[key], lab.replace("\n", " "), f"{m:.4f}", f"{lo:.4f}", f"{hi:.4f}"])
        print(f"(b) {lab.replace(chr(10), ' ')} | {NAMES[key]}: {m:.3f} [{lo:.3f}, {hi:.3f}]")
b.axvline(1, color=INK, lw=0.7, ls=DASH, zorder=1)
b.set_yticks(range(len(ROWS))); b.set_yticklabels([r[0] for r in ROWS]); b.set_ylim(len(ROWS) - 0.5, -0.5)
b.set_xlim(0.38, 1.06); b.set_xticks([0.4, 0.6, 0.8, 1.0]); b.set_xlabel("TBR/HTQ relative to the undisplaced layout")
assert b.get_xlim()[0] < xlo and xhi < b.get_xlim()[1], "a confidence interval lies outside the axis"
b.grid(axis="y", visible=False); b.tick_params(axis="y", length=0)
ci = Line2D([], [], color=INK, lw=0.8, marker="|", ms=4.2, mew=0.8, label="95% confidence interval")
h = [Line2D([], [], marker=MK["uniform"], color=COL["uniform"], ms=5.6, mec="white", mew=0.5, lw=0, label=NAMES["uniform"]),
     Line2D([], [], marker=MK["selected"], color=COL["selected"], ms=5.6, mec="white", mew=0.5, lw=0, label=NAMES["selected"])]
leg = b.legend(handles=h, loc="lower right", ncol=2, fontsize=FS, borderpad=0, handletextpad=0.2, columnspacing=1.4, bbox_to_anchor=(1.0, 1.005))
b.add_artist(leg)
b.legend(handles=[ci], handler_map={ci: HandlerLine2D(numpoints=2)}, loc="center left", fontsize=FS, borderpad=0.2, handlelength=1.6, handletextpad=0.5,
         bbox_to_anchor=(0.03, 0.75), frameon=False)     # the left of the first two rows is empty: confidence interval marker (covers no data)
ss.panel_labels([a], x=-0.13, y=1.03); ss.panel_labels([b], labels="b", x=-0.64, y=1.03)

with open(OUT / "Fig7_values.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["panel", "layout", "condition", "mean", "CI_low", "CI_high"]); w.writerows(rows_csv)
    w.writerow([]); w.writerow(["source", "(a) results/E10A_2026-11-22/e10a_targets.csv; (b) results/E8_2026-11-21/e8_targets.csv; remaining 94 patients, 3868 targets"])
    w.writerow(["note", "(a) error-aware = criterion with diagonal loading for ±10%/±10°; for the unconstrained layout the layout was also reselected (Y3_r10)"])
ss.save(fig, OUT / "Fig7")
