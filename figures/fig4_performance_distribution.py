# -*- coding: utf-8 -*-
"""Fig. 4 of the paper: distribution of the gain over the uniform array (a) and gain by target position (b).

Data and computation (remaining 94 patients, 3868 targets):
  TBR: results/E4_K3_2026-11-20/e4_rule.csv (eigenvector, exact). HTQ and TBR/HTQ: results/E2c_2026-11-20/e2c_targets.csv (L-BFGS).
  Confidence intervals: patient-level bootstrap (common.boot, 4000 resamples, seed 1). Violin: log ratio, between the 0.5th and 99.5th percentiles.
(a) Violins of the TBR, HTQ and TBR/HTQ ratios to the uniform array over targets, patient means as dots, median and interquartile range.
    The mean and its confidence interval are not written on the figure (they are in Table 2). The axis labels carry the color of the metric.
(b) Mean ratio by distance of the target from the breast center, with horizontal guide lines only.
Output: Fig4.pdf, Fig4.png and Fig4_values.csv.

"""
import csv
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.stdout.reconfigure(encoding="utf-8")
from common import ss, OUT, RES, C, FS, remaining, boot   # noqa: E402

INK, MUTED, DASH = "#101010", "#52514e", (0, (4, 3))
COLS = {"TBR": C["selected"], "HTQ": "#1baf7a", "TBR/HTQ": "#6250d6"}
ss.use("elsevier")
e4 = remaining(pd.read_csv(RES / "E4_K3_2026-11-20" / "e4_rule.csv"))
e2 = remaining(pd.read_csv(RES / "E2c_2026-11-20" / "e2c_targets.csv"))
e4 = e2[["pid", "tid"]].merge(e4, on=["pid", "tid"], how="left", validate="one_to_one")     # same row order as e2
assert (e4.pid.to_numpy() == e2.pid.to_numpy()).all() and (e4.tid.to_numpy() == e2.tid.to_numpy()).all() and e4.Y2_lam.notna().all()
pat = e2.patient.to_numpy(); dist = e2.dist.to_numpy()
G = {"TBR": (e4.Y2_lam / e4.Y0_lam).to_numpy(), "HTQ": (e2.Y2_htq / e2.Y0_htq).to_numpy(), "TBR/HTQ": (e2.Y2_reward / e2.Y0_reward).to_numpy()}
rows_a, rows_b = [], []

fig, (a, b) = plt.subplots(1, 2, figsize=ss.figsize("double", 72), gridspec_kw=dict(width_ratios=[1, 1.05], left=0.075, right=0.985,
                                                                                   top=0.93, bottom=0.17, wspace=0.24))
# ---------------------------------------------------------------- (a) distributions
rng = np.random.default_rng(3)                                               # horizontal jitter of the patient means
XM = 0.31                                                                    # horizontal offset of the median and interquartile range
for i, (k, v) in enumerate(G.items()):
    lv = np.log(v); lo, hi = np.quantile(lv, [0.005, 0.995])
    vp = a.violinplot(lv[(lv >= lo) & (lv <= hi)], positions=[i], widths=0.82, showextrema=False)
    for body in vp["bodies"]:
        body.set_facecolor(COLS[k]); body.set_alpha(0.20); body.set_edgecolor(COLS[k]); body.set_linewidth(0.8)
    pm = pd.Series(v).groupby(pat).mean().to_numpy()                         # patient means
    a.plot(i + rng.uniform(-0.13, 0.13, len(pm)), np.log(pm), "o", ms=2.7, mfc=COLS[k], mec="white", mew=0.35, zorder=3)
    q1, md, q3 = np.quantile(v, [0.25, 0.5, 0.75]); m, lo_, hi_ = boot(v, pat)
    a.plot([i + XM, i + XM], np.log([q1, q3]), color=INK, lw=2.4, solid_capstyle="butt", zorder=4)
    a.plot(i + XM, np.log(md), "o", ms=4.0, mfc="white", mec=INK, mew=0.9, zorder=5)
    rows_a.append([k, len(v), len(pm), f"{m:.4f}", f"{lo_:.4f}", f"{hi_:.4f}", f"{md:.4f}", f"{q1:.4f}", f"{q3:.4f}", f"{pm.min():.4f}", f"{pm.max():.4f}",
                   f"{np.exp(lo):.4f}", f"{np.exp(hi):.4f}"])
    print(f"(a) {k}: mean {m:.3f} [{lo_:.3f}, {hi_:.3f}], median {md:.3f}, quartiles {q1:.3f}-{q3:.3f}, patient means {pm.min():.2f}-{pm.max():.2f}")
a.axhline(0, color=INK, lw=0.7, ls=DASH, zorder=1)
ticks = [0.5, 1, 2, 4, 8]
a.set_yticks(np.log(ticks)); a.set_yticklabels([f"{t:g}" for t in ticks]); a.set_ylim(np.log(0.38), np.log(9.2))
a.set_xticks(range(3)); a.set_xticklabels(list(G)); a.set_xlim(-0.6, 2.65)
for lab, k in zip(a.get_xticklabels(), G):
    lab.set_color(COLS[k]); lab.set_fontweight("bold")
a.set_ylabel("Ratio to the uniform array"); a.grid(axis="x", visible=False)
a.text(-0.56, np.log(0.96), "no change", ha="left", va="top", fontsize=FS, color=MUTED)
h = [Patch(fc="#8a8880", ec="#8a8880", alpha=0.35, lw=0.8, label="Distribution over targets"),
     Line2D([], [], marker="o", ms=2.7, mfc="#6f6e69", mec="white", mew=0.35, ls="none", label="Patient mean"),
     Line2D([], [], color=INK, lw=2.4, marker="o", ms=4.0, mfc="white", mec=INK, mew=0.9, solid_capstyle="butt", label="Median and interquartile range")]
a.legend(handles=h, loc="upper left", fontsize=FS, borderpad=0.2, handlelength=1.5, handletextpad=0.5, labelspacing=0.3, bbox_to_anchor=(0.0, 1.02),
         frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)      # white background: the grid line does not cut the text

# ---------------------------------------------------------------- (b) by target position
edges = np.array([0, 5, 10, 15, 20, 25, 30, 35, 45])
for k, mk in (("TBR/HTQ", "o"), ("TBR", "s")):
    m, lo_, hi_, xm = [], [], [], []
    for l, hgh in zip(edges[:-1], edges[1:]):
        s = (dist >= l) & (dist < hgh)
        r = boot(G[k][s], pat[s]); m.append(r[0]); lo_.append(r[1]); hi_.append(r[2]); xm.append(dist[s].mean())
        rows_b.append([k, l, hgh, int(s.sum()), f"{dist[s].mean():.3f}", f"{r[0]:.4f}", f"{r[1]:.4f}", f"{r[2]:.4f}"])
    b.fill_between(xm, lo_, hi_, color=COLS[k], alpha=0.18, lw=0)
    b.plot(xm, m, "-", marker=mk, color=COLS[k], ms=4.4, mec="white", mew=0.5, lw=1.4)
    b.text(xm[-1] + 0.9, m[-1], k, color=COLS[k], fontsize=FS, va="center", ha="left", fontweight="bold")
    print(f"(b) {k}: " + ", ".join(f"{l}-{hgh} mm {v_:.2f}" for l, hgh, v_ in zip(edges[:-1], edges[1:], m)))
b.axhline(1, color=INK, lw=0.7, ls=DASH, zorder=1)
b.set_xlim(0, 51); b.set_ylim(0.9, 3.0); b.set_yticks([1.0, 1.5, 2.0, 2.5, 3.0]); b.set_xticks([0, 10, 20, 30, 40])
b.set_xlabel("Distance of the target from the breast center (mm)"); b.set_ylabel("Ratio to the uniform array"); b.grid(axis="x", visible=False)
ss.panel_labels([a, b], x=-0.16, y=1.01)

with open(OUT / "Fig4_values.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["panel a", "n_targets", "n_patients", "mean", "CI_low", "CI_high", "median", "quartile_1", "quartile_3", "patient_mean_min", "patient_mean_max",
                "violin_lower_limit", "violin_upper_limit"])
    w.writerows(rows_a); w.writerow([])
    w.writerow(["panel b", "bin_lower_mm", "bin_upper_mm", "n_targets", "mean_distance_mm", "mean", "CI_low", "CI_high"]); w.writerows(rows_b)
    w.writerow([]); w.writerow(["source", "results/E4_K3_2026-11-20/e4_rule.csv; results/E2c_2026-11-20/e2c_targets.csv; remaining 94 patients"])
ss.save(fig, OUT / "Fig4")
