# -*- coding: utf-8 -*-
"""Fig. 6 of the paper: comparison of layout selection methods (a, b) and computational time per target (c).

Data and computation (remaining 94 patients, 3868 targets):
  results/E4_K3_2026-11-20/e4_rule.csv (rule-based layouts, branch-and-bound and their times),
  results/E8_2026-11-21/e8_targets.csv (random layouts),
  results/E9_2026-11-21/e9_targets.csv (DSIA, SP-FOCO and the time of SP-FOCO),
  results/E10A_2026-11-22/e10a_targets.csv (rotated uniform array),
  results/E2b_all_2026-11-20/e2b_target_layouts.csv (time of the two-stage TBR/HTQ pipeline: pre-screening + 200 L-BFGS refinements).
Marker: mean over targets of the ratio. Line with black caps: 95% confidence interval (patient-level bootstrap, 4000 resamples, seed 1).
Thin line: 10th-90th percentile of the targets. No interval is clipped at an axis limit (the script asserts this).
Times are medians, measured with the A and B matrices ready; they do not include the field (FEM) solution.
In (c), all layout selection times are filled squares and the complete two-stage pipeline is an open diamond.
Output: Fig6.pdf, Fig6.png and Fig6_values.csv.

"""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerLine2D

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure_style as ss  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = Path(__file__).resolve().parent
FS = 8
INK, GREY = "#101010", "#6f6e69"
BLUE, PURPLE = "#2a78d6", "#6250d6"                      # colors of TBR and TBR/HTQ in Fig. 4

e4 = pd.read_csv(RES / "E4_K3_2026-11-20" / "e4_rule.csv")
e8 = pd.read_csv(RES / "E8_2026-11-21" / "e8_targets.csv")
e9 = pd.read_csv(RES / "E9_2026-11-21" / "e9_targets.csv")
key = ["pid", "tid"]
d = e4.merge(e8[key + ["A4_rand_lam", "A4_rand_reward", "A4_rand_reward_max"]], on=key).merge(
    e9[key + ["DSIA_30_lam", "DSIA_30_reward", "SPFOCO_30_lam", "SPFOCO_30_reward", "t_spfoco"]], on=key).merge(
    pd.read_csv(RES / "E10A_2026-11-22" / "e10a_targets.csv", usecols=key + ["Y1_lam", "Y1L_nom_reward"]), on=key, validate="one_to_one")
# per-target time of the two-stage TBR/HTQ pipeline: pre-screening (19,305 layouts) + L-BFGS refinement of the top 200 layouts
e2b = pd.read_csv(RES / "E2b_all_2026-11-20" / "e2b_target_layouts.csv", usecols=key + ["step", "ms", "prescreen_ms", "rank"])
e2b = e2b[e2b.step == "Y2"]
assert e2b.groupby(key)["rank"].min().eq(0).all()
e2b = e2b[e2b["rank"] < 200]                             # all layouts had been refined for the 20 verification targets; the pipeline refines only the top 200
g2 = e2b.groupby(key).agg(n=("ms", "size"), ref_ms=("ms", "sum"), pre_ms=("prescreen_ms", "first")).reset_index()
assert (g2.n == 200).all(), g2.n.value_counts().to_dict()
g2["TS_s"] = (g2.ref_ms + g2.pre_ms) / 1e3
d = d.merge(g2[key + ["TS_s"]], on=key, how="left", validate="one_to_one")
u = np.unique(e4.patient.to_numpy())
dev = set(np.random.default_rng(0).choice(u, 10, replace=False).tolist())   # same as e2b_grad.dev_patients
d = d[~d.patient.isin(dev)].reset_index(drop=True)
assert len(d) == 3868 and d.patient.nunique() == 94 and d.TS_s.notna().all(), (len(d), d.patient.nunique())

# (group, label, TBR column, TBR/HTQ column, time column, marker). "one" = 1.00 by definition; None = not computed (dash)
ROWS = [
    ("Reference layouts", "Uniform array", "Y0_lam", "Y0_reward", None, "o"),
    ("Reference layouts", "Rotated uniform array", "Y1_lam", "Y1L_nom_reward", None, "o"),
    ("Reference layouts", "Random layout", "A4_rand_lam", "A4_rand_reward", None, "o"),
    ("Reference layouts", "Best of 20 random layouts", None, "A4_rand_reward_max", None, "o"),
    ("Heuristic methods", "Target-directed arc", "ARC1_tbr", "ARC1_reward", None, "s"),
    ("Heuristic methods", "Greedy", "GR_tbr", "GR_reward", "GR_s", "s"),
    ("Heuristic methods", "Greedy + swap", "GRS_tbr", "GRS_reward", "GRS_s", "s"),
    ("Heuristic methods", "Optimized arc", "ARC24_tbr", "ARC24_reward", None, "s"),
    ("Literature methods", "DSIA", "DSIA_30_lam", "DSIA_30_reward", None, "^"),
    ("Literature methods", "SP-FOCO", "SPFOCO_30_lam", "SPFOCO_30_reward", "t_spfoco", "^"),
    ("Proposed methods", "Branch-and-bound", "one", None, "BB_s", "D"),
    ("Proposed methods", "Two-stage TBR/HTQ optimization", None, "one", "TS_s", "D"),
]
PROP = "Proposed methods"
assert np.allclose(d.BB_tbr / d.Y2_lam, 1.0, rtol=1e-9), "the branch-and-bound TBR must equal the exhaustive-enumeration TBR"


def stat(col, ref):
    """Mean, patient-level bootstrap 95% CI, and the 10th and 90th percentiles of the targets."""
    r = (d[col] / d[ref]).to_numpy()
    ok = np.isfinite(r)
    g = pd.DataFrame({"p": d.patient.to_numpy()[ok], "r": r[ok]}).groupby("p").r.agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(1)
    ix = rng.integers(0, len(g), (4000, len(g)))
    b = g[ix, 0].sum(1) / g[ix, 1].sum(1)
    return r[ok].mean(), *np.quantile(b, [0.025, 0.975]), *np.quantile(r[ok], [0.10, 0.90]), int(ok.sum())


ss.use("elsevier")
fig = plt.figure(figsize=ss.figsize("double", 98))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.8], left=0.262, right=0.985, top=0.94, bottom=0.135, wspace=0.10)
axs = [fig.add_subplot(gs[0, i]) for i in range(3)]

# row positions: a gap between groups and one row for each group heading
ypos, heads, y, last = [], [], 0.0, None
for grp, *_ in ROWS:
    if grp != last:
        y += 0.9 if last is not None else 0.0
        heads.append((y, grp)); y += 1.0; last = grp
    ypos.append(y); y += 1.0
ymax = y - 0.4
rows_csv = []

PANELS = ((axs[0], 2, "Y2_lam", "TBR relative to the TBR-optimal layout", BLUE, "TBR"),
          (axs[1], 3, "OPT_reward", "TBR/HTQ relative to the\nTBR/HTQ-optimized layout", PURPLE, "TBR/HTQ"))
for ax, which, ref, lab, col_, short in PANELS:
    S = {row[1]: stat(row[which], ref) for row in ROWS if row[which] not in (None, "one")}
    xmin = min(v[3] for v in S.values()); xmax = max(v[4] for v in S.values())
    lo_lim = np.floor((xmin - 0.02) * 20) / 20; xnum = max(xmax, 1.0) + 0.03       # number column to the right of all intervals
    for yy, row in zip(ypos, ROWS):
        c, m = row[which], row[5]
        if c is None:
            ax.text(xnum, yy, "–", color=GREY, va="center", ha="left", fontsize=FS)
            rows_csv.append([short, row[0], row[1], "not computed", "", "", "", "", ""]); continue
        if c == "one":
            ax.plot(1.0, yy, m, color=col_, ms=6.0, mec="white", mew=0.5, zorder=5)
            ax.text(xnum, yy, "1.00", color=col_, fontsize=FS, ha="left", va="center", fontweight="bold")
            rows_csv.append([short, row[0], row[1], "1.0000 (by definition)", "", "", "", "", len(d)]); continue
        mean, lo, hi, p10, p90, n = S[row[1]]
        ax.plot([p10, p90], [yy, yy], color=col_, lw=0.8, alpha=0.55, solid_capstyle="butt", zorder=2)
        ax.plot(mean, yy, m, color=col_, ms=5.6, mec="white", mew=0.5, zorder=3)
        ax.errorbar(mean, yy, xerr=[[mean - lo], [hi - mean]], fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.9, capthick=0.8, zorder=4)
        ax.text(xnum, yy, f"{mean:.2f}", color=INK, fontsize=FS, ha="left", va="center")
        rows_csv.append([short, row[0], row[1], f"{mean:.4f}", f"{lo:.4f}", f"{hi:.4f}", f"{p10:.4f}", f"{p90:.4f}", n])
        print(f"{short:8s} {row[1]:28s} {mean:.3f} [{lo:.3f}, {hi:.3f}]  p10-p90 {p10:.3f}-{p90:.3f}")
    ax.axvline(1.0, color=INK, lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.set_xlim(lo_lim, xnum + 0.115)
    assert lo_lim < xmin and xmax < xnum, "an interval is clipped at the axis limit"
    assert all(lo_lim < v[3] and v[4] < xnum + 0.115 for v in S.values())
    ax.set_xticks([t for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2) if lo_lim - 1e-9 <= t <= max(xmax, 1.0) + 1e-9])
    ax.set_xlabel(lab)
    print(f"   {short}: smallest 10th percentile {xmin:.3f}, largest 90th percentile {xmax:.3f}, axis {lo_lim:.2f} ... {xnum + 0.115:.2f}")

# ---- (c) time
ax = axs[2]
for yy, row in zip(ypos, ROWS):
    c, m = row[4], row[5]
    if c is None:
        continue
    t = float(np.nanmedian(d[c])); two = c == "TS_s"
    col_ = PURPLE if two else (BLUE if row[0] == PROP else GREY)
    ax.plot([1e-3, t], [yy, yy], color=col_, lw=0.8, alpha=0.55, zorder=2)
    ax.plot(t, yy, "D" if two else "s", color=col_, ms=6.0 if two else 5.0, mfc="white" if two else col_, mec=col_ if two else "white",
            mew=1.3 if two else 0.5, zorder=3)      # selection times: filled square; complete two-stage pipeline: open diamond
    txt = f"{t:.1f} s" if two else (f"{t:.2g} s" if t < 10 else f"{t:.0f} s")
    ax.text(t * (2.3 if two else 1.75), yy, txt, color=INK, fontsize=FS, ha="left", va="center")
    rows_csv.append(["time (median, s)", row[0], row[1], f"{t:.4f}", "", "", "", "", int(d[c].notna().sum())])
    print(f"time     {row[1]:28s} median {t:.4f} s")
ax.set_xscale("log"); ax.set_xlim(1e-3, 900); ax.set_xticks([1e-3, 1e-2, 1e-1, 1, 10, 100])
ax.set_xlabel("Median computational time\nper target (s)")
h = [Line2D([], [], marker="s", ms=5.0, mfc=GREY, mec="white", mew=0.5, ls="none", label="Layout selection"),
     Line2D([], [], marker="D", ms=5.0, mfc="white", mec=PURPLE, mew=1.3, ls="none", label="Complete two-stage\noptimization")]
ax.legend(handles=h, loc="upper right", fontsize=FS, borderpad=0.3, handletextpad=0.3, labelspacing=0.45, bbox_to_anchor=(1.0, 0.985),
          frameon=True, facecolor="white", edgecolor="none", framealpha=1.0)

for i, ax in enumerate(axs):
    ax.set_ylim(ymax, -0.6); ax.set_yticks(ypos)
    ax.set_yticklabels([r[1] for r in ROWS] if i == 0 else [])
    ax.tick_params(axis="y", length=0); ax.grid(axis="y", visible=False); ax.spines["left"].set_visible(False)
    for hy, _ in heads[1:]:
        ax.axhline(hy - 0.45, color=ss.GRID, lw=0.5)
for hy, grp in heads:                      # group headings at the left edge, bold
    axs[0].text(-0.262 / (axs[0].get_position().width) + 0.012 / axs[0].get_position().width, hy, grp, transform=axs[0].get_yaxis_transform(),
                fontsize=FS, fontweight="bold", color=INK, ha="left", va="center")
for lab_, r in zip(axs[0].get_yticklabels(), ROWS):
    lab_.set_color(INK); lab_.set_fontweight("bold" if r[0] == PROP else "normal")
# ---- statistics legend (lower left corner, below the method names)
ci = Line2D([], [], color=INK, lw=0.8, marker="|", ms=4.2, mew=0.8, label="95% confidence interval")
hs = [Line2D([], [], marker="o", ms=5.6, mfc=GREY, mec="white", mew=0.5, ls="none", label="Mean"), ci,
      Line2D([], [], color=GREY, lw=0.8, alpha=0.75, label="10th–90th percentile")]
fig.legend(handles=hs, handler_map={ci: HandlerLine2D(numpoints=2)}, loc="lower left", fontsize=FS, borderpad=0, handlelength=1.6, handletextpad=0.5,
           labelspacing=0.3, bbox_to_anchor=(0.012, 0.012))
ss.panel_labels(axs, x=0.0, y=1.01)

with open(OUT / "Fig6_values.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["panel", "group", "method", "mean", "CI_low", "CI_high", "percentile_10", "percentile_90", "n_targets"]); w.writerows(rows_csv)
    w.writerow([]); w.writerow(["source", "E4_K3_2026-11-20, E8_2026-11-21, E9_2026-11-21, E10A_2026-11-22, E2b_all_2026-11-20; remaining 94 patients"])
    w.writerow(["note", "times were measured with the A and B matrices ready and do not include the field (FEM) solution; two-stage time = pre-screening + 200 L-BFGS refinements"])
ss.save(fig, OUT / "Fig6")
