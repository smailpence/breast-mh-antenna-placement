# -*- coding: utf-8 -*-
"""E12 summary: results when skin is included in the healthy tissue, and peak SAR in the skin. Input: results/E12_SKIN_2026-12-02/e12a_targets.csv
(and e12b_targets.csv if present). Ratios are means of per-target ratios, 95 % CI by patient-level bootstrap (4000, seed 0), the rule used in the paper.

python experiments/e12_report.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "results" / "E12_SKIN_2026-12-02"
L = []


def boot(x, pat):
    x = np.asarray(x, float); upat = np.unique(pat); grp = [np.flatnonzero(pat == u) for u in upat]
    sm = np.array([x[g].sum() for g in grp]); n = np.array([len(g) for g in grp])
    b = np.random.default_rng(0).integers(0, len(upat), (4000, len(upat))); m = sm[b].sum(1) / n[b].sum(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), np.median(x)


def ratio(lab, x, pat):
    m, lo, hi, md = boot(x, pat)
    L.append(f"  {lab:62s} {m:6.3f} [{lo:.3f}, {hi:.3f}]  median {md:.3f}")


def levels(lab, d, cols):
    L.append(f"  {lab:28s} " + "  ".join(f"{c}: {d[c].mean():7.2f}" for c in cols))


a = pd.read_csv(OUT / "e12a_targets.csv"); pat = a.patient.to_numpy()
assert len(a) == 3868 and a.patient.nunique() == 94, (len(a), a.patient.nunique())
L += [f"E12 skin analysis, remaining patients: {len(a)} targets, {a.patient.nunique()} patients.",
      "H = breast - target - 3 mm margin - skin (paper). H_s = breast - target - 3 mm margin (skin included). The suffix '_s' marks values computed with H_s.",
      "Skin metrics are relative to the mean SAR in the target: skin_peak is the peak, skin_top1 the mean of the hottest 1 %. margin_peak: peak in the 3 mm margin.", ""]

L.append("1. Solutions from the paper taken as they are, scored with skin INCLUDED (no re-optimization)")
L.append(" Levels (mean over targets):")
for s, lab in (("Y0", "TBR solution, fixed uniform"), ("Y1", "TBR solution, rotated array"), ("Y2", "TBR solution, TBR-optimal")):
    levels(lab, a, [f"{s}_tbr", f"{s}_tbr_s"])
for s, lab in (("Y0L", "TBR/HTQ, fixed uniform"), ("Y1L", "TBR/HTQ, rotated array"), ("Y2L", "TBR/HTQ, optimized")):
    levels(lab, a, [f"{s}_htq", f"{s}_htq_s", f"{s}_reward", f"{s}_reward_s"])
L.append(" Ratios (proposed / reference):")
ratio("TBR, definition in the paper (Y2/Y0)", a.Y2_tbr / a.Y0_tbr, pat)
ratio("TBR, skin included (Y2/Y0)", a.Y2_tbr_s / a.Y0_tbr_s, pat)
ratio("TBR, skin included (Y2/Y1)", a.Y2_tbr_s / a.Y1_tbr_s, pat)
ratio("HTQ, definition in the paper (Y2L/Y0L)", a.Y2L_htq / a.Y0L_htq, pat)
ratio("HTQ, skin included (Y2L/Y0L)", a.Y2L_htq_s / a.Y0L_htq_s, pat)
ratio("TBR/HTQ, definition in the paper (Y2L/Y0L)", a.Y2L_reward / a.Y0L_reward, pat)
ratio("TBR/HTQ, skin included (Y2L/Y0L)", a.Y2L_reward_s / a.Y0L_reward_s, pat)
ratio("TBR/HTQ, skin included (Y2L/Y1L)", a.Y2L_reward_s / a.Y1L_reward_s, pat)
L.append(f"  fraction of targets where the optimized layout is worse than the uniform array in TBR/HTQ with skin included: {np.mean(a.Y2L_reward_s < a.Y0L_reward_s):.1%}; "
         f"worse than the rotated array: {np.mean(a.Y2L_reward_s < a.Y1L_reward_s):.1%}")
L.append(f"  fraction of targets where the TBR-optimal layout is worse than the uniform array in TBR with skin included: {np.mean(a.Y2_tbr_s < a.Y0_tbr_s):.1%}")
L.append("")

L.append("2. SAR in the skin and in the margin (TBR/HTQ solutions, excitations from the paper)")
for s, lab in (("Y0L", "uniform"), ("Y1L", "rotated array"), ("Y2L", "optimized")):
    L.append(f"  {lab:14s} skin_peak mean {a[f'{s}_skin_peak'].mean():6.2f} median {a[f'{s}_skin_peak'].median():6.2f} | skin_top1 mean {a[f'{s}_skin_top1'].mean():6.2f} | "
             f"skin_mean {a[f'{s}_skin_mean'].mean():5.2f} | margin_peak mean {a[f'{s}_margin_peak'].mean():5.2f} | fraction of the hottest 1 % of H_s in the skin {a[f'{s}_hot_in_skin'].mean():.2f} | "
             f"non-target peak in the skin {a[f'{s}_peak_in_skin'].mean():.1%}")
ratio("skin peak SAR / target mean SAR, optimized / uniform (Y2L/Y0L)", a.Y2L_skin_peak / a.Y0L_skin_peak, pat)
ratio("skin peak SAR / target mean SAR, optimized / rotated array (Y2L/Y1L)", a.Y2L_skin_peak / a.Y1L_skin_peak, pat)
ratio("skin hottest 1 % SAR, optimized / uniform (Y2L/Y0L)", a.Y2L_skin_top1 / a.Y0L_skin_top1, pat)
ratio("margin peak SAR, optimized / uniform (Y2L/Y0L)", a.Y2L_margin_peak / a.Y0L_margin_peak, pat)
L.append(f"  fraction of targets where the peak SAR in the skin (relative to the target mean) is HIGHER than with the uniform array: {np.mean(a.Y2L_skin_peak > a.Y0L_skin_peak):.1%}; "
         f"higher than with the rotated array: {np.mean(a.Y2L_skin_peak > a.Y1L_skin_peak):.1%}")
for s, lab in (("Y0", "uniform"), ("Y2", "TBR-optimal")):
    L.append(f"  TBR solution, {lab:13s} skin_peak mean {a[f'{s}_skin_peak'].mean():6.2f} median {a[f'{s}_skin_peak'].median():6.2f} | non-target peak in the skin {a[f'{s}_peak_in_skin'].mean():.1%}")
ratio("skin peak SAR, TBR-optimal / uniform (Y2/Y0)", a.Y2_skin_peak / a.Y0_skin_peak, pat)
L.append(" By distance group (TBR/HTQ solutions): skin peak ratio Y2L/Y0L and TBR/HTQ ratio with skin included Y2L/Y0L")
for lo_, hi_, g in ((0, 15, "central (<15 mm)"), (15, 30, "middle (15-30 mm)"), (30, 100, "peripheral (>30 mm)")):
    s_ = (a.dist >= lo_) & (a.dist < hi_)
    m1 = boot((a.Y2L_skin_peak / a.Y0L_skin_peak)[s_], pat[s_]); m2 = boot((a.Y2L_reward_s / a.Y0L_reward_s)[s_], pat[s_])
    m3 = boot((a.Y2L_reward / a.Y0L_reward)[s_], pat[s_])
    L.append(f"  {g:18s} n={int(s_.sum()):4d}  skin peak {m1[0]:.3f} [{m1[1]:.3f}, {m1[2]:.3f}]  TBR/HTQ skin included {m2[0]:.3f} [{m2[1]:.3f}, {m2[2]:.3f}]  paper definition {m3[0]:.3f}")
L.append("")

L.append("3. Re-optimization WITH skin counted: TBR (exhaustive enumeration instead of branch-and-bound, with B_s)")
ratio("TBR skin included, re-optimized (Y2s/Y0s)", a.Y2s_tbr_s / a.Y0s_tbr_s, pat)
ratio("TBR skin included, re-optimized (Y2s/Y1s)", a.Y2s_tbr_s / a.Y1s_tbr_s, pat)
ratio("TBR skin included: optimized for skin / layout from the paper (Y2s/Y2)", a.Y2s_tbr_s / a.Y2_tbr_s, pat)
ratio("TBR paper definition: optimized for skin / from the paper (Y2s/Y2)", a.Y2s_tbr / a.Y2_tbr, pat)
ratio("skin peak SAR, optimized for skin / uniform (Y2s/Y0s)", a.Y2s_skin_peak / a.Y0s_skin_peak, pat)
L.append(f"  fraction of targets where the TBR-optimal layout stays the same when skin is counted: {a.Y2s_same.mean():.1%}")
L.append("")

pb = OUT / "e12b_targets.csv"
if pb.exists():
    b = pd.read_csv(pb); b = b.merge(a[["pid", "tid", "Y0L_reward_s", "Y2L_reward_s", "Y2L_skin_peak", "Y2L_htq_s", "Y2L_tbr_s", "Y0L_htq_s",
                                         "Y0L_reward", "Y2L_reward", "Y0L_skin_peak"]], on=["pid", "tid"])
    pb_ = b.patient.to_numpy()
    L.append(f"4. Re-optimization WITH skin counted: TBR/HTQ (two-stage method, top 200 layouts), {len(b)} targets")
    for s, lab in (("Y0Ls", "uniform"), ("Y1Ls", "rotated array"), ("Y2Ls", "optimized")):
        levels(lab, b, [f"{s}_tbr_s", f"{s}_htq_s", f"{s}_reward_s", f"{s}_skin_peak"])
    ratio("TBR/HTQ skin included (Y2Ls/Y0Ls)", b.Y2Ls_reward_s / b.Y0Ls_reward_s, pb_)
    ratio("TBR/HTQ skin included (Y2Ls/Y1Ls)", b.Y2Ls_reward_s / b.Y1Ls_reward_s, pb_)
    ratio("HTQ skin included (Y2Ls/Y0Ls)", b.Y2Ls_htq_s / b.Y0Ls_htq_s, pb_)
    ratio("TBR skin included, in this solution (Y2Ls/Y0Ls)", b.Y2Ls_tbr_s / b.Y0Ls_tbr_s, pb_)
    ratio("skin peak SAR (Y2Ls/Y0Ls)", b.Y2Ls_skin_peak / b.Y0Ls_skin_peak, pb_)
    ratio("TBR/HTQ skin included: optimized for skin / solution from the paper (Y2Ls/Y2L)", b.Y2Ls_reward_s / b.Y2L_reward_s, pb_)
    L.append(f"  fraction of targets where the TBR/HTQ layout stays the same when skin is counted: {b.Y2Ls_same.mean():.1%}; "
             f"fraction where the optimized layout is worse than the uniform array: {np.mean(b.Y2Ls_reward_s < b.Y0Ls_reward_s):.1%}")
    ratio("TBR/HTQ paper definition: optimized for skin / solution from the paper (Y2Ls/Y2L)", b.Y2Ls_reward / b.Y2L_reward, pb_)
    ratio("TBR/HTQ paper definition, solution optimized for skin (Y2Ls/Y0Ls)", b.Y2Ls_reward / b.Y0Ls_reward, pb_)
    L.append(f"  fraction of targets where the skin peak SAR with the layout optimized for skin is HIGHER than with the uniform array (excitation optimized for skin): "
             f"{np.mean(b.Y2Ls_skin_peak > b.Y0Ls_skin_peak):.1%}; higher than with the uniform-array solution from the paper: {np.mean(b.Y2Ls_skin_peak > b.Y0L_skin_peak):.1%}")
    L.append(" By distance group: TBR/HTQ skin included Y2Ls/Y0Ls, skin peak Y2Ls/Y0Ls, paper Y2L/Y0L")
    for lo_, hi_, g in ((0, 15, "central (<15 mm)"), (15, 30, "middle (15-30 mm)"), (30, 100, "peripheral (>30 mm)")):
        s_ = ((b.dist >= lo_) & (b.dist < hi_)).to_numpy()
        m1 = boot((b.Y2Ls_reward_s / b.Y0Ls_reward_s)[s_], pb_[s_]); m2 = boot((b.Y2Ls_skin_peak / b.Y0Ls_skin_peak)[s_], pb_[s_])
        m3 = boot((b.Y2L_reward / b.Y0L_reward)[s_], pb_[s_])
        L.append(f"  {g:18s} n={int(s_.sum()):4d}  TBR/HTQ skin included {m1[0]:.3f} [{m1[1]:.3f}, {m1[2]:.3f}]  skin peak {m2[0]:.3f} [{m2[1]:.3f}, {m2[2]:.3f}]  paper {m3[0]:.3f}")
    L.append(f"  time: median per target {b.time_s.median():.1f} s")
txt = "\n".join(L); print(txt)
(OUT / "e12_summary.txt").write_text(txt + "\n", encoding="utf-8")
