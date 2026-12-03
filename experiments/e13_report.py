# -*- coding: utf-8 -*-
"""E13 summary (all cells of Table 2). Input: results/E13_TABLE2_2026-12-02/e13_targets.csv.

Ratios are means of per-target ratios, 95 % CI by patient-level bootstrap (4000, seed 0), the rule used in the paper (e10_statistics.ratio).
For TC25 and TC50 the difference in percentage points is used instead of a ratio. Patient-weighted mean: first the mean within each patient, then the mean over the 94 patients;
the CI is a bootstrap of the patient means (4000, seed 0).

python experiments/e13_report.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "results" / "E13_TABLE2_2026-12-02"
d = pd.read_csv(OUT / "e13_targets.csv"); pat = d.patient.to_numpy()
assert len(d) == 3868 and d.patient.nunique() == 94
upat = np.unique(pat); grp = [np.flatnonzero(pat == u) for u in upat]; n = np.array([len(g) for g in grp])
B = np.random.default_rng(0).integers(0, len(upat), (4000, len(upat)))
L = []


def tw(x):
    """Target-weighted mean and the bootstrap CI used in the paper."""
    x = np.asarray(x, float); sm = np.array([x[g].sum() for g in grp]); m = sm[B].sum(1) / n[B].sum(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), np.median(x)


def pw(x):
    """Patient-weighted mean and the bootstrap CI of the patient means."""
    x = np.asarray(x, float); pm = np.array([x[g].mean() for g in grp]); m = pm[B].mean(1)
    return pm.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), np.median(pm)


def line(lab, r, fmt="{:.3f}"):
    L.append(f"  {lab:58s} " + fmt.format(r[0]) + " [" + fmt.format(r[1]) + ", " + fmt.format(r[2]) + "]  median " + fmt.format(r[3]))


SOL = {"TBR": ("Y0", "Y1", "Y2"), "TBR/HTQ": ("Y0L", "Y1L", "Y2L")}
MET = (("TBR", "tbr", 1), ("HTQ", "htq", 1), ("TBR/HTQ", "reward", 1), ("TC25 (%)", "tc25_ns", 100), ("TC50 (%)", "tc50_ns", 100))
L += [f"E13: all cells of Table 2, remaining patients: {len(d)} targets, {len(upat)} patients. All metrics are computed directly from the SAR "
      "(ma.core.score), skin excluded (H in the paper). TC25/TC50: the maximum SAR is taken in the skinless phantom (definition in the paper).", ""]

L.append("1. Table 2, levels (mean over targets)")
L.append(f"  {'Objective':10s} {'Metric':10s} {'Fixed uniform':>15s} {'Rotated':>10s} {'Proposed':>10s}")
for opt, ss in SOL.items():
    for lab, k, sc in MET:
        L.append(f"  {opt:10s} {lab:10s} " + " ".join(f"{sc * d[f'{s}_{k}'].mean():>{15 if j == 0 else 10}.2f}" for j, s in enumerate(ss)))
L.append("")

L.append("1.1 Difference between the TBR computed from the SAR and the regularized generalized eigenvalue (TBR solutions)")
for s in SOL["TBR"]:
    rel = (d[f"{s}_tbr"] / d[f"{s}_lam"] - 1)
    L.append(f"  {s}: level from eigenvalue {d[f'{s}_lam'].mean():.6f}, from SAR {d[f'{s}_tbr'].mean():.6f}; largest relative difference |{rel.abs().max():.2e}|, "
             f"median {rel.median():+.2e}")
L.append("  HTQ, TBR/HTQ and TC25 are always computed directly from the SAR, the eigenvalue is not used.")
L.append("  Largest relative difference from the values in the paper (E10A, E2c): in the run log (log.txt), below 5e-7.")
L.append("")

L.append("1.2 Proposed / reference ratios (difference in percentage points for TC25 and TC50), target-weighted, CI by patient-level bootstrap")
for opt, (s0, s1, s2) in SOL.items():
    L.append(f" {opt} optimization:")
    for lab, k, sc in MET:
        if sc == 1:
            line(f"{lab}: proposed / fixed uniform", tw(d[f"{s2}_{k}"] / d[f"{s0}_{k}"]))
            line(f"{lab}: proposed / rotated", tw(d[f"{s2}_{k}"] / d[f"{s1}_{k}"]))
        else:
            line(f"{lab}: proposed - fixed uniform (pp)", tw(sc * (d[f"{s2}_{k}"] - d[f"{s0}_{k}"])), "{:.2f}")
            line(f"{lab}: proposed - rotated (pp)", tw(sc * (d[f"{s2}_{k}"] - d[f"{s1}_{k}"])), "{:.2f}")
    L.append(f"   fraction of targets where the proposed layout is worse than the fixed array: TBR {np.mean(d[s2 + '_tbr'] < d[s0 + '_tbr']):.1%}, "
             f"HTQ (high) {np.mean(d[s2 + '_htq'] > d[s0 + '_htq']):.1%}, TBR/HTQ {np.mean(d[s2 + '_reward'] < d[s0 + '_reward']):.1%}, "
             f"TC25 (low) {np.mean(d[s2 + '_tc25_ns'] < d[s0 + '_tc25_ns']):.1%}")
L.append("")

L.append("1.3 Switching from TBR optimization to TBR/HTQ optimization (same array type, per target; percentage points for TC)")
e1 = pd.read_csv(HERE / "results" / "E1_2026-11-20" / "e1_targets.csv", usecols=["pid", "tid", "Y2_subset"])
e2c = pd.read_csv(HERE / "results" / "E2c_2026-11-20" / "e2c_targets.csv", usecols=["pid", "tid", "Y2_subset"]).rename(columns={"Y2_subset": "Y2L_subset"})
q = d[["pid", "tid"]].merge(e1, on=["pid", "tid"]).merge(e2c, on=["pid", "tid"])
srt = lambda s: " ".join(map(str, sorted(int(v) for v in str(s).split())))  # noqa: E731
L.append(f"  fraction of targets where the proposed layout is the same in both optimizations: {np.mean(q.Y2_subset.map(srt) == q.Y2L_subset.map(srt)):.1%}")
for a_, b_, lab in (("Y2", "Y2L", "proposed"), ("Y0", "Y0L", "fixed uniform"), ("Y1", "Y1L", "rotated")):
    L.append(f" {lab}:")
    for mlab, k, sc in MET:
        if sc == 1:
            line(f"{mlab}: TBR/HTQ opt. / TBR opt.", tw(d[f"{b_}_{k}"] / d[f"{a_}_{k}"]))
        else:
            line(f"{mlab}: TBR/HTQ opt. - TBR opt. (pp)", tw(sc * (d[f"{b_}_{k}"] - d[f"{a_}_{k}"])), "{:.2f}")
L.append("")

L.append("3. Target-weighted and patient-weighted mean (proposed / reference)")
L.append(f"  number of targets per patient: median {np.median(n):.0f}, min {n.min()}, max {n.max()}")
for lab, x in (("TBR, relative to fixed uniform (Y2/Y0)", d.Y2_tbr / d.Y0_tbr), ("TBR/HTQ, relative to fixed uniform (Y2L/Y0L)", d.Y2L_reward / d.Y0L_reward),
               ("HTQ, relative to fixed uniform (Y2L/Y0L)", d.Y2L_htq / d.Y0L_htq), ("TBR, relative to rotated array (Y2/Y1)", d.Y2_tbr / d.Y1_tbr),
               ("TBR/HTQ, relative to rotated array (Y2L/Y1L)", d.Y2L_reward / d.Y1L_reward), ("HTQ, relative to rotated array (Y2L/Y1L)", d.Y2L_htq / d.Y1L_htq)):
    L.append(f" {lab}:")
    line("target-weighted", tw(x)); line("patient-weighted", pw(x))
txt = "\n".join(L); print(txt)
(OUT / "e13_summary.txt").write_text(txt + "\n", encoding="utf-8")
