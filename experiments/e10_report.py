"""Summary of E10 part A (from the output of experiments/e10_reviewer_analyses.py). Does not recompute any result.

python experiments/e10_report.py results/E10A_2026-11-22
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "experiments"))
from e2b_grad import dev_patients   # noqa: E402

E1 = HERE / "results" / "E1_2026-11-20"
LV = (("nom", "no error"), ("a5_p5", "±5%, ±5°"), ("a10_p10", "±10%, ±10°"))
LD = (("", "none"), ("_r5", "r5"), ("_r10", "r10"), ("_r20", "r20"))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1]); d = pd.read_csv(out / "e10a_targets.csv")
    e1 = pd.read_csv(E1 / "e1_targets.csv")
    dev = dev_patients(e1.patient.to_numpy())
    rng = np.random.default_rng(0)

    def ci(x, pat):
        x = np.asarray(x, float); upat = np.unique(pat); grp = [np.flatnonzero(pat == u) for u in upat]
        s = np.array([x[g].sum() for g in grp]); n = np.array([len(g) for g in grp])
        b = rng.integers(0, len(upat), (4000, len(upat))); m = s[b].sum(1) / n[b].sum(1)
        return np.percentile(m, 2.5), np.percentile(m, 97.5)

    def f(x, pat):
        x = np.asarray(x, float); lo, hi = ci(x, pat)
        return f"{x.mean():.3f} [{lo:.3f}, {hi:.3f}] (median {np.median(x):.3f})"

    def wil(r, pat):
        """Two-sided Wilcoxon test on the per-patient median of the log ratio. (p, number of patients with ratio > 1, number of patients)"""
        g = pd.Series(np.log(np.asarray(r, float))).groupby(np.asarray(pat)).median()
        return wilcoxon(g).pvalue, int((g > 0).sum()), len(g)

    L = [f"E10 part A summary: {len(d)} targets. Median time per target {d.time_s.median():.1f} s. Number of draws 50.",
         "Ratios are means of the per-target ratios, the interval is a patient-level bootstrap (4000).", ""]
    chk = d[["pid", "tid"]].merge(pd.read_csv(HERE / "results" / "E5b_Y3_2026-11-20" / "e5b_targets.csv"), on=["pid", "tid"], suffixes=("", "_e5"))
    m1 = d[["pid", "tid"]].merge(e1, on=["pid", "tid"])
    assert (chk.pid.values == d.pid.values).all() and (m1.tid.values == d.tid.values).all()
    L.append("Check (largest relative difference from earlier runs): " + ", ".join(
        [f"{st}_lam/E1 {np.abs(d[f'{st}_lam'] / m1[f'{st}_lam'] - 1).max():.1e}" for st in ("Y0", "Y1", "Y2", "Y4")] +
        [f"{st} reward/E5b {np.abs(d[f'{st}_nom_reward'] / chk[f'{st}_nom_reward'] - 1).max():.1e}" for st in ("Y0L", "Y2L", "Y3L")]))
    L.append("")
    for name, sel in (("Remaining 94 patients (main result)", ~d.patient.isin(dev)), ("Development 10 patients", d.patient.isin(dev))):
        s = d[sel].reset_index(drop=True); pat = s.patient.to_numpy()
        if not len(s):
            continue
        L.append(f"=== {name}: {len(s)} targets, {s.patient.nunique()} patients ===")
        # ------------------------------------------------------------------ 1. rotation
        L.append("1. Ring rotation (Y1 = best of the 0°, 15°, 30° rotations of the fixed array)")
        L.append(f"  TBR (eigenvector): Y0 {s.Y0_nom_tbr.mean():.2f}, Y1 {s.Y1_nom_tbr.mean():.2f}, Y2 {s.Y2_nom_tbr.mean():.2f}")
        L.append(f"    Y1/Y0 {f(s.Y1_nom_tbr / s.Y0_nom_tbr, pat)}")
        L.append(f"    Y2/Y0 {f(s.Y2_nom_tbr / s.Y0_nom_tbr, pat)}")
        L.append(f"    Y2/Y1 {f(s.Y2_nom_tbr / s.Y1_nom_tbr, pat)}; share of targets with Y2 = Y1 {np.mean(s.Y2_nom_tbr <= s.Y1_nom_tbr * (1 + 1e-9)):.1%}")
        L.append(f"    share of each best rotation (0°, 15°, 30°): {', '.join(f'{np.mean(s.Y1_rot == j):.1%}' for j in range(3))}")
        L.append(f"  TBR/HTQ (L-BFGS): Y0 {s.Y0L_nom_reward.mean():.2f}, Y1 {s.Y1L_nom_reward.mean():.2f}, Y2 {s.Y2L_nom_reward.mean():.2f}")
        L.append(f"    Y1/Y0 {f(s.Y1L_nom_reward / s.Y0L_nom_reward, pat)}")
        L.append(f"    Y2/Y0 {f(s.Y2L_nom_reward / s.Y0L_nom_reward, pat)}")
        r21 = s.Y2L_nom_reward / s.Y1L_nom_reward; p, npos, npat = wil(r21, pat)
        L.append(f"    Y2/Y1 {f(r21, pat)}; share of targets with Y2 < Y1 {np.mean(r21 < 1):.2%}; Wilcoxon p {p:.1e}, patients with Y2 better {npos}/{npat}")
        rt = s.Y2_nom_tbr / s.Y1_nom_tbr; p, npos, npat = wil(rt, pat)
        L.append(f"    (Wilcoxon p {p:.1e} for TBR Y2/Y1, patients {npos}/{npat}; the direction is known by construction)")
        L.append(f"  HTQ (L-BFGS): Y0 {s.Y0L_nom_htq.mean():.2f}, Y1 {s.Y1L_nom_htq.mean():.2f}, Y2 {s.Y2L_nom_htq.mean():.2f}; "
                 f"Y1/Y0 {f(s.Y1L_nom_htq / s.Y0L_nom_htq, pat)}; Y2/Y1 {f(s.Y2L_nom_htq / s.Y1L_nom_htq, pat)}")
        L.append(f"  TBR under TBR/HTQ excitation: Y1 {s.Y1L_nom_tbr.mean():.2f}; TC25 without skin Y1 {s.Y1L_tc25_ns.mean():.3f}, TC50 without skin Y1 {s.Y1L_tc50_ns.mean():.3f}; "
                 f"power proxy Y1/Y0 median {(s.Y1L_power / s.Y0L_power).median():.2f}")
        L.append(f"  Share of the gain obtained by rotation (from the means): TBR {(s.Y1_nom_tbr.mean() - s.Y0_nom_tbr.mean()) / (s.Y2_nom_tbr.mean() - s.Y0_nom_tbr.mean()):.0%}, "
                 f"TBR/HTQ {(s.Y1L_nom_reward.mean() - s.Y0L_nom_reward.mean()) / (s.Y2L_nom_reward.mean() - s.Y0L_nom_reward.mean()):.0%}")
        L.append(f"  At ±10%, ±10° error: TBR Y1/Y0 {f(s.Y1_a10_p10_tbr / s.Y0_a10_p10_tbr, pat)}; TBR/HTQ Y1/Y0 {f(s.Y1L_a10_p10_reward / s.Y0L_a10_p10_reward, pat)}; "
                 f"Y2/Y1 {f(s.Y2L_a10_p10_reward / s.Y1L_a10_p10_reward, pat)}")
        for lab, lo_, hi_ in (("central (<15 mm)", 0, 15), ("intermediate (15-30 mm)", 15, 30), ("peripheral (>30 mm)", 30, 1e9)):
            q = s[(s.dist >= lo_) & (s.dist < hi_)]
            L.append(f"    {lab}: {len(q)} targets; TBR Y1/Y0 {(q.Y1_nom_tbr / q.Y0_nom_tbr).mean():.2f}, Y2/Y0 {(q.Y2_nom_tbr / q.Y0_nom_tbr).mean():.2f}; "
                     f"TBR/HTQ Y1/Y0 {(q.Y1L_nom_reward / q.Y0L_nom_reward).mean():.2f}, Y2/Y0 {(q.Y2L_nom_reward / q.Y0L_nom_reward).mean():.2f}")
        # ------------------------------------------------------------------ 2. additions for Table 2
        L.append("2. Unconstrained layout (Y3, selected by TBR) and full 24-antenna array (Y4), TBR/HTQ excitation (L-BFGS), no regularization")
        for st in ("Y0L", "Y1L", "Y2L", "Y3L", "Y4L"):
            ex = "" if st in ("Y0L", "Y2L") else f"; TC25 without skin {s[f'{st}_tc25_ns'].mean():.3f}, TC50 without skin {s[f'{st}_tc50_ns'].mean():.3f}"
            L.append(f"  {st}: TBR {s[f'{st}_nom_tbr'].mean():.2f}, HTQ {s[f'{st}_nom_htq'].mean():.2f}, TBR/HTQ {s[f'{st}_nom_reward'].mean():.2f}; "
                     f"TBR/HTQ / Y0 {f(s[f'{st}_nom_reward'] / s.Y0L_nom_reward, pat)}; HTQ / Y0 {(s[f'{st}_nom_htq'] / s.Y0L_nom_htq).mean():.3f}; "
                     f"at ±10%, ±10° error / Y0 {f(s[f'{st}_a10_p10_reward'] / s.Y0L_a10_p10_reward, pat)}; "
                     f"power proxy / Y0 median {(s[f'{st}_power'] / s.Y0L_power).median():.3f}; amplitude spread median {s[f'{st}_spread'].median():.1f}{ex}")
        # ------------------------------------------------------------------ 3. regularized excitation
        L.append("3. Regularized (loaded for the expected value of the error) excitation. Row: loading level and error level. Cell: mean value (mean of the ratios to Y0 at the same loading and error)")
        for block, cols, m in (("TBR (eigenvector)", ["Y0", "Y1", "Y2f", "Y2", "Y3f", "Y3", "Y4"], "tbr"),
                               ("TBR/HTQ (L-BFGS)", ["Y0L", "Y1L", "Y2L", "Y3fL", "Y3L", "Y4L"], "reward")):
            L.append(f"  {block}")
            L.append("    loading | error       | " + " | ".join(f"{c:>14s}" for c in cols))
            for ls, ln in LD:
                for k, kn in LV:
                    cells = []
                    for c in cols:
                        base = c.replace("f", "") if ls == "" else c
                        x = s[f"{base}{ls}_{k}_{m}"]; x0 = s[f"{cols[0]}{ls}_{k}_{m}"]
                        cells.append(f"{x.mean():6.2f} ({(x / x0).mean():5.3f})")
                    L.append(f"    {ln:7s} | {kn:11s} | " + " | ".join(f"{c:>14s}" for c in cells))
            L.append("    Main comparisons, ±10%, ±10° error, matching loading (r10). Denominator: unregularized Y0 at the same error")
            k = "a10_p10"; y0 = s[f"{cols[0]}_{k}_{m}"]
            for c, ls in ([(cols[0], "_r10"), (cols[1], ""), (cols[1], "_r10"), (cols[2].replace("f", ""), ""), (cols[2], "_r10")] +
                          ([("Y2", "_r10")] if m == "tbr" else []) +
                          [("Y3" if m == "tbr" else "Y3L", ""), (cols[-3], "_r10"), (cols[-2], "_r10"), (cols[-1], ""), (cols[-1], "_r10")]):
                x = s[f"{c}{ls}_{k}_{m}"]
                L.append(f"      {c + ls:10s}: / Y0 {f(x / y0, pat)}; ratio to its error-free value {(x / s[f'{c}{ls}_nom_{m}']).mean():.3f} (worst target {(x / s[f'{c}{ls}_nom_{m}']).min():.3f}); "
                         f"power proxy / Y0 median {(s[f'{c}{ls}_power'] / s[f'{cols[0]}_power']).median():.3f}, share below 0.5 {np.mean(s[f'{c}{ls}_power'] / s[f'{cols[0]}_power'] < 0.5):.1%}; "
                         f"amplitude spread median {s[f'{c}{ls}_spread'].median():.1f}")
            a = "Y2" if m == "tbr" else "Y2L"; b3 = "Y3_r10" if m == "tbr" else "Y3L_r10"; b4 = cols[-1] + "_r10"
            L.append(f"      share of targets where {b3} < {a} (unregularized) under error {np.mean(s[f'{b3}_{k}_{m}'] < s[f'{a}_{k}_{m}']):.1%}; "
                     f"share where {b4} < {a} under error {np.mean(s[f'{b4}_{k}_{m}'] < s[f'{a}_{k}_{m}']):.1%}; "
                     f"{b3}/{a} {f(s[f'{b3}_{k}_{m}'] / s[f'{a}_{k}_{m}'], pat)}; {b4}/{a} {f(s[f'{b4}_{k}_{m}'] / s[f'{a}_{k}_{m}'], pat)}")
            L.append(f"      worst 5% of draws (±10%, ±10°), / Y0: " + ", ".join(
                f"{c} {(s[f'{c}_{k}_{m}_p5'] / s[f'{cols[0]}_{k}_{m}_p5']).mean():.3f}" for c in (a, a + "_r10", b3, b4)))
        L.append(f"  Layout: mean number of adjacent 15° pairs in Y3 {s.Y3_adj15.mean():.2f}; in the reselected Y3 " +
                 ", ".join(f"{ln} {s[f'Y3_{ln}_adj15'].mean():.2f} (share that satisfies the 30° rule by itself {np.mean(s[f'Y3_{ln}_adj15'] == 0):.1%}, same as the old layout {s[f'Y3_{ln}_same'].mean():.1%})" for _, ln in LD[1:]))
        L.append("  Share of the same layout when Y2 is reselected: " + ", ".join(f"{ln} {s[f'Y2_{ln}_same'].mean():.1%}" for _, ln in LD[1:]) +
                 f"; branch-and-bound time median " + ", ".join(f"{ln} {s[f'Y3_{ln}_bb_s'].median():.1f} s" for _, ln in LD[1:]))
        L.append("")
    # ---------------------------------------------------------------------- 4. slice and target geometry
    ks = out / "e10_slices.csv"
    k = pd.read_csv(ks) if ks.exists() else pd.DataFrame(columns=["patient"])
    k = k[~k.patient.isin(dev)]
    if len(k):
        q = lambda c: ", ".join(f"P{p} {np.percentile(k[c], p):.1f}" for p in (5, 50, 95))   # noqa: E731
        L.append(f"4. Ring-to-tissue distance (remaining patients, {len(k)} slices, mm). Distance from an antenna position to the nearest tissue pixel.")
        L.append(f"  mean over the 24 positions: {q('d_mean')}; nearest position: {q('d_min')}; farthest position: {q('d_max')}; largest radius of the slice: {q('r_max')}")
        g = d[~d.patient.isin(dev)].merge(k[["pid", "d_mean"]], on="pid")
        pm = g.assign(rt=g.Y2_nom_tbr / g.Y0_nom_tbr, rr=g.Y2L_nom_reward / g.Y0L_nom_reward).groupby("patient")[["rt", "rr", "d_mean"]].mean()
        from scipy.stats import spearmanr
        L.append(f"  Patient-level Spearman correlation (mean distance vs. gain): TBR {spearmanr(pm.d_mean, pm.rt).statistic:+.2f}, TBR/HTQ {spearmanr(pm.d_mean, pm.rr).statistic:+.2f}")
    ev = e1[~e1.patient.isin(dev)]
    mins = []
    for _, g in ev.groupby("pid"):
        c = g[["cx", "cy"]].to_numpy()
        if len(c) > 1:
            dm = np.hypot(c[:, None, 0] - c[None, :, 0], c[:, None, 1] - c[None, :, 1]); dm[np.diag_indices(len(c))] = np.inf
            mins += dm.min(1).tolist()
    mins = np.array(mins)
    L.append(f"5. Targets in the same slice: median distance between a target center and its nearest neighbor {np.median(mins):.1f} mm; share of targets closer than 10 mm (overlapping disks) {np.mean(mins < 10):.1%}")
    L.append(f"6. Condition number of B (E1, remaining patients): for the Y2 layout median {ev.Y2_cond_B.median():.1f}, maximum {ev.Y2_cond_B.max():.1f}; "
             f"for all 24 positions median {ev.Y4_cond_B.median():.2e}, maximum {ev.Y4_cond_B.max():.2e}")
    txt = "\n".join(L); print(txt)
    (out / "e10a_summary.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
