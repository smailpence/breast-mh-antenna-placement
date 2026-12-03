"""Numbers from E10 part A that enter the paper, as key = value lines. Remaining 94 patients only.

Ratio lines: mean, lower and upper 95% CI, median (mean of the per-target ratios, patient-level bootstrap, 4000 resamples, seed 0 for every key).
Tests: two-sided Wilcoxon test on the per-patient median of the log ratio, Holm correction over four tests (HTQ and TBR/HTQ, against the fixed array and against the rotatable array).
TBR is not tested: the fixed array and its rotations are candidate layouts of the search, so the direction of the difference is known by construction.

python experiments/e10_statistics.py results/E10A_2026-11-22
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


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path(sys.argv[1]); d = pd.read_csv(out / "e10a_targets.csv")
    e2c = pd.read_csv(HERE / "results" / "E2c_2026-11-20" / "e2c_targets.csv")[["pid", "tid", "Y0_tc25_ns", "Y0_tc50_ns", "Y2_tc25_ns", "Y2_tc50_ns", "Y0_htq", "Y2_htq", "Y0_reward", "Y2_reward"]]
    d = d.merge(e2c.rename(columns=lambda c: c if c in ("pid", "tid") else "e2c_" + c), on=["pid", "tid"], validate="one_to_one")
    dev = dev_patients(pd.read_csv(HERE / "results" / "E1_2026-11-20" / "e1_targets.csv").patient.to_numpy())
    s = d[~d.patient.isin(dev)].reset_index(drop=True); pat = s.patient.to_numpy()
    assert len(s) == 3868 and s.patient.nunique() == 94
    assert np.abs(s.Y2L_nom_reward / s.e2c_Y2_reward - 1).max() < 1e-5 and np.abs(s.Y0L_nom_htq / s.e2c_Y0_htq - 1).max() < 1e-5
    upat = np.unique(pat); grp = [np.flatnonzero(pat == u) for u in upat]; n = np.array([len(g) for g in grp])
    L = [f"# E10 numbers for the paper, remaining 94 patients, 3868 targets. Source: {out.name}/e10a_targets.csv"]

    def ratio(key, x):
        x = np.asarray(x, float); sm = np.array([x[g].sum() for g in grp])
        b = np.random.default_rng(0).integers(0, len(upat), (4000, len(upat))); m = sm[b].sum(1) / n[b].sum(1)
        L.append(f"{key} = {x.mean():.6f} {np.percentile(m, 2.5):.6f} {np.percentile(m, 97.5):.6f} {np.median(x):.6f}")

    def mean(key, x):
        L.append(f"{key} = {np.mean(x):.4f}")

    def wil(r):
        g = pd.Series(np.log(np.asarray(r, float))).groupby(pat).median()
        return wilcoxon(g).pvalue, int((g > 0).sum())

    # ---- levels
    for key, col in (("lev_tbr_Y0", "Y0_nom_tbr"), ("lev_tbr_Y1", "Y1_nom_tbr"), ("lev_tbr_Y2", "Y2_nom_tbr"), ("lev_tbr_Y3", "Y3_nom_tbr"), ("lev_tbr_Y4", "Y4_nom_tbr"),
                     ("lev_htq_Y0", "Y0L_nom_htq"), ("lev_htq_Y1", "Y1L_nom_htq"), ("lev_htq_Y2", "Y2L_nom_htq"), ("lev_htq_Y3", "Y3L_nom_htq"), ("lev_htq_Y4", "Y4L_nom_htq"),
                     ("lev_rw_Y0", "Y0L_nom_reward"), ("lev_rw_Y1", "Y1L_nom_reward"), ("lev_rw_Y2", "Y2L_nom_reward"), ("lev_rw_Y3", "Y3L_nom_reward"), ("lev_rw_Y4", "Y4L_nom_reward"),
                     ("lev_tc25_Y0", "e2c_Y0_tc25_ns"), ("lev_tc25_Y1", "Y1L_tc25_ns"), ("lev_tc25_Y2", "e2c_Y2_tc25_ns"), ("lev_tc25_Y3", "Y3L_tc25_ns"), ("lev_tc50_Y3", "Y3L_tc50_ns"),
                     ("lev_tc50_Y0", "e2c_Y0_tc50_ns"), ("lev_tc50_Y1", "Y1L_tc50_ns"), ("lev_tc50_Y2", "e2c_Y2_tc50_ns")):
        mean(key, s[col])
    # ---- rotation
    ratio("tbr_Y1_Y0", s.Y1_nom_tbr / s.Y0_nom_tbr); ratio("tbr_Y2_Y0", s.Y2_nom_tbr / s.Y0_nom_tbr); ratio("tbr_Y2_Y1", s.Y2_nom_tbr / s.Y1_nom_tbr)
    ratio("htq_Y1_Y0", s.Y1L_nom_htq / s.Y0L_nom_htq); ratio("htq_Y2_Y0", s.Y2L_nom_htq / s.Y0L_nom_htq); ratio("htq_Y2_Y1", s.Y2L_nom_htq / s.Y1L_nom_htq)
    ratio("rw_Y1_Y0", s.Y1L_nom_reward / s.Y0L_nom_reward); ratio("rw_Y2_Y0", s.Y2L_nom_reward / s.Y0L_nom_reward); ratio("rw_Y2_Y1", s.Y2L_nom_reward / s.Y1L_nom_reward)
    ratio("tc25_Y2_minus_Y1", s.e2c_Y2_tc25_ns - s.Y1L_tc25_ns); ratio("tc50_Y2_minus_Y1", s.e2c_Y2_tc50_ns - s.Y1L_tc50_ns)
    ratio("tc25_Y1_minus_Y0", s.Y1L_tc25_ns - s.e2c_Y0_tc25_ns); ratio("tc50_Y1_minus_Y0", s.Y1L_tc50_ns - s.e2c_Y0_tc50_ns)
    mean("frac_rw_Y2_lt_Y1", s.Y2L_nom_reward < s.Y1L_nom_reward); mean("frac_htq_Y2_gt_Y1", s.Y2L_nom_htq > s.Y1L_nom_htq)
    L.append(f"min_rw_Y2_Y1 = {(s.Y2L_nom_reward / s.Y1L_nom_reward).min():.4f}")
    L.append(f"share_rot_tbr = {(s.Y1_nom_tbr.mean() - s.Y0_nom_tbr.mean()) / (s.Y2_nom_tbr.mean() - s.Y0_nom_tbr.mean()):.4f}")
    L.append(f"share_rot_rw = {(s.Y1L_nom_reward.mean() - s.Y0L_nom_reward.mean()) / (s.Y2L_nom_reward.mean() - s.Y0L_nom_reward.mean()):.4f}")
    mean("power_Y1L_med", [np.median(s.Y1L_power / s.Y0L_power)])
    # ---- tests
    tests = [("htq_Y2_Y0", s.Y2L_nom_htq / s.Y0L_nom_htq, -1), ("rw_Y2_Y0", s.Y2L_nom_reward / s.Y0L_nom_reward, 1),
             ("htq_Y2_Y1", s.Y2L_nom_htq / s.Y1L_nom_htq, -1), ("rw_Y2_Y1", s.Y2L_nom_reward / s.Y1L_nom_reward, 1)]
    ps = []; same = []
    for key, r, sign in tests:
        p, npos = wil(r); ps.append(p); same.append(npos if sign > 0 else len(upat) - npos)
    order = np.argsort(ps); holm = np.empty(len(ps)); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i]); holm[i] = min(run, 1.0)
    for (key, _, _), p, h, sm_ in zip(tests, ps, holm, same):
        L.append(f"test_{key} = p {p:.3e} holm {h:.3e} same_direction {sm_}/{len(upat)}")
    L.append(f"holm_max = {holm.max():.3e}")
    # ---- excitation error: unregularized and error-loaded (r5 matches ±5%/±5°, r10 matches ±10%/±10°)
    for m, cols in (("tbr", ("Y0", "Y1", "Y2", "Y3", "Y4")), ("reward", ("Y0L", "Y1L", "Y2L", "Y3L", "Y4L"))):
        mk = "tbr" if m == "tbr" else "rw"
        for k in ("nom", "a5_p5", "a10_p10"):
            y0 = s[f"{cols[0]}_{k}_{m}"]
            for c in cols[1:]:
                ratio(f"err_{mk}_{c}_{k}", s[f"{c}_{k}_{m}"] / y0)
                for lv in ("r5", "r10", "r20"):
                    ratio(f"err_{mk}_{c}_{lv}_{k}", s[f"{c}_{lv}_{k}_{m}"] / y0)
            for lv in ("r5", "r10", "r20"):
                ratio(f"err_{mk}_{cols[0]}_{lv}_{k}", s[f"{cols[0]}_{lv}_{k}_{m}"] / y0)
                f3 = "Y3f" if m == "tbr" else "Y3fL"
                ratio(f"err_{mk}_{f3}_{lv}_{k}", s[f"{f3}_{lv}_{k}_{m}"] / y0)
        k = "a10_p10"; a2, a3, a4 = cols[2], cols[3] + "_r10", cols[4] + "_r10"
        ratio(f"err_{mk}_Y3r10_over_Y2_{k}", s[f"{a3}_{k}_{m}"] / s[f"{a2}_{k}_{m}"]); ratio(f"err_{mk}_Y4r10_over_Y2_{k}", s[f"{a4}_{k}_{m}"] / s[f"{a2}_{k}_{m}"])
        mean(f"frac_{mk}_Y3r10_lt_Y2_{k}", s[f"{a3}_{k}_{m}"] < s[f"{a2}_{k}_{m}"]); mean(f"frac_{mk}_Y3_lt_Y2_{k}", s[f"{cols[3]}_{k}_{m}"] < s[f"{a2}_{k}_{m}"])
        for c in (cols[1], cols[2], cols[2] + "_r10", cols[3], a3, cols[4], a4):
            pr = s[f"{c}_power"] / s[f"{cols[0]}_power"]
            L.append(f"power_{mk}_{c} = med {pr.median():.4f} p10 {pr.quantile(0.1):.4f} frac_below_half {np.mean(pr < 0.5):.4f} spread_med {s[f'{c}_spread'].median():.2f}")
    for lv in ("r5", "r10", "r20"):
        L.append(f"layout_Y3_{lv} = adj15 {s[f'Y3_{lv}_adj15'].mean():.3f} zero_adj_frac {np.mean(s[f'Y3_{lv}_adj15'] == 0):.4f} same_frac {s[f'Y3_{lv}_same'].mean():.4f}; Y2 same_frac {s[f'Y2_{lv}_same'].mean():.4f}")
    L.append(f"layout_Y3_nom = adj15 {s.Y3_adj15.mean():.3f}")
    txt = "\n".join(L); print(txt)
    (out / "e10a_paper_numbers.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
