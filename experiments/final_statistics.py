"""Single statistics script for the family of comparisons reported in the paper.

Family (remaining 94 patients, Holm correction over five tests):
  1. TBR, Y2 / Y0 (eigenvector, exact, E1)
  2. HTQ, Y2 / Y0 (L-BFGS, TBR/HTQ objective, E2c)
  3. TBR/HTQ, Y2 / Y0 (L-BFGS, E2c)
  4. TBR, Y3 / Y0 (E1_Y3)
  5. TBR, Y3 / Y2 (E1_Y3)
Ring rotation (Y1) is not in the family. Confidence interval: patient-level bootstrap, 4000 resamples, mean of the ratios.
Test: Wilcoxon signed-rank test on the patient median of the log ratio.
Additional: ratio of means, median, TC (target coverage; skin excluded = main definition, skin included = for information),
and the result with the targets on tumor-bearing slices removed (sensitivity analysis).

python experiments/final_statistics.py
"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "experiments"))
from e2b_grad import dev_patients   # noqa: E402

R = HERE / "results"
NBOOT = 4000


def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min((len(p) - i) * p[j], 1.0)); adj[j] = run
    return adj


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    e1 = pd.read_csv(R / "E1_2026-11-20" / "e1_targets.csv")[["pid", "tid", "patient", "Y0_lam", "Y2_lam"]]
    y3 = pd.read_csv(R / "E1_Y3_2026-11-20" / "e1_targets.csv")[["pid", "tid", "Y3_lam"]]
    c = pd.read_csv(R / "E2c_2026-11-20" / "e2c_targets.csv")
    c = c[["pid", "tid"] + [f"{s}_{m}" for s in ("Y0", "Y2") for m in ("tbr", "htq", "reward", "tc25", "tc50", "tc25_ns", "tc50_ns", "power")]]
    d = e1.merge(y3, on=["pid", "tid"]).merge(c, on=["pid", "tid"])
    assert len(d) == len(e1) == 4373
    z = np.load(HERE / "data" / "dataset_ali24.npz", allow_pickle=False)
    tis = z["tissue"]; tum_pid = set(z["pids"][(tis == 5).reshape(len(tis), -1).any(1)].tolist())
    d["has_tumor"] = d.pid.isin(tum_pid)
    dev = dev_patients(e1.patient.to_numpy())
    rng = np.random.default_rng(0)

    def ci(x, pat):
        upat = np.unique(pat); grp = [np.flatnonzero(pat == u) for u in upat]
        s = np.array([x[g].sum() for g in grp]); n = np.array([len(g) for g in grp])
        b = rng.integers(0, len(upat), (NBOOT, len(upat))); m = s[b].sum(1) / n[b].sum(1)
        return np.percentile(m, 2.5), np.percentile(m, 97.5)

    fam = [("TBR Y2/Y0 (eigenvector)", "Y2_lam", "Y0_lam"), ("HTQ Y2/Y0 (L-BFGS)", "Y2_htq", "Y0_htq"), ("TBR/HTQ Y2/Y0 (L-BFGS)", "Y2_reward", "Y0_reward"),
           ("TBR Y3/Y0 (eigenvector)", "Y3_lam", "Y0_lam"), ("TBR Y3/Y2 (eigenvector)", "Y3_lam", "Y2_lam")]
    extra = [("TBR Y2/Y0 (L-BFGS, TBR/HTQ obj.)", "Y2_tbr", "Y0_tbr")]

    def table(s, rows, test=True):
        pat = s.patient.to_numpy(); out = []; ps = []
        for lab, a, b in rows:
            q = (s[a] / s[b]).to_numpy(); lo, hi = ci(q, pat)
            pm = pd.Series(np.log(q)).groupby(pat).median()
            p = wilcoxon(pm).pvalue if test else np.nan; ps.append(p)
            n_same = int((pm > 0).sum()) if np.median(pm) > 0 else int((pm < 0).sum())
            out.append([lab, s[b].mean(), s[a].mean(), q.mean(), lo, hi, np.median(q), s[a].mean() / s[b].mean(), p, n_same, len(pm)])
        adj = holm(ps) if test else ps
        L = ["  Comparison                        | denom mean | num mean | mean of ratios [95% CI] | median  | ratio of means | Wilcoxon p | Holm p  | patients, same direction"]
        for r, pa in zip(out, adj):
            L.append(f"  {r[0]:33s} | {r[1]:10.3f} | {r[2]:8.3f} | {r[3]:.3f} [{r[4]:.3f}, {r[5]:.3f}]    | {r[6]:.3f}   | {r[7]:.3f}          | "
                     + (f"{r[8]:.1e}    | {pa:.1e} | {r[9]}/{r[10]}" if test else "-          | -       | -"))
        return L

    L = [f"Final statistics, {time.strftime('%Y-%m-%d %H:%M')}. Patient-level bootstrap ({NBOOT} resamples), Wilcoxon on the patient median of the log ratio, Holm over five tests.",
         "Mean of ratios = mean of the per-target ratio (as given in the paper). Ratio of means = ratio of the means (for information).", ""]
    for name, s in (("Remaining 94 patients (main result)", d[~d.patient.isin(dev)]), ("All 104 patients (for information)", d)):
        L.append(f"{name}: {len(s)} targets, {s.patient.nunique()} patients"); L += table(s, fam); L += table(s, extra, test=False)[1:]
        pat = s.patient.to_numpy()
        for m, lab in (("tc25_ns", "TC25 without skin (main)"), ("tc50_ns", "TC50 without skin (main)"), ("tc25", "TC25 with skin"), ("tc50", "TC50 with skin")):
            x0 = s[f"Y0_{m}"].to_numpy(); x2 = s[f"Y2_{m}"].to_numpy(); lo, hi = ci(x2 - x0, pat)
            L.append(f"  {lab:25s}: Y0 {x0.mean():.3f}, Y2 {x2.mean():.3f}, difference {np.mean(x2 - x0):+.3f} [{lo:+.3f}, {hi:+.3f}], ratio of means {x2.mean() / x0.mean():.2f}")
        pr = s.Y2_power / s.Y0_power
        L.append(f"  Power proxy Y2/Y0: median {pr.median():.2f}, 10th percentile {pr.quantile(0.1):.2f}, share of targets below 0.5: {np.mean(pr < 0.5):.1%}")
        L.append("")
    s = d[~d.patient.isin(dev)]
    L.append(f"Sensitivity analysis (remaining 94 patients): disk targets on tumor-bearing slices {int(s.has_tumor.sum())} targets, {s[s.has_tumor].patient.nunique()} patients "
             f"(all patients: {int(d.has_tumor.sum())} targets, {d[d.has_tumor].patient.nunique()} patients). In these targets malignant tissue counts as healthy-region tissue.")
    for name, ss in (("All", s), ("Tumor-bearing slices removed", s[~s.has_tumor]), ("Tumor-bearing slices only", s[s.has_tumor])):
        L.append(f" {name}: {len(ss)} targets, {ss.patient.nunique()} patients; Y0 HTQ {ss.Y0_htq.mean():.2f}"); L += table(ss, fam[:3], test=False)[1:]
    txt = "\n".join(L); print(txt)
    out = R / f"FINAL_STATISTICS_{time.strftime('%Y-%m-%d')}"; out.mkdir(parents=True, exist_ok=True)
    (out / "final_statistics.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
