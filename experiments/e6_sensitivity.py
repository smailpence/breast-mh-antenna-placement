"""E6 sensitivity (added after an internal code review): area threshold (0, 20, 50 pixels) and patient set (all, excluding development).

The main result is reported on all 15 patients with the 20-pixel threshold. Values excluding the development patients and the
other thresholds are given as sensitivity rows. The run without a threshold (65 slices) is in a separate folder. The other
thresholds are subsets of it (the target definition does not depend on the threshold).

python experiments/e6_sensitivity.py [--threshold0 results/E6_threshold0_2026-11-20]
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "experiments"))
from e2b_grad import dev_patients   # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--threshold0", default=str(HERE / "results" / "E6_threshold0_2026-11-20"))
    ap.add_argument("--main", default=str(HERE / "results" / "E6_2026-11-20"))
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    d = pd.read_csv(Path(a.threshold0) / "e6_targets.csv"); main_df = pd.read_csv(Path(a.main) / "e6_targets.csv")
    m = main_df.merge(d, on="pid", suffixes=("_a", "_b")); assert len(m) == len(main_df)
    diff = max(np.abs(m[f"{c}_a"] / m[f"{c}_b"] - 1).max() for c in ("Y0_lam", "Y2_lam", "Y0_reward", "Y2_reward"))
    dev = dev_patients(pd.read_csv(HERE / "results" / "E1_2026-11-20" / "e1_targets.csv").patient.to_numpy())
    rng = np.random.default_rng(0)

    def ci(x, pat):
        upat = np.unique(pat); grp = [np.flatnonzero(pat == u) for u in upat]
        s = np.array([x[g].sum() for g in grp]); n = np.array([len(g) for g in grp])
        b = rng.integers(0, len(upat), (4000, len(upat))); mm = s[b].sum(1) / n[b].sum(1)
        return np.percentile(mm, 2.5), np.percentile(mm, 97.5)

    L = [f"E6 sensitivity, {time.strftime('%Y-%m-%d %H:%M')}. Run without a threshold: {len(d)} slices, {d.patient.nunique()} patients. "
         f"Largest relative difference on the common slices with the main run ({len(main_df)} slices) {diff:.1e}.",
         "Main result: threshold 20 pixels, all patients. Ratio = Y2 / Y0, mean [95% CI, patient bootstrap] (median).",
         "Wilcoxon on the patient median of the log ratio. With n patients the smallest possible p value is 2 / 2^n.", "",
         "Thr. | patient set       | slice | n_pat | TBR (eigenvector)           | HTQ (L-BFGS)                | TBR/HTQ (L-BFGS)            | TBR/HTQ minimum  | p (TBR) | p (TBR/HTQ)"]
    for thr in (0, 20, 50):
        for pset, sel in (("all", np.ones(len(d), bool)), ("excl. development", ~d.patient.isin(dev).to_numpy()), ("development only", d.patient.isin(dev).to_numpy())):
            s = d[sel & (d.area >= thr).to_numpy()]; pat = s.patient.to_numpy(); cells = []
            for c2, c0 in (("Y2_lam", "Y0_lam"), ("Y2_htq", "Y0_htq"), ("Y2_reward", "Y0_reward")):
                q = (s[c2] / s[c0]).to_numpy(); lo, hi = ci(q, pat); cells.append(f"{q.mean():.2f} [{lo:.2f}, {hi:.2f}] ({np.median(q):.2f})")
            pm = s.assign(lt=np.log(s.Y2_lam / s.Y0_lam), lr=np.log(s.Y2_reward / s.Y0_reward)).groupby("patient")[["lt", "lr"]].median()
            p1 = wilcoxon(pm["lt"]).pvalue if len(pm) > 5 else np.nan; p2 = wilcoxon(pm["lr"]).pvalue if len(pm) > 5 else np.nan
            L.append(f"{thr:4d} | {pset:17s} | {len(s):5d} | {s.patient.nunique():5d} | {cells[0]:27s} | {cells[1]:27s} | {cells[2]:27s} | "
                     f"{(s.Y2_reward / s.Y0_reward).min():.3f}            | {p1:.1e} | {p2:.1e}")
    small = d[d.area < 20]
    L.append("")
    L.append(f"Tumors smaller than 20 pixels: {len(small)} slices, {small.patient.nunique()} patients, area {small.area.min()}-{small.area.max()} pixels; "
             f"mean TBR ratio {(small.Y2_lam / small.Y0_lam).mean():.2f}, mean TBR/HTQ ratio {(small.Y2_reward / small.Y0_reward).mean():.2f} "
             f"(minimum {(small.Y2_reward / small.Y0_reward).min():.2f}); mean Y0 TBR {small.Y0_lam.mean():.1f}")
    txt = "\n".join(L); print(txt)
    (Path(a.threshold0) / "e6_sensitivity.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
