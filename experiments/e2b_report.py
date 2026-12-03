"""E2b result report: Y2 (first 200 candidates, L-BFGS, TBR/HTQ) vs Y0 (L-BFGS, TBR/HTQ), with remaining / development / all patients reported separately.
python experiments/e2b_report.py results/E2b_all_2026-11-20/e2b_target_layouts.csv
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

sys.stdout.reconfigure(encoding="utf-8")
p = Path(sys.argv[1])
r = pd.read_csv(p, usecols=["pid", "tid", "step", "rank", "patient", "dist", "eig_tbr", "eig_htq", "eig_reward", "g_tbr", "g_htq", "g_reward"])
dev = dev_patients(pd.read_csv(HERE / "results" / "E1_2026-11-20" / "e1_targets.csv").patient.to_numpy())
y0 = r[r.step == "Y0"].set_index(["pid", "tid"])
y2 = r[(r.step == "Y2") & (r["rank"] < 200)]
best = y2.loc[y2.groupby(["pid", "tid"]).g_reward.idxmax()].set_index(["pid", "tid"]).loc[y0.index]
d = pd.DataFrame({"patient": y0.patient, "dist": y0.dist, "t0": y0.g_tbr, "h0": y0.g_htq, "r0": y0.g_reward,
                  "t2": best.g_tbr, "h2": best.g_htq, "r2": best.g_reward, "t0e": y0.eig_tbr, "h0e": y0.eig_htq})
rng = np.random.default_rng(0)


def ci(x, pat):
    upat = np.unique(pat); grp = [np.flatnonzero(pat == u) for u in upat]
    s = np.array([x[g].sum() for g in grp]); n = np.array([len(g) for g in grp])
    b = rng.integers(0, len(upat), (4000, len(upat)))
    m = s[b].sum(1) / n[b].sum(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


L = [f"E2b report ({p.parent.name}): Y2 = layout with the best TBR/HTQ among the first 200 candidates, Y0 = fixed 8; in both, excitation by eigenvector + L-BFGS (TBR/HTQ)", ""]
for name, sel in (("Remaining 94 patients (main result)", ~d.patient.isin(dev)), ("Development 10 patients", d.patient.isin(dev)), ("All 104 patients", np.ones(len(d), bool))):
    s = d[sel]; pat = s.patient.to_numpy()
    rt = (s.t2 / s.t0).to_numpy(); rh = (s.h2 / s.h0).to_numpy(); rr = (s.r2 / s.r0).to_numpy()
    L.append(f"{name}: {len(s)} targets, {len(np.unique(pat))} patients")
    L.append(f"  Y0: TBR {s.t0.mean():.2f}, HTQ {s.h0.mean():.2f}, TBR/HTQ {s.r0.mean():.2f}   (with the TBR eigenvector only: TBR {s.t0e.mean():.2f}, HTQ {s.h0e.mean():.2f})")
    L.append(f"  Y2: TBR {s.t2.mean():.2f}, HTQ {s.h2.mean():.2f}, TBR/HTQ {s.r2.mean():.2f}")
    for lab, x in (("TBR ratio Y2/Y0", rt), ("HTQ ratio Y2/Y0", rh), ("TBR/HTQ ratio Y2/Y0", rr)):
        lo, hi = ci(x, pat)
        L.append(f"  {lab:20s} mean {x.mean():.3f} [{lo:.3f}, {hi:.3f}], median {np.median(x):.3f}, 10th percentile {np.percentile(x, 10):.3f}, "
                 f"minimum {x.min():.3f}, maximum {x.max():.3f}")
    L.append(f"  Share of targets where TBR decreased {np.mean(rt < 1):.1%}, where HTQ worsened {np.mean(rh > 1):.1%}, where the reward decreased {np.mean(rr < 1):.1%}")
    pm = pd.DataFrame({"p": pat, "lt": np.log(rt), "lh": np.log(rh)}).groupby("p").median()
    L.append(f"  Wilcoxon (patient median of log ratio): TBR p = {wilcoxon(pm['lt']).pvalue:.1e}, HTQ p = {wilcoxon(pm['lh']).pvalue:.1e}")
    bins = [0, 15, 30, 100]
    L.append("  Mean TBR/HTQ ratio by distance from the center: " + "; ".join(
        f"{a}-{b} mm {rr[(s.dist >= a) & (s.dist < b)].mean():.2f} ({int(((s.dist >= a) & (s.dist < b)).sum())} targets)" for a, b in zip(bins[:-1], bins[1:])))
    L.append("")
txt = "\n".join(L); print(txt)
(p.parent / "e2b_report.txt").write_text(txt + "\n", encoding="utf-8")
