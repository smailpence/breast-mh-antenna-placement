"""Compares pre-screening criteria on the E2b targets with exhaustive enumeration: ranking by TBR (eigenvalue) versus ranking by eigenvector reward (TBR/HTQ).
If L-BFGS were applied to the top K layouts under each criterion, what fraction of the best reward found by exhaustive enumeration would be reached?
python experiments/prescreening_analysis.py results/E2b_development_2026-11-20/e2b_target_layouts.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
p = Path(sys.argv[1])
r = pd.read_csv(p)
t = r[r.full & (r.step == "Y2")]
Ks = [1, 5, 10, 20, 50, 100, 200, 500, 1000]
res = {"TBR ranking": {k: [] for k in Ks}, "eigenvector reward ranking": {k: [] for k in Ks}}
rank_best = {"TBR ranking": [], "eigenvector reward ranking": []}
for (pid, tid), g in t.groupby(["pid", "tid"]):
    best = g.g_reward.max()
    orders = {"TBR ranking": g.sort_values("rank").g_reward.to_numpy(),
              "eigenvector reward ranking": g.sort_values("eig_reward", ascending=False).g_reward.to_numpy()}
    for name, gr in orders.items():
        rank_best[name].append(int(np.argmax(gr)))
        for k in Ks:
            res[name][k].append(gr[:k].max() / best)
L = [f"Pre-screening analysis: {t.groupby(['pid', 'tid']).ngroups} targets with exhaustive enumeration, {len(t) // t.groupby(['pid', 'tid']).ngroups} layouts per target", ""]
for name in res:
    rb = np.array(rank_best[name])
    L.append(f"{name}: rank of the best-reward layout, median {np.median(rb):.0f}, maximum {rb.max()}")
    L.append("   " + ", ".join(f"K={k}: mean {np.mean(res[name][k]):.3f} / minimum {np.min(res[name][k]):.3f}" for k in Ks))
c = t.groupby(["pid", "tid"]).apply(lambda g: pd.Series({
    "spearman_tbr": g[["eig_tbr", "g_reward"]].corr("spearman").iloc[0, 1],
    "spearman_eigr": g[["eig_reward", "g_reward"]].corr("spearman").iloc[0, 1]}))
L.append("")
L.append(f"Spearman rank correlation (with the final reward), mean over targets: TBR {c.spearman_tbr.mean():.2f}, eigenvector reward {c.spearman_eigr.mean():.2f}")
txt = "\n".join(L); print(txt)
(p.parent / "prescreening_summary.txt").write_text(txt + "\n", encoding="utf-8")
