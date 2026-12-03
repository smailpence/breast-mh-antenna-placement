"""E7: pre-specified subgroups (target depth, breast density, angle between the target direction and the nearest fixed antenna).

Gain = Y2/Y0. TBR: E1 (eigenvector, exact). TBR/HTQ and HTQ: E2c (L-BFGS). The report covers the remaining 94 patients, with patient-level bootstrap.
Density = ratio of gland (fibroglandular) pixels to tissue pixels in the slice, split into tertiles over the remaining patients.

python experiments/e7_subgroups.py [--e2c results/E2c_2026-11-20]
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "experiments"))
from e2b_grad import dev_patients   # noqa: E402

E1 = HERE / "results" / "E1_2026-11-20"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--e2c", default=str(HERE / "results" / "E2c_2026-11-20"))
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    e1 = pd.read_csv(E1 / "e1_targets.csv")[["pid", "tid", "patient", "dist", "ang_off", "Y0_lam", "Y2_lam"]]
    d = pd.read_csv(Path(a.e2c) / "e2c_targets.csv")[["pid", "tid", "Y0_reward", "Y2_reward", "Y0_htq", "Y2_htq"]].merge(e1, on=["pid", "tid"])
    z = np.load(HERE / "data" / "dataset_ali24.npz", allow_pickle=False)
    tis = z["tissue"]; pm = tis > 0
    info = pd.DataFrame({"pid": z["pids"], "density": (tis == 2).reshape(len(tis), -1).sum(1) / pm.reshape(len(tis), -1).sum(1),
                         "area_cm2": pm.reshape(len(tis), -1).sum(1) / 100.0})
    d = d.merge(info, on="pid")
    dev = dev_patients(e1.patient.to_numpy()); d = d[~d.patient.isin(dev)].reset_index(drop=True)
    rng = np.random.default_rng(0)

    def ci(x, pat):
        upat = np.unique(pat); grp = [np.flatnonzero(pat == u) for u in upat]
        s = np.array([x[g].sum() for g in grp]); n = np.array([len(g) for g in grp])
        b = rng.integers(0, len(upat), (4000, len(upat))); nn = n[b].sum(1); m = s[b].sum(1)[nn > 0] / nn[nn > 0]
        return np.percentile(m, 2.5), np.percentile(m, 97.5)

    d["g_tbr"] = d.Y2_lam / d.Y0_lam; d["g_rew"] = d.Y2_reward / d.Y0_reward; d["g_htq"] = d.Y2_htq / d.Y0_htq
    q = d.density.quantile([1 / 3, 2 / 3]).to_numpy(); qa = d.area_cm2.quantile([1 / 3, 2 / 3]).to_numpy()
    groups = [("Distance of the target from the center (mm)", "dist", [(0, 15), (15, 30), (30, 100)]),
              ("Breast density (gland fraction)", "density", [(0, q[0]), (q[0], q[1]), (q[1], 1.01)]),
              ("Slice area (cm2)", "area_cm2", [(0, qa[0]), (qa[0], qa[1]), (qa[1], 1e9)]),
              ("Angle between the target direction and the nearest fixed antenna (degrees)", "ang_off", [(0, 7.5), (7.5, 15), (15, 22.6)])]
    L = [f"E7 subgroups: remaining 94 patients, {len(d)} targets. Gain = target-specific layout (Y2) / fixed 8 (Y0), mean [95% CI, patient bootstrap].", ""]
    for title, col, bins in groups:
        L.append(title)
        L.append("  interval        | n_tgt | n_pat | Y0 TBR | Y0 HTQ | TBR gain             | HTQ ratio            | TBR/HTQ gain")
        for lo, hi in bins:
            s = d[(d[col] >= lo) & (d[col] < hi)]; pat = s.patient.to_numpy()
            cells = []
            for c in ("g_tbr", "g_htq", "g_rew"):
                x = s[c].to_numpy(); l_, h_ = ci(x, pat); cells.append(f"{x.mean():.2f} [{l_:.2f}, {h_:.2f}]")
            L.append(f"  {lo:6.2f}-{min(hi, 999):6.2f}   | {len(s):5d} | {s.patient.nunique():5d} | {s.Y0_lam.mean():6.2f} | {s.Y0_htq.mean():6.2f} | {cells[0]:20s} | {cells[1]:20s} | {cells[2]}")
        sp = d[[col, "g_tbr", "g_rew"]].corr("spearman")[col]
        L.append(f"  Spearman: TBR gain {sp['g_tbr']:.2f}, TBR/HTQ gain {sp['g_rew']:.2f}")
        L.append("")
    sp0 = d[["Y0_lam", "g_tbr", "Y0_reward", "g_rew"]].corr("spearman")
    L.append(f"Performance of the fixed array vs gain: Spearman(Y0 TBR, TBR gain) {sp0.loc['Y0_lam', 'g_tbr']:.2f}, (Y0 TBR/HTQ, TBR/HTQ gain) {sp0.loc['Y0_reward', 'g_rew']:.2f}")
    pg = d.groupby("patient").g_rew.mean()
    L.append(f"Mean TBR/HTQ gain per patient: smallest {pg.min():.2f}, median {pg.median():.2f}, largest {pg.max():.2f}; patients with a gain below 1.5: {int((pg < 1.5).sum())}/{len(pg)}")
    txt = "\n".join(L); print(txt)
    out = HERE / "results" / "E7_2026-11-20"; out.mkdir(parents=True, exist_ok=True)
    (out / "e7_summary.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
