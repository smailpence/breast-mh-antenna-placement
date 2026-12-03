"""E4 (step 1): where do the selected antennas go relative to the target direction? Statistics only; the rule is tested in e4_rule.py.

Input: results/E2c_*/e2c_targets.csv (Y2 layout selected by TBR/HTQ) and the Y2 layout from E1 that is best by TBR.
Relative angle = antenna angle - target direction (az), rounded to 15-degree bins. The rule is derived from the development patients.

python experiments/e4_distribution.py [--e2c results/E2c_2026-11-20]
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "experiments"))
from ma.core import ANT_DEG, NPOS       # noqa: E402
from e2b_grad import dev_patients       # noqa: E402

E1 = HERE / "results" / "E1_2026-11-20"
BINS = [(0, 15), (15, 30), (30, 100)]


def rel_bins(sub, az):
    """Bin index of the selected antennas relative to the target direction, -11..12 (0 = target direction)."""
    d = (ANT_DEG[sub] - az + 180.0) % 360.0 - 180.0
    return np.round(d / 15.0).astype(int)


def stats(subs, az):
    occ = np.zeros((len(subs), 13)); near = np.zeros(len(subs)); maxgap = np.zeros(len(subs)); gapdir = np.zeros(len(subs))
    ngap2 = np.zeros(len(subs)); span = np.zeros(len(subs))
    for i, (S, a) in enumerate(zip(subs, az)):
        S = np.sort(np.asarray(S)); d = (ANT_DEG[S] - a + 180.0) % 360.0 - 180.0
        b = np.minimum(np.round(np.abs(d) / 15.0).astype(int), 12)
        np.add.at(occ[i], b, 1)
        near[i] = np.sum(np.abs(d) < 90.0)
        g = np.diff(np.concatenate([S, S[:1] + NPOS])); j = int(np.argmax(g))
        maxgap[i] = g[j] * 15.0; ngap2[i] = np.sum(g == 2)
        mid = ANT_DEG[S[j]] + g[j] * 7.5                                  # center angle of the largest gap
        gapdir[i] = abs((mid - a + 180.0) % 360.0 - 180.0)
        span[i] = 360.0 - maxgap[i]
    return occ, near, maxgap, gapdir, ngap2, span


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--e2c", default=str(HERE / "results" / "E2c_2026-11-20"))
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    d = pd.read_csv(Path(a.e2c) / "e2c_targets.csv")
    e1 = pd.read_csv(E1 / "e1_targets.csv")[["pid", "tid", "Y2_subset"]].rename(columns={"Y2_subset": "tbr_subset"})
    d = d.merge(e1, on=["pid", "tid"])
    dev = dev_patients(pd.read_csv(E1 / "e1_targets.csv").patient.to_numpy())
    parse = lambda s: np.array(list(map(int, s.split())))
    L = ["E4 layout pattern: distribution of the 8 selected antennas relative to the target direction (Y2, adjacent spacing at least 30 degrees)",
         "Occupancy = probability that a position at that relative angle (|antenna angle - target direction|, 15-degree bin) is selected. There is one position at 0 and 180 degrees and two positions in the other bins.", ""]
    for setname, sel in (("Development 10 patients (the rule is derived from these)", d.patient.isin(dev)), ("Remaining 94 patients", ~d.patient.isin(dev))):
        s = d[sel]
        L.append(f"== {setname}: {len(s)} targets ==")
        for crit, col in (("selected by TBR/HTQ", "Y2_subset"), ("best by TBR", "tbr_subset")):
            L.append(f"-- {crit} --")
            for lo, hi in BINS + [(0, 100)]:
                g = s[(s.dist >= lo) & (s.dist < hi)]
                occ, near, maxgap, gapdir, ngap2, span = stats([parse(x) for x in g[col]], g.az.to_numpy())
                npos = np.array([1] + [2] * 11 + [1])
                p = occ.mean(0) / npos
                L.append(f"  distance from center {lo}-{hi} mm ({len(g)} targets): mean number of antennas on the target side (|angle| < 90) {near.mean():.2f}; "
                         f"largest gap mean {maxgap.mean():.0f} degrees (median {np.median(maxgap):.0f}), angle between the gap and the target direction, median {np.median(gapdir):.0f}; "
                         f"mean number of 30-degree adjacent spacings {ngap2.mean():.2f} / 8")
                L.append("     occupancy 0..180 degrees: " + " ".join(f"{x:.2f}" for x in p))
                L.append("     distribution of the largest gap (degrees: fraction): " + ", ".join(
                    f"{int(v)}: {np.mean(maxgap == v):.0%}" for v in np.unique(maxgap) if np.mean(maxgap == v) >= 0.03))
            L.append("")
        same = np.mean(s.Y2_subset == s.tbr_subset)
        ov = np.mean([len(set(parse(x)) & set(parse(y))) for x, y in zip(s.Y2_subset, s.tbr_subset)])
        L.append(f"  Fraction of targets where the TBR/HTQ selection and the TBR selection are the same layout: {same:.0%}; mean number of common antennas {ov:.2f} / 8")
        L.append("")
    txt = "\n".join(L); print(txt)
    out = HERE / "results" / "E4_2026-11-20"; out.mkdir(parents=True, exist_ok=True)
    (out / "e4_distribution.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
