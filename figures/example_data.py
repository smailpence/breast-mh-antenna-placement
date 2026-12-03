# -*- coding: utf-8 -*-
"""Extracts the SAR maps of the example targets into a small file (for Fig. 1 and Fig. 2).

Selection rule (no manual choice): among the remaining 94 patients, in three groups by distance from the center
(0-15, 15-30, > 30 mm), the target whose TBR/HTQ gain is closest to the median of its group. Excitations come from
results/E2c_2026-11-20/e2c_w.npz (L-BFGS, TBR/HTQ objective). The metrics are recomputed with ma.core.score and
compared with e2c_targets.csv. Loads the whole dataset (about 3 GB), so do not run it at the same time as another
data run.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
from ma.core import matrices, score, OLD_ROWS, ANT_DEG   # noqa: E402
from ma.masks import target_masks                      # noqa: E402

R_TUMOR, MARGIN, SKIN = 5.0, 3.0, 3
OUT = Path(__file__).resolve().parent / "example_data.npz"

d = pd.read_csv(ROOT / "results" / "E2c_2026-11-20" / "e2c_targets.csv")
u = np.unique(pd.read_csv(ROOT / "results" / "E1_2026-11-20" / "e1_targets.csv").patient.to_numpy())
dev = set(np.random.default_rng(0).choice(u, 10, replace=False).tolist())
d = d[~d.patient.isin(dev)].reset_index(drop=True)
assert len(d) == 3868
d["gain"] = d.Y2_reward / d.Y0_reward
picks = []
for lo, hi in ((0, 15), (15, 30), (30, 100)):
    g = d[(d.dist >= lo) & (d.dist < hi)]
    med = g.gain.median()
    r = g.loc[(g.gain - med).abs().idxmin()]
    picks.append(r)
    print(f"distance {lo}-{hi} mm: {len(g)} targets, median gain {med:.3f}; selected pid {int(r.pid)} tid {int(r.tid)} "
          f"patient {r.patient} distance {r.dist:.1f} mm gain {r.gain:.3f}")

W = np.load(ROOT / "results" / "E2c_2026-11-20" / "e2c_w.npz")
wkey = {(int(p), int(t)): i for i, (p, t) in enumerate(zip(W["pid"], W["tid"]))}
z = np.load(ROOT / "data" / "dataset_ali24.npz", allow_pickle=False)
print("arrays in the file:", z.files)
pids = z["pids"].tolist()
x, y = z["x_mm"], z["y_mm"]
X, Y = np.meshgrid(x, y)
tissue_all, sigma_all, rho_all, eps_all = z["tissue"], z["sigma"], z["rho"], z["eps"] if "eps" in z.files else None
Ez = z["Ez"]
out = dict(x=x, y=y, ant_deg=ANT_DEG, old_rows=OLD_ROWS)
for n, r in enumerate(picks):
    pid, tid = int(r.pid), int(r.tid)
    j = pids.index(pid)
    tis = tissue_all[j]; pm = tis > 0; skin = tis == SKIN
    cp = (sigma_all[j] / (2 * np.maximum(rho_all[j], 1e-12)))[pm].astype(np.float64)
    tum, hea = target_masks(X, Y, pm, np.array([[r.cx, r.cy]]), r_tumor_mm=R_TUMOR, risk_margin_mm=MARGIN, excluded=skin)
    tum, hea = tum[0], hea[0]
    Ep = Ez[j][:, pm].astype(np.complex128)
    A, B = matrices(Ep, cp, tum[pm], hea[pm])
    # check: the field of each antenna should peak at the tissue pixel nearest to its own angle (angle rule 90 + 15k degrees)
    xp, yp = X[pm], Y[pm]
    amp = np.abs(Ep)
    pk = amp.argmax(1)
    d_ang = np.abs((np.degrees(np.arctan2(yp[pk], xp[pk])) - ANT_DEG + 180) % 360 - 180)
    print(f"   antenna angle check: difference between the direction of the strongest field and the antenna angle, median {np.median(d_ang):.1f}°, maximum {d_ang.max():.1f}°")
    assert np.median(d_ang) < 15, "antenna angle rule does not hold"
    if n == 1:                                           # for Fig. 1: matrices and the field amplitude of three antennas
        out["fig1_A"] = A; out["fig1_B"] = B
        for k in (2, 10, 18):
            m = np.full(pm.shape, np.nan); m[pm] = amp[k]
            out[f"fig1_E{k}"] = m.astype(np.float32)
    i = wkey[(pid, tid)]
    for step in ("Y0", "Y2"):
        w = W[f"{step}_w"][i]
        S = np.flatnonzero(np.abs(w) > 0)
        sc = score(w, Ep, cp, tum[pm], hea[pm], B, S, ~skin[pm])
        ref_t, ref_h = float(r[f"{step}_tbr"]), float(r[f"{step}_htq"])
        assert abs(sc["tbr"] / ref_t - 1) < 1e-6 and abs(sc["htq"] / ref_h - 1) < 1e-6, (sc["tbr"], ref_t, sc["htq"], ref_h)
        E = w @ Ep
        sar = np.full(pm.shape, np.nan); sar[pm] = cp * np.abs(E) ** 2
        out[f"t{n}_{step}_sar"] = sar.astype(np.float32)
        out[f"t{n}_{step}_w"] = w
        out[f"t{n}_{step}_tbr"] = sc["tbr"]; out[f"t{n}_{step}_htq"] = sc["htq"]
        print(f"   {step}: antennas {S.tolist()}  TBR {sc['tbr']:.2f}  HTQ {sc['htq']:.2f}")
    out[f"t{n}_tissue"] = tis; out[f"t{n}_tumor"] = tum; out[f"t{n}_hea"] = hea
    out[f"t{n}_sigma"] = sigma_all[j].astype(np.float32)
    if eps_all is not None:
        out[f"t{n}_eps"] = eps_all[j].astype(np.float32)
    out[f"t{n}_meta"] = np.array([pid, tid, r.cx, r.cy, r.dist, r.gain], dtype=np.float64)
    print("   tissue labels:", np.unique(tis).tolist())
np.savez_compressed(OUT, **out)
print("written:", OUT, f"{OUT.stat().st_size / 1e3:.0f} kB")
