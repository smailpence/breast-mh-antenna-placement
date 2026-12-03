# -*- coding: utf-8 -*-
"""E13: the cross cells of Table 2. Solutions from the paper are taken as they are, skin excluded (H in the paper).

Six solutions, each scored directly from the SAR distribution (ma.core.score):
  TBR optimization (eigenvector): Y0 fixed uniform, Y1 rotated (E10A Y1_rot), Y2 proposed (E1 Y2_subset).
  TBR/HTQ optimization (L-BFGS): Y0L, Y2L (E2c excitations), Y1L (refined again at the E10A Y1L_rot rotation, same as in E12).
Metrics: tbr, htq, reward = tbr/htq, tc25_ns, tc50_ns (maximum SAR taken in the skinless phantom, definition in the paper), tc25 (skin included).
For the TBR solutions the regularized eigenvalue (lam) is also written: its difference from the TBR computed from the SAR is checked.
Remaining patients only (94 patients, 3868 targets). Loads the dataset, so do not run it at the same time as another run that loads the data.
Output: results/E13_TABLE2_2026-12-02/e13_targets.csv

python experiments/e13_table2.py [--workers 7] [--max-slices N]
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "experiments"))
from ma.core import matrices, best_excitation, score, OLD_ROWS            # noqa: E402
from e2b_grad import dev_patients                                         # noqa: E402
from e12_skin import ROT, lbfgs_w                                         # noqa: E402

R_TUMOR, MARGIN, SKIN = 5.0, 3.0, 3
RES = HERE / "results"
OUT = RES / "E13_TABLE2_2026-12-02"


def run_slice(job):
    pid, Ep, cp, masks, noskin, tids, info, w0s, w2s = job
    out = []
    for i, (tid, (tum, hea)) in enumerate(zip(tids, masks)):
        A, B = matrices(Ep, cp, tum, hea); Eh = Ep[:, hea] * np.sqrt(cp[hea])[None]
        row = dict(pid=pid, tid=tid); sols = {}
        for name, S in (("Y0", OLD_ROWS), ("Y1", ROT[info[i]["Y1_rot"]]), ("Y2", np.asarray(info[i]["Y2_subset"], dtype=np.intp))):
            lam, w = best_excitation(A, B, S); sols[name] = w; row[f"{name}_lam"] = lam
        sols["Y0L"] = w0s[i]; sols["Y2L"] = w2s[i]
        sols["Y1L"] = lbfgs_w(A, B, Eh, ROT[info[i]["Y1L_rot"]])[1]
        for name, w in sols.items():
            r = score(w, Ep, cp, tum, hea, noskin=noskin)
            for k in ("tbr", "htq", "tc25", "tc25_ns", "tc50_ns"):
                row[f"{name}_{k}"] = float(r[k])
            row[f"{name}_reward"] = float(r["tbr"] / r["htq"])
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=7); ap.add_argument("--max-slices", type=int, default=0)
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8"); t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    from ma.masks import target_masks
    df = pd.read_csv(RES / "E1_2026-11-20" / "e1_targets.csv", usecols=["pid", "tid", "patient", "cx", "cy", "dist", "Y2_subset"])
    dev = dev_patients(df.patient.to_numpy())
    W = np.load(RES / "E2c_2026-11-20" / "e2c_w.npz")
    assert (W["pid"] == df.pid.to_numpy()).all() and (W["tid"] == df.tid.to_numpy()).all()
    e10 = pd.read_csv(RES / "E10A_2026-11-22" / "e10a_targets.csv", usecols=["pid", "tid", "Y1_rot", "Y1L_rot"])
    df = df.merge(e10, on=["pid", "tid"], how="left", validate="one_to_one"); df["i"] = np.arange(len(df))
    sub = df[~df.patient.isin(dev)]
    if a.max_slices:
        sub = sub[sub.pid.isin(sub.pid.drop_duplicates().to_numpy()[:a.max_slices])]
    z = np.load(HERE / "data" / "dataset_ali24.npz", allow_pickle=False)
    pidx = {p: i for i, p in enumerate(z["pids"].tolist())}
    X, Y = np.meshgrid(z["x_mm"], z["y_mm"])
    Ez = z["Ez"]; tissue = z["tissue"]; sigma = z["sigma"]; rho = z["rho"]
    print(f"{len(sub)} targets, {sub.pid.nunique()} slices, {sub.patient.nunique()} patients, {a.workers} processes", flush=True)

    def jobs():
        for pid, g in sub.groupby("pid", sort=False):
            j = pidx[int(pid)]; pm = tissue[j] > 0; noskin = (tissue[j] != SKIN)[pm]
            cp = (sigma[j] / (2 * np.maximum(rho[j], 1e-12)))[pm].astype(np.float64)
            tum, hea = target_masks(X, Y, pm, g[["cx", "cy"]].to_numpy(), r_tumor_mm=R_TUMOR, risk_margin_mm=MARGIN, excluded=tissue[j] == SKIN)
            masks = [(t_, h_) for t_, h_ in zip(tum[:, pm], hea[:, pm])]
            info = [dict(Y2_subset=list(map(int, str(r.Y2_subset).split())), Y1_rot=int(r.Y1_rot), Y1L_rot=int(r.Y1L_rot)) for r in g.itertuples()]
            ii = g.i.to_numpy()
            yield (int(pid), Ez[j][:, pm].astype(np.complex128), cp, masks, noskin, g.tid.tolist(), info, W["Y0_w"][ii], W["Y2_w"][ii])

    rows = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for k, res in enumerate(ex.map(run_slice, jobs(), chunksize=2)):
            rows += res
            if (k + 1) % 100 == 0:
                print(f"  {k + 1} slices, {(time.time() - t0) / 60:.1f} min", flush=True)
    d = pd.DataFrame(rows).merge(df.drop(columns=["i"]), on=["pid", "tid"], how="left", validate="one_to_one")
    # check: are the values in the paper (E10A and E2c) reproduced
    e10n = pd.read_csv(RES / "E10A_2026-11-22" / "e10a_targets.csv",
                       usecols=["pid", "tid", "Y0_nom_tbr", "Y1_nom_tbr", "Y2_nom_tbr", "Y0L_nom_htq", "Y1L_nom_htq", "Y2L_nom_htq",
                                "Y0L_nom_reward", "Y1L_nom_reward", "Y2L_nom_reward", "Y1L_tc25_ns"])
    e10n = e10n.rename(columns={"Y1L_tc25_ns": "p_Y1L_tc25"})
    e2c = pd.read_csv(RES / "E2c_2026-11-20" / "e2c_targets.csv", usecols=["pid", "tid", "Y0_tc25_ns", "Y2_tc25_ns"]).rename(
        columns={"Y0_tc25_ns": "p_Y0L_tc25", "Y2_tc25_ns": "p_Y2L_tc25"})
    c = d.merge(e10n, on=["pid", "tid"]).merge(e2c, on=["pid", "tid"])
    err = {"TBR": max((c[f"{s}_tbr"] / c[f"{s}_nom_tbr"] - 1).abs().max() for s in ("Y0", "Y1", "Y2")),
           "HTQ": max((c[f"{s}L_htq"] / c[f"{s}L_nom_htq"] - 1).abs().max() for s in ("Y0", "Y1", "Y2")),
           "TBR/HTQ": max((c[f"{s}L_reward"] / c[f"{s}L_nom_reward"] - 1).abs().max() for s in ("Y0", "Y1", "Y2")),
           "TC25": max((c[f"{s}L_tc25_ns"] - c[f"p_{s}L_tc25"]).abs().max() for s in ("Y0", "Y1", "Y2"))}
    print("check, largest difference from the values in the paper: " + ", ".join(f"{k} {v:.2e}" for k, v in err.items()), flush=True)
    d.to_csv(OUT / "e13_targets.csv", index=False)
    print(f"done: {len(d)} targets, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
