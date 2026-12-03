# -*- coding: utf-8 -*-
"""Check: does the TBR-optimal layout change when the regularization (REG = 1e-9) is removed?

For each target, lambda_max(A_S, B_S) of all 19 305 feasible layouts is computed without regularization (exhaustive enumeration).
The best layout is compared with the (regularized) exhaustive enumeration of E1 and with the branch-and-bound layout of E4.
Input: results/E1_2026-11-20/e1_matrices.npz (A, B), e1_targets.csv, results/E4_K3_2026-11-20/e4_rule.csv.
Output: results/BNB_UNREG_2026-12-01/. The dataset is not loaded.
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from ma.core import subsets   # noqa: E402

OUT = HERE / "results" / "BNB_UNREG_2026-12-01"
SUBS = subsets(8, 2).astype(np.intp)


def lam_noreg(A, B):
    As = A[SUBS[:, :, None], SUBS[:, None, :]]; Bs = B[SUBS[:, :, None], SUBS[:, None, :]]
    Lc = np.linalg.cholesky(Bs)                            # no regularization
    X = np.linalg.solve(Lc, As)
    Y = np.linalg.solve(Lc, X.conj().transpose(0, 2, 1))
    return np.linalg.eigvalsh(Y)[:, -1]


def work(args):
    i, A, B = args
    v = lam_noreg(A, B)
    o = np.argsort(v)[::-1][:2]
    return i, " ".join(map(str, SUBS[o[0]])), float(v[o[0]]), float(v[o[1]])


def main():
    sys.stdout.reconfigure(encoding="utf-8"); t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    M = np.load(HERE / "results" / "E1_2026-11-20" / "e1_matrices.npz")
    d = pd.read_csv(HERE / "results" / "E1_2026-11-20" / "e1_targets.csv", usecols=["pid", "tid", "Y2_lam", "Y2_subset"])
    e = pd.read_csv(HERE / "results" / "E4_K3_2026-11-20" / "e4_rule.csv", usecols=["pid", "tid", "BB_tbr", "BB_subset"])
    assert len(SUBS) == 19305 and (M["pid"] == d.pid.to_numpy()).all() and (M["tid"] == d.tid.to_numpy()).all()
    d = d.merge(e, on=["pid", "tid"], how="left", validate="one_to_one"); assert d.BB_subset.notna().all()
    A, B = M["A"], M["B"]; rows = [None] * len(d)
    with ProcessPoolExecutor(6) as ex:
        for k, (i, s, v1, v2) in enumerate(ex.map(work, ((i, A[i], B[i]) for i in range(len(d))), chunksize=8)):
            rows[i] = (s, v1, v2)
            if (k + 1) % 500 == 0:
                print(f"{k + 1}/{len(d)}  {time.time() - t0:.0f} s", flush=True)
    d["NR_subset"] = [r[0] for r in rows]; d["NR_lam"] = [r[1] for r in rows]; d["NR_lam2"] = [r[2] for r in rows]
    d["same_E1"] = d.NR_subset == d.Y2_subset; d["same_BB"] = d.NR_subset == d.BB_subset
    d["rel_diff_E1"] = d.NR_lam / d.Y2_lam - 1; d["rel_diff_BB"] = d.NR_lam / d.BB_tbr - 1; d["gap_to_second"] = 1 - d.NR_lam2 / d.NR_lam
    d.to_csv(OUT / "bnb_unreg.csv", index=False)
    L = [f"Unregularized exhaustive-enumeration check, {time.strftime('%Y-%m-%d %H:%M')}: {len(d)} targets, 19 305 layouts, time {(time.time() - t0) / 60:.1f} min",
         f"Best unregularized layout = E1 exhaustive enumeration (regularized): {int(d.same_E1.sum())}/{len(d)}",
         f"Best unregularized layout = E4 branch-and-bound: {int(d.same_BB.sum())}/{len(d)}",
         f"Relative difference of the best TBR, unregularized / E1 - 1: largest absolute {d.rel_diff_E1.abs().max():.2e}, median {d.rel_diff_E1.abs().median():.2e}",
         f"Relative difference of the best TBR, unregularized / branch-and-bound - 1: largest absolute {d.rel_diff_BB.abs().max():.2e}",
         f"Relative difference between the best and the second-best layout: smallest {d.gap_to_second.min():.2e}, median {d.gap_to_second.median():.2e}; targets with a gap below 1e-8: {int((d.gap_to_second < 1e-8).sum())}"]
    (OUT / "bnb_unreg_summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
