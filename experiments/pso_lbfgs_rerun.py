"""Rerun of the comparison between PSO and eigenvector + L-BFGS with the current code.

PSO values are read from the CSV of the E2 development run (10,605 target-layout pairs). L-BFGS is rerun on the same
pairs with the current ma/grad.py. The paper reports the result as "on par with PSO".

python experiments/pso_lbfgs_rerun.py
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "experiments"))
from ma.core import matrices       # noqa: E402
from e2b_grad import refine        # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    from ma.masks import target_masks
    pso = pd.read_csv(HERE / "results" / "E2_development_2026-11-20" / "e2_target_layouts.csv")
    E1 = pd.read_csv(HERE / "results" / "E1_2026-11-20" / "e1_targets.csv").set_index(["pid", "tid"])
    z = np.load(HERE / "data" / "dataset_ali24.npz", allow_pickle=False)
    allp = z["pids"].tolist(); X, Y = np.meshgrid(z["x_mm"], z["y_mm"])
    Ez = z["Ez"]; tissue = z["tissue"]; sigma = z["sigma"]; rho = z["rho"]
    rows = []; t0 = time.time()
    for n, (pid, g) in enumerate(pso.groupby("pid", sort=False)):
        j = allp.index(int(pid)); pm = tissue[j] > 0; skin = tissue[j] == 3
        cp = (sigma[j] / (2 * np.maximum(rho[j], 1e-12)))[pm].astype(np.float64)
        Ep = Ez[j][:, pm].astype(np.complex128)
        tids = sorted(g.tid.unique())
        cen = E1.loc[[(pid, t) for t in tids], ["cx", "cy"]].to_numpy()
        tum, hea = target_masks(X, Y, pm, cen, r_tumor_mm=5.0, risk_margin_mm=3.0, excluded=skin)
        for i, tid in enumerate(tids):
            tm, hm = tum[i, pm], hea[i, pm]
            A, B = matrices(Ep, cp, tm, hm); EhS = Ep[:, hm] * np.sqrt(cp[hm])[None]
            for _, r in g[g.tid == tid].iterrows():
                S = np.array(list(map(int, r.subset.split())))
                t1 = time.perf_counter(); lam, er, _, _, res = refine(A, B, EhS, S)
                rows.append(dict(pid=pid, tid=tid, step=r.step, subset=r.subset, pso_reward=r.pso_reward, eig_reward=er,
                                 lbfgs_reward=res["reward"], ms=(time.perf_counter() - t1) * 1e3))
        if (n + 1) % 20 == 0:
            print(f"  {n + 1} slices, {len(rows)} pairs, {time.time() - t0:.0f} s", flush=True)
    d = pd.DataFrame(rows); q = d.lbfgs_reward / d.pso_reward
    out = HERE / "results" / f"GRAD_rerun_{time.strftime('%Y-%m-%d')}"; out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "pso_lbfgs.csv", index=False)
    L = [f"PSO versus eigenvector + L-BFGS, rerun with the current code, {time.strftime('%Y-%m-%d %H:%M')}: {len(d)} pairs, {d.groupby(['pid', 'tid']).ngroups} targets, {d.pid.nunique()} slices",
         f"L-BFGS / PSO reward (TBR/HTQ): mean {q.mean():.5f}, median {q.median():.5f}, minimum {q.min():.5f}, maximum {q.max():.4f}",
         f"Share of pairs with ratio >= 0.999: {np.mean(q >= 0.999):.1%}; share with |ratio - 1| < 0.001: {np.mean(np.abs(q - 1) < 1e-3):.1%}; share with |ratio - 1| < 0.01: {np.mean(np.abs(q - 1) < 1e-2):.1%}",
         f"Eigenvector start / PSO: mean {(d.eig_reward / d.pso_reward).mean():.3f} (contribution of the refinement)",
         f"L-BFGS time per layout, median {d.ms.median():.0f} ms (single process)"]
    txt = "\n".join(L); print(txt); (out / "pso_lbfgs_summary.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
