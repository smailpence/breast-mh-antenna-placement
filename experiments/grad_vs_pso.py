"""Compares gradient refinement (Adam and L-BFGS, both started from the eigenvector) with PSO on the same targets and layouts.

PSO results are read from the CSV of the E2 run (e2_partial.csv or e2_target_layouts.csv).
python experiments/grad_vs_pso.py --csv results/E2_development_2026-11-20/e2_partial.csv [--max-slices 6]
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from ma.core import matrices, best_excitation            # noqa: E402
from ma.grad import GradObjective, adam, lbfgs           # noqa: E402
from ma.masks import target_masks                     # noqa: E402

VARIANTS = [("adam_30_lr0.05", dict(kind="adam", steps=30, lr=0.05)),
            ("adam_100_lr0.05", dict(kind="adam", steps=100, lr=0.05)),
            ("adam_100_lr0.1", dict(kind="adam", steps=100, lr=0.1)),
            ("adam_300_lr0.05", dict(kind="adam", steps=300, lr=0.05)),
            ("lbfgs_200", dict(kind="lbfgs", maxiter=200))]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--csv", required=True); ap.add_argument("--max-slices", type=int, default=6)
    ap.add_argument("--out", default="")
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    pso = pd.read_csv(a.csv)
    pids = pso.pid.drop_duplicates().to_numpy()[:a.max_slices]; pso = pso[pso.pid.isin(pids)]
    E1 = pd.read_csv(HERE / "results" / "E1_2026-11-20" / "e1_targets.csv")
    z = np.load(HERE / "data" / "dataset_ali24.npz", allow_pickle=False)
    allp = z["pids"].tolist(); X, Y = np.meshgrid(z["x_mm"], z["y_mm"])
    Ez = z["Ez"]; tissue = z["tissue"]; sigma = z["sigma"]; rho = z["rho"]
    rows = []; t_all = time.time()
    for pid in pids:
        j = allp.index(int(pid)); pm = tissue[j] > 0; skin = tissue[j] == 3
        cp = (sigma[j] / (2 * np.maximum(rho[j], 1e-12)))[pm].astype(np.float64)
        Ep = Ez[j][:, pm].astype(np.complex128)
        g = pso[pso.pid == pid]; tids = sorted(g.tid.unique())
        cen = E1.set_index(["pid", "tid"]).loc[[(pid, t) for t in tids], ["cx", "cy"]].to_numpy()
        tum, hea = target_masks(X, Y, pm, cen, r_tumor_mm=5.0, risk_margin_mm=3.0, excluded=skin)
        for i, tid in enumerate(tids):
            tm, hm = tum[i, pm], hea[i, pm]
            A, B = matrices(Ep, cp, tm, hm)
            EhS_all = Ep[:, hm] * np.sqrt(cp[hm])[None]
            for _, r in g[g.tid == tid].iterrows():
                S = np.array(list(map(int, r.subset.split())))
                lam, w = best_excitation(A, B, S); w0 = w[S]
                obj = GradObjective(A[np.ix_(S, S)], B[np.ix_(S, S)], EhS_all[S])
                l0, _, t0, h0 = obj.value_grad(w0 / np.linalg.norm(w0))
                row = dict(pid=pid, tid=tid, step=r.step, rank=r["rank"], pso_reward=r.pso_reward, pso_tbr=r.pso_tbr,
                           pso_htq=r.pso_htq, eig_reward=np.exp(l0), eig_check=np.exp(l0) / r.eig_reward - 1)
                for name, v in VARIANTS:
                    t1 = time.perf_counter()
                    res = adam(obj, w0, steps=v["steps"], lr=v["lr"]) if v["kind"] == "adam" else lbfgs(obj, w0, v["maxiter"])
                    row[f"{name}_ms"] = (time.perf_counter() - t1) * 1e3
                    row[f"{name}_reward"] = res["reward"]; row[f"{name}_tbr"] = res["tbr"]; row[f"{name}_htq"] = res["htq"]
                rows.append(row)
        print(f"  slice {pid}: {len(rows)} rows, {time.time() - t_all:.0f} s", flush=True)
    d = pd.DataFrame(rows)
    out = Path(a.out) if a.out else HERE / "results" / f"GRAD_{time.strftime('%Y-%m-%d')}"
    out.mkdir(parents=True, exist_ok=True); d.to_csv(out / "grad_vs_pso.csv", index=False)
    L = [f"Gradient refinement and PSO, {time.strftime('%Y-%m-%d %H:%M')}: {len(d)} (target, layout) pairs, "
         f"{d.groupby(['pid', 'tid']).ngroups} targets, {len(pids)} slices",
         f"Eigenvector reward check (relative difference to the E2 CSV, maximum): {d.eig_check.abs().max():.1e}",
         f"PSO / eigenvector reward ratio, median {np.median(d.pso_reward / d.eig_reward):.3f}", "",
         "Method              | reward/PSO mean | median  | 5th pct  | minimum  | >=0.99 share | >1 share | time ms median"]
    for name, _ in VARIANTS:
        q = d[f"{name}_reward"] / d.pso_reward
        L.append(f"{name:19s} | {q.mean():15.3f} | {q.median():7.3f} | {q.quantile(0.05):8.3f} | {q.min():8.3f} | "
                 f"{np.mean(q >= 0.99):12.0%} | {np.mean(q > 1):8.0%} | {d[f'{name}_ms'].median():.1f}")
    best = d.loc[:, [f"{n}_reward" for n, _ in VARIANTS]].max(1) / d.pso_reward
    L.append(f"{'best (all methods)':19s} | {best.mean():15.3f} | {best.median():7.3f} | {best.quantile(0.05):8.3f} | {best.min():8.3f} | "
             f"{np.mean(best >= 0.99):12.0%} | {np.mean(best > 1):8.0%} |")
    txt = "\n".join(L); print(txt); (out / "grad_summary.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
