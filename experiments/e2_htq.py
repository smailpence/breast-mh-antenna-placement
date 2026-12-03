"""E2: HTQ and two-stage selection.

For each target, the excitation is refined by PSO for the TBR/HTQ objective (warm start from the eigenvector) for Y0 (fixed 8)
and for each of the best K layouts of Y2 by TBR. Then the layout with the best reward is selected. The sensitivity to K
(1, 5, 10, 20) is measured on the development set.

python experiments/e2_htq.py --patients development [--K 20] [--workers 8] [--max-targets 0]
python experiments/e2_htq.py --patients all --K <selected>
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, sys, time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from ma.core import matrices, best_excitation, OLD_ROWS   # noqa: E402
from ma.pso import FastEvaluator as Evaluator, run_pso    # noqa: E402  (numba, tests/test_pso.py)

R_TUMOR, MARGIN, SKIN = 5.0, 3.0, 3
E1 = HERE / "results" / "E1_2026-11-20"
N_DEV_PATIENTS = 10


def dev_patients(patients):
    u = np.unique(patients); rng = np.random.default_rng(0)
    return set(rng.choice(u, N_DEV_PATIENTS, replace=False).tolist())


def run_slice(job):
    pid, Ep, cp, tums, heas, tids, tops, K = job
    out = []
    for tid, tum, hea, top in zip(tids, tums, heas, tops):
        A, B = matrices(Ep, cp, tum, hea)
        layouts = [("Y0", 0, OLD_ROWS)] + [("Y2", r, top[r]) for r in range(K)]
        for step, rank, S in layouts:
            S = np.asarray(S, dtype=np.intp)
            lam, w = best_excitation(A, B, S)
            ev = Evaluator(Ep[S], cp, tum, hea)
            r0, t0, h0 = ev(w[S][None])
            res = run_pso(ev, len(S), w0=w[S], seed=int(pid) * 1000 + int(tid) * 50 + rank)
            out.append(dict(pid=pid, tid=tid, step=step, rank=rank, subset=" ".join(map(str, S)), eig_tbr=float(t0[0]),
                            eig_htq=float(h0[0]), eig_reward=float(r0[0]), pso_tbr=res["tbr"], pso_htq=res["htq"],
                            pso_reward=res["reward"], iters=res["iters"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", choices=["development", "all", "remaining"], default="development")
    ap.add_argument("--K", type=int, default=20); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-targets", type=int, default=0); ap.add_argument("--out", default="")
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    from ma.masks import target_masks
    df = pd.read_csv(E1 / "e1_targets.csv"); top = np.load(E1 / "e1_top.npz")["Y2_top_subsets"]
    dev = dev_patients(df.patient.to_numpy())
    sel = df.patient.isin(dev) if a.patients == "development" else ~df.patient.isin(dev) if a.patients == "remaining" else np.ones(len(df), bool)
    idx = np.flatnonzero(sel)
    if a.max_targets:
        idx = idx[:a.max_targets]
    z = np.load(HERE / "data" / "dataset_ali24.npz", allow_pickle=False)
    pids = z["pids"].tolist(); pidx = {p: i for i, p in enumerate(pids)}
    X, Y = np.meshgrid(z["x_mm"], z["y_mm"])
    Ez = z["Ez"]; tissue = z["tissue"]; sigma = z["sigma"]; rho = z["rho"]   # npz re-reads the file on every access, so load once
    sub = df.iloc[idx]
    print(f"{a.patients}: {len(sub)} targets, {sub.pid.nunique()} slices, {sub.patient.nunique()} patients, K = {a.K}, {a.workers} processes "
          f"(development patients: {sorted(dev)})", flush=True)

    def jobs():
        for pid, g in sub.groupby("pid", sort=False):
            j = pidx[int(pid)]
            pm = tissue[j] > 0; skin = tissue[j] == SKIN
            cp = (sigma[j] / (2 * np.maximum(rho[j], 1e-12)))[pm].astype(np.float64)
            tum, hea = target_masks(X, Y, pm, g[["cx", "cy"]].to_numpy(), r_tumor_mm=R_TUMOR, risk_margin_mm=MARGIN, excluded=skin)
            yield (int(pid), Ez[j][:, pm], cp, tum[:, pm], hea[:, pm], g.tid.tolist(), top[g.index.to_numpy(), :a.K], a.K)

    out = Path(a.out) if a.out else HERE / "results" / f"E2_{a.patients}_{time.strftime('%Y-%m-%d')}"
    out.mkdir(parents=True, exist_ok=True)
    part_csv = out / "e2_partial.csv"
    if part_csv.exists():
        part_csv.unlink()
    rows = []; n_sl = sub.pid.nunique(); done = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        it = jobs(); pending = set()
        for _ in range(2 * a.workers):
            try:
                pending.add(ex.submit(run_slice, next(it)))
            except StopIteration:
                break
        while pending:
            fin, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in fin:
                res = f.result(); rows += res; done += 1
                pd.DataFrame(res).to_csv(part_csv, mode="a", header=not part_csv.exists(), index=False)
                try:
                    pending.add(ex.submit(run_slice, next(it)))
                except StopIteration:
                    pass
                if done % 10 == 0 or done == n_sl:
                    el = time.time() - t0
                    print(f"  {done}/{n_sl} slices, {el / 60:.1f} min, remaining ~{el / done * (n_sl - done) / 60:.0f} min", flush=True)
    r = pd.DataFrame(rows).merge(df[["pid", "tid", "patient", "dist"]], on=["pid", "tid"])
    r.to_csv(out / "e2_target_layouts.csv", index=False)
    txt = summarize(r, a.K, time.time() - t0); print(txt)
    (out / "e2_summary.txt").write_text(txt + "\n", encoding="utf-8")


def summarize(r, Kmax, elapsed):
    y0 = r[r.step == "Y0"].set_index(["pid", "tid"]); y2 = r[r.step == "Y2"]
    pat = y0.patient.to_numpy(); upat = np.unique(pat); rng = np.random.default_rng(0)
    grp = [np.flatnonzero(pat == u) for u in upat]

    def ci(x):
        s = np.array([x[g].sum() for g in grp]); n = np.array([len(g) for g in grp])
        b = rng.integers(0, len(upat), (4000, len(upat)))
        m = s[b].sum(1) / n[b].sum(1)
        return np.percentile(m, 2.5), np.percentile(m, 97.5)

    L = [f"E2, {time.strftime('%Y-%m-%d %H:%M')}: {len(y0)} targets, {len(upat)} patients, best {Kmax} layouts in Y2, time {elapsed / 60:.0f} min",
         f"PSO iteration median {r.iters.median():.0f}, stopped before 500 by the patience criterion {np.mean(r.iters < 500):.0%}",
         "", "Layout and excitation                       | TBR mean | HTQ mean | TBR/HTQ mean | TBR / Y0-PSO [95% CI] | HTQ / Y0-PSO [95% CI]"]
    base_t = y0.pso_tbr; base_h = y0.pso_htq
    L.append(f"Y0, eigenvector (TBR only)                 | {y0.eig_tbr.mean():8.2f} | {y0.eig_htq.mean():8.2f} | {y0.eig_reward.mean():12.2f} |")
    L.append(f"Y0, PSO (TBR/HTQ)                          | {y0.pso_tbr.mean():8.2f} | {y0.pso_htq.mean():8.2f} | {y0.pso_reward.mean():12.2f} | 1                     | 1")
    for K in [k for k in (1, 5, 10, 20) if k <= Kmax]:
        g = y2[y2["rank"] < K]
        best = g.loc[g.groupby(["pid", "tid"]).pso_reward.idxmax()].set_index(["pid", "tid"]).loc[y0.index]
        rt = (best.pso_tbr / base_t).to_numpy(); rh = (best.pso_htq / base_h).to_numpy()
        lt, ht = ci(rt); lh, hh = ci(rh)
        L.append(f"Y2, PSO on the best {K:2d} TBR layouts, selected by reward | {best.pso_tbr.mean():8.2f} | {best.pso_htq.mean():8.2f} | "
                 f"{best.pso_reward.mean():12.2f} | {rt.mean():.3f} [{lt:.3f}, {ht:.3f}]  | {rh.mean():.3f} [{lh:.3f}, {hh:.3f}]")
    e = y2[y2["rank"] == 0].set_index(["pid", "tid"]).loc[y0.index]
    L.append(f"Y2, best TBR layout, eigenvector           | {e.eig_tbr.mean():8.2f} | {e.eig_htq.mean():8.2f} | {e.eig_reward.mean():12.2f} | "
             f"{(e.eig_tbr / base_t).mean():.3f}                 | {(e.eig_htq / base_h).mean():.3f}")
    g = y2.loc[y2.groupby(["pid", "tid"]).pso_reward.idxmax()]
    L.append("")
    L.append(f"TBR rank of the best reward (0 = best TBR layout): share of rank 0 {np.mean(g['rank'] == 0):.0%}, "
             f"rank < 5 {np.mean(g['rank'] < 5):.0%}, rank < 10 {np.mean(g['rank'] < 10):.0%}; median {g['rank'].median():.0f}")
    L.append(f"Median reward gain of PSO over the eigenvector: Y0 {np.median(y0.pso_reward / y0.eig_reward):.2f}, "
             f"Y2 rank 0 {np.median(e.pso_reward / e.eig_reward):.2f}")
    return "\n".join(L)


if __name__ == "__main__":
    main()
