"""E2b: two-stage selection with the excitation obtained by eigenvector + L-BFGS instead of PSO (ma/grad.py; its equivalence to PSO is checked in experiments/grad_vs_pso.py).

For each target, TBR is computed through the eigenvalue for all 19 305 layouts of Y2. The excitation of the best K layouts (in TBR order)
and of Y0 is refined with L-BFGS for the TBR/HTQ objective. With --full N, all 19 305 layouts are refined on N targets per patient
in the development set: this shows whether the TBR order is sufficient as pre-screening.

python experiments/e2b_grad.py --patients development --K 200 [--full 2] [--workers 8]
python experiments/e2b_grad.py --patients all --K <selected>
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
from ma.core import matrices, best_excitation, lam_max, subsets, OLD_ROWS   # noqa: E402
from ma.grad import GradObjective, lbfgs, eig_rewards                       # noqa: E402

R_TUMOR, MARGIN, SKIN = 5.0, 3.0, 3
E1 = HERE / "results" / "E1_2026-11-20"
N_DEV_PATIENTS = 10
_Y2 = None


def dev_patients(patients):
    u = np.unique(patients); rng = np.random.default_rng(0)
    return set(rng.choice(u, N_DEV_PATIENTS, replace=False).tolist())


def refine(A, B, EhS, S):
    S = np.asarray(S, dtype=np.intp)
    lam, w = best_excitation(A, B, S)
    obj = GradObjective(A[np.ix_(S, S)], B[np.ix_(S, S)], EhS[S])
    l0, _, t0, h0 = obj.value_grad(w[S] / np.linalg.norm(w[S]))
    r = lbfgs(obj, w[S], 200)
    return lam, float(np.exp(l0)), t0, h0, r


def _ranks(key):
    rk = np.empty(len(key), np.int64); rk[np.argsort(-key, kind="stable")] = np.arange(len(key)); return rk


def run_slice(job):
    global _Y2
    if _Y2 is None:
        _Y2 = subsets(8, 2)
    pid, Ep, cp, tums, heas, tids, K, full, ranking = job
    out = []
    for tid, tum, hea, fl in zip(tids, tums, heas, full):
        A, B = matrices(Ep, cp, tum, hea)
        EhS = Ep[:, hea] * np.sqrt(cp[hea])[None]
        t1 = time.perf_counter()
        lam_all = lam_max(A, B, _Y2); tbr_rank = _ranks(lam_all)
        if ranking == "reward":
            rew_all, _ = eig_rewards(A, B, EhS, _Y2); reward_rank = _ranks(rew_all); key = rew_all
        else:
            reward_rank = np.full(len(_Y2), -1); key = lam_all
        t_pre = (time.perf_counter() - t1) * 1e3
        order = np.argsort(-key, kind="stable")
        n = len(order) if fl else K
        lays = [("Y0", 0, -1, -1, OLD_ROWS)] + [("Y2", r, tbr_rank[order[r]], reward_rank[order[r]], _Y2[order[r]]) for r in range(n)]
        for step, rank, tr, rew_rank, S in lays:
            t1 = time.perf_counter()
            lam, er, et, eh, r = refine(A, B, EhS, S)
            out.append(dict(pid=pid, tid=tid, step=step, rank=rank, tbr_rank=tr, reward_rank=rew_rank, full=bool(fl),
                            subset=" ".join(map(str, S)), eig_tbr=et, eig_htq=eh, eig_reward=er, g_tbr=r["tbr"], g_htq=r["htq"],
                            g_reward=r["reward"], nit=r["nit"], ms=(time.perf_counter() - t1) * 1e3, prescreen_ms=t_pre))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", choices=["development", "all", "remaining"], default="development")
    ap.add_argument("--K", type=int, default=200); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--full", type=int, default=0, help="number of targets per patient on which all layouts are refined")
    ap.add_argument("--full-patients", type=int, default=0, help="exhaustive enumeration only on this many random patients (0 = all)")
    ap.add_argument("--ranking", choices=["reward", "tbr"], default="reward", help="pre-screening: eigenvector reward (TBR/HTQ) or TBR")
    ap.add_argument("--max-slices", type=int, default=0, help="first N slices for a quick test")
    ap.add_argument("--out", default="")
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    from ma.masks import target_masks
    df = pd.read_csv(E1 / "e1_targets.csv")
    dev = dev_patients(df.patient.to_numpy())
    sel = df.patient.isin(dev) if a.patients == "development" else ~df.patient.isin(dev) if a.patients == "remaining" else np.ones(len(df), bool)
    sub = df[sel].copy()
    if a.max_slices:
        sub = sub[sub.pid.isin(sub.pid.drop_duplicates().to_numpy()[:a.max_slices])]
    sub["full"] = False
    if a.full:
        rng = np.random.default_rng(1)
        pts = np.unique(sub.patient)
        if a.full_patients:
            pts = rng.choice(pts, min(a.full_patients, len(pts)), replace=False)
        for p, g in sub[sub.patient.isin(pts)].groupby("patient"):
            sub.loc[rng.choice(g.index.to_numpy(), min(a.full, len(g)), replace=False), "full"] = True
    z = np.load(HERE / "data" / "dataset_ali24.npz", allow_pickle=False)
    pids = z["pids"].tolist(); pidx = {p: i for i, p in enumerate(pids)}
    X, Y = np.meshgrid(z["x_mm"], z["y_mm"])
    Ez = z["Ez"]; tissue = z["tissue"]; sigma = z["sigma"]; rho = z["rho"]
    print(f"{a.patients}: {len(sub)} targets, {sub.pid.nunique()} slices, {sub.patient.nunique()} patients, K = {a.K}, pre-screening {a.ranking}, "
          f"exhaustive enumeration on {int(sub.full.sum())} targets, {a.workers} processes", flush=True)
    out = Path(a.out) if a.out else HERE / "results" / f"E2b_{a.patients}_{time.strftime('%Y-%m-%d')}"
    out.mkdir(parents=True, exist_ok=True)
    part_csv = out / "e2b_partial.csv"
    if part_csv.exists():
        part_csv.unlink()

    def jobs():
        # slices with exhaustive enumeration first, because they take long
        order = sub.groupby("pid").full.any().sort_values(ascending=False).index
        for pid in order:
            g = sub[sub.pid == pid]; j = pidx[int(pid)]
            pm = tissue[j] > 0; skin = tissue[j] == SKIN
            cp = (sigma[j] / (2 * np.maximum(rho[j], 1e-12)))[pm].astype(np.float64)
            tum, hea = target_masks(X, Y, pm, g[["cx", "cy"]].to_numpy(), r_tumor_mm=R_TUMOR, risk_margin_mm=MARGIN, excluded=skin)
            yield (int(pid), Ez[j][:, pm].astype(np.complex128), cp, tum[:, pm], hea[:, pm], g.tid.tolist(), a.K, g.full.tolist(), a.ranking)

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
    r.to_csv(out / "e2b_target_layouts.csv", index=False); part_csv.unlink()
    txt = summarize(r, a.K, time.time() - t0); print(txt)
    (out / "e2b_summary.txt").write_text(txt + "\n", encoding="utf-8")


def _ci(x, pat, rng):
    upat = np.unique(pat); grp = [np.flatnonzero(pat == u) for u in upat]
    s = np.array([x[g].sum() for g in grp]); n = np.array([len(g) for g in grp])
    b = rng.integers(0, len(upat), (4000, len(upat)))
    m = s[b].sum(1) / n[b].sum(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def summarize(r, Kmax, elapsed):
    rng = np.random.default_rng(0)
    y0 = r[r.step == "Y0"].set_index(["pid", "tid"]); y2 = r[r.step == "Y2"]
    pat = y0.patient.to_numpy()
    L = [f"E2b, {time.strftime('%Y-%m-%d %H:%M')}: {len(y0)} targets, {len(np.unique(pat))} patients, first {Kmax} candidates in Y2, "
         f"excitation by eigenvector + L-BFGS (TBR/HTQ), time {elapsed / 60:.0f} min",
         f"L-BFGS time per layout median {r.ms.median():.1f} ms, iteration median {r.nit.median():.0f}; pre-screening (19 305 layouts) median per target {r.groupby(['pid', 'tid']).prescreen_ms.first().median() / 1e3:.1f} s",
         "", "Layout and excitation                       | TBR mean | HTQ mean | TBR/HTQ mean | TBR / Y0 [95% CI]     | HTQ / Y0 [95% CI]     | reward / Y0 median"]
    L.append(f"Y0, eigenvector (TBR only)                 | {y0.eig_tbr.mean():8.2f} | {y0.eig_htq.mean():8.2f} | {y0.eig_reward.mean():12.2f} |")
    L.append(f"Y0, L-BFGS (TBR/HTQ)                       | {y0.g_tbr.mean():8.2f} | {y0.g_htq.mean():8.2f} | {y0.g_reward.mean():12.2f} | 1                     | 1")
    best_by_K = {}
    for K in [k for k in (1, 5, 10, 20, 50, 100, 200, 500) if k <= Kmax]:
        g = y2[y2["rank"] < K]
        best = g.loc[g.groupby(["pid", "tid"]).g_reward.idxmax()].set_index(["pid", "tid"]).loc[y0.index]
        best_by_K[K] = best
        rt = (best.g_tbr / y0.g_tbr).to_numpy(); rh = (best.g_htq / y0.g_htq).to_numpy(); rr = (best.g_reward / y0.g_reward).to_numpy()
        lt, ht = _ci(rt, pat, rng); lh, hh = _ci(rh, pat, rng)
        L.append(f"Y2, best {K:3d} candidates, selected by reward | {best.g_tbr.mean():8.2f} | {best.g_htq.mean():8.2f} | "
                 f"{best.g_reward.mean():12.2f} | {rt.mean():.3f} [{lt:.3f}, {ht:.3f}] | {rh.mean():.3f} [{lh:.3f}, {hh:.3f}] | {np.median(rr):.3f}")
    e = y2[y2["rank"] == 0].set_index(["pid", "tid"]).loc[y0.index]
    L.append(f"Y2, first candidate, eigenvector (no L-BFGS) | {e.eig_tbr.mean():8.2f} | {e.eig_htq.mean():8.2f} | {e.eig_reward.mean():12.2f} |")
    g = y2[y2["rank"] < Kmax]; g = g.loc[g.groupby(["pid", "tid"]).g_reward.idxmax()]
    L.append("")
    L.append(f"Pre-screening rank of the best reward (within the first {Kmax}): share of rank 0 {np.mean(g['rank'] == 0):.0%}, < 5 {np.mean(g['rank'] < 5):.0%}, "
             f"< 20 {np.mean(g['rank'] < 20):.0%}, < 100 {np.mean(g['rank'] < 100):.0%}; median {g['rank'].median():.0f}")
    Ks = sorted(best_by_K)
    if len(Ks) > 1:
        top = best_by_K[Ks[-1]].g_reward
        L.append("Reward of the best K / that of the best " + str(Ks[-1]) + " (mean, minimum): " +
                 ", ".join(f"K={k}: {(best_by_K[k].g_reward / top).mean():.3f} ({(best_by_K[k].g_reward / top).min():.3f})" for k in Ks[:-1]))
    t = r[r.full]
    if len(t):
        tt = t[t.step == "Y2"]
        gb = tt.loc[tt.groupby(["pid", "tid"]).g_reward.idxmax()].set_index(["pid", "tid"])
        L.append("")
        L.append(f"Exhaustive enumeration ({gb.shape[0]} targets, all 19 305 layouts with L-BFGS): pre-screening rank of the best reward median "
                 f"{gb['rank'].median():.0f}, maximum {gb['rank'].max():.0f}; share within the first {Kmax} {np.mean(gb['rank'] < Kmax):.0%}")
        for k in Ks:
            bk = best_by_K[k].loc[gb.index]
            q = bk.g_reward / gb.g_reward
            L.append(f"  reward reached with the best {k:3d} candidates / best reward in the exhaustive enumeration: mean {q.mean():.3f}, minimum {q.min():.3f}")
    return "\n".join(L)


if __name__ == "__main__":
    main()
