"""E1: main TBR comparison, over all targets.

For each target and each layout step (default Y0, Y1, Y2, Y4; Y3 separately with --steps): the best subset, the TBR optimum, and the
HTQ, TC, power proxy, amplitude spread and condition number of that excitation. The best 20 subsets of each step and the per-target A, B
matrices are also stored (E2, E3 use them).

python experiments/e1_main.py [--data data/dataset_ali24.npz] [--steps Y0,Y1,Y2,Y4] [--out results/E1_<date>] [--workers 8]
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
from ma.core import matrices, ladder, lam_max, best_excitation, score, ANT_DEG, OLD_ROWS   # noqa: E402

R_TUMOR, MARGIN, SKIN = 5.0, 3.0, 3
TOPK = 20
METRICS = ("tbr", "htq", "tc25", "tc50", "tc25_ns", "tc50_ns", "power", "amp_spread", "cond_B", "lam")
_LAD = None


def _ladder():
    global _LAD
    if _LAD is None:
        _LAD = ladder()
    return _LAD


def run_slice(job):
    """All targets of one slice. job = (pid, Ep [24, P], cp [P], noskin [P], tums [T, P], heas [T, P], tids, steps)."""
    pid, Ep, cp, noskin, tums, heas, tids, steps = job
    lad = _ladder(); out = []
    for tid, tum, hea in zip(tids, tums, heas):
        A, B = matrices(Ep, cp, tum, hea)
        rec = dict(pid=pid, tid=tid, A=A, B=B)
        for name in steps:
            subs = lad[name]
            lam = lam_max(A, B, subs)
            k = min(TOPK, len(subs))
            order = np.argpartition(-lam, k - 1)[:k]; order = order[np.argsort(-lam[order])]
            S = subs[order[0]]
            lam1, w = best_excitation(A, B, S)
            sc = score(w, Ep, cp, tum, hea, B, S, noskin)
            sc.update(lam=lam1, subset=S.astype(np.int16), top_lam=lam[order], top_subsets=subs[order].astype(np.int16), w=w)
            rec[name] = sc
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data" / "dataset_ali24.npz"))
    ap.add_argument("--steps", default="Y0,Y1,Y2,Y4")
    ap.add_argument("--out", default=str(HERE / "results" / f"E1_{time.strftime('%Y-%m-%d')}"))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    steps = a.steps.split(",")
    t0 = time.time()
    from ma.masks import target_masks
    z = np.load(a.data, allow_pickle=False)
    pids = z["pids"].tolist(); names = [str(n) for n in z["name"]]; pidx = {p: i for i, p in enumerate(pids)}
    Ez = z["Ez"]; tissue = z["tissue"]; sigma = z["sigma"]; rho = z["rho"]
    X, Y = np.meshgrid(z["x_mm"], z["y_mm"])
    tg_all = pd.read_csv(HERE / "pilot0" / "targets_all.csv")
    rows = tg_all.index[tg_all.pid.isin(pids)].to_numpy()
    tg = tg_all.loc[rows].reset_index(drop=True)
    print(f"data loaded ({time.time() - t0:.0f} s): {len(pids)} slices, {len(tg)} targets, {tg.patient.nunique()} patients, "
          f"steps {steps}, {a.workers} processes", flush=True)

    def jobs():
        for pid, g in tg.groupby("pid", sort=False):
            j = pidx[int(pid)]
            pm = tissue[j] > 0; skin = tissue[j] == SKIN
            cp = (sigma[j] / (2 * np.maximum(rho[j], 1e-12)))[pm].astype(np.float64)
            tum, hea = target_masks(X, Y, pm, g[["cx", "cy"]].to_numpy(), r_tumor_mm=R_TUMOR, risk_margin_mm=MARGIN, excluded=skin)
            yield (int(pid), Ez[j][:, pm], cp, ~skin[pm], tum[:, pm], hea[:, pm], g.tid.tolist(), steps)

    res = {}; n_sl = tg.pid.nunique(); done = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        it = jobs(); pending = set()
        for _ in range(3 * a.workers):
            try:
                pending.add(ex.submit(run_slice, next(it)))
            except StopIteration:
                break
        while pending:
            fin, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in fin:
                for r in f.result():
                    res[(r["pid"], r["tid"])] = r
                done += 1
                try:
                    pending.add(ex.submit(run_slice, next(it)))
                except StopIteration:
                    pass
                if done % 50 == 0 or done == n_sl:
                    el = time.time() - t0
                    print(f"  {done}/{n_sl} slices, {len(res)} targets, {el / 60:.1f} min, remaining ~{el / done * (n_sl - done) / 60:.0f} min", flush=True)

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R = [res[(int(r.pid), int(r.tid))] for r in tg.itertuples()]
    y0_ang = np.deg2rad(ANT_DEG[OLD_ROWS])
    rec = []
    for r, o in zip(tg.itertuples(), R):
        az = np.rad2deg(np.arctan2(r.cy, r.cx))
        off = np.rad2deg(np.abs(np.angle(np.exp(1j * (np.deg2rad(az) - y0_ang))))).min()
        d = dict(name=names[pidx[int(r.pid)]], pid=r.pid, tid=r.tid, patient=r.patient, split=r.split, cx=r.cx, cy=r.cy,
                 dist=float(np.hypot(r.cx, r.cy)), az=az, ang_off=off)
        for s in steps:
            v = o[s]
            for k in METRICS:
                d[f"{s}_{k}"] = v.get(k, np.nan)
            d[f"{s}_subset"] = " ".join(map(str, v["subset"]))
            d[f"{s}_near_side"] = int((np.cos(np.deg2rad(ANT_DEG[v["subset"]] - az)) > 0).sum())
        rec.append(d)
    df = pd.DataFrame(rec)
    p0 = np.load(HERE / "pilot0" / "pilot0_subsets.npz")
    df["p0_tbr8"] = p0["tbr"][rows, 254]; df["p0_htq8"] = p0["htq"][rows, 254]
    df.to_csv(out / "e1_targets.csv", index=False)
    top = {}
    for s in steps:
        top[f"{s}_top_subsets"] = np.stack([o[s]["top_subsets"] for o in R]); top[f"{s}_top_lam"] = np.stack([o[s]["top_lam"] for o in R])
        top[f"{s}_w"] = np.stack([o[s]["w"] for o in R])
    np.savez_compressed(out / "e1_top.npz", pid=df.pid.to_numpy(), tid=df.tid.to_numpy(), **top)
    np.savez_compressed(out / "e1_matrices.npz", pid=df.pid.to_numpy(), tid=df.tid.to_numpy(),
                        A=np.stack([o["A"] for o in R]), B=np.stack([o["B"] for o in R]))
    txt = summarize(df, steps, time.time() - t0)
    print(txt)
    (out / "e1_summary.txt").write_text(txt + "\n", encoding="utf-8")


def summarize(df, steps, elapsed):
    from scipy.stats import wilcoxon
    pat = df.patient.to_numpy(); upat = np.unique(pat); rng = np.random.default_rng(0)
    grp = [np.flatnonzero(pat == u) for u in upat]

    def ci(x):
        s = np.array([x[g].sum() for g in grp]); n = np.array([len(g) for g in grp])
        b = rng.integers(0, len(upat), (4000, len(upat)))
        m = s[b].sum(1) / n[b].sum(1)
        return np.percentile(m, 2.5), np.percentile(m, 97.5)

    test = (df.split == "test").to_numpy()
    L = [f"E1 main comparison, {time.strftime('%Y-%m-%d %H:%M')}: {len(df)} targets, {df.pid.nunique()} slices, {len(upat)} patients, time {elapsed / 60:.0f} min"]
    d7 = np.abs(df.Y0_tbr / df.p0_tbr8 - 1).max(); d7h = np.abs(df.Y0_htq / df.p0_htq8 - 1).max()
    L.append(f"Check: Y0 (new fields) = pilot 0 (old 8 fields), largest relative difference TBR {d7:.1e}, HTQ {d7h:.1e}. "
             f"406 test targets: TBR mean {df.Y0_tbr[test].mean():.2f}, median {df.Y0_tbr[test].median():.2f}, HTQ {df.Y0_htq[test].mean():.2f} "
             f"(old 8-antenna dataset: 10.07 / 8.81 / 3.80)")
    chk = {s: float(np.abs(df[f"{s}_tbr"] / df[f"{s}_lam"] - 1).max()) for s in steps}
    order = [s for s in ("Y0", "Y1", "Y2", "Y3", "Y4") if s in steps]
    mono = all((df[f"{a_}_tbr"] <= df[f"{b_}_tbr"] * (1 + 1e-6)).all() for a_, b_ in zip(order[:-1], order[1:]))
    L.append("Check: eigenvalue vs TBR from the field, largest relative difference " + ", ".join(f"{s} {v:.1e}" for s, v in chk.items())
             + f"; steps ordered for every target: {'yes' if mono else 'NO'}")
    L.append("")
    L.append("Step    | TBR mean | median  | HTQ mean | TC50  | TC50 skinless | near side    | power/Y0 median | amp. spread median     | cond. median")
    for s in order:
        L.append(f"{s:7s} | {df[f'{s}_tbr'].mean():8.2f} | {df[f'{s}_tbr'].median():7.2f} | {df[f'{s}_htq'].mean():8.2f} | "
                 f"{df[f'{s}_tc50'].mean():.3f} | {df[f'{s}_tc50_ns'].mean():12.3f} | {df[f'{s}_near_side'].mean():12.2f} | "
                 f"{np.median(df[f'{s}_power'] / df.Y0_power):14.2f} | {df[f'{s}_amp_spread'].median():22.1f} | {df[f'{s}_cond_B'].median():.1e}")
    L.append("")
    L.append("Paired TBR ratio (per target) | mean [95% CI, patient bootstrap] | median | 10th pct | min | share >= 1.10 | 406 test targets only")
    pairs = [(n_, d_) for n_, d_ in [("Y1", "Y0"), ("Y2", "Y0"), ("Y2", "Y1"), ("Y3", "Y0"), ("Y3", "Y2"), ("Y4", "Y0"), ("Y2", "Y4")]
             if n_ in steps and d_ in steps]
    for n_, d_ in pairs:
        x = (df[f"{n_}_tbr"] / df[f"{d_}_tbr"]).to_numpy(); lo, hi = ci(x)
        L.append(f"{n_}/{d_}                          | {x.mean():.3f} [{lo:.3f}, {hi:.3f}]             | {np.median(x):.3f}   | "
                 f"{np.percentile(x, 10):.3f}     | {x.min():.3f}    | {np.mean(x >= 1.10):6.1%}       | {x[test].mean():.3f}")
    L.append("")
    L.append("HTQ ratio (lower is better)   | mean [95% CI] | median | share of targets where HTQ got worse")
    for n_, d_ in [p for p in pairs if p[1] == "Y0" or p == ("Y2", "Y1")]:
        x = (df[f"{n_}_htq"] / df[f"{d_}_htq"]).to_numpy(); lo, hi = ci(x)
        L.append(f"{n_}/{d_}                   | {x.mean():.3f} [{lo:.3f}, {hi:.3f}] | {np.median(x):.3f}   | {np.mean(x > 1):.1%}")
    L.append("")
    tests = [p for p in [("Y1", "Y0"), ("Y2", "Y0"), ("Y2", "Y1"), ("Y3", "Y2")] if p in pairs]
    pv = []
    for n_, d_ in tests:
        lr = np.log(df[f"{n_}_tbr"] / df[f"{d_}_tbr"]).to_numpy()
        med = np.array([np.median(lr[g]) for g in grp])
        pv.append(wilcoxon(med).pvalue)
    o = np.argsort(pv); holm = np.empty(len(pv)); run = 0.0
    for r_, i in enumerate(o):
        run = max(run, min(1.0, (len(pv) - r_) * pv[i])); holm[i] = run
    L.append("Wilcoxon signed-rank test, patient median of log(TBR ratio), Holm-corrected p: "
             + ", ".join(f"{n_}/{d_} p = {h:.1e}" for (n_, d_), h in zip(tests, holm)))
    L.append("")
    L.append("Subgroups (mean TBR ratio Y2/Y0):")
    for lab, col, bins in [("distance of the target from the center (mm)", "dist", (0, 15, 30, 100)),
                           ("angle between the target direction and the nearest fixed antenna (degrees)", "ang_off", (0, 7.5, 15, 22.6))]:
        parts = []
        for lo_, hi_ in zip(bins[:-1], bins[1:]):
            m = (df[col] >= lo_) & (df[col] < hi_)
            if m.any():
                parts.append(f"{lo_}-{hi_}: {(df.Y2_tbr / df.Y0_tbr)[m].mean():.3f} ({m.sum()} targets)")
        L.append(f"  {lab}: " + "; ".join(parts))
    g = (df.Y2_tbr / df.Y0_tbr).mean() if "Y2" in steps else np.nan
    L.append("")
    L.append(f"DECISION GATE 2: mean Y2/Y0 {g:.3f} -> " + ("strong (>= 1.25)" if g >= 1.25 else "moderate (1.10-1.25)" if g >= 1.10 else "weak (< 1.10)"))
    return "\n".join(L)


if __name__ == "__main__":
    main()
