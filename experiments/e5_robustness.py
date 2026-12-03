"""E5: robustness to excitation errors. The excitations stored in E2c (Y0 and Y2, L-BFGS, TBR/HTQ) are perturbed and rescored.

Error model: independent and uniformly distributed at each antenna. Amplitude a -> a (1 + u), u ~ U(-d_a, d_a). Phase p -> p + v, v ~ U(-d_p, d_p).
Levels: (amplitude 5%, phase 5 degrees), (10%, 10 degrees), amplitude only 10%, phase only 10 degrees. 100 draws per target.
Position errors are not tested here (fields exist only for the 24 positions).

python experiments/e5_robustness.py [--e2c results/E2c_2026-11-20] [--workers 8]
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
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "experiments"))
from ma.pso import FastEvaluator        # noqa: E402
from e2b_grad import dev_patients       # noqa: E402

R_TUMOR, MARGIN, SKIN, NDRAW = 5.0, 3.0, 3, 100
E1 = HERE / "results" / "E1_2026-11-20"
LEVELS = (("a5_p5", 0.05, 5.0), ("a10_p10", 0.10, 10.0), ("a10", 0.10, 0.0), ("p10", 0.0, 10.0))


def run_slice(job):
    pid, Ep, cp, tums, heas, tids, w0s, w2s = job
    out = []
    for tid, tum, hea, w0, w2 in zip(tids, tums, heas, w0s, w2s):
        rng = np.random.default_rng(int(pid) * 1000 + int(tid))
        row = dict(pid=pid, tid=tid)
        for st, w in (("Y0", w0), ("Y2", w2)):
            S = np.flatnonzero(np.abs(w) > 0); ws = w[S]
            ev = FastEvaluator(Ep[S], cp, tum, hea)
            r, t, h = ev(ws[None]); row.update({f"{st}_nom_tbr": t[0], f"{st}_nom_htq": h[0], f"{st}_nom_reward": r[0]})
            for name, da, dp in LEVELS:
                u = rng.uniform(-da, da, (NDRAW, len(S))); v = np.deg2rad(rng.uniform(-dp, dp, (NDRAW, len(S))))
                r, t, h = ev(ws[None] * (1 + u) * np.exp(1j * v))
                row.update({f"{st}_{name}_tbr": t.mean(), f"{st}_{name}_htq": h.mean(), f"{st}_{name}_reward": r.mean(),
                            f"{st}_{name}_reward_p5": np.percentile(r, 5), f"{st}_{name}_tbr_p5": np.percentile(t, 5),
                            f"{st}_{name}_htq_p95": np.percentile(h, 95)})
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--e2c", default=str(HERE / "results" / "E2c_2026-11-20"))
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--out", default="")
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    from ma.masks import target_masks
    df = pd.read_csv(E1 / "e1_targets.csv")
    e2c = pd.read_csv(Path(a.e2c) / "e2c_targets.csv"); Wz = np.load(Path(a.e2c) / "e2c_w.npz")
    assert (Wz["pid"] == df.pid.to_numpy()).all() and (Wz["tid"] == df.tid.to_numpy()).all()
    W0 = Wz["Y0_w"]; W2 = Wz["Y2_w"]
    z = np.load(HERE / "data" / "dataset_ali24.npz", allow_pickle=False)
    pids = z["pids"].tolist(); pidx = {p: i for i, p in enumerate(pids)}
    X, Y = np.meshgrid(z["x_mm"], z["y_mm"])
    Ez = z["Ez"]; tissue = z["tissue"]; sigma = z["sigma"]; rho = z["rho"]
    print(f"{len(df)} targets, {df.pid.nunique()} slices, {NDRAW} draws, {a.workers} processes", flush=True)

    def jobs():
        for pid, g in df.groupby("pid", sort=False):
            j = pidx[int(pid)]; pm = tissue[j] > 0; skin = tissue[j] == SKIN
            cp = (sigma[j] / (2 * np.maximum(rho[j], 1e-12)))[pm].astype(np.float64)
            tum, hea = target_masks(X, Y, pm, g[["cx", "cy"]].to_numpy(), r_tumor_mm=R_TUMOR, risk_margin_mm=MARGIN, excluded=skin)
            ii = g.index.to_numpy()
            yield (int(pid), Ez[j][:, pm].astype(np.complex128), cp, tum[:, pm], hea[:, pm], g.tid.tolist(), W0[ii], W2[ii])

    rows = []; n_sl = df.pid.nunique(); done = 0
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
                rows += f.result(); done += 1
                try:
                    pending.add(ex.submit(run_slice, next(it)))
                except StopIteration:
                    pass
                if done % 100 == 0 or done == n_sl:
                    print(f"  {done}/{n_sl} slices, {(time.time() - t0) / 60:.1f} min", flush=True)
    d = pd.DataFrame(rows).merge(df[["pid", "tid", "patient", "dist"]], on=["pid", "tid"]).merge(
        e2c[["pid", "tid", "Y0_reward", "Y2_reward", "Y0_cond_B", "Y2_cond_B", "Y0_amp_spread", "Y2_amp_spread"]], on=["pid", "tid"])
    out = Path(a.out) if a.out else HERE / "results" / f"E5_{time.strftime('%Y-%m-%d')}"
    out.mkdir(parents=True, exist_ok=True); d.to_csv(out / "e5_targets.csv", index=False)
    txt = summarize(d, time.time() - t0); print(txt)
    (out / "e5_summary.txt").write_text(txt + "\n", encoding="utf-8")


def summarize(d, elapsed):
    dev = dev_patients(pd.read_csv(E1 / "e1_targets.csv").patient.to_numpy())
    rng = np.random.default_rng(0)

    def ci(x, pat):
        upat = np.unique(pat); grp = [np.flatnonzero(pat == u) for u in upat]
        s = np.array([x[g].sum() for g in grp]); n = np.array([len(g) for g in grp])
        b = rng.integers(0, len(upat), (4000, len(upat))); m = s[b].sum(1) / n[b].sum(1)
        return np.percentile(m, 2.5), np.percentile(m, 97.5)

    lab = {"a5_p5": "amp. ±5%, phase ±5°", "a10_p10": "amp. ±10%, phase ±10°", "a10": "amplitude only ±10%", "p10": "phase only ±10°"}
    L = [f"E5 robustness to excitation errors, {time.strftime('%Y-%m-%d %H:%M')}: {len(d)} targets, {NDRAW} draws per target, time {elapsed / 60:.1f} min",
         "The error is independent and uniform at each antenna. Values are the mean over draws, then the mean over targets.",
         f"Check: error-free reward / E2c - 1, largest absolute value: Y0 {np.abs(d.Y0_nom_reward / d.Y0_reward - 1).max():.1e}, Y2 {np.abs(d.Y2_nom_reward / d.Y2_reward - 1).max():.1e}", ""]
    for name, sel in (("Remaining 94 patients (main result)", ~d.patient.isin(dev)), ("Development 10 patients", d.patient.isin(dev))):
        s = d[sel]; pat = s.patient.to_numpy()
        L.append(f"{name}: {len(s)} targets")
        L.append("  Error level            | Y0: TBR, HTQ, TBR/HTQ vs error-free  | Y2: TBR, HTQ, TBR/HTQ vs error-free  | Y2 / Y0 (with error) TBR, HTQ, TBR/HTQ [95% CI] | fraction with Y2 (error) < Y0 (error-free) | Y2/Y0 reward in worst 5% of draws")
        rr0 = (s.Y2_nom_reward / s.Y0_nom_reward).to_numpy(); lo, hi = ci(rr0, pat)
        L.append(f"  {'error-free':22s} | 1, 1, 1                              | 1, 1, 1                              | "
                 f"{(s.Y2_nom_tbr / s.Y0_nom_tbr).mean():.3f}, {(s.Y2_nom_htq / s.Y0_nom_htq).mean():.3f}, {rr0.mean():.3f} [{lo:.3f}, {hi:.3f}] |")
        for k in ("a5_p5", "a10_p10", "a10", "p10"):
            q = {st: [(s[f"{st}_{k}_{m}"] / s[f"{st}_nom_{m}"]).mean() for m in ("tbr", "htq", "reward")] for st in ("Y0", "Y2")}
            rr = (s[f"Y2_{k}_reward"] / s[f"Y0_{k}_reward"]).to_numpy(); lo, hi = ci(rr, pat)
            L.append(f"  {lab[k]:22s} | {q['Y0'][0]:.3f}, {q['Y0'][1]:.3f}, {q['Y0'][2]:.3f}                  | {q['Y2'][0]:.3f}, {q['Y2'][1]:.3f}, {q['Y2'][2]:.3f}                  | "
                     f"{(s[f'Y2_{k}_tbr'] / s[f'Y0_{k}_tbr']).mean():.3f}, {(s[f'Y2_{k}_htq'] / s[f'Y0_{k}_htq']).mean():.3f}, {rr.mean():.3f} [{lo:.3f}, {hi:.3f}] | "
                     f"{np.mean(s[f'Y2_{k}_reward'] < s.Y0_nom_reward):.1%}                        | {(s[f'Y2_{k}_reward_p5'] / s[f'Y0_{k}_reward_p5']).mean():.3f}")
        k = "a10_p10"; loss2 = 1 - s[f"Y2_{k}_reward"] / s.Y2_nom_reward; loss0 = 1 - s[f"Y0_{k}_reward"] / s.Y0_nom_reward
        L.append(f"  Reward loss at ±10%, ±10°: Y0 median {loss0.median():.1%} (90th percentile {loss0.quantile(0.9):.1%}), Y2 median {loss2.median():.1%} (90th percentile {loss2.quantile(0.9):.1%})")
        L.append(f"  Spearman correlation of the Y2 reward loss with the condition number {pd.concat([loss2, s.Y2_cond_B], axis=1).corr('spearman').iloc[0, 1]:.2f}, "
                 f"with the amplitude spread {pd.concat([loss2, s.Y2_amp_spread], axis=1).corr('spearman').iloc[0, 1]:.2f}")
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
