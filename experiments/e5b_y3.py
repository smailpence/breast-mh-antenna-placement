"""E5b: robustness to excitation errors, including the unconstrained layout (Y3) and Y4. Added after an internal code review.

Two blocks:
  TBR block: for Y0, Y2, Y3 and Y4, the layout that maximizes TBR (E1 and E1_Y3) is used and the eigenvector excitation is perturbed.
  TBR/HTQ block: L-BFGS excitations from E2c for Y0 and Y2. For Y3, the excitation is refined with L-BFGS for the TBR/HTQ
  objective on the layout selected by TBR (no layout search by TBR/HTQ was done for Y3, so the Y3 value is a lower bound).

The error model is the same as in E5: independent and uniform at each antenna. Amplitude a -> a (1 + u), phase p -> p + v. 100 draws per target.
Scoring is done in double precision directly from the fields (float32 is not used because the condition number of Y4 is large).

python experiments/e5b_y3.py [--workers 8] [--max-slices N] [--out folder]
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
from ma.core import matrices, best_excitation, NPOS, HTQ_TOP   # noqa: E402
from e2b_grad import dev_patients, refine                      # noqa: E402

R_TUMOR, MARGIN, SKIN, NDRAW = 5.0, 3.0, 3, 100
E1 = HERE / "results" / "E1_2026-11-20"
E1Y3 = HERE / "results" / "E1_Y3_2026-11-20"
E2C = HERE / "results" / "E2c_2026-11-20"
LEVELS = (("a5_p5", 0.05, 5.0), ("a10_p10", 0.10, 10.0), ("a10", 0.10, 0.0), ("p10", 0.0, 10.0))
LAB = {"a5_p5": "amp. ±5%, phase ±5°", "a10_p10": "amp. ±10%, phase ±10°", "a10": "amplitude only ±10%", "p10": "phase only ±10°"}


def run_slice(job):
    pid, Ep, cp, tums, heas, tids, subs, w0s, w2s = job
    out = []
    for i, (tid, tum, hea) in enumerate(zip(tids, tums, heas)):
        A, B = matrices(Ep, cp, tum, hea)
        Et = Ep[:, tum] * np.sqrt(cp[tum])[None]; Eh = Ep[:, hea] * np.sqrt(cp[hea])[None]
        nh = Eh.shape[1]; k = max(int(np.ceil(HTQ_TOP * nh)), 1)

        def ev(W, S):
            ft = W @ Et[S]; fh = W @ Eh[S]
            st = (ft.real ** 2 + ft.imag ** 2).mean(1); sh = fh.real ** 2 + fh.imag ** 2
            hot = np.partition(sh, nh - k, axis=1)[:, nh - k:].mean(1)
            tbr = st / sh.mean(1); htq = hot / st
            return tbr, htq, tbr / htq

        rng = np.random.default_rng(int(pid) * 1000 + int(tid))
        row = dict(pid=pid, tid=tid)
        cfg = []
        for st in ("Y0", "Y2", "Y3", "Y4"):                          # TBR block: eigenvector
            S = np.asarray(subs[st][i], dtype=np.intp); lam, w = best_excitation(A, B, S)
            cfg.append((st, S, w[S])); row[f"{st}_lam"] = lam
        S3 = np.asarray(subs["Y3"][i], dtype=np.intp)                # TBR/HTQ block: L-BFGS
        r3 = refine(A, B, Eh, S3)[4]
        for st, w in (("Y0L", w0s[i]), ("Y2L", w2s[i])):
            S = np.flatnonzero(np.abs(w) > 0); cfg.append((st, S, w[S]))
        cfg.append(("Y3L", S3, r3["w"]))
        for st, S, ws in cfg:
            t, h, r = ev(ws[None], S)
            row.update({f"{st}_nom_tbr": t[0], f"{st}_nom_htq": h[0], f"{st}_nom_reward": r[0]})
            for name, da, dp in LEVELS:
                u = rng.uniform(-da, da, (NDRAW, len(S))); v = np.deg2rad(rng.uniform(-dp, dp, (NDRAW, len(S))))
                t, h, r = ev(ws[None] * (1 + u) * np.exp(1j * v), S)
                row.update({f"{st}_{name}_tbr": t.mean(), f"{st}_{name}_htq": h.mean(), f"{st}_{name}_reward": r.mean(),
                            f"{st}_{name}_tbr_p5": np.percentile(t, 5), f"{st}_{name}_reward_p5": np.percentile(r, 5)})
        d = np.diff(np.concatenate([S3, S3[:1] + NPOS])); row["Y3_adj15"] = int((d == 1).sum())
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--max-slices", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    from ma.masks import target_masks
    df = pd.read_csv(E1 / "e1_targets.csv"); y3 = pd.read_csv(E1Y3 / "e1_targets.csv")
    assert (df.pid == y3.pid).all() and (df.tid == y3.tid).all()
    df["Y3_subset"] = y3.Y3_subset; df["Y3_lam_csv"] = y3.Y3_lam
    Wz = np.load(E2C / "e2c_w.npz")
    assert (Wz["pid"] == df.pid.to_numpy()).all() and (Wz["tid"] == df.tid.to_numpy()).all()
    W0 = Wz["Y0_w"]; W2 = Wz["Y2_w"]
    z = np.load(HERE / "data" / "dataset_ali24.npz", allow_pickle=False)
    pids = z["pids"].tolist(); pidx = {p: i for i, p in enumerate(pids)}
    X, Y = np.meshgrid(z["x_mm"], z["y_mm"])
    Ez = z["Ez"]; tissue = z["tissue"]; sigma = z["sigma"]; rho = z["rho"]
    groups = list(df.groupby("pid", sort=False))
    if a.max_slices:
        groups = groups[:a.max_slices]
    print(f"{sum(len(g) for _, g in groups)} targets, {len(groups)} slices, {NDRAW} draws, {a.workers} processes", flush=True)
    parse = lambda s: [int(v) for v in s.split()]   # noqa: E731

    def jobs():
        for pid, g in groups:
            j = pidx[int(pid)]; pm = tissue[j] > 0; skin = tissue[j] == SKIN
            cp = (sigma[j] / (2 * np.maximum(rho[j], 1e-12)))[pm].astype(np.float64)
            tum, hea = target_masks(X, Y, pm, g[["cx", "cy"]].to_numpy(), r_tumor_mm=R_TUMOR, risk_margin_mm=MARGIN, excluded=skin)
            ii = g.index.to_numpy()
            subs = {st: [parse(s) for s in g[f"{st}_subset"]] for st in ("Y0", "Y2", "Y3")}
            subs["Y4"] = [list(range(NPOS))] * len(g)
            yield (int(pid), Ez[j][:, pm].astype(np.complex128), cp, tum[:, pm], hea[:, pm], g.tid.tolist(), subs, W0[ii], W2[ii])

    rows = []; n_sl = len(groups); done = 0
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
    e2c = pd.read_csv(E2C / "e2c_targets.csv")[["pid", "tid", "Y0_reward", "Y2_reward"]].rename(columns={"Y0_reward": "e2c_Y0_reward", "Y2_reward": "e2c_Y2_reward"})
    d = pd.DataFrame(rows).merge(df[["pid", "tid", "patient", "dist", "Y0_lam", "Y2_lam", "Y4_lam", "Y3_lam_csv"]].rename(
        columns={"Y0_lam": "Y0_lam_csv", "Y2_lam": "Y2_lam_csv", "Y4_lam": "Y4_lam_csv"}), on=["pid", "tid"]).merge(e2c, on=["pid", "tid"])
    out = Path(a.out) if a.out else HERE / "results" / f"E5b_Y3_{time.strftime('%Y-%m-%d')}"
    out.mkdir(parents=True, exist_ok=True); d.to_csv(out / "e5b_targets.csv", index=False)
    txt = summarize(d, time.time() - t0); print(txt)
    (out / "e5b_summary.txt").write_text(txt + "\n", encoding="utf-8")


def summarize(d, elapsed):
    dev = dev_patients(pd.read_csv(E1 / "e1_targets.csv").patient.to_numpy())
    rng = np.random.default_rng(0)

    def ci(x, pat):
        upat = np.unique(pat); grp = [np.flatnonzero(pat == u) for u in upat]
        s = np.array([x[g].sum() for g in grp]); n = np.array([len(g) for g in grp])
        b = rng.integers(0, len(upat), (4000, len(upat))); m = s[b].sum(1) / n[b].sum(1)
        return np.percentile(m, 2.5), np.percentile(m, 97.5)

    chk = {st: np.abs(d[f"{st}_nom_tbr"] / d[f"{st}_lam_csv"] - 1).max() for st in ("Y0", "Y2", "Y3", "Y4")}
    L = [f"E5b robustness to excitation errors (including Y3 and Y4), {time.strftime('%Y-%m-%d %H:%M')}: {len(d)} targets, {NDRAW} draws per target, time {elapsed / 60:.1f} min",
         "The error is independent and uniform at each antenna. Values are the mean over draws, then the mean over targets. Ratio = Y? / Y0, both with the same error level.",
         "Check: error-free TBR computed from the field / E1 eigenvalue - 1, largest absolute value: " + ", ".join(f"{st} {v:.1e}" for st, v in chk.items()),
         f"Check: error-free reward / E2c - 1, largest absolute value: Y0 {np.abs(d.Y0L_nom_reward / d.e2c_Y0_reward - 1).max():.1e}, Y2 {np.abs(d.Y2L_nom_reward / d.e2c_Y2_reward - 1).max():.1e}", ""]
    for name, sel in (("Remaining 94 patients (main result)", ~d.patient.isin(dev)), ("Development 10 patients", d.patient.isin(dev))):
        s = d[sel]; pat = s.patient.to_numpy()
        if not len(s):
            continue
        L.append(f"{name}: {len(s)} targets, {s.patient.nunique()} patients. Mean number of 15° adjacent pairs in the Y3 layout {s.Y3_adj15.mean():.1f}")
        for block, sts, m, mlab in (("TBR block (eigenvector excitation, layout selected by TBR)", ("Y0", "Y2", "Y3", "Y4"), "tbr", "TBR"),
                                    ("TBR/HTQ block (L-BFGS excitation; Y3 layout selected by TBR, lower bound)", ("Y0L", "Y2L", "Y3L"), "reward", "TBR/HTQ")):
            L.append(f"  {block}")
            L.append(f"    Error level            | layout  | {mlab} mean | ratio to error-free, mean (worst)   | ratio to Y0, mean [95% CI]")
            for k in (None,) + tuple(n for n, _, _ in LEVELS):
                for st in sts:
                    col = f"{st}_nom_{m}" if k is None else f"{st}_{k}_{m}"
                    x = s[col].to_numpy(); kept = x / s[f"{st}_nom_{m}"].to_numpy()
                    x0 = s[f"{sts[0]}_nom_{m}" if k is None else f"{sts[0]}_{k}_{m}"].to_numpy()
                    q = x / x0; lo, hi = ci(q, pat)
                    L.append(f"    {('error-free' if k is None else LAB[k]):22s} | {st:7s} | {x.mean():8.2f} | {kept.mean():.3f} ({kept.min():.3f})"
                             f"                       | {q.mean():.3f} [{lo:.3f}, {hi:.3f}]")
            k = "a10_p10"; a3, a2 = sts[2], sts[1]
            L.append(f"    ±10%, ±10°: fraction of targets with {a3} (with error) < {a2} (with error) {np.mean(s[f'{a3}_{k}_{m}'] < s[f'{a2}_{k}_{m}']):.1%}; "
                     f"{a3} (with error) < {sts[0]} (error-free) {np.mean(s[f'{a3}_{k}_{m}'] < s[f'{sts[0]}_nom_{m}']):.1%}; "
                     f"{a2} (with error) < {sts[0]} (error-free) {np.mean(s[f'{a2}_{k}_{m}'] < s[f'{sts[0]}_nom_{m}']):.1%}")
            L.append(f"    ±10%, ±10°, worst 5% of draws: {a2}/{sts[0]} {(s[f'{a2}_{k}_{m}_p5'] / s[f'{sts[0]}_{k}_{m}_p5']).mean():.3f}, "
                     f"{a3}/{sts[0]} {(s[f'{a3}_{k}_{m}_p5'] / s[f'{sts[0]}_{k}_{m}_p5']).mean():.3f}")
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
