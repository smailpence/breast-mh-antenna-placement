"""E8: additional analyses (A1, A2, A4).

A1, number of candidate positions: 12 candidates (30° step) instead of 24. Antennas are placed only on the even rows (12a) or only on the odd rows (12b).
    On this grid every 8-antenna layout satisfies the 30° constraint automatically (495 layouts), i.e. Y12 ⊂ Y2.
    TBR: eigenvalue (exact) over all 495 layouts. TBR/HTQ: pre-screening with the eigenvector reward, first 50 candidates, L-BFGS (same path as E2b).
A2, position error: in the layout selected in E2c (Y0 and Y2, TBR/HTQ, L-BFGS), one antenna is shifted by one step (15° = 18 mm at 70 mm radius).
    If the adjacent position is occupied, that shift is skipped. Two cases: (i) the excitation stays the same (the error goes unnoticed),
    (ii) the excitation is refined again with L-BFGS for the shifted positions (the position is measured).
A4, random layout: rank of Y0 by TBR among all 19,305 Y2 layouts (exact) and the L-BFGS TBR/HTQ value of 20 random Y2 layouts
    (fixed seed per target).

python experiments/e8_extra_analyses.py [--workers 7] [--max-slices N] [--out folder]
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
from ma.core import matrices, lam_max, subsets, NPOS, HTQ_TOP, OLD_ROWS   # noqa: E402
from ma.grad import eig_rewards                                           # noqa: E402
from e2b_grad import dev_patients, refine                                 # noqa: E402

R_TUMOR, MARGIN, SKIN = 5.0, 3.0, 3
K12, NRAND = 50, 20
E1 = HERE / "results" / "E1_2026-11-20"
E2C = HERE / "results" / "E2c_2026-11-20"
_G = {}


def _grids():
    if not _G:
        from itertools import combinations
        _G["Y2"] = subsets(8, 2)
        for grid, rows in (("12a", np.arange(0, NPOS, 2)), ("12b", np.arange(1, NPOS, 2))):
            _G[grid] = np.array([rows[list(c)] for c in combinations(range(12), 8)], dtype=np.int16)
        key = {tuple(s): i for i, s in enumerate(_G["Y2"].tolist())}
        _G["y0_idx"] = key[tuple(OLD_ROWS.tolist())]
    return _G


def run_slice(job):
    G = _grids()
    pid, Ep, cp, tums, heas, tids, w0s, w2s = job
    out = []
    for i, (tid, tum, hea) in enumerate(zip(tids, tums, heas)):
        A, B = matrices(Ep, cp, tum, hea)
        Et = Ep[:, tum] * np.sqrt(cp[tum])[None]; Eh = Ep[:, hea] * np.sqrt(cp[hea])[None]
        nh = Eh.shape[1]; k = max(int(np.ceil(HTQ_TOP * nh)), 1)

        def ev(W, S):
            ft = W @ Et[S]; fh = W @ Eh[S]
            st = (ft.real ** 2 + ft.imag ** 2).mean(1); sh = fh.real ** 2 + fh.imag ** 2
            hot = np.partition(sh, nh - k, axis=1)[:, nh - k:].mean(1)
            return st / sh.mean(1), hot / st

        row = dict(pid=pid, tid=tid)
        # A4: rank of Y0 by TBR among the Y2 layouts, random layouts
        lam_all = lam_max(A, B, G["Y2"]); y0 = lam_all[G["y0_idx"]]
        row.update(A4_y0_lam=y0, A4_y2_lam=lam_all.max(), A4_med_lam=np.median(lam_all), A4_mean_lam=lam_all.mean(),
                   A4_frac_better=float(np.mean(lam_all > y0 * (1 + 1e-9))))
        rng = np.random.default_rng(int(pid) * 1000 + int(tid))
        pick = rng.choice(len(G["Y2"]), NRAND, replace=False)
        rr = np.array([refine(A, B, Eh, G["Y2"][m])[4]["reward"] for m in pick])
        row.update(A4_rand_lam=lam_all[pick].mean(), A4_rand_reward=rr.mean(), A4_rand_reward_min=rr.min(), A4_rand_reward_max=rr.max())
        # A1: 12 candidate positions
        for grid in ("12a", "12b"):
            subs = G[grid]; la = lam_max(A, B, subs)
            rew, _ = eig_rewards(A, B, Eh, subs)
            best = max((refine(A, B, Eh, subs[m])[4]["reward"] for m in np.argsort(-rew, kind="stable")[:K12]))
            row.update({f"A1_{grid}_lam": la.max(), f"A1_{grid}_reward": best})
        # A2: shift of one antenna by one step
        for st, w in (("Y0", w0s[i]), ("Y2", w2s[i])):
            S = np.flatnonzero(np.abs(w) > 0); ws = w[S]
            t0, h0 = ev(ws[None], S); row.update({f"A2_{st}_nom_reward": (t0 / h0)[0]})
            fx_r, fx_t, fx_h, ro_r = [], [], [], []
            for j in range(len(S)):
                for d in (-1, 1):
                    q = (S[j] + d) % NPOS
                    if q in S:
                        continue
                    S2 = S.copy(); S2[j] = q
                    t, h = ev(ws[None], S2); fx_r.append((t / h)[0]); fx_t.append(t[0]); fx_h.append(h[0])
                    ro_r.append(refine(A, B, Eh, np.sort(S2))[4]["reward"])
            fx_r, ro_r = np.array(fx_r), np.array(ro_r)
            row.update({f"A2_{st}_n": len(fx_r), f"A2_{st}_fix_mean": fx_r.mean(), f"A2_{st}_fix_min": fx_r.min(),
                        f"A2_{st}_fix_tbr_mean": np.mean(fx_t), f"A2_{st}_fix_htq_mean": np.mean(fx_h),
                        f"A2_{st}_reopt_mean": ro_r.mean(), f"A2_{st}_reopt_min": ro_r.min()})
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=7); ap.add_argument("--max-slices", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    from ma.masks import target_masks
    df = pd.read_csv(E1 / "e1_targets.csv")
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
    print(f"{sum(len(g) for _, g in groups)} targets, {len(groups)} slices, {a.workers} processes", flush=True)

    def jobs():
        for pid, g in groups:
            j = pidx[int(pid)]; pm = tissue[j] > 0; skin = tissue[j] == SKIN
            cp = (sigma[j] / (2 * np.maximum(rho[j], 1e-12)))[pm].astype(np.float64)
            tum, hea = target_masks(X, Y, pm, g[["cx", "cy"]].to_numpy(), r_tumor_mm=R_TUMOR, risk_margin_mm=MARGIN, excluded=skin)
            ii = g.index.to_numpy()
            yield (int(pid), Ez[j][:, pm].astype(np.complex128), cp, tum[:, pm], hea[:, pm], g.tid.tolist(), W0[ii], W2[ii])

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
                if done % 50 == 0 or done == n_sl:
                    print(f"  {done}/{n_sl} slices, {(time.time() - t0) / 60:.1f} min", flush=True)
    e2c = pd.read_csv(E2C / "e2c_targets.csv")[["pid", "tid", "Y0_reward", "Y2_reward"]]
    d = pd.DataFrame(rows).merge(df[["pid", "tid", "patient", "dist", "Y0_lam", "Y2_lam"]], on=["pid", "tid"]).merge(e2c, on=["pid", "tid"])
    out = Path(a.out) if a.out else HERE / "results" / f"E8_{time.strftime('%Y-%m-%d')}"
    out.mkdir(parents=True, exist_ok=True); d.to_csv(out / "e8_targets.csv", index=False)
    txt = summarize(d, time.time() - t0); print(txt)
    (out / "e8_summary.txt").write_text(txt + "\n", encoding="utf-8")


def summarize(d, elapsed):
    dev = dev_patients(pd.read_csv(E1 / "e1_targets.csv").patient.to_numpy())
    rng = np.random.default_rng(0)

    def ci(x, pat):
        upat = np.unique(pat); grp = [np.flatnonzero(pat == u) for u in upat]
        s = np.array([x[g].sum() for g in grp]); n = np.array([len(g) for g in grp])
        b = rng.integers(0, len(upat), (4000, len(upat))); m = s[b].sum(1) / n[b].sum(1)
        return np.percentile(m, 2.5), np.percentile(m, 97.5)

    def f(x, pat):
        lo, hi = ci(np.asarray(x, float), pat); return f"{np.mean(x):.3f} [{lo:.3f}, {hi:.3f}] (median {np.median(x):.3f})"

    chk = max(np.abs(d.A4_y0_lam / d.Y0_lam - 1).max(), np.abs(d.A4_y2_lam / d.Y2_lam - 1).max())
    chk2 = max(np.abs(d.A2_Y0_nom_reward / d.Y0_reward - 1).max(), np.abs(d.A2_Y2_nom_reward / d.Y2_reward - 1).max())
    L = [f"E8 additional analyses (A1, A2, A4), {time.strftime('%Y-%m-%d %H:%M')}: {len(d)} targets, time {elapsed / 60:.1f} min",
         f"Check: largest relative difference of the Y0 and Y2 TBR from E1 {chk:.1e}; error-free reward vs E2c {chk2:.1e}",
         "Ratios are per target, mean [95% CI, patient bootstrap]. TBR from the eigenvector (exact), TBR/HTQ from L-BFGS.", ""]
    for name, sel in (("Remaining 94 patients (main result)", ~d.patient.isin(dev)), ("Development 10 patients", d.patient.isin(dev))):
        s = d[sel]; pat = s.patient.to_numpy()
        if not len(s):
            continue
        L.append(f"{name}: {len(s)} targets, {s.patient.nunique()} patients")
        L.append("  A1, number of candidate positions (8 antennas, spacing of at least 30°):")
        L.append(f"    24 candidates (Y2, 19,305 layouts): TBR/Y0 {f(s.Y2_lam / s.Y0_lam, pat)}, TBR-HTQ/Y0 {f(s.Y2_reward / s.Y0_reward, pat)}")
        for grid, lab in (("12a", "12 candidates, even rows"), ("12b", "12 candidates, odd rows")):
            g_t = (s[f"A1_{grid}_lam"] - s.Y0_lam) / (s.Y2_lam - s.Y0_lam); g_r = (s[f"A1_{grid}_reward"] - s.Y0_reward) / (s.Y2_reward - s.Y0_reward)
            L.append(f"    {lab} (495 layouts): TBR/Y0 {f(s[f'A1_{grid}_lam'] / s.Y0_lam, pat)}, TBR-HTQ/Y0 {f(s[f'A1_{grid}_reward'] / s.Y0_reward, pat)}")
            L.append(f"      share of the 24-candidate gain: TBR median {np.median(g_t):.2f}, TBR-HTQ median {np.median(g_r):.2f}; "
                     f"fraction of targets worse than Y0: TBR {np.mean(s[f'A1_{grid}_lam'] < s.Y0_lam * (1 - 1e-9)):.1%}, TBR-HTQ {np.mean(s[f'A1_{grid}_reward'] < s.Y0_reward * (1 - 1e-9)):.1%}")
        best12 = np.maximum(s.A1_12a_lam, s.A1_12b_lam); best12r = np.maximum(s.A1_12a_reward, s.A1_12b_reward)
        L.append(f"    better of the two 12-candidate grids: TBR/Y0 {f(best12 / s.Y0_lam, pat)}, TBR-HTQ/Y0 {f(best12r / s.Y0_reward, pat)}")
        L.append("  A4, random layout:")
        L.append(f"    Fraction of Y2 layouts with a higher TBR than Y0: mean {s.A4_frac_better.mean():.1%}, median {s.A4_frac_better.median():.1%}; "
                 f"fraction of targets where Y0 is in the better half {np.mean(s.A4_frac_better < 0.5):.1%}")
        L.append(f"    TBR of the median layout / Y0: {f(s.A4_med_lam / s.Y0_lam, pat)}")
        L.append(f"    20 random layouts, mean: TBR/Y0 {f(s.A4_rand_lam / s.Y0_lam, pat)}, TBR-HTQ/Y0 {f(s.A4_rand_reward / s.Y0_reward, pat)}")
        L.append(f"    best of 20 random layouts: TBR-HTQ/Y0 {f(s.A4_rand_reward_max / s.Y0_reward, pat)}; selected Y2 / best random {f(s.Y2_reward / s.A4_rand_reward_max, pat)}")
        L.append("  A2, shift of one antenna by one step (15°, 18 mm), TBR/HTQ (L-BFGS excitation):")
        for st in ("Y0", "Y2"):
            nom = s[f"A2_{st}_nom_reward"]
            L.append(f"    {st}: mean number of shifts {s[f'A2_{st}_n'].mean():.1f}. Same excitation: reward/error-free mean {f(s[f'A2_{st}_fix_mean'] / nom, pat)}, "
                     f"worst shift {f(s[f'A2_{st}_fix_min'] / nom, pat)}")
            L.append(f"        after re-refining the excitation: mean {f(s[f'A2_{st}_reopt_mean'] / nom, pat)}, worst shift {f(s[f'A2_{st}_reopt_min'] / nom, pat)}")
        L.append(f"    Shifted Y2 / error-free Y0 (same excitation): mean shift {f(s.A2_Y2_fix_mean / s.A2_Y0_nom_reward, pat)}, worst shift {f(s.A2_Y2_fix_min / s.A2_Y0_nom_reward, pat)}")
        L.append(f"    Fraction of targets where Y2 falls below error-free Y0 at the worst shift {np.mean(s.A2_Y2_fix_min < s.A2_Y0_nom_reward):.1%}; "
                 f"shifted Y2 / shifted Y0 (mean shift) {f(s.A2_Y2_fix_mean / s.A2_Y0_fix_mean, pat)}")
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
