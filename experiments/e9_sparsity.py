"""E9 (A3): comparison with antenna selection methods from the literature.

Bellizzi et al. 2019 (IEEE J-ERM 3(4):240-246, doi:10.1109/JERM.2019.2909441) compare two methods:
  DSIA (clinical rule): the antennas that alone produce the most SAR in the target are selected. Here: the 8 largest diagonal entries of A.
  SP-FOCO: Re E is maximal at the target point, Im E = 0, |E|^2 <= MF in healthy tissue, ||I||_1 <= eps (convex).
    eps = (8/24) * ||I_full||_1, where I_full is the 24-antenna FOCO solution (averaged over patients in Bellizzi et al., per target here).
    Then the 8 largest |I| are selected (thresholding).
Adaptations: in 2D the field is scalar (Ez), so the dominant-component assumption is not needed. The target point is the target pixel closest to the disk center.
Mask: A is not given for the MF = A / (sigma_N + A) of Bellizzi et al. In the limit A -> 0 the mask approaches 1/sigma. Here an upper bound is
placed directly on the SAR in healthy tissue: c |E|^2 <= 1, c = sigma / (2 rho). The constraint region is our healthy region (excluding the target, the 3 mm margin and skin).
Each method also has a version with the 30° constraint: keeping the ranking, the first 8 positions that do not violate the 30° rule are selected.
In each selected layout the excitation is found with our method (TBR: eigenvector, TBR/HTQ: L-BFGS), so only the quality of the selection is compared.
Comparison: the 30°-constrained versions are normalized by the exact Y2 optimum, the unconstrained versions by the exact Y3 optimum (TBR).

python experiments/e9_sparsity.py [--workers 7] [--max-slices N] [--out folder]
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
from ma.core import matrices, NPOS                      # noqa: E402
from e2b_grad import dev_patients, refine               # noqa: E402

R_TUMOR, MARGIN, SKIN, NA = 5.0, 3.0, 3, 8
E1 = HERE / "results" / "E1_2026-11-20"
E1Y3 = HERE / "results" / "E1_Y3_2026-11-20"
E2C = HERE / "results" / "E2c_2026-11-20"


def pick(order, gap):
    """First 8 positions from the ranking. If gap = 2, positions that violate the 30° rule are skipped."""
    S = []
    for q in order:
        if all(min(abs(q - p), NPOS - abs(q - p)) >= gap for p in S):
            S.append(int(q))
        if len(S) == NA:
            break
    return np.sort(S) if len(S) == NA else None


def foco(et, G, eps=None):
    """Scaled FOCO: the rows of G are divided by the largest row norm and the target vector by its own norm (the location of the solution does not change).
    Variable x = I * gmax. eps is also given in units of x. If CLARABEL fails, SCS is tried. If both fail, None is returned."""
    import cvxpy as cp
    gmax = np.linalg.norm(G, axis=1).max(); Gs = G / gmax; es = et / np.linalg.norm(et)
    x = cp.Variable(NPOS, complex=True)
    f = es @ x
    cons = [cp.imag(f) == 0, cp.abs(Gs @ x) <= 1.0]
    if eps is not None:
        cons.append(cp.norm1(x) <= eps)
    pr = cp.Problem(cp.Maximize(cp.real(f)), cons)
    for solver in (cp.CLARABEL, cp.SCS):
        try:
            pr.solve(solver=solver)
        except cp.error.SolverError:
            continue
        if x.value is not None and pr.status in ("optimal", "optimal_inaccurate"):
            return np.asarray(x.value), f"{solver}:{pr.status}"
    return None, "failed"


def run_slice(job):
    pid, Ep, cp_, Xp, Yp, cens, tums, heas, tids = job
    out = []
    for (cx, cy), tid, tum, hea in zip(cens, tids, tums, heas):
        A, B = matrices(Ep, cp_, tum, hea)
        Eh = Ep[:, hea] * np.sqrt(cp_[hea])[None]
        ti = np.flatnonzero(tum); it = ti[np.argmin((Xp[ti] - cx) ** 2 + (Yp[ti] - cy) ** 2)]
        et = Ep[:, it]; G = Eh.T
        row = dict(pid=pid, tid=tid)
        t1 = time.perf_counter()
        I_full, st1 = foco(et, G)
        I_sp, st2 = (foco(et, G, NA / NPOS * np.abs(I_full).sum()) if I_full is not None else (None, "skipped"))
        row.update(t_spfoco=time.perf_counter() - t1, sp_status=f"{st1}/{st2}")
        orders = {"DSIA": np.argsort(-np.real(np.diag(A)), kind="stable")}
        if I_sp is not None:
            row.update(sp_nonzero=int((np.abs(I_sp) > 1e-3 * np.abs(I_sp).max()).sum()),
                       sp_trunc=float(1 - np.sort(np.abs(I_sp) ** 2)[-NA:].sum() / (np.abs(I_sp) ** 2).sum()))
            orders["SPFOCO"] = np.argsort(-np.abs(I_sp), kind="stable")
        for method, od in orders.items():
            for gap, suf in ((1, "free"), (2, "30")):
                S = pick(od, gap)
                lam, _, _, _, r = refine(A, B, Eh, S)
                d = np.diff(np.concatenate([S, S[:1] + NPOS]))
                row.update({f"{method}_{suf}_lam": lam, f"{method}_{suf}_reward": r["reward"], f"{method}_{suf}_subset": " ".join(map(str, S)),
                            f"{method}_{suf}_adj15": int((d == 1).sum())})
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=7); ap.add_argument("--max-slices", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    from ma.masks import target_masks
    df = pd.read_csv(E1 / "e1_targets.csv")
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
            cp_ = (sigma[j] / (2 * np.maximum(rho[j], 1e-12)))[pm].astype(np.float64)
            cen = g[["cx", "cy"]].to_numpy()
            tum, hea = target_masks(X, Y, pm, cen, r_tumor_mm=R_TUMOR, risk_margin_mm=MARGIN, excluded=skin)
            yield (int(pid), Ez[j][:, pm].astype(np.complex128), cp_, X[pm], Y[pm], cen, tum[:, pm], hea[:, pm], g.tid.tolist())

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
    e1 = df[["pid", "tid", "patient", "dist", "Y0_lam", "Y2_lam"]]
    y3 = pd.read_csv(E1Y3 / "e1_targets.csv")[["pid", "tid", "Y3_lam"]]
    e2c = pd.read_csv(E2C / "e2c_targets.csv")[["pid", "tid", "Y0_reward", "Y2_reward"]]
    d = pd.DataFrame(rows).merge(e1, on=["pid", "tid"]).merge(y3, on=["pid", "tid"]).merge(e2c, on=["pid", "tid"])
    out = Path(a.out) if a.out else HERE / "results" / f"E9_{time.strftime('%Y-%m-%d')}"
    out.mkdir(parents=True, exist_ok=True); d.to_csv(out / "e9_targets.csv", index=False)
    txt = summarize(d, time.time() - t0); print(txt)
    (out / "e9_summary.txt").write_text(txt + "\n", encoding="utf-8")


def summarize(d, elapsed):
    dev = dev_patients(pd.read_csv(E1 / "e1_targets.csv").patient.to_numpy())
    rng = np.random.default_rng(0)

    def ci(x, pat):
        upat = np.unique(pat); grp = [np.flatnonzero(pat == u) for u in upat]
        s = np.array([x[g].sum() for g in grp]); n = np.array([len(g) for g in grp])
        b = rng.integers(0, len(upat), (4000, len(upat))); m = s[b].sum(1) / n[b].sum(1)
        return np.percentile(m, 2.5), np.percentile(m, 97.5)

    def f(x, pat):
        x = np.asarray(x, float); ok = ~np.isnan(x); x, pat = x[ok], np.asarray(pat)[ok]; lo, hi = ci(x, pat); return f"{x.mean():.3f} [{lo:.3f}, {hi:.3f}] (median {np.median(x):.3f}, min {x.min():.3f})"

    L = [f"E9 (A3) antenna selection methods from the literature, {time.strftime('%Y-%m-%d %H:%M')}: {len(d)} targets, time {elapsed / 60:.1f} min",
         "DSIA = the 8 antennas that alone produce the most SAR in the target. SP-FOCO = focusing with an L1 sparsity constraint + the 8 largest amplitudes (Bellizzi et al. 2019).",
         "In the selected layout the excitation is found with our method. TBR: eigenvector (exact). TBR/HTQ: L-BFGS.",
         f"SP-FOCO solver status: {d.sp_status.value_counts().to_dict()}; unsolved targets {int(d.SPFOCO_30_lam.isna().sum())} (excluded from the ratios); "
         f"number of nonzero amplitudes, median {d.sp_nonzero.median():.0f} "
         f"(min {d.sp_nonzero.min()}, max {d.sp_nonzero.max()}); thresholding loss (energy fraction) median {d.sp_trunc.median():.1%}, 90th percentile {d.sp_trunc.quantile(0.9):.1%}", ""]
    for name, sel in (("Remaining 94 patients (main result)", ~d.patient.isin(dev)), ("Development 10 patients", d.patient.isin(dev))):
        s = d[sel]; pat = s.patient.to_numpy()
        if not len(s):
            continue
        L.append(f"{name}: {len(s)} targets, {s.patient.nunique()} patients")
        L.append("  Selection with the 30° constraint (our exact solution = Y2):")
        for method in ("DSIA", "SPFOCO"):
            L.append(f"    {method:6s}: TBR / Y2 optimum {f(s[f'{method}_30_lam'] / s.Y2_lam, pat)}; TBR/HTQ / Y2 {f(s[f'{method}_30_reward'] / s.Y2_reward, pat)}")
            L.append(f"            TBR / Y0 {f(s[f'{method}_30_lam'] / s.Y0_lam, pat)}; TBR/HTQ / Y0 {f(s[f'{method}_30_reward'] / s.Y0_reward, pat)}; "
                     f"fraction that find the optimum (TBR) {np.mean(s[f'{method}_30_lam'] >= s.Y2_lam * (1 - 1e-9)):.1%}; fraction worse than Y0 (TBR/HTQ) {np.mean(s[f'{method}_30_reward'] < s.Y0_reward):.1%}")
        L.append("  Unconstrained selection (our exact solution = Y3, TBR only):")
        for method in ("DSIA", "SPFOCO"):
            L.append(f"    {method:6s}: TBR / Y3 optimum {f(s[f'{method}_free_lam'] / s.Y3_lam, pat)}; mean number of 15° adjacent pairs {s[f'{method}_free_adj15'].mean():.1f}; "
                     f"fraction of selections that violate the 30° rule {np.mean(s[f'{method}_free_adj15'] > 0):.1%}")
            L.append(f"            TBR/HTQ / Y2 (our 30°-constrained selection) {f(s[f'{method}_free_reward'] / s.Y2_reward, pat)}")
        L.append(f"  SP-FOCO time (two convex solves, single process) median {s.t_spfoco.median():.2f} s, max {s.t_spfoco.max():.2f} s")
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
