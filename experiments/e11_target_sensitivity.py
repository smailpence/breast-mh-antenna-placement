"""E11: sensitivity to the target definition (justification of the 5 mm radius and the 3 mm margin).

The disk radius and the healthy-tissue margin are varied on the same 4373 target centers. No new field solution is needed.
Variants: (radius, margin) = (5, 0), (5, 1), (5, 2), (5, 5), (3, 3), (10, 3).
The main definition (5, 3) is recomputed as a check (TBR only).
For every target and variant:
  TBR: Y0, Y1 (best of the three rotations) and Y2 (exact best of the 19 305 layouts), from the eigenvalue.
  TBR/HTQ: only for the remaining patients, on at most NSUB random targets per patient (fixed seed). Same procedure as the main pipeline:
    pre-screening with the eigenvector reward, L-BFGS on the first 200 layouts; L-BFGS also for Y0 and the three rotations.
With a large disk, part of the target may extend beyond the breast or the gland fraction may fall below 80%. Therefore the fraction of
the disk that lies in tissue (inside) and the gland fraction (gland) are recorded, and the summary gives both all targets and those that meet the criterion.

python experiments/e11_target_sensitivity.py [--workers 8] [--max-slices N] [--out DIR]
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
from ma.core import matrices, lam_max, subsets, NPOS, OLD_ROWS   # noqa: E402
from ma.grad import eig_rewards                                  # noqa: E402
from e2b_grad import dev_patients, refine                        # noqa: E402

SKIN, GLAND, KMAX, NSUB = 3, 2, 200, 10
VARS = (("r5_m3", 5.0, 3.0), ("r5_m0", 5.0, 0.0), ("r5_m1", 5.0, 1.0), ("r5_m2", 5.0, 2.0), ("r5_m5", 5.0, 5.0),
        ("r3_m3", 3.0, 3.0), ("r10_m3", 10.0, 3.0))
E1 = HERE / "results" / "E1_2026-11-20"
E2C = HERE / "results" / "E2c_2026-11-20"
ROT = [np.arange(r, NPOS, 3, dtype=np.intp) for r in range(3)]
_G = {}


def _sets():
    if not _G:
        _G["Y2"] = subsets(8, 2)
        key = {tuple(s): i for i, s in enumerate(_G["Y2"].tolist())}
        _G["rot"] = np.array([key[tuple(S.tolist())] for S in ROT])
        assert tuple(_G["Y2"][_G["rot"][0]]) == tuple(OLD_ROWS.tolist())
    return _G


def run_slice(job):
    G = _sets()
    pid, Ep, cp, tids, full, masks = job
    out = []
    for i, tid in enumerate(tids):
        row = dict(pid=pid, tid=tid, full=bool(full[i]))
        for name, tum, hea, inside, gland in masks[i]:
            A, B = matrices(Ep, cp, tum, hea)
            la = lam_max(A, B, G["Y2"])
            row.update({f"{name}_inside": inside, f"{name}_gland": gland, f"{name}_nt": int(tum.sum()), f"{name}_nh": int(hea.sum()),
                        f"{name}_Y0_lam": la[G["rot"][0]], f"{name}_Y1_lam": la[G["rot"]].max(), f"{name}_Y2_lam": la.max()})
            if full[i] and name != "r5_m3":
                Eh = Ep[:, hea] * np.sqrt(cp[hea])[None]
                rew, _ = eig_rewards(A, B, Eh, G["Y2"])
                rr = [refine(A, B, Eh, G["Y2"][m])[4] for m in np.argsort(-rew, kind="stable")[:KMAX]]
                b = rr[int(np.argmax([x["reward"] for x in rr]))]
                r1 = [refine(A, B, Eh, S)[4] for S in ROT]; r0 = r1[0]; b1 = r1[int(np.argmax([x["reward"] for x in r1]))]
                for st, r in (("Y0", r0), ("Y1", b1), ("Y2", b)):
                    row.update({f"{name}_{st}_reward": r["reward"], f"{name}_{st}_tbr": r["tbr"], f"{name}_{st}_htq": r["htq"]})
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--max-slices", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--data", default="", help="alternative data file (small set for trials)")
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    from ma.masks import target_masks, disk_mask
    df = pd.read_csv(E1 / "e1_targets.csv")
    dev = dev_patients(df.patient.to_numpy())
    df["full"] = False
    rng = np.random.default_rng(11)
    for _, g in df[~df.patient.isin(dev)].groupby("patient"):
        df.loc[rng.choice(g.index.to_numpy(), min(NSUB, len(g)), replace=False), "full"] = True
    z = np.load(a.data if a.data else HERE / "data" / "dataset_ali24.npz", allow_pickle=False)
    pids = z["pids"].tolist(); pidx = {p: i for i, p in enumerate(pids)}
    df = df[df.pid.isin(pids)]
    X, Y = np.meshgrid(z["x_mm"], z["y_mm"])
    Ez = z["Ez"]; tissue = z["tissue"]; sigma = z["sigma"]; rho = z["rho"]
    groups = list(df.groupby("pid", sort=False))
    if a.max_slices:
        groups = groups[:a.max_slices]
    print(f"{sum(len(g) for _, g in groups)} targets, {len(groups)} slices, TBR/HTQ on {int(sum(g.full.sum() for _, g in groups))} targets, {a.workers} processes", flush=True)

    def jobs():
        # slices with TBR/HTQ first (they take long)
        for pid, g in sorted(groups, key=lambda t: -int(t[1].full.sum())):
            j = pidx[int(pid)]; pm = tissue[j] > 0; skin = tissue[j] == SKIN; gl = tissue[j] == GLAND
            cp = (sigma[j] / (2 * np.maximum(rho[j], 1e-12)))[pm].astype(np.float64)
            cen = g[["cx", "cy"]].to_numpy(); masks = [[] for _ in range(len(g))]
            for name, r, m in VARS:
                tum, hea = target_masks(X, Y, pm, cen, r_tumor_mm=r, risk_margin_mm=m, excluded=skin)
                for i, (cx, cy) in enumerate(cen):
                    dk = disk_mask(X, Y, cx, cy, r)
                    masks[i].append((name, tum[i][pm], hea[i][pm], float((dk & pm).sum() / dk.sum()), float((dk & gl).sum() / dk.sum())))
            yield (int(pid), Ez[j][:, pm].astype(np.complex128), cp, g.tid.tolist(), g.full.tolist(), masks)

    out = Path(a.out) if a.out else HERE / "results" / f"E11_{time.strftime('%Y-%m-%d')}"
    out.mkdir(parents=True, exist_ok=True)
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
                if done % 25 == 0 or done == n_sl:
                    el = time.time() - t0
                    print(f"  {done}/{n_sl} slices, {el / 60:.1f} min", flush=True)
    d = df[["pid", "tid", "patient", "dist", "az", "Y0_lam", "Y2_lam"]].rename(columns={"Y0_lam": "e1_Y0_lam", "Y2_lam": "e1_Y2_lam"}).merge(
        pd.DataFrame(rows), on=["pid", "tid"], how="inner")
    e2c = pd.read_csv(E2C / "e2c_targets.csv")[["pid", "tid", "Y0_reward", "Y2_reward"]].rename(columns={"Y0_reward": "r5_m3_Y0_reward", "Y2_reward": "r5_m3_Y2_reward"})
    d = d.merge(e2c, on=["pid", "tid"])
    d.to_csv(out / "e11_targets.csv", index=False, float_format="%.7g")
    txt = summarize(d, dev, time.time() - t0); print(txt)
    (out / "e11_summary.txt").write_text(txt + "\n", encoding="utf-8")


def summarize(d, dev, elapsed, nd=3):
    """nd: number of decimals of the intervals. The bootstrap order does not depend on nd (e11_paper_numbers.py calls it with nd=5)."""
    rng = np.random.default_rng(0)

    def f(x, pat):
        x = np.asarray(x, float); pat = np.asarray(pat); upat = np.unique(pat); grp = [np.flatnonzero(pat == u) for u in upat]
        s = np.array([x[g].sum() for g in grp]); n = np.array([len(g) for g in grp])
        b = rng.integers(0, len(upat), (4000, len(upat))); m = s[b].sum(1) / n[b].sum(1)
        return f"{x.mean():.{nd}f} [{np.percentile(m, 2.5):.{nd}f}, {np.percentile(m, 97.5):.{nd}f}]"

    L = [f"E11 sensitivity to the target definition, {time.strftime('%Y-%m-%d %H:%M')}: {len(d)} targets, time {elapsed / 60:.1f} min",
         "Same target centers. Ratios are means of the per-target ratios, the interval is a patient-level bootstrap (4000). Remaining 94 patients only.",
         f"Check: Y0 and Y2 eigenvalue for (5 mm, 3 mm) / E1 - 1, largest absolute value: {np.abs(d.r5_m3_Y0_lam / d.e1_Y0_lam - 1).max():.1e}, {np.abs(d.r5_m3_Y2_lam / d.e1_Y2_lam - 1).max():.1e}; "
         f"smallest gland fraction in the main definition {d.r5_m3_gland.min():.2f}, smallest tissue fraction {d.r5_m3_inside.min():.2f}", ""]
    s = d[~d.patient.isin(dev)].reset_index(drop=True)
    for name, r, m in VARS:
        L.append(f"Radius {r:g} mm, margin {m:g} mm ({name})")
        for lab, sel in (("all targets", np.ones(len(s), bool)), ("disk inside the breast and gland fraction at least 80%", ((s[f"{name}_inside"] > 0.999) & (s[f"{name}_gland"] >= 0.8)).to_numpy())):
            q = s[sel]; pat = q.patient.to_numpy()
            if not len(q):
                L.append(f"  {lab}: no targets"); continue
            L.append(f"  {lab}: {len(q)} targets, {q.patient.nunique()} patients; median gland fraction {q[f'{name}_gland'].median():.2f}; "
                     f"TBR Y0 {q[f'{name}_Y0_lam'].mean():.2f}, Y1 {q[f'{name}_Y1_lam'].mean():.2f}, Y2 {q[f'{name}_Y2_lam'].mean():.2f}")
            L.append(f"    TBR gain Y2/Y0 {f(q[f'{name}_Y2_lam'] / q[f'{name}_Y0_lam'], pat)}; Y1/Y0 {f(q[f'{name}_Y1_lam'] / q[f'{name}_Y0_lam'], pat)}")
            t = q[q.full]
            if f"{name}_Y1_reward" in t and t[f"{name}_Y2_reward"].notna().any():
                tp = t.patient.to_numpy()
                L.append(f"    TBR/HTQ ({len(t)} targets, {t.patient.nunique()} patients): Y0 {t[f'{name}_Y0_reward'].mean():.2f}, Y2 {t[f'{name}_Y2_reward'].mean():.2f}; "
                         f"gain Y2/Y0 {f(t[f'{name}_Y2_reward'] / t[f'{name}_Y0_reward'], tp)}; Y1/Y0 {f(t[f'{name}_Y1_reward'] / t[f'{name}_Y0_reward'], tp)}; "
                         f"HTQ Y0 {t[f'{name}_Y0_htq'].mean():.2f}, Y2 {t[f'{name}_Y2_htq'].mean():.2f}")
            elif name == "r5_m3":
                t = q[q.full]; tp = t.patient.to_numpy()
                L.append(f"    TBR/HTQ, on the same subsample from E2c ({len(t)} targets): gain Y2/Y0 {f(t.r5_m3_Y2_reward / t.r5_m3_Y0_reward, tp)}; "
                         f"on all targets {f(q.r5_m3_Y2_reward / q.r5_m3_Y0_reward, pat)}")
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
