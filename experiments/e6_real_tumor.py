"""E6: real tumor targets. Target = all malignant tumor pixels in the slice (tissue == 5, tissue_fine == 9).

Healthy region = phantom excluding pixels closer than 3 mm to the tumor and excluding skin (the counterpart of the 3 mm margin of the
disk targets). Lower limit: tumor area of at least --min-area pixels (1 pixel = 1 mm2). For each target, E1 (TBR, exact over 19,305
layouts) and E2 (TBR/HTQ, pre-screening with the eigenvector reward, first 200 candidates, L-BFGS) are repeated.

python experiments/e6_real_tumor.py [--min-area 20] [--workers 8]
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "experiments"))
from ma.core import matrices, lam_max, subsets, score, NPOS, OLD_ROWS   # noqa: E402
from ma.grad import eig_rewards                                         # noqa: E402
from e2b_grad import refine, dev_patients                               # noqa: E402

MARGIN, SKIN, TUMOR, K = 3.0, 3, 5, 200
_Y2 = None


def run_slice(job):
    global _Y2
    if _Y2 is None:
        _Y2 = subsets(8, 2)
    pid, Ep, cp, noskin, tum, hea = job
    A, B = matrices(Ep, cp, tum, hea)
    EhS = Ep[:, hea] * np.sqrt(cp[hea])[None]
    lam_all = lam_max(A, B, _Y2); rew_all, _ = eig_rewards(A, B, EhS, _Y2)
    order = np.argsort(-rew_all, kind="stable")[:K]
    row = dict(pid=pid, Y2_lam=float(lam_all.max()), Y2_tbr_subset=" ".join(map(str, _Y2[int(np.argmax(lam_all))])))
    lam0, er0, _, _, r0 = refine(A, B, EhS, OLD_ROWS)
    row.update(Y0_lam=lam0, Y0_tbr=r0["tbr"], Y0_htq=r0["htq"], Y0_reward=r0["reward"])
    best = None
    for rank, m in enumerate(order):
        lam, er, _, _, r = refine(A, B, EhS, _Y2[m])
        if best is None or r["reward"] > best[1]["reward"]:
            best = (rank, r, _Y2[m])
    rank, r, S = best
    row.update(Y2_tbr=r["tbr"], Y2_htq=r["htq"], Y2_reward=r["reward"], Y2_rank=rank, Y2_subset=" ".join(map(str, S)))
    for st, SS, rr in (("Y0", OLD_ROWS, r0), ("Y2", S, r)):
        SS = np.asarray(SS, dtype=np.intp); w = np.zeros(NPOS, complex); w[SS] = rr["w"]
        sc = score(w, Ep, cp, tum, hea, B, SS, noskin)
        row.update({f"{st}_tc25_ns": sc["tc25_ns"], f"{st}_tc50_ns": sc["tc50_ns"], f"{st}_power": sc["power"]})
    return row


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--min-area", type=int, default=20); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="")
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    z = np.load(HERE / "data" / "dataset_ali24.npz", allow_pickle=False)
    tissue = z["tissue"]; sigma = z["sigma"]; rho = z["rho"]; pids = z["pids"]; patient = z["patient"]; Ez = z["Ez"]
    X, Y = np.meshgrid(z["x_mm"], z["y_mm"])
    assert np.array_equal(tissue == TUMOR, z["tissue_fine"] == 9)
    idx = np.flatnonzero((tissue == TUMOR).reshape(len(tissue), -1).any(1))
    meta = []; jobs = []
    for j in idx:
        tm = tissue[j] == TUMOR; pm = tissue[j] > 0; skin = tissue[j] == SKIN
        lab, n = ndimage.label(tm, structure=np.ones((3, 3)))
        cx, cy = float(X[tm].mean()), float(Y[tm].mean())
        info = dict(pid=int(pids[j]), patient=int(patient[j]), area=int(tm.sum()), n_comp=n, cx=cx, cy=cy, dist=float(np.hypot(cx, cy)),
                    eq_radius=float(np.sqrt(tm.sum() / np.pi)))
        meta.append(info)
        if info["area"] < a.min_area:
            continue
        hea = pm & (ndimage.distance_transform_edt(~tm) > MARGIN) & ~skin
        cp = (sigma[j] / (2 * np.maximum(rho[j], 1e-12)))[pm].astype(np.float64)
        jobs.append((int(pids[j]), Ez[j][:, pm].astype(np.complex128), cp, ~skin[pm], tm[pm], hea[pm]))
    meta = pd.DataFrame(meta)
    print(f"Slices with tumor {len(meta)}, patients {meta.patient.nunique()}; area >= {a.min_area} pixels: {len(jobs)} slices", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(run_slice, jobs))
    d = pd.DataFrame(rows).merge(meta, on="pid")
    out = Path(a.out) if a.out else HERE / "results" / f"E6_{time.strftime('%Y-%m-%d')}"
    out.mkdir(parents=True, exist_ok=True); d.to_csv(out / "e6_targets.csv", index=False); meta.to_csv(out / "e6_all_tumor_slices.csv", index=False)
    txt = summarize(d, meta, a.min_area, time.time() - t0); print(txt)
    (out / "e6_summary.txt").write_text(txt + "\n", encoding="utf-8")


def summarize(d, meta, min_area, elapsed):
    rng = np.random.default_rng(0)
    dev = dev_patients(pd.read_csv(HERE / "results" / "E1_2026-11-20" / "e1_targets.csv").patient.to_numpy())

    def ci(x, pat):
        upat = np.unique(pat); grp = [np.flatnonzero(pat == u) for u in upat]
        s = np.array([x[g].sum() for g in grp]); n = np.array([len(g) for g in grp])
        b = rng.integers(0, len(upat), (4000, len(upat))); m = s[b].sum(1) / n[b].sum(1)
        return np.percentile(m, 2.5), np.percentile(m, 97.5)

    pat = d.patient.to_numpy()
    L = [f"E6 real tumor targets, {time.strftime('%Y-%m-%d %H:%M')}, time {elapsed / 60:.1f} min",
         f"Slices with tumor {len(meta)} ({meta.patient.nunique()} patients), median area {meta.area.median():.0f} pixels (smallest {meta.area.min()}, largest {meta.area.max()}).",
         f"Lower limit: area >= {min_area} pixels (equivalent radius >= {np.sqrt(min_area / np.pi):.1f} mm) -> {len(d)} slices, {d.patient.nunique()} patients "
         f"({d.patient.isin(dev).sum()} slices, {d[d.patient.isin(dev)].patient.nunique()} patients from the development set). Excluded: {len(meta) - len(d)} slices.",
         f"Target = all malignant pixels in the slice; median equivalent radius {d.eq_radius.median():.1f} mm ({d.eq_radius.min():.1f}-{d.eq_radius.max():.1f}); "
         f"median distance from center {d.dist.median():.0f} mm; fraction with more than one component {np.mean(d.n_comp > 1):.0%}", "",
         "Metric (excitation)             | Y0     | Y2     | ratio Y2/Y0 mean [95% CI, patient bootstrap]  | median  | smallest | largest"]
    for lab, c0, c2 in (("TBR (eigenvector, exact)", "Y0_lam", "Y2_lam"), ("TBR (L-BFGS, TBR/HTQ objective)", "Y0_tbr", "Y2_tbr"), ("HTQ (L-BFGS)", "Y0_htq", "Y2_htq"),
                        ("TBR/HTQ (L-BFGS)", "Y0_reward", "Y2_reward")):
        q = (d[c2] / d[c0]).to_numpy(); lo, hi = ci(q, pat)
        L.append(f"{lab:31s} | {d[c0].mean():6.2f} | {d[c2].mean():6.2f} | {q.mean():.3f} [{lo:.3f}, {hi:.3f}]                         | {np.median(q):.3f}   | {q.min():.3f}    | {q.max():.3f}")
    L.append(f"TC25 no skin: Y0 {d.Y0_tc25_ns.mean():.3f}, Y2 {d.Y2_tc25_ns.mean():.3f}; TC50 no skin: Y0 {d.Y0_tc50_ns.mean():.3f}, Y2 {d.Y2_tc50_ns.mean():.3f}; "
             f"power proxy Y2/Y0 median {(d.Y2_power / d.Y0_power).median():.2f}")
    L.append(f"Pre-screening rank of the selected layout: median {d.Y2_rank.median():.0f}, largest {d.Y2_rank.max()}")
    pm = d.assign(lt=np.log(d.Y2_lam / d.Y0_lam), lr=np.log(d.Y2_reward / d.Y0_reward)).groupby("patient")[["lt", "lr"]].median()
    from scipy.stats import wilcoxon
    L.append(f"Wilcoxon (patient median of the log ratio, {len(pm)} patients): TBR p = {wilcoxon(pm['lt']).pvalue:.1e}, TBR/HTQ p = {wilcoxon(pm['lr']).pvalue:.1e}")
    L.append("")
    L.append("By tumor area (pixels): " + "; ".join(
        f"{lo}-{hi}: {((d.area >= lo) & (d.area < hi)).sum()} slices, TBR ratio {(d.Y2_lam / d.Y0_lam)[(d.area >= lo) & (d.area < hi)].mean():.2f}, "
        f"TBR/HTQ ratio {(d.Y2_reward / d.Y0_reward)[(d.area >= lo) & (d.area < hi)].mean():.2f}" for lo, hi in ((0, 79), (79, 300), (300, 10000)) if ((d.area >= lo) & (d.area < hi)).any()))
    L.append("Mean TBR/HTQ ratio per patient: " + ", ".join(f"pt{p}: {v:.2f}" for p, v in (d.Y2_reward / d.Y0_reward).groupby(d.patient).mean().items()))
    return "\n".join(L)


if __name__ == "__main__":
    main()
