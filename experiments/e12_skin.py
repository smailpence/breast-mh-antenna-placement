# -*- coding: utf-8 -*-
"""E12: results when skin is included in the healthy tissue, and peak SAR in the skin.

In the paper, healthy tissue H = breast - target - 3 mm margin - skin. Here H_s = breast - target - 3 mm margin (skin included).
Remaining patients only (94 patients, 3868 targets).

Part A (--part A, fast): the solutions from the paper are taken as they are and scored with two masks.
  TBR solutions (eigenvector, with nominal B): Y0 fixed uniform array, Y1 best rotation (E10A Y1_rot), Y2 TBR-optimal (E1 Y2_subset).
  TBR/HTQ solutions (L-BFGS, nominal objective): Y0L and Y2L (E2c excitations), Y1L (refined again at the E10A Y1L_rot rotation).
  Also re-optimization of TBR with skin counted as healthy tissue (fast): Y0, Y1 (best of 3 rotations), Y2 (exhaustive enumeration of the 19 305 layouts) with B_s.
Part B (--part B, slow): re-optimization of TBR/HTQ with skin counted as healthy tissue, using the same two-stage method as in the paper:
  the 19 305 layouts are ranked by eigenvector reward and the top 200 are refined with L-BFGS; Y0 and Y1 (3 rotations) are refined as well.
Metrics of each solution (relative to the mean SAR in the target):
  tbr, htq (H, definition in the paper), tbr_s, htq_s (H_s, skin included), skin: peak, mean of the hottest 1 %, mean;
  3 mm margin: peak; fraction of the hottest 1 % of H_s pixels that lie in the skin; whether the peak SAR of the breast (outside the target) lies in the skin.
Output: results/E12_SKIN_2026-12-02/ (e12a_targets.csv, e12b_targets.csv, summaries). Loads the dataset, so do not run it at the same time as another run that loads the data.

python experiments/e12_skin.py --part A [--workers 7]
python experiments/e12_skin.py --part B [--workers 7]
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
from ma.core import matrices, best_excitation, lam_max, subsets, NPOS, OLD_ROWS, HTQ_TOP   # noqa: E402
from ma.grad import eig_rewards                                                            # noqa: E402
from e2b_grad import dev_patients, refine                                                  # noqa: E402

R_TUMOR, MARGIN, SKIN, KMAX = 5.0, 3.0, 3, 200
RES = HERE / "results"
OUT = RES / "E12_SKIN_2026-12-02"
ROT = [np.arange(r, NPOS, 3, dtype=np.intp) for r in range(3)]
_G = {}


def y2():
    if "Y2" not in _G:
        _G["Y2"] = subsets(8, 2).astype(np.intp)
    return _G["Y2"]


def topk_mean(x, frac=HTQ_TOP):
    n = len(x); k = max(int(np.ceil(frac * n)), 1)
    idx = np.argpartition(x, n - k)[n - k:]
    return float(x[idx].mean()), idx


def metr(w, Ep, cp, m):
    """w [24] (inactive antennas 0). m: dict of masks (bool, over tissue pixels)."""
    E = w @ Ep; sar = cp * (E.real ** 2 + E.imag ** 2)
    mu_t = float(sar[m["tum"]].mean())
    r = {}
    for suf, M in (("", m["hea"]), ("_s", m["hea_s"])):
        sh = sar[M]; hot, idx = topk_mean(sh)
        r["tbr" + suf] = mu_t / float(sh.mean()); r["htq" + suf] = hot / mu_t
        if suf == "_s":
            r["hot_in_skin"] = float(m["skin_in_hs"][idx].mean())          # fraction of the hottest 1 % of H_s pixels that lie in the skin
    r["reward"] = r["tbr"] / r["htq"]; r["reward_s"] = r["tbr_s"] / r["htq_s"]
    sk = sar[m["skin"]]
    r["skin_peak"] = float(sk.max()) / mu_t; r["skin_top1"] = topk_mean(sk)[0] / mu_t; r["skin_mean"] = float(sk.mean()) / mu_t
    r["margin_peak"] = float(sar[m["margin"]].max()) / mu_t
    nt = ~m["tum"]; r["peak_in_skin"] = float(m["skin"][nt][np.argmax(sar[nt])])
    r["hea_peak"] = float(sar[m["hea"]].max()) / mu_t
    return r


def full(S, wS):
    w = np.zeros(NPOS, np.complex128); w[np.asarray(S, dtype=np.intp)] = wS; return w


def eig_w(A, B, S):
    lam, w = best_excitation(A, B, S); return lam, w


def lbfgs_w(A, B, Eh, S):
    S = np.asarray(S, dtype=np.intp)
    lam, er, et, eh, r = refine(A, B, Eh, S)
    return r["reward"], full(S, r["w"])


def run_slice(job):
    part, pid, Ep, cp, masks, tids, info, w0s, w2s = job
    out = []
    for i, (tid, m) in enumerate(zip(tids, masks)):
        A, B = matrices(Ep, cp, m["tum"], m["hea"]); _, Bs = matrices(Ep, cp, m["tum"], m["hea_s"])
        Eh = Ep[:, m["hea"]] * np.sqrt(cp[m["hea"]])[None]; Ehs = Ep[:, m["hea_s"]] * np.sqrt(cp[m["hea_s"]])[None]
        row = dict(pid=pid, tid=tid); sols = {}
        t1 = time.perf_counter()
        if part == "A":
            S2 = np.asarray(info[i]["Y2_subset"], dtype=np.intp)
            sols["Y0"] = eig_w(A, B, OLD_ROWS)[1]; sols["Y1"] = eig_w(A, B, ROT[info[i]["Y1_rot"]])[1]; sols["Y2"] = eig_w(A, B, S2)[1]
            sols["Y0L"] = w0s[i]; sols["Y2L"] = w2s[i]
            sols["Y1L"] = lbfgs_w(A, B, Eh, ROT[info[i]["Y1L_rot"]])[1]
            # re-optimization of TBR with skin counted as healthy tissue
            lam_all = lam_max(A, Bs, y2()); j = int(np.argmax(lam_all)); S2s = y2()[j]
            sols["Y0s"] = eig_w(A, Bs, OLD_ROWS)[1]
            rl = [eig_w(A, Bs, R_) for R_ in ROT]; jr = int(np.argmax([q[0] for q in rl])); sols["Y1s"] = rl[jr][1]
            sols["Y2s"] = eig_w(A, Bs, S2s)[1]
            row.update(Y2s_subset=" ".join(map(str, S2s)), Y2s_same=int(np.array_equal(np.sort(S2s), np.sort(S2))), Y1s_rot=jr,
                       Y2s_lam=float(lam_all[j]))
        else:
            # re-optimization of TBR/HTQ with skin counted as healthy tissue (two-stage method of the paper)
            rew_all, _ = eig_rewards(A, Bs, Ehs, y2()); order = np.argsort(-rew_all, kind="stable")[:KMAX]
            best = (-np.inf, None, None)
            for S in y2()[order]:
                rw, w = lbfgs_w(A, Bs, Ehs, S)
                if rw > best[0]:
                    best = (rw, w, S)
            sols["Y2Ls"] = best[1]; sols["Y0Ls"] = lbfgs_w(A, Bs, Ehs, OLD_ROWS)[1]
            rr = [lbfgs_w(A, Bs, Ehs, R_) for R_ in ROT]; jr = int(np.argmax([q[0] for q in rr])); sols["Y1Ls"] = rr[jr][1]
            S2n = np.asarray(info[i]["Y2L_subset"], dtype=np.intp)
            row.update(Y2Ls_subset=" ".join(map(str, np.sort(best[2]))), Y2Ls_same=int(np.array_equal(np.sort(best[2]), np.sort(S2n))), Y1Ls_rot=jr)
        for name, w in sols.items():
            for k_, v in metr(w, Ep, cp, m).items():
                row[f"{name}_{k_}"] = v
        row["time_s"] = time.perf_counter() - t1
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", choices=["A", "B"], required=True)
    ap.add_argument("--workers", type=int, default=7); ap.add_argument("--max-slices", type=int, default=0)
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8"); t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    from ma.masks import target_masks
    df = pd.read_csv(RES / "E1_2026-11-20" / "e1_targets.csv", usecols=["pid", "tid", "patient", "cx", "cy", "dist", "Y2_subset"])
    dev = dev_patients(df.patient.to_numpy())
    W = np.load(RES / "E2c_2026-11-20" / "e2c_w.npz")
    assert (W["pid"] == df.pid.to_numpy()).all() and (W["tid"] == df.tid.to_numpy()).all()
    e10 = pd.read_csv(RES / "E10A_2026-11-22" / "e10a_targets.csv", usecols=["pid", "tid", "Y1_rot", "Y1L_rot"])
    e2c = pd.read_csv(RES / "E2c_2026-11-20" / "e2c_targets.csv", usecols=["pid", "tid", "Y2_subset", "Y0_tbr", "Y0_htq", "Y2_tbr", "Y2_htq"])
    df = df.merge(e10, on=["pid", "tid"], how="left", validate="one_to_one").merge(
        e2c.rename(columns={"Y2_subset": "Y2L_subset", "Y0_tbr": "e2c_Y0_tbr", "Y0_htq": "e2c_Y0_htq", "Y2_tbr": "e2c_Y2_tbr", "Y2_htq": "e2c_Y2_htq"}),
        on=["pid", "tid"], how="left", validate="one_to_one")
    df["i"] = np.arange(len(df))
    sub = df[~df.patient.isin(dev)]
    if a.max_slices:
        sub = sub[sub.pid.isin(sub.pid.drop_duplicates().to_numpy()[:a.max_slices])]
    z = np.load(HERE / "data" / "dataset_ali24.npz", allow_pickle=False)
    pids = z["pids"].tolist(); pidx = {p: i for i, p in enumerate(pids)}
    X, Y = np.meshgrid(z["x_mm"], z["y_mm"])
    Ez = z["Ez"]; tissue = z["tissue"]; sigma = z["sigma"]; rho = z["rho"]
    print(f"part {a.part}: {len(sub)} targets, {sub.pid.nunique()} slices, {sub.patient.nunique()} patients, {a.workers} processes", flush=True)
    part_csv = OUT / f"e12{a.part.lower()}_partial.csv"
    if part_csv.exists():
        part_csv.unlink()

    def jobs():
        for pid, g in sub.groupby("pid", sort=False):
            j = pidx[int(pid)]; pm = tissue[j] > 0; skin = (tissue[j] == SKIN)[pm]
            cp = (sigma[j] / (2 * np.maximum(rho[j], 1e-12)))[pm].astype(np.float64)
            tum, hea = target_masks(X, Y, pm, g[["cx", "cy"]].to_numpy(), r_tumor_mm=R_TUMOR, risk_margin_mm=MARGIN, excluded=tissue[j] == SKIN)
            _, hea_s = target_masks(X, Y, pm, g[["cx", "cy"]].to_numpy(), r_tumor_mm=R_TUMOR, risk_margin_mm=MARGIN, excluded=None)
            masks = []
            for t_, h_, hs_ in zip(tum[:, pm], hea[:, pm], hea_s[:, pm]):
                assert not (t_ & hs_).any() and (h_ <= hs_).all() and not (h_ & skin).any()
                masks.append(dict(tum=t_, hea=h_, hea_s=hs_, skin=skin, skin_in_hs=skin[hs_], margin=~t_ & ~hs_))
            info = [dict(Y2_subset=list(map(int, str(r.Y2_subset).split())), Y1_rot=int(r.Y1_rot), Y1L_rot=int(r.Y1L_rot),
                         Y2L_subset=list(map(int, str(r.Y2L_subset).split()))) for r in g.itertuples()]
            ii = g.i.to_numpy()
            yield (a.part, int(pid), Ez[j][:, pm].astype(np.complex128), cp, masks, g.tid.tolist(), info, W["Y0_w"][ii], W["Y2_w"][ii])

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
                if done % 25 == 0 or done == n_sl:
                    el = time.time() - t0
                    print(f"  {done}/{n_sl} slices, {el / 60:.1f} min, remaining ~{el / done * (n_sl - done) / 60:.0f} min", flush=True)
    d = pd.DataFrame(rows).merge(df.drop(columns=["i"]), on=["pid", "tid"], how="left", validate="one_to_one")
    if a.part == "A":                                                    # check: are the values in the paper reproduced
        e1 = pd.read_csv(RES / "E1_2026-11-20" / "e1_targets.csv", usecols=["pid", "tid", "Y0_lam", "Y2_lam"])
        c = d.merge(e1, on=["pid", "tid"])
        err = max((c.Y2_tbr / c.Y2_lam - 1).abs().max(), (c.Y0_tbr / c.Y0_lam - 1).abs().max(),
                  (c.Y2L_tbr / c.e2c_Y2_tbr - 1).abs().max(), (c.Y2L_htq / c.e2c_Y2_htq - 1).abs().max(), (c.Y0L_htq / c.e2c_Y0_htq - 1).abs().max())
        print(f"check: largest relative difference from the TBR and HTQ values in the paper {err:.2e}", flush=True)
        assert err < 1e-5, err
    d.to_csv(OUT / f"e12{a.part.lower()}_targets.csv", index=False); part_csv.unlink()
    print(f"done: {len(d)} targets, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
