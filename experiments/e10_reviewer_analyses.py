"""E10: additional analyses.

Part A (all targets):
  Ring rotation: the fixed array rotated by 0°, 15° and 30° (Y1). TBR: best rotation (eigenvector, exact). TBR/HTQ: L-BFGS at
    the three rotations, the best one is kept (Y1L). Additional metrics from ma.core.score (same definition as in E2c).
  For Table 2: TBR/HTQ (L-BFGS) of the unconstrained layout (Y3, selected by TBR) and of the full 24-antenna array (Y4).
  Error-aware excitation: criterion that uses the expected value of the excitation error (ma/robust.py, diagonal loading s2).
    Three levels: s2 corresponding to errors of ±5%/±5°, ±10%/±10° and ±20%/±20°. At each level:
      Y0, Y4: same layout, loaded eigenvector. Y1: best rotation under the loaded criterion.
      Y2f, Y3f: layout fixed from the error-free criterion, only the excitation is loaded.
      Y2, Y3: the layout is also reselected under the loaded criterion (Y2 exhaustive enumeration, Y3 exact branch-and-bound).
      TBR/HTQ: L-BFGS with RobustObjective on the same layouts (the layout of Y2L is the one selected in E2c).
  Every solution is scored error-free and at two error levels (same model as in E5, NDRAW draws per target) with the true A, B and fields.
Part S (development patients only): sensitivity of SP-FOCO to the ℓ1 bound (4/24, 12/24 and the 8 largest amplitudes of unbounded FOCO).
The ring-to-tissue distance per slice is written to e10_slices.csv.

python experiments/e10_reviewer_analyses.py --part A [--workers 8] [--max-slices N] [--out DIR]
python experiments/e10_reviewer_analyses.py --part S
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
from ma.core import matrices, best_excitation, lam_max, subsets, score, NPOS, HTQ_TOP, OLD_ROWS   # noqa: E402
from ma.grad import lbfgs                                                                         # noqa: E402
from ma.robust import RobustObjective, loading, loaded                                            # noqa: E402
from e2b_grad import dev_patients, refine                                                         # noqa: E402

R_TUMOR, MARGIN, SKIN, NDRAW, R_RING = 5.0, 3.0, 3, 50, 70.0
E1 = HERE / "results" / "E1_2026-11-20"
E1Y3 = HERE / "results" / "E1_Y3_2026-11-20"
E2C = HERE / "results" / "E2c_2026-11-20"
LEVELS = (("a5_p5", 0.05, 5.0), ("a10_p10", 0.10, 10.0))
LOAD = (("r5", loading(0.05, 5.0)), ("r10", loading(0.10, 10.0)), ("r20", loading(0.20, 20.0)))
ROT = [np.arange(r, NPOS, 3, dtype=np.intp) for r in range(3)]
S4 = np.arange(NPOS, dtype=np.intp)
SP_FRACS = (4, 12)
_G = {}


def _y2():
    if "Y2" not in _G:
        _G["Y2"] = subsets(8, 2)
    return _G["Y2"]


def eig(Am, Bm, S):
    S = np.asarray(S, dtype=np.intp); lam, w = best_excitation(Am, Bm, S)
    return lam, w[S]


def best_rot(Am, Bm):
    r = [eig(Am, Bm, S) for S in ROT]; j = int(np.argmax([x[0] for x in r]))
    return j, r[j][0], r[j][1]


def bb_best(Am, Bm, seeds):
    """Exact best layout of 8 antennas without the spacing constraint (adjacent spacing 15°). seeds: starting candidates."""
    from layout_search import bnb, lam_set, swap_search
    vals = [lam_set(Am, Bm, S) for S in seeds]; i = int(np.argmax(vals))
    S, v, _ = swap_search(Am, Bm, sorted(int(q) for q in seeds[i]), vals[i], 1)
    S, v, nodes = bnb(Am, Bm, 1, S, v)
    return np.asarray(sorted(S), dtype=np.intp), v, nodes


def adj15(S):
    S = np.sort(np.asarray(S)); return int((np.diff(np.concatenate([S, S[:1] + NPOS])) == 1).sum())


def part_a(row, pid, tid, Ep, cp, noskin, tum, hea, S2, S3, w0, w2):
    A, B = matrices(Ep, cp, tum, hea)
    Et = Ep[:, tum] * np.sqrt(cp[tum])[None]; Eh = Ep[:, hea] * np.sqrt(cp[hea])[None]
    nh = Eh.shape[1]; k = max(int(np.ceil(HTQ_TOP * nh)), 1)

    def ev(W, S):
        ft = W @ Et[S]; fh = W @ Eh[S]
        st = (ft.real ** 2 + ft.imag ** 2).mean(1); sh = fh.real ** 2 + fh.imag ** 2
        hot = np.partition(sh, nh - k, axis=1)[:, nh - k:].mean(1)
        tbr = st / sh.mean(1); htq = hot / st
        return tbr, htq, tbr / htq, st / (np.abs(W) ** 2).sum(1)

    S0 = np.asarray(OLD_ROWS, dtype=np.intp); S2 = np.asarray(S2, dtype=np.intp); S3 = np.asarray(S3, dtype=np.intp)
    cfg = []; extra = []
    # error-free criterion, TBR (eigenvector)
    for lab, S in (("Y0", S0), ("Y2", S2), ("Y3", S3), ("Y4", S4)):
        lam, w = eig(A, B, S); cfg.append((lab, S, w)); row[f"{lab}_lam"] = lam
    j, lam, w = best_rot(A, B); cfg.append(("Y1", ROT[j], w)); row.update(Y1_lam=lam, Y1_rot=j); extra.append(len(cfg) - 1)
    # error-free criterion, TBR/HTQ (L-BFGS)
    for lab, w in (("Y0L", w0), ("Y2L", w2)):
        S = np.flatnonzero(np.abs(w) > 0); cfg.append((lab, S, w[S]))
    S2L = cfg[-1][1]
    rr = [refine(A, B, Eh, S)[4] for S in ROT]; j = int(np.argmax([x["reward"] for x in rr]))
    cfg.append(("Y1L", ROT[j], rr[j]["w"])); row["Y1L_rot"] = j; extra.append(len(cfg) - 1)
    row["Y1L_rot0_reward"] = rr[0]["reward"]
    cfg.append(("Y3L", S3, refine(A, B, Eh, S3)[4]["w"])); extra.append(len(cfg) - 1)
    cfg.append(("Y4L", S4, refine(A, B, Eh, S4)[4]["w"])); extra.append(len(cfg) - 1)
    # loaded (error-regularized) criterion
    for lv, s2 in LOAD:
        Al, Bl = loaded(A, s2), loaded(B, s2)

        def rref(S):
            S = np.asarray(S, dtype=np.intp)
            return lbfgs(RobustObjective(A[np.ix_(S, S)], B[np.ix_(S, S)], Eh[S], s2), eig(Al, Bl, S)[1], 200)

        cfg.append((f"Y0_{lv}", S0, eig(Al, Bl, S0)[1]))
        j, _, w = best_rot(Al, Bl); cfg.append((f"Y1_{lv}", ROT[j], w)); row[f"Y1_{lv}_rot"] = j
        cfg.append((f"Y2f_{lv}", S2, eig(Al, Bl, S2)[1]))
        la = lam_max(Al, Bl, _y2()); S2r = _y2()[int(np.argmax(la))].astype(np.intp)
        cfg.append((f"Y2_{lv}", S2r, eig(Al, Bl, S2r)[1]))
        cfg.append((f"Y3f_{lv}", S3, eig(Al, Bl, S3)[1]))
        t1 = time.perf_counter(); S3r, _, nodes = bb_best(Al, Bl, [S3, S2r])
        cfg.append((f"Y3_{lv}", S3r, eig(Al, Bl, S3r)[1]))
        cfg.append((f"Y4_{lv}", S4, eig(Al, Bl, S4)[1]))
        row.update({f"Y2_{lv}_subset": " ".join(map(str, S2r)), f"Y2_{lv}_same": int(np.array_equal(S2r, np.sort(S2))),
                    f"Y3_{lv}_subset": " ".join(map(str, S3r)), f"Y3_{lv}_same": int(np.array_equal(S3r, np.sort(S3))),
                    f"Y3_{lv}_adj15": adj15(S3r), f"Y3_{lv}_nodes": nodes, f"Y3_{lv}_bb_s": time.perf_counter() - t1})
        cfg.append((f"Y0L_{lv}", S0, rref(S0)["w"]))
        rr = [rref(S) for S in ROT]; j = int(np.argmax([x["reward"] for x in rr]))
        cfg.append((f"Y1L_{lv}", ROT[j], rr[j]["w"]))
        cfg.append((f"Y2L_{lv}", S2L, rref(S2L)["w"]))
        cfg.append((f"Y3fL_{lv}", S3, rref(S3)["w"]))
        cfg.append((f"Y3L_{lv}", S3r, rref(S3r)["w"]))
        cfg.append((f"Y4L_{lv}", S4, rref(S4)["w"]))
    row["Y3_adj15"] = adj15(S3)
    rng = np.random.default_rng(int(pid) * 1000 + int(tid) + 10)
    for ci, (lab, S, ws) in enumerate(cfg):
        S = np.asarray(S, dtype=np.intp)
        t, h, r, p = ev(ws[None], S); a = np.abs(ws)
        row.update({f"{lab}_nom_tbr": t[0], f"{lab}_nom_htq": h[0], f"{lab}_nom_reward": r[0], f"{lab}_power": p[0], f"{lab}_spread": a.max() / a.min()})
        for name, da, dp in LEVELS:
            u = rng.uniform(-da, da, (NDRAW, len(S))); v = np.deg2rad(rng.uniform(-dp, dp, (NDRAW, len(S))))
            t, h, r, _ = ev(ws[None] * (1 + u) * np.exp(1j * v), S)
            row.update({f"{lab}_{name}_tbr": t.mean(), f"{lab}_{name}_htq": h.mean(), f"{lab}_{name}_reward": r.mean()})
            if name == "a10_p10":
                row.update({f"{lab}_{name}_tbr_p5": np.percentile(t, 5), f"{lab}_{name}_reward_p5": np.percentile(r, 5)})
        if ci in extra:
            wf = np.zeros(NPOS, np.complex128); wf[S] = ws
            sc = score(wf, Ep, cp, tum, hea, B, S, noskin)
            row.update({f"{lab}_{m}": sc[m] for m in ("tc25", "tc50", "tc25_ns", "tc50_ns", "cond_B")})


def part_s(row, Ep, cp, tum, hea, Xp, Yp, cx, cy):
    from e9_sparsity import foco, pick
    A, B = matrices(Ep, cp, tum, hea)
    Eh = Ep[:, hea] * np.sqrt(cp[hea])[None]
    ti = np.flatnonzero(tum); it = ti[np.argmin((Xp[ti] - cx) ** 2 + (Yp[ti] - cy) ** 2)]
    et = Ep[:, it]; Gm = Eh.T
    t1 = time.perf_counter()
    I_full, st = foco(et, Gm); row["S_status_full"] = st
    if I_full is None:
        return
    sols = {"full": I_full}; l1 = np.abs(I_full).sum()
    for fr in SP_FRACS:
        I, st = foco(et, Gm, fr / NPOS * l1); row[f"S_status_e{fr}"] = st
        if I is not None:
            sols[f"e{fr}"] = I
    row["S_time_s"] = time.perf_counter() - t1
    for lab, I in sols.items():
        od = np.argsort(-np.abs(I), kind="stable")
        row[f"S_{lab}_nonzero"] = int((np.abs(I) > 1e-3 * np.abs(I).max()).sum())
        for gap, suf in ((1, "free"), (2, "30")):
            S = pick(od, gap); lam, _, _, _, r = refine(A, B, Eh, S)
            row.update({f"S_{lab}_{suf}_lam": lam, f"S_{lab}_{suf}_reward": r["reward"], f"S_{lab}_{suf}_subset": " ".join(map(str, S))})


def run_slice(job):
    part, pid, Ep, cp, noskin, Xp, Yp, cens, tums, heas, tids, s2s, s3s, w0s, w2s = job
    out = []
    for i, (tid, tum, hea) in enumerate(zip(tids, tums, heas)):
        row = dict(pid=pid, tid=tid); t1 = time.perf_counter()
        if part == "A":
            part_a(row, pid, tid, Ep, cp, noskin, tum, hea, s2s[i], s3s[i], w0s[i], w2s[i])
        else:
            part_s(row, Ep, cp, tum, hea, Xp, Yp, cens[i][0], cens[i][1])
        row["time_s"] = time.perf_counter() - t1
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", choices=["A", "S"], required=True)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--max-slices", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    from ma.masks import target_masks
    df = pd.read_csv(E1 / "e1_targets.csv"); y3 = pd.read_csv(E1Y3 / "e1_targets.csv")
    assert (df.pid == y3.pid).all() and (df.tid == y3.tid).all()
    df["Y3_subset"] = y3.Y3_subset
    Wz = np.load(E2C / "e2c_w.npz")
    assert (Wz["pid"] == df.pid.to_numpy()).all() and (Wz["tid"] == df.tid.to_numpy()).all()
    W0 = Wz["Y0_w"]; W2 = Wz["Y2_w"]
    dev = dev_patients(df.patient.to_numpy())
    sub = df[df.patient.isin(dev)] if a.part == "S" else df
    z = np.load(HERE / "data" / "dataset_ali24.npz", allow_pickle=False)
    pids = z["pids"].tolist(); pidx = {p: i for i, p in enumerate(pids)}
    X, Y = np.meshgrid(z["x_mm"], z["y_mm"])
    Ez = z["Ez"]; tissue = z["tissue"]; sigma = z["sigma"]; rho = z["rho"]
    groups = list(sub.groupby("pid", sort=False))
    if a.max_slices:
        groups = groups[:a.max_slices]
    print(f"part {a.part}: {sum(len(g) for _, g in groups)} targets, {len(groups)} slices, {a.workers} processes; "
          f"loading s2 = {', '.join(f'{n} {v:.5f}' for n, v in LOAD)}", flush=True)
    parse = lambda s: [int(v) for v in s.split()]   # noqa: E731
    ang = np.deg2rad(90.0 + 15.0 * np.arange(NPOS)); ax_, ay_ = R_RING * np.cos(ang), R_RING * np.sin(ang)
    slice_rows = []

    def jobs():
        for pid, g in groups:
            j = pidx[int(pid)]; pm = tissue[j] > 0; skin = tissue[j] == SKIN
            cp = (sigma[j] / (2 * np.maximum(rho[j], 1e-12)))[pm].astype(np.float64)
            cen = g[["cx", "cy"]].to_numpy()
            tum, hea = target_masks(X, Y, pm, cen, r_tumor_mm=R_TUMOR, risk_margin_mm=MARGIN, excluded=skin)
            ii = g.index.to_numpy(); xp, yp = X[pm], Y[pm]
            dd = np.sqrt((xp[None] - ax_[:, None]) ** 2 + (yp[None] - ay_[:, None]) ** 2).min(1)
            slice_rows.append(dict(pid=int(pid), patient=g.patient.iloc[0], r_max=float(np.hypot(xp, yp).max()),
                                   d_min=float(dd.min()), d_mean=float(dd.mean()), d_max=float(dd.max())))
            yield (a.part, int(pid), Ez[j][:, pm].astype(np.complex128), cp, ~skin[pm], xp, yp, cen, tum[:, pm], hea[:, pm], g.tid.tolist(),
                   [parse(s) for s in g.Y2_subset], [parse(s) for s in g.Y3_subset], W0[ii], W2[ii])

    out = Path(a.out) if a.out else HERE / "results" / f"E10{a.part}_{time.strftime('%Y-%m-%d')}"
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
                    print(f"  {done}/{n_sl} slices, {el / 60:.1f} min, remaining ~{el / done * (n_sl - done) / 60:.0f} min", flush=True)
                if done % 100 == 0:
                    pd.DataFrame(rows).to_csv(out / "e10_partial.csv", index=False, float_format="%.7g")
    d = sub[["pid", "tid", "patient", "dist", "az"]].merge(pd.DataFrame(rows), on=["pid", "tid"], how="inner")   # the order of sub is preserved
    d.to_csv(out / f"e10{a.part.lower()}_targets.csv", index=False, float_format="%.7g")
    pd.DataFrame(slice_rows).to_csv(out / "e10_slices.csv", index=False, float_format="%.5g")
    (out / "e10_partial.csv").unlink(missing_ok=True)
    print(f"done: {len(d)} targets, {(time.time() - t0) / 60:.1f} min, median per target {d.time_s.median():.1f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
