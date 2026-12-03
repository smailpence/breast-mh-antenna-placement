"""E0: ceiling test on the 10 slices of the S1 dataset file.

Layout steps for each target: Y0 fixed uniform array of 8 antennas, Y1 ring rotation (3 rotations), Y2 independent layout with adjacent spacing >= 30 degrees (19 305),
Y4 all 24 antennas (ceiling). With --y3, Y3 (unconstrained, 735 471 subsets) is also computed.
Consistency check: the TBR and HTQ of Y0 must equal those obtained with the earlier 8 fields in pilot0.

python experiments/e0_ceiling.py [--y3] [--workers 8]
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from ma.core import matrices, ladder, lam_max, best_excitation, score, ANT_DEG, NPOS   # noqa: E402

R_TUMOR, MARGIN, SKIN = 5.0, 3.0, 3
TOPK = 20
LADDER = None


def _ladder():
    global LADDER
    if LADDER is None:
        LADDER = ladder()
    return LADDER


def run_target(job):
    Ep, cp, tum, hea, steps = job
    A, B = matrices(Ep, cp, tum, hea)
    lad = _ladder(); out = {}
    for name in steps:
        subs = lad[name]
        lam = lam_max(A, B, subs)
        order = np.argsort(lam)[::-1][:TOPK]
        S = subs[order[0]]
        lam1, w = best_excitation(A, B, S)
        sc = score(w, Ep, cp, tum, hea, B, S)
        sc.update(lam=lam1, subset=S.astype(int).tolist(), top_lam=lam[order].tolist(),
                  top_subsets=subs[order].astype(int).tolist(), n_subsets=int(len(subs)))
        out[name] = sc
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--y3", action="store_true"); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    from ma.masks import target_masks
    z = np.load(HERE / "data" / "dataset_ali24_S1.npz", allow_pickle=False)
    pids = z["pids"].tolist(); names = [str(n) for n in z["name"]]
    X, Y = np.meshgrid(z["x_mm"], z["y_mm"])
    tg_all = pd.read_csv(HERE / "pilot0" / "targets_all.csv")
    p0 = np.load(HERE / "pilot0" / "pilot0_subsets.npz")
    rows = tg_all.index[tg_all.pid.isin(pids)].to_numpy()
    tg = tg_all.loc[rows].reset_index(drop=True)
    steps = ["Y0", "Y1", "Y2", "Y4"] + (["Y3"] if a.y3 else [])
    jobs = []
    for r in tg.itertuples():
        j = pids.index(int(r.pid))
        pm = z["tissue"][j] > 0; skin = z["tissue"][j] == SKIN
        cp = (z["sigma"][j] / (2 * np.maximum(z["rho"][j], 1e-12)))[pm].astype(np.float64)
        tum, hea = target_masks(X, Y, pm, np.array([[r.cx, r.cy]]), r_tumor_mm=R_TUMOR, risk_margin_mm=MARGIN, excluded=skin)
        jobs.append((z["Ez"][j][:, pm], cp, tum[0][pm], hea[0][pm], steps))
    print(f"{len(jobs)} targets, {len(pids)} slices, steps {steps}, {a.workers} processes", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(run_target, jobs, chunksize=1))
    print(f"computation done ({time.time() - t0:.0f} s)", flush=True)

    out_dir = HERE / "results" / f"E0_{time.strftime('%Y-%m-%d')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = []
    for r, o in zip(tg.itertuples(), res):
        az = np.rad2deg(np.arctan2(r.cy, r.cx))
        d = dict(name=names[pids.index(int(r.pid))], pid=r.pid, tid=r.tid, patient=r.patient, cx=r.cx, cy=r.cy,
                 dist=float(np.hypot(r.cx, r.cy)), az=az)
        for s, v in o.items():
            for k in ("tbr", "htq", "tc25", "tc50", "power", "amp_spread", "cond_B", "lam"):
                d[f"{s}_{k}"] = v[k]
            d[f"{s}_subset"] = " ".join(map(str, v["subset"]))
            rel = np.deg2rad(ANT_DEG[v["subset"]] - az)
            d[f"{s}_near_side"] = int((np.cos(rel) > 0).sum())        # number of antennas on the target side (within ±90 degrees)
        rec.append(d)
    df = pd.DataFrame(rec)
    df["p0_tbr8"] = p0["tbr"][rows, 254]; df["p0_htq8"] = p0["htq"][rows, 254]
    df.to_csv(out_dir / "e0_targets.csv", index=False)
    json.dump([{k: v for k, v in o.items()} for o in res], open(out_dir / "e0_raw.json", "w"), default=lambda x: x.tolist() if hasattr(x, "tolist") else x)

    # ---------------- summary
    pat = df.patient.to_numpy(); upat = np.unique(pat); rng = np.random.default_rng(0)

    def ci(x):
        s = np.array([x[pat == u].sum() for u in upat]); n = np.array([(pat == u).sum() for u in upat])
        b = rng.integers(0, len(upat), (4000, len(upat)))
        m = s[b].sum(1) / n[b].sum(1)
        return np.percentile(m, 2.5), np.percentile(m, 97.5)

    L = [f"E0 ceiling test, {time.strftime('%Y-%m-%d %H:%M')}: {len(df)} targets, {len(pids)} slices, {len(upat)} patients"]
    rel_tbr = np.abs(df.Y0_tbr / df.p0_tbr8 - 1).max(); rel_htq = np.abs(df.Y0_htq / df.p0_htq8 - 1).max()
    L.append(f"Consistency check (Y0 with the new fields = the earlier 8 antennas of pilot0): mean TBR {df.Y0_tbr.mean():.2f} (expected 9.22), "
             f"HTQ {df.Y0_htq.mean():.2f} (expected 4.17); largest relative difference TBR {rel_tbr:.1e}, HTQ {rel_htq:.1e}")
    chk = max(np.abs(df[f"{s}_tbr"] / df[f"{s}_lam"] - 1).max() for s in steps)
    mono = all((df[f"{a_}_tbr"] <= df[f"{b_}_tbr"] * (1 + 1e-6)).all() for a_, b_ in zip(["Y0", "Y1", "Y2"], ["Y1", "Y2", "Y4"]))
    L.append(f"Check: largest relative difference between the eigenvalue and the TBR computed from the field {chk:.1e}; Y0 <= Y1 <= Y2 <= Y4 for every target: {'yes' if mono else 'NO'}")
    L.append("")
    L.append("Step    | TBR mean | median  | HTQ mean | TC50 mean | antennas on target side | power proxy / Y0 | amplitude spread median | condition number median")
    for s in steps:
        L.append(f"{s:7s} | {df[f'{s}_tbr'].mean():8.2f} | {df[f'{s}_tbr'].median():7.2f} | {df[f'{s}_htq'].mean():8.2f} | "
                 f"{df[f'{s}_tc50'].mean():9.3f} | {df[f'{s}_near_side'].mean():23.2f} | {np.median(df[f'{s}_power'] / df.Y0_power):14.2f} | "
                 f"{df[f'{s}_amp_spread'].median():23.1f} | {df[f'{s}_cond_B'].median():.1e}")
    L.append("")
    L.append("Paired ratio (per target)    | mean [95% CI, patient bootstrap] | median | smallest | share >= 1.10")
    pairs = [("Y1", "Y0"), ("Y2", "Y0"), ("Y4", "Y0"), ("Y2", "Y1"), ("Y2", "Y4")] + ([("Y3", "Y0"), ("Y3", "Y2")] if a.y3 else [])
    for n_, d_ in pairs:
        x = (df[f"{n_}_tbr"] / df[f"{d_}_tbr"]).to_numpy(); lo, hi = ci(x)
        L.append(f"TBR {n_}/{d_}                   | {x.mean():.3f} [{lo:.3f}, {hi:.3f}]             | {np.median(x):.3f}   | {x.min():.3f}    | {np.mean(x >= 1.10):5.1%}")
    for n_, d_ in [("Y2", "Y0"), ("Y4", "Y0")]:
        x = (df[f"{n_}_htq"] / df[f"{d_}_htq"]).to_numpy()
        L.append(f"HTQ {n_}/{d_} (lower is better)  | {x.mean():.3f}                            | {np.median(x):.3f}   | largest {x.max():.3f}")
    L.append("")
    g = (df.Y4_tbr / df.Y0_tbr).mean()
    L.append(f"DECISION GATE 1: mean Y4/Y0 {g:.3f} -> {'PASSED (>= 1.10): S2 run recommended' if g >= 1.10 else 'FAILED (< 1.10): stop and reconsider the design'}")
    L.append("")
    L.append("Y2/Y0 and Y4/Y0 by the target's distance from the center (mean):")
    for lo_, hi_ in ((0, 15), (15, 30), (30, 100)):
        m = (df.dist >= lo_) & (df.dist < hi_)
        if m.any():
            L.append(f"  {lo_}-{hi_} mm ({m.sum()} targets): Y2/Y0 {(df.Y2_tbr / df.Y0_tbr)[m].mean():.3f}, Y4/Y0 {(df.Y4_tbr / df.Y0_tbr)[m].mean():.3f}")
    L.append("Mean Y2/Y0 per slice:")
    for nm, gg in df.groupby("name", sort=False):
        L.append(f"  {nm:8s} Y0 TBR {gg.Y0_tbr.mean():6.2f}  Y2/Y0 {(gg.Y2_tbr / gg.Y0_tbr).mean():.3f}  Y4/Y0 {(gg.Y4_tbr / gg.Y0_tbr).mean():.3f}")
    L.append(f"\ntime {time.time() - t0:.0f} s")
    txt = "\n".join(L); print(txt)
    (out_dir / "e0_summary.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
