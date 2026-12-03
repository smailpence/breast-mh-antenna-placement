"""E2c: additional metrics (TC25, TC50, power proxy, amplitude spread, condition number) and excitations of the E2b solutions.

For each target, L-BFGS is rerun (deterministic) for Y0 and for the Y2 layout selected by E2b (best TBR/HTQ among the first
200 candidates). The reward is compared with the E2b CSV, the metrics are computed with ma.core.score, and w is stored.

python experiments/e2c_metrics.py [--e2b results/E2b_all_2026-11-20] [--workers 8]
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
from ma.core import matrices, best_excitation, score, NPOS, OLD_ROWS   # noqa: E402
from ma.grad import GradObjective, lbfgs                               # noqa: E402
from e2b_grad import dev_patients                                      # noqa: E402

R_TUMOR, MARGIN, SKIN, KMAX = 5.0, 3.0, 3, 200
E1 = HERE / "results" / "E1_2026-11-20"
METRICS = ("tbr", "htq", "tc25", "tc50", "tc25_ns", "tc50_ns", "power", "amp_spread", "cond_B")


def run_slice(job):
    pid, Ep, cp, noskin, tums, heas, tids, subs, refs = job
    out = []
    for tid, tum, hea, S2, ref in zip(tids, tums, heas, subs, refs):
        A, B = matrices(Ep, cp, tum, hea)
        EhS = Ep[:, hea] * np.sqrt(cp[hea])[None]
        rec = dict(pid=pid, tid=tid)
        for step, S, rf in (("Y0", OLD_ROWS, ref[0]), ("Y2", S2, ref[1])):
            S = np.asarray(S, dtype=np.intp)
            _, w0 = best_excitation(A, B, S)
            r = lbfgs(GradObjective(A[np.ix_(S, S)], B[np.ix_(S, S)], EhS[S]), w0[S], 200)
            w = np.zeros(NPOS, np.complex128); w[S] = r["w"] * np.exp(-1j * np.angle(r["w"][0]))
            sc = score(w, Ep, cp, tum, hea, B, S, noskin)
            rec[step] = dict(sc, reward=sc["tbr"] / sc["htq"], ref_err=r["reward"] / rf - 1, w=w, subset=" ".join(map(str, S)))
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--e2b", default=str(HERE / "results" / "E2b_all_2026-11-20"))
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--out", default="")
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    from ma.masks import target_masks
    r = pd.read_csv(Path(a.e2b) / "e2b_target_layouts.csv", usecols=["pid", "tid", "step", "rank", "subset", "g_reward"])
    y0 = r[r.step == "Y0"].set_index(["pid", "tid"])
    y2 = r[(r.step == "Y2") & (r["rank"] < KMAX)]
    best = y2.loc[y2.groupby(["pid", "tid"]).g_reward.idxmax()].set_index(["pid", "tid"])
    df = pd.read_csv(E1 / "e1_targets.csv")
    z = np.load(HERE / "data" / "dataset_ali24.npz", allow_pickle=False)
    pids = z["pids"].tolist(); pidx = {p: i for i, p in enumerate(pids)}
    X, Y = np.meshgrid(z["x_mm"], z["y_mm"])
    Ez = z["Ez"]; tissue = z["tissue"]; sigma = z["sigma"]; rho = z["rho"]
    print(f"{len(df)} targets, {df.pid.nunique()} slices, {a.workers} processes", flush=True)

    def jobs():
        for pid, g in df.groupby("pid", sort=False):
            j = pidx[int(pid)]; pm = tissue[j] > 0; skin = tissue[j] == SKIN
            cp = (sigma[j] / (2 * np.maximum(rho[j], 1e-12)))[pm].astype(np.float64)
            tum, hea = target_masks(X, Y, pm, g[["cx", "cy"]].to_numpy(), r_tumor_mm=R_TUMOR, risk_margin_mm=MARGIN, excluded=skin)
            keys = [(int(pid), int(t)) for t in g.tid]
            subs = [list(map(int, best.loc[k, "subset"].split())) for k in keys]
            refs = [(float(y0.loc[k, "g_reward"]), float(best.loc[k, "g_reward"])) for k in keys]
            yield (int(pid), Ez[j][:, pm].astype(np.complex128), cp, ~skin[pm], tum[:, pm], hea[:, pm], g.tid.tolist(), subs, refs)

    recs = []; n_sl = df.pid.nunique(); done = 0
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
                recs += f.result(); done += 1
                try:
                    pending.add(ex.submit(run_slice, next(it)))
                except StopIteration:
                    pass
                if done % 100 == 0 or done == n_sl:
                    print(f"  {done}/{n_sl} slices, {(time.time() - t0) / 60:.1f} min", flush=True)
    rec = {(q["pid"], q["tid"]): q for q in recs}
    rows = []; W = {"Y0": [], "Y2": []}
    for pid, tid in zip(df.pid, df.tid):
        q = rec[(int(pid), int(tid))]; row = dict(pid=pid, tid=tid)
        for s in ("Y0", "Y2"):
            for m in METRICS + ("reward", "ref_err", "subset"):
                row[f"{s}_{m}"] = q[s][m]
            W[s].append(q[s]["w"])
        rows.append(row)
    d = pd.DataFrame(rows).merge(df[["pid", "tid", "patient", "dist", "az", "cx", "cy", "Y0_power", "Y2_power", "Y0_tc50_ns", "Y2_tc50_ns",
                                     "Y0_tc25_ns", "Y2_tc25_ns", "Y0_amp_spread", "Y2_amp_spread"]]
                                 .rename(columns=lambda c: c if c in ("pid", "tid", "patient", "dist", "az", "cx", "cy") else "e1_" + c), on=["pid", "tid"])
    out = Path(a.out) if a.out else HERE / "results" / f"E2c_{time.strftime('%Y-%m-%d')}"
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "e2c_targets.csv", index=False)
    np.savez_compressed(out / "e2c_w.npz", pid=d.pid.to_numpy(), tid=d.tid.to_numpy(), Y0_w=np.array(W["Y0"]), Y2_w=np.array(W["Y2"]))
    txt = summarize(d, time.time() - t0); print(txt)
    (out / "e2c_summary.txt").write_text(txt + "\n", encoding="utf-8")


def summarize(d, elapsed):
    dev = dev_patients(pd.read_csv(E1 / "e1_targets.csv").patient.to_numpy())
    L = [f"E2c additional metrics, {time.strftime('%Y-%m-%d %H:%M')}: {len(d)} targets, time {elapsed / 60:.1f} min. Excitation eigenvector + L-BFGS (TBR/HTQ), Y2 = layout selected by E2b.",
         f"Check: rerun L-BFGS reward / E2b CSV - 1, largest absolute value: Y0 {d.Y0_ref_err.abs().max():.1e}, Y2 {d.Y2_ref_err.abs().max():.1e}", ""]
    for name, sel in (("Remaining 94 patients (main result)", ~d.patient.isin(dev)), ("Development 10 patients", d.patient.isin(dev)), ("All 104 patients", np.ones(len(d), bool))):
        s = d[sel]
        L.append(f"{name}: {len(s)} targets, {s.patient.nunique()} patients")
        L.append("  Array | TBR   | HTQ  | TC25 | TC50 | TC25 no skin | TC50 no skin | amplitude spread (med) | cond. number (med)")
        for st in ("Y0", "Y2"):
            L.append(f"  {st}    | {s[st + '_tbr'].mean():5.2f} | {s[st + '_htq'].mean():4.2f} | {s[st + '_tc25'].mean():.3f} | {s[st + '_tc50'].mean():.3f} | "
                     f"{s[st + '_tc25_ns'].mean():12.3f} | {s[st + '_tc50_ns'].mean():12.3f} | {s[st + '_amp_spread'].median():22.1f} | {s[st + '_cond_B'].median():.1f}")
        L.append(f"  (TBR eigenvector only, E1: TC25 no skin Y0 {s.e1_Y0_tc25_ns.mean():.3f}, Y2 {s.e1_Y2_tc25_ns.mean():.3f}; "
                 f"TC50 no skin Y0 {s.e1_Y0_tc50_ns.mean():.3f}, Y2 {s.e1_Y2_tc50_ns.mean():.3f})")
        pr = s.Y2_power / s.Y0_power
        L.append(f"  Power proxy (mean target SAR / total |w|^2) Y2/Y0: median {pr.median():.2f}, 10th percentile {pr.quantile(0.1):.2f}, 90th percentile {pr.quantile(0.9):.2f}, "
                 f"fraction < 0.5: {np.mean(pr < 0.5):.1%}")
        L.append(f"  Power proxy, L-BFGS / TBR eigenvector only (same array): Y0 median {(s.Y0_power / s.e1_Y0_power).median():.2f}, "
                 f"Y2 (layout may differ) {(s.Y2_power / s.e1_Y2_power).median():.2f}")
        L.append(f"  Fraction of targets with TC25 no skin > 0: Y0 {np.mean(s.Y0_tc25_ns > 0):.1%}, Y2 {np.mean(s.Y2_tc25_ns > 0):.1%}; "
                 f"TC50 no skin > 0: Y0 {np.mean(s.Y0_tc50_ns > 0):.1%}, Y2 {np.mean(s.Y2_tc50_ns > 0):.1%}")
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
