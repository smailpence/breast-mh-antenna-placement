"""E3 + E4 (step 2): how close do a simple placement rule and heuristics get to the optimum? All targets.

Rule (derived from the distribution on the development set, e4_distribution.py): "target-directed tight arc" = 8 antennas at 30-degree
spacing, with the middle of the 210-degree arc at the position closest to the target direction. There are 24 tight arcs.
  ARC1  target-directed tight arc (no search)
  ARC24 best of the 24 tight arcs (by eigenvalue for TBR, by L-BFGS reward for TBR/HTQ)
  GR    forward greedy (TBR), GRS = greedy followed by swap search
  BB    exact branch-and-bound (TBR): must find the same optimum as the E1 exhaustive enumeration; time and node count
For every layout, TBR is computed from the eigenvalue (exact) and TBR/HTQ from the eigenvector + L-BFGS.

python experiments/e4_rule.py [--workers 8] [--max-slices 0]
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
from ma.core import matrices, best_excitation, ANT_DEG, NPOS, OLD_ROWS   # noqa: E402
from ma.grad import GradObjective, lbfgs                                 # noqa: E402
from layout_search import greedy_forward, swap_search, bnb, lam_set      # noqa: E402
from e2b_grad import dev_patients                                        # noqa: E402

R_TUMOR, MARGIN, SKIN = 5.0, 3.0, 3
E1 = HERE / "results" / "E1_2026-11-20"
ARCS = np.array([[(s + 2 * i) % NPOS for i in range(8)] for s in range(NPOS)])      # arc s: its middle is at position s + 7


def arc_for(az):
    """Index of the tight arc whose middle is closest to the target direction."""
    d = np.abs((ANT_DEG - az + 180.0) % 360.0 - 180.0)
    return int((int(np.argmin(d)) - 7) % NPOS)


def reward_of(A, B, EhS, S):
    S = np.sort(np.asarray(S, dtype=np.intp))
    lam, w = best_excitation(A, B, S)
    r = lbfgs(GradObjective(A[np.ix_(S, S)], B[np.ix_(S, S)], EhS[S]), w[S], 200)
    return lam, r["reward"], r["tbr"], r["htq"]


def run_slice(job):
    pid, Ep, cp, tums, heas, tids, azs = job
    out = []
    for tid, tum, hea, az in zip(tids, tums, heas, azs):
        A, B = matrices(Ep, cp, tum, hea)
        EhS = Ep[:, hea] * np.sqrt(cp[hea])[None]
        row = dict(pid=pid, tid=tid)
        arcs = [reward_of(A, B, EhS, S) for S in ARCS]                    # (lam, reward, tbr, htq) x 24
        k1 = arc_for(az); lam_a = np.array([x[0] for x in arcs]); rew_a = np.array([x[1] for x in arcs])
        row.update(ARC1_arc=k1, ARC1_tbr=lam_a[k1], ARC1_reward=rew_a[k1], ARC1_htq=arcs[k1][3], ARC1_rtbr=arcs[k1][2])
        jb = int(np.argmax(lam_a)); jr = int(np.argmax(rew_a))
        row.update(ARC24_tbr=lam_a[jb], ARC24_tbr_arc=jb, ARC24_reward=rew_a[jr], ARC24_reward_arc=jr, ARC24_htq=arcs[jr][3], ARC24_rtbr=arcs[jr][2])
        t1 = time.perf_counter(); Sg, vg = greedy_forward(A, B, 2); tg = time.perf_counter() - t1
        _, rg, _, _ = reward_of(A, B, EhS, Sg)
        t1 = time.perf_counter(); Ss, vs, ev = swap_search(A, B, Sg, vg, 2); ts = time.perf_counter() - t1
        _, rs, _, _ = reward_of(A, B, EhS, Ss)
        t1 = time.perf_counter(); Sb, vb, nodes = bnb(A, B, 2, Ss, vs); tb = time.perf_counter() - t1
        row.update(GR_tbr=vg, GR_reward=rg, GR_s=tg, GRS_tbr=vs, GRS_reward=rs, GRS_s=tg + ts,
                   BB_tbr=vb, BB_nodes=nodes, BB_s=tg + ts + tb, BB_subset=" ".join(map(str, Sb)))
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--max-slices", type=int, default=0)
    ap.add_argument("--e2c", default=str(HERE / "results" / "E2c_2026-11-20")); ap.add_argument("--out", default="")
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    from ma.masks import target_masks
    df = pd.read_csv(E1 / "e1_targets.csv")
    if a.max_slices:
        df = df[df.pid.isin(df.pid.drop_duplicates().to_numpy()[:a.max_slices])]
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
            yield (int(pid), Ez[j][:, pm].astype(np.complex128), cp, tum[:, pm], hea[:, pm], g.tid.tolist(), g.az.tolist())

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
                    el = time.time() - t0
                    print(f"  {done}/{n_sl} slices, {el / 60:.1f} min, remaining ~{el / done * (n_sl - done) / 60:.0f} min", flush=True)
    e2c = pd.read_csv(Path(a.e2c) / "e2c_targets.csv")[["pid", "tid", "Y0_tbr", "Y0_reward", "Y2_reward", "Y2_tbr", "Y2_htq", "Y0_htq"]]
    e2c.columns = ["pid", "tid", "Y0r_tbr", "Y0_reward", "OPT_reward", "OPTr_tbr", "OPT_htq", "Y0_htq"]
    d = pd.DataFrame(rows).merge(df[["pid", "tid", "patient", "dist", "az", "Y0_lam", "Y2_lam", "Y2_subset"]], on=["pid", "tid"]).merge(e2c, on=["pid", "tid"])
    out = Path(a.out) if a.out else HERE / "results" / "E4_2026-11-20"
    out.mkdir(parents=True, exist_ok=True); d.to_csv(out / "e4_rule.csv", index=False)
    txt = summarize(d, time.time() - t0); print(txt)
    (out / "e4_rule_summary.txt").write_text(txt + "\n", encoding="utf-8")


def summarize(d, elapsed):
    dev = dev_patients(pd.read_csv(E1 / "e1_targets.csv").patient.to_numpy())
    rng = np.random.default_rng(0)

    def ci(x, pat):
        upat = np.unique(pat); grp = [np.flatnonzero(pat == u) for u in upat]
        s = np.array([x[g].sum() for g in grp]); n = np.array([len(g) for g in grp])
        b = rng.integers(0, len(upat), (4000, len(upat))); m = s[b].sum(1) / n[b].sum(1)
        return np.percentile(m, 2.5), np.percentile(m, 97.5)

    L = [f"E3 + E4 rule and heuristics, {time.strftime('%Y-%m-%d %H:%M')}: {len(d)} targets, time {elapsed / 60:.1f} min",
         "Optimum: E1 exhaustive enumeration for TBR (19,305 layouts), E2b selection for TBR/HTQ (first 200 candidates + L-BFGS).",
         f"Branch-and-bound check: BB_tbr / exhaustive enumeration - 1, largest absolute value {np.abs(d.BB_tbr / d.Y2_lam - 1).max():.1e}; fraction with the same layout {np.mean(d.BB_subset == d.Y2_subset):.1%}", ""]
    for name, sel in (("Remaining 94 patients (main result)", ~d.patient.isin(dev)), ("Development 10 patients", d.patient.isin(dev))):
        s = d[sel]; pat = s.patient.to_numpy()
        if not len(s):
            continue
        L.append(f"{name}: {len(s)} targets")
        L.append("  Method                         | TBR / optimum mean [95% CI] | min      | TBR / Y0 | share of gain | TBR/HTQ / optimum mean [95% CI] | min      | TBR/HTQ / Y0 | share of gain")
        for lab, tc, rc in (("Y0 fixed 8", "Y0_lam", "Y0_reward"), ("ARC1 target-directed tight arc", "ARC1_tbr", "ARC1_reward"), ("ARC24 best of 24 tight arcs", "ARC24_tbr", "ARC24_reward"),
                            ("GR forward greedy (TBR)", "GR_tbr", "GR_reward"), ("GRS greedy + swap (TBR)", "GRS_tbr", "GRS_reward")):
            qt = (s[tc] / s.Y2_lam).to_numpy(); qr = (s[rc] / s.OPT_reward).to_numpy()
            lt, ht = ci(qt, pat); lr, hr = ci(qr, pat)
            gt = (s[tc].mean() - s.Y0_lam.mean()) / (s.Y2_lam.mean() - s.Y0_lam.mean())
            gr = (s[rc].mean() - s.Y0_reward.mean()) / (s.OPT_reward.mean() - s.Y0_reward.mean())
            L.append(f"  {lab:30s} | {qt.mean():.3f} [{lt:.3f}, {ht:.3f}]        | {qt.min():.3f}    | {(s[tc] / s.Y0_lam).mean():.3f}    | {gt:13.0%} | "
                     f"{qr.mean():.3f} [{lr:.3f}, {hr:.3f}]            | {qr.min():.3f}    | {(s[rc] / s.Y0_reward).mean():.3f}        | {gr:.0%}")
        L.append(f"  Fraction of targets where ARC1 is worse than Y0: TBR {np.mean(s.ARC1_tbr < s.Y0_lam):.1%}, TBR/HTQ {np.mean(s.ARC1_reward < s.Y0_reward):.1%}; "
                 f"ARC24: TBR {np.mean(s.ARC24_tbr < s.Y0_lam):.1%}, TBR/HTQ {np.mean(s.ARC24_reward < s.Y0_reward):.1%}")
        L.append(f"  Fraction with ARC1 = ARC24 (same arc for TBR/HTQ) {np.mean(s.ARC1_arc == s.ARC24_reward_arc):.0%}; fraction that find the optimum exactly (TBR): GR {np.mean(s.GR_tbr >= s.Y2_lam * (1 - 1e-9)):.0%}, "
                 f"GRS {np.mean(s.GRS_tbr >= s.Y2_lam * (1 - 1e-9)):.0%}")
        L.append("  By distance from center, ARC1 TBR/HTQ / optimum: " + "; ".join(
            f"{a}-{b} mm {(s.ARC1_reward / s.OPT_reward)[(s.dist >= a) & (s.dist < b)].mean():.3f}" for a, b in ((0, 15), (15, 30), (30, 100))) +
            " | ARC24: " + "; ".join(f"{a}-{b} mm {(s.ARC24_reward / s.OPT_reward)[(s.dist >= a) & (s.dist < b)].mean():.3f}" for a, b in ((0, 15), (15, 30), (30, 100))))
        L.append(f"  Time (single process, while 8 processes run at once; s/target median): greedy {s.GR_s.median():.3f}, greedy + swap {s.GRS_s.median():.3f}, "
                 f"branch-and-bound (including swap) {s.BB_s.median():.3f} (mean {s.BB_s.mean():.3f}, max {s.BB_s.max():.2f}), median node count {s.BB_nodes.median():.0f}")
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    main()
