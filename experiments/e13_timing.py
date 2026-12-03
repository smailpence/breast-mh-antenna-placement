# -*- coding: utf-8 -*-
"""E13 timing: comparable run times of exhaustive enumeration and branch-and-bound.

Same targets, same computer, single process, single thread, no other run in the background.
Targets: one random target from each patient in the remaining set (94 targets, seed 0).
Methods (all four run one after another on each target, the order rotates from target to target):
  exhaustive enumeration, compiled (numba, experiments/layout_search.lam_max_nb): 19 305 layouts with the 30° constraint and 735 471 without
  branch-and-bound (experiments/layout_search.bnb), including the greedy + swap start: 30° constraint (gap 2) and unconstrained (gap 1)
Uses the stored A, B matrices (results/E1_2026-11-20/e1_matrices.npz) and does not load the dataset.
Output: results/E13_TIMING_2026-12-02/ (timing_targets.csv, timing_summary.txt)

python experiments/e13_timing.py [--n-per-patient 1]
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse, platform, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "experiments"))
from ma.core import subsets, REG                                                               # noqa: E402
from layout_search import lam_max_nb, greedy_forward, swap_search, bnb                        # noqa: E402
from e2b_grad import dev_patients                                                              # noqa: E402

OUT = HERE / "results" / "E13_TIMING_2026-12-02"


def cpu_name():
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True, timeout=30)
        return r.stdout.strip() or platform.processor()
    except Exception:
        return platform.processor()


def run_bnb(A, B, gap):
    t = time.perf_counter()
    Sg, vg = greedy_forward(A, B, gap)
    Ss, vs, _ = swap_search(A, B, Sg, vg, gap)
    S, v, nodes = bnb(A, B, gap, Ss, vs)
    return time.perf_counter() - t, sorted(int(q) for q in S), float(v), int(nodes)


def run_ex(A, B, subs):
    t = time.perf_counter()
    v = lam_max_nb(A, B, subs, REG); j = int(np.argmax(v))
    return time.perf_counter() - t, sorted(int(q) for q in subs[j]), float(v[j])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-per-patient", type=int, default=1)
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8"); OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()
    M = np.load(HERE / "results" / "E1_2026-11-20" / "e1_matrices.npz"); AA, BB = M["A"], M["B"]
    e1 = pd.read_csv(HERE / "results" / "E1_2026-11-20" / "e1_targets.csv", usecols=["pid", "tid", "patient", "Y2_subset"])
    assert (M["pid"] == e1.pid.to_numpy()).all() and (M["tid"] == e1.tid.to_numpy()).all()
    dev = dev_patients(e1.patient.to_numpy()); ev = e1[~e1.patient.isin(dev)]
    rng = np.random.default_rng(0)
    idx = np.sort(np.concatenate([rng.choice(g.index.to_numpy(), min(a.n_per_patient, len(g)), replace=False)
                                  for _, g in ev.groupby("patient", sort=True)]))
    s2 = subsets(8, 2).astype(np.int64); s1 = subsets(8, 1).astype(np.int64)
    assert len(s2) == 19305 and len(s1) == 735471
    lam_max_nb(AA[idx[0]], BB[idx[0]], s2[:10], REG)                                           # compilation, not included in the time
    cpu = cpu_name()
    print(f"{len(idx)} targets, {ev.loc[idx].patient.nunique()} patients; processor: {cpu}", flush=True)
    rows = []
    for k, i in enumerate(idx):
        A, B = AA[i], BB[i]; r = dict(pid=int(e1.pid[i]), tid=int(e1.tid[i]), patient=e1.patient[i])
        order = ["ex2", "bb2", "ex1", "bb1"]; order = order[k % 4:] + order[:k % 4]        # the order rotates from target to target
        for m in order:
            if m.startswith("ex"):
                r[f"{m}_s"], S, v = run_ex(A, B, s2 if m == "ex2" else s1)
            else:
                r[f"{m}_s"], S, v, r[f"{m}_nodes"] = run_bnb(A, B, 2 if m == "bb2" else 1)
            r[f"{m}_subset"] = " ".join(map(str, S)); r[f"{m}_lam"] = v
        rows.append(r)
        if (k + 1) % 10 == 0:
            print(f"  {k + 1}/{len(idx)} targets, {(time.time() - t0) / 60:.1f} min", flush=True)
    d = pd.DataFrame(rows); d.to_csv(OUT / "timing_targets.csv", index=False)
    same2 = (d.ex2_subset == d.bb2_subset).mean(); same1 = (d.ex1_subset == d.bb1_subset).mean()
    ref = e1.loc[idx, "Y2_subset"].map(lambda s: " ".join(map(str, sorted(int(q) for q in str(s).split())))).to_numpy()
    L = [f"E13 timing, {time.strftime('%Y-%m-%d %H:%M')}. Processor: {cpu}. Single process, single thread, no other run in the background.",
         f"Targets: {a.n_per_patient} random target(s) from each patient in the remaining set (seed 0): {len(d)} targets, {d.patient.nunique()} patients.",
         "The branch-and-bound time includes the greedy + swap start. Exhaustive enumeration is a single compiled (numba) loop. Compilation time is not included.",
         f"Same layout: 30° constraint {same2:.0%}, unconstrained {same1:.0%}; exhaustive enumeration with the constraint = E1 layout from the paper {np.mean(d.ex2_subset.to_numpy() == ref):.0%}",
         "", f"{'':38s}{'30° spacing':>14s}{'unconstrained':>14s}",
         f"{'number of layouts':38s}{19305:>14d}{735471:>14d}",
         f"{'targets timed':38s}{len(d):>14d}{len(d):>14d}"]
    for lab, f in (("mean", np.mean), ("median", np.median), ("5th percentile", lambda x: np.percentile(x, 5)),
                   ("95th percentile", lambda x: np.percentile(x, 95)), ("maximum", np.max)):
        L.append(f"{'exhaustive, ' + lab + ' (s)':38s}{f(d.ex2_s):>14.3f}{f(d.ex1_s):>14.3f}")
        L.append(f"{'branch-and-bound, ' + lab + ' (s)':38s}{f(d.bb2_s):>14.3f}{f(d.bb1_s):>14.3f}")
    L.append(f"{'speed ratio, ratio of the means':38s}{d.ex2_s.mean() / d.bb2_s.mean():>14.1f}{d.ex1_s.mean() / d.bb1_s.mean():>14.1f}")
    L.append(f"{'speed ratio, median per-target ratio':38s}{np.median(d.ex2_s / d.bb2_s):>14.1f}{np.median(d.ex1_s / d.bb1_s):>14.1f}")
    L.append(f"{'targets with slower branch-and-bound':38s}{np.mean(d.bb2_s > d.ex2_s):>14.1%}{np.mean(d.bb1_s > d.ex1_s):>14.1%}")
    L.append(f"{'branch-and-bound node count, median':38s}{d.bb2_nodes.median():>14.0f}{d.bb1_nodes.median():>14.0f}")
    L.append(f"Total time {(time.time() - t0) / 60:.1f} min")
    txt = "\n".join(L); print(txt); (OUT / "timing_summary.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
