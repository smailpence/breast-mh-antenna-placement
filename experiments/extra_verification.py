# -*- coding: utf-8 -*-
"""Additional verification checks. The dataset is not loaded, the stored A and B matrices are used.

Part 1 (all 4373 targets): instead of subset-dependent regularization, a fixed diagonal loading of the whole 24x24 B matrix,
    B_c = B + eps * (tr(B) / 24) * I, eps = 1e-9. Exhaustive enumeration of the 19 305 feasible layouts (no additional regularization in the submatrix).
    The best layout is compared with the exhaustive enumeration of E1 (subset-dependent regularization).
Part 2 (all 4373 targets): branch-and-bound without the spacing constraint (adjacent spacing of at least 15 degrees), using the functions of the study
    (greedy + swap start, experiments/layout_search.bnb). The result is compared with the exhaustive enumeration of E1_Y3 over 735 471 layouts.
Part 3 (200 random targets of the evaluation set): unconstrained exhaustive enumeration on matrices loaded for the excitation error (±10%, ±10°).
    The result is compared with the layout found by branch-and-bound in E10 (Y3_r10_subset).
Output: results/VERIFICATION_2026-12-01/.

python experiments/extra_verification.py [--workers 7] [--n3 200]
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "experiments"))
from ma.core import subsets, lam_max                      # noqa: E402
from ma.robust import loading, loaded                     # noqa: E402

OUT = HERE / "results" / "VERIFICATION_2026-12-01"
EPS = 1e-9
_G = {}


def subs(gap):
    if gap not in _G:
        _G[gap] = subsets(8, gap).astype(np.intp)
    return _G[gap]


def lam_plain(A, B, S, chunk=20000):
    """Largest generalized eigenvalue without additional regularization in the submatrices."""
    out = np.empty(len(S))
    for s in range(0, len(S), chunk):
        T = S[s:s + chunk]
        As = A[T[:, :, None], T[:, None, :]]; Bs = B[T[:, :, None], T[:, None, :]]
        Lc = np.linalg.cholesky(Bs); X = np.linalg.solve(Lc, As); Y = np.linalg.solve(Lc, X.conj().transpose(0, 2, 1))
        out[s:s + chunk] = np.linalg.eigvalsh(Y)[:, -1]
    return out


def work1(args):
    i, A, B = args
    Bc = B + EPS * (np.trace(B).real / 24) * np.eye(24)
    v = lam_plain(A, Bc, subs(2)); j = int(np.argmax(v))
    return i, " ".join(map(str, subs(2)[j])), float(v[j])


def work2(args):
    from layout_search import bnb, greedy_forward, swap_search
    i, A, B = args
    t = time.perf_counter()
    g = greedy_forward(A, B, 1)
    S, v = (g[0], g[1]) if isinstance(g, tuple) else (g, None)
    if v is None:
        from layout_search import lam_set
        v = lam_set(A, B, S)
    S, v, _ = swap_search(A, B, sorted(int(q) for q in S), v, 1)
    S, v, nodes = bnb(A, B, 1, S, v)
    return i, " ".join(map(str, sorted(int(q) for q in S))), float(v), int(nodes), time.perf_counter() - t


def work3(args):
    i, A, B, s2 = args
    v = lam_max(loaded(A, s2), loaded(B, s2), subs(1)); j = int(np.argmax(v))
    return i, " ".join(map(str, subs(1)[j])), float(v[j])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=7); ap.add_argument("--n3", type=int, default=200)
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8"); OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()
    M = np.load(HERE / "results" / "E1_2026-11-20" / "e1_matrices.npz"); A, B = M["A"], M["B"]
    e1 = pd.read_csv(HERE / "results" / "E1_2026-11-20" / "e1_targets.csv", usecols=["pid", "tid", "patient", "Y2_lam", "Y2_subset"])
    y3 = pd.read_csv(HERE / "results" / "E1_Y3_2026-11-20" / "e1_targets.csv", usecols=["pid", "tid", "Y3_lam", "Y3_subset"])
    assert (M["pid"] == e1.pid.to_numpy()).all() and (M["tid"] == e1.tid.to_numpy()).all() and (y3.pid == e1.pid).all() and (y3.tid == e1.tid).all()
    d = e1.copy(); d["Y3_lam"] = y3.Y3_lam; d["Y3_subset"] = y3.Y3_subset; n = len(d); L = []

    def norm(s):
        return " ".join(map(str, sorted(int(q) for q in str(s).split())))

    with ProcessPoolExecutor(a.workers) as ex:
        # ---- Part 1
        r = [None] * n
        for k, (i, s, v) in enumerate(ex.map(work1, ((i, A[i], B[i]) for i in range(n)), chunksize=8)):
            r[i] = (s, v)
        d["C_subset"] = [x[0] for x in r]; d["C_lam"] = [x[1] for x in r]
        same = d.C_subset.map(norm) == d.Y2_subset.map(norm); rel = (d.C_lam / d.Y2_lam - 1).abs()
        L += [f"Additional verifications, {time.strftime('%Y-%m-%d %H:%M')}",
              f"Part 1, fixed diagonal loading (whole B, eps = {EPS:g} x tr(B)/24), {n} targets, exhaustive enumeration of 19 305 layouts:",
              f"  best layout = E1 exhaustive enumeration (subset-dependent regularization): {int(same.sum())}/{n}",
              f"  relative difference of the best TBR: largest {rel.max():.2e}, median {rel.median():.2e}"]
        print("\n".join(L), f"\n  ({(time.time() - t0) / 60:.1f} min)", flush=True)
        # ---- Part 2
        r = [None] * n
        for k, (i, s, v, nodes, sec) in enumerate(ex.map(work2, ((i, A[i], B[i]) for i in range(n)), chunksize=4)):
            r[i] = (s, v, nodes, sec)
            if (k + 1) % 500 == 0:
                print(f"  branch-and-bound {k + 1}/{n}, {(time.time() - t0) / 60:.1f} min", flush=True)
        d["BB3_subset"] = [x[0] for x in r]; d["BB3_lam"] = [x[1] for x in r]; d["BB3_nodes"] = [x[2] for x in r]; d["BB3_s"] = [x[3] for x in r]
        same = d.BB3_subset.map(norm) == d.Y3_subset.map(norm); rel = (d.BB3_lam / d.Y3_lam - 1).abs()
        L2 = [f"Part 2, branch-and-bound without spacing constraint (735 471 layouts), {n} targets, comparison with the E1_Y3 exhaustive enumeration:",
              f"  same layout: {int(same.sum())}/{n}; largest relative TBR difference {rel.max():.2e}",
              f"  largest relative TBR difference among targets with a different layout {rel[~same].max() if (~same).any() else 0:.2e}",
              f"  nodes median {d.BB3_nodes.median():.0f}, maximum {d.BB3_nodes.max()}; time median {d.BB3_s.median():.3f} s, mean {d.BB3_s.mean():.3f} s, maximum {d.BB3_s.max():.1f} s ({a.workers} processes running at the same time)"]
        print("\n".join(L2), flush=True); L += L2
        d.to_csv(OUT / "verification_targets.csv", index=False)
        # ---- Part 3
        e10 = pd.read_csv(HERE / "results" / "E10A_2026-11-22" / "e10a_targets.csv", usecols=["pid", "tid", "patient", "Y3_r10_subset"])
        u = np.unique(e1.patient.to_numpy()); dev = set(np.random.default_rng(0).choice(u, 10, replace=False).tolist())
        key = {(int(p), int(t)): i for i, (p, t) in enumerate(zip(e1.pid, e1.tid))}
        ev = e10[~e10.patient.isin(dev)].reset_index(drop=True)
        pick = ev.iloc[np.sort(np.random.default_rng(5).choice(len(ev), a.n3, replace=False))].reset_index(drop=True)
        s2 = loading(0.10, 10.0); idx = [key[(int(p), int(t))] for p, t in zip(pick.pid, pick.tid)]
        res = {}
        for i, s, v in ex.map(work3, ((i, A[i], B[i], s2) for i in idx), chunksize=2):
            res[i] = (s, v)
        pick["EX_subset"] = [res[i][0] for i in idx]; pick["EX_lam"] = [res[i][1] for i in idx]
        same = pick.EX_subset.map(norm) == pick.Y3_r10_subset.map(norm)
        L3 = [f"Part 3, criterion loaded for the excitation error (s2 = {s2:.5f}), unconstrained exhaustive enumeration, {a.n3} random targets of the evaluation set:",
              f"  exhaustive enumeration = E10 branch-and-bound layout (Y3_r10): {int(same.sum())}/{a.n3}"]
        print("\n".join(L3), flush=True); L += L3
        pick.to_csv(OUT / "verification_loaded_example.csv", index=False)
    L.append(f"Total time {(time.time() - t0) / 60:.1f} min")
    (OUT / "verification_summary.txt").write_text("\n".join(L) + "\n", encoding="utf-8"); print(L[-1])


if __name__ == "__main__":
    main()
