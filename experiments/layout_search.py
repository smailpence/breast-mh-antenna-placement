"""Speed study: ways to find the best-TBR layout faster when choosing 8 antennas out of 24 positions.

Problem: for every subset S, TBR_S = lambda_max(A_S, B_S) (generalized Rayleigh quotient). This is a
"cardinality-constrained generalized eigenvalue problem" (Moghaddam, Weiss, Avidan, ICML 2006, sparse LDA).

Approaches tried (with the A, B matrices stored in E1, on random targets):
  M0  numpy batched (the method used in the main experiments): Cholesky + two solves + eigvalsh for every subset
  M1  numba: the same computation in a single compiled loop; 8x8 Cholesky and triangular solves by hand, eigenvalues by eigvalsh
  M2  exact branch and bound: inclusion principle (if S is a subset of T then lambda(S) <= lambda(T)); the initial
      solution comes from greedy + swap search
  M3  heuristics: forward greedy, backward elimination, forward greedy + swap search (rate of finding the exact optimum)
Also a structure measurement: the effective rank of A and the tightness of the trace bound (tr(B_S^-1 A_S) >= lambda_max).

python experiments/layout_search.py [--n 40] [--y3 10]
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eigh
import numba as nb

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from ma.core import lam_max, subsets, REG, NPOS   # noqa: E402

K = 8


# --------------------------------------------------------------------------- M1: numba
@nb.njit(cache=True)
def _lam_one(A, B, S, reg):
    n = S.shape[0]
    As = np.empty((n, n), np.complex128); L = np.zeros((n, n), np.complex128); Bs = np.empty((n, n), np.complex128)
    tr = 0.0
    for i in range(n):
        for j in range(n):
            As[i, j] = A[S[i], S[j]]; Bs[i, j] = B[S[i], S[j]]
        tr += Bs[i, i].real
    d = reg * max(tr / n, 1e-30)
    for i in range(n):
        Bs[i, i] += d
    for j in range(n):                                    # Cholesky, lower triangular
        s = Bs[j, j].real
        for k in range(j):
            s -= (L[j, k] * np.conj(L[j, k])).real
        L[j, j] = np.sqrt(s)
        for i in range(j + 1, n):
            t = Bs[i, j]
            for k in range(j):
                t -= L[i, k] * np.conj(L[j, k])
            L[i, j] = t / L[j, j]
    X = np.empty((n, n), np.complex128)                   # X = L^-1 A
    for c in range(n):
        for i in range(n):
            t = As[i, c]
            for k in range(i):
                t -= L[i, k] * X[k, c]
            X[i, c] = t / L[i, i]
    C = np.empty((n, n), np.complex128)                   # C = L^-1 X^H = L^-1 A L^-H
    for c in range(n):
        for i in range(n):
            t = np.conj(X[c, i])
            for k in range(i):
                t -= L[i, k] * C[k, c]
            C[i, c] = t / L[i, i]
    for i in range(n):                                    # make Hermitian (rounding)
        C[i, i] = C[i, i].real
        for j in range(i + 1, n):
            v = 0.5 * (C[i, j] + np.conj(C[j, i])); C[i, j] = v; C[j, i] = np.conj(v)
    return np.linalg.eigvalsh(C)[-1]


@nb.njit(cache=True)
def lam_max_nb(A, B, subs, reg):
    out = np.empty(subs.shape[0])
    for m in range(subs.shape[0]):
        out[m] = _lam_one(A, B, subs[m], reg)
    return out


# --------------------------------------------------------------------------- helpers
def lam_set(A, B, S):
    S = np.asarray(S, dtype=np.intp); n = len(S)
    Bs = B[np.ix_(S, S)]; Bs = Bs + REG * max(np.trace(Bs).real / n, 1e-30) * np.eye(n)
    return float(eigh(A[np.ix_(S, S)], Bs, eigvals_only=True)[-1])


def circ_ok(S, q, gap):
    return all(min(abs(q - p), NPOS - abs(q - p)) >= gap for p in S)


def greedy_forward(A, B, gap):
    S = []
    while len(S) < K:
        cand = [q for q in range(NPOS) if q not in S and circ_ok(S, q, gap)]
        if not cand:
            return None, -np.inf
        vals = [lam_set(A, B, S + [q]) for q in cand]
        S.append(cand[int(np.argmax(vals))])
    return sorted(S), lam_set(A, B, S)


def backward(A, B, gap):
    """Start from all 24, at each step drop the antenna whose removal hurts least; (None, -inf) if the spacing constraint fails at the end."""
    S = list(range(NPOS))
    while len(S) > K:
        vals = [lam_set(A, B, S[:i] + S[i + 1:]) for i in range(len(S))]
        S.pop(int(np.argmax(vals)))
    ok = all(circ_ok([p for p in S if p != q], q, gap) for q in S)
    return (sorted(S), lam_set(A, B, S)) if ok else (None, -np.inf)


def swap_search(A, B, S, val, gap):
    S = list(S); improved = True; evals = 0
    while improved:
        improved = False
        for i in range(K):
            rest = S[:i] + S[i + 1:]
            for q in range(NPOS):
                if q in S or not circ_ok(rest, q, gap):
                    continue
                v = lam_set(A, B, rest + [q]); evals += 1
                if v > val * (1 + 1e-12):
                    S, val, improved = sorted(rest + [q]), v, True
                    break
            if improved:
                break
    return S, val, evals


def bnb(A, B, gap, inc_set, inc_val):
    """Exact branch and bound. Node: selected positions I, undecided candidates U (compatible with I). Bound: lambda(I u U)."""
    single = np.real(np.diag(A) / np.diag(B))
    order = list(np.argsort(-single))                     # promising positions first
    best = [inc_val, list(inc_set)]; nodes = [0]

    def dfs(I, U):
        nodes[0] += 1
        if len(I) == K:
            v = lam_set(A, B, I)
            if v > best[0]:
                best[0], best[1] = v, sorted(I)
            return
        if len(I) + len(U) < K:
            return
        T = I + U
        ub = lam_set(A, B, T)
        # The regularization scales with the subset's own trace (relative 1e-9), so the inclusion principle can be
        # violated at the 1e-9 level. The pruning margin is kept larger than that.
        if ub <= best[0] * (1 - 1e-8):
            return
        # If |T| = K, T is a valid layout only if the candidates in U are also compatible with each other (U is compatible with I only)
        if len(T) == K and all(min(abs(p - q), NPOS - abs(p - q)) >= gap for i_, p in enumerate(U) for q in U[i_ + 1:]):
            best[0], best[1] = ub, sorted(T); return
        p = U[0]
        dfs(I + [p], [q for q in U[1:] if min(abs(q - p), NPOS - abs(q - p)) >= gap])
        dfs(I, U[1:])

    dfs([], order)
    return best[1], best[0], nodes[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=40); ap.add_argument("--y3", type=int, default=10)
    a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8")
    e1 = HERE / "results" / "E1_2026-11-20"
    M = np.load(e1 / "e1_matrices.npz"); df = pd.read_csv(e1 / "e1_targets.csv")
    rng = np.random.default_rng(7); pick = rng.choice(len(df), a.n, replace=False)
    sY2 = subsets(8, 2); sY3 = subsets(8, 1)
    L = [f"Speed study, {time.strftime('%Y-%m-%d %H:%M')}: {a.n} random targets (Y2), {a.y3} targets (Y3). "
         f"Note: times depend on the machine load; read them as ratios between methods (the timing benchmark of the paper is e13_timing.py)."]

    # structure: effective rank of A and trace bound
    r1 = []; tr_ratio = []
    for i in pick:
        A, B = M["A"][i], M["B"][i]
        mu = np.sort(np.linalg.eigvalsh(A))[::-1]; r1.append(mu[0] / mu.sum())
        S = np.array(df.Y2_subset[i].split(), int)
        Bs = B[np.ix_(S, S)]; tr_ratio.append(lam_set(A, B, S) / np.trace(np.linalg.solve(Bs, A[np.ix_(S, S)])).real)
    L.append(f"Structure: the largest eigenvalue of A is {100 * np.median(r1):.1f}% of its trace (median; minimum {100 * np.min(r1):.1f}%); "
             f"for the best Y2 layout, lambda_max / tr(B^-1 A) has median {np.median(tr_ratio):.3f} (minimum {np.min(tr_ratio):.3f})")

    # M0 and M1: exhaustive enumeration, Y2
    lam_max_nb(M["A"][pick[0]], M["B"][pick[0]], sY2[:10].astype(np.int64), REG)          # compilation
    s64 = sY2.astype(np.int64)
    t0 = time.perf_counter(); v0 = [lam_max(M["A"][i], M["B"][i], sY2) for i in pick]; t_m0 = (time.perf_counter() - t0) / a.n
    t0 = time.perf_counter(); v1 = [lam_max_nb(M["A"][i], M["B"][i], s64, REG) for i in pick]; t_m1 = (time.perf_counter() - t0) / a.n
    dev = max(np.abs(x / y - 1).max() for x, y in zip(v1, v0))
    e1_ok = max(abs(np.max(x) / df.Y2_lam[i] - 1) for x, i in zip(v0, pick))
    L.append(f"M0 numpy batched enumeration (Y2, 19,305 subsets): {t_m0:.3f} s/target ({t_m0 / len(sY2) * 1e6:.1f} microseconds/subset); "
             f"largest relative difference to the E1 best value {e1_ok:.1e}")
    L.append(f"M1 numba enumeration: {t_m1:.3f} s/target ({t_m1 / len(sY2) * 1e6:.1f} microseconds/subset), {t_m0 / t_m1:.1f}x faster than M0; "
             f"largest relative difference to M0 {dev:.1e}")

    # M3 heuristics and M2 branch and bound, Y2
    rows = []
    for i, v in zip(pick, v0):
        A, B = M["A"][i], M["B"][i]; opt = float(np.max(v))
        t = time.perf_counter(); Sg, vg = greedy_forward(A, B, 2); tg = time.perf_counter() - t
        t = time.perf_counter(); Sb, vb = backward(A, B, 2); tb = time.perf_counter() - t
        t = time.perf_counter(); Ss, vs, ev = swap_search(A, B, Sg, vg, 2); ts = time.perf_counter() - t + tg
        t = time.perf_counter(); Sx, vx, nodes = bnb(A, B, 2, Ss, vs); tx = time.perf_counter() - t + ts
        assert all(circ_ok([p for p in Sx if p != q], q, 2) for q in Sx), f"branch and bound violated the constraint: {Sx}"
        rows.append(dict(opt=opt, g=vg / opt, b=vb / opt if Sb is not None else np.nan, s=vs / opt, x=vx / opt,
                         tg=tg, tb=tb, ts=ts, tx=tx, nodes=nodes))
    r = pd.DataFrame(rows)
    L.append("")
    L.append("Y2 (19,305 subsets)      | ratio to optimum, mean | minimum | optimum found | time s/target (single process)")
    L.append(f"Forward greedy           | {r.g.mean():.4f}                 | {r.g.min():.4f}  | {np.mean(r.g > 1 - 1e-9):6.1%}        | {r.tg.mean():.3f}")
    if r.b.notna().any():
        L.append(f"Backward elimination     | {np.nanmean(r.b):.4f}                 | {np.nanmin(r.b):.4f}  | {np.mean(r.b > 1 - 1e-9):6.1%}        | {r.tb.mean():.3f}  "
                 f"(targets where the constraint was not satisfied: {r.b.isna().sum()})")
    else:
        L.append(f"Backward elimination     | not applicable: in none of the {len(r)} targets did the result satisfy the 30 degree spacing constraint (selected antennas adjacent)")
    L.append(f"Greedy + swap            | {r.s.mean():.4f}                 | {r.s.min():.4f}  | {np.mean(r.s > 1 - 1e-9):6.1%}        | {r.ts.mean():.3f}")
    L.append(f"Branch and bound (exact) | {r.x.mean():.4f}                 | {r.x.min():.4f}  | {np.mean(r.x > 1 - 1e-9):6.1%}        | {r.tx.mean():.3f}  "
             f"(nodes: median {r.nodes.median():.0f}, maximum {r.nodes.max()})")
    L.append(f"Comparison: exhaustive enumeration M0 {t_m0:.3f} s, M1 {t_m1:.3f} s")

    # Y3: branch and bound and numba exhaustive enumeration
    if a.y3:
        rows = []; s3 = sY3.astype(np.int64)
        for i in pick[:a.y3]:
            A, B = M["A"][i], M["B"][i]
            t = time.perf_counter(); full = lam_max_nb(A, B, s3, REG); tf = time.perf_counter() - t
            opt = float(full.max())
            t = time.perf_counter(); Sg, vg = greedy_forward(A, B, 1); Ss, vs, _ = swap_search(A, B, Sg, vg, 1)
            Sx, vx, nodes = bnb(A, B, 1, Ss, vs); tx = time.perf_counter() - t
            rows.append(dict(s=vs / opt, x=vx / opt, tf=tf, tx=tx, nodes=nodes))
        r3 = pd.DataFrame(rows)
        L.append("")
        L.append(f"Y3 (735,471 subsets), {a.y3} targets: numba exhaustive enumeration {r3.tf.mean():.1f} s/target; branch and bound {r3.tx.mean():.2f} s/target "
                 f"(nodes: median {r3.nodes.median():.0f}), optimum found in {np.mean(r3.x > 1 - 1e-9):.0%}; greedy + swap ratio to optimum "
                 f"mean {r3.s.mean():.4f}, optimum found in {np.mean(r3.s > 1 - 1e-9):.0%}")
    txt = "\n".join(L); print(txt)
    out = HERE / "results" / f"SPEED_{time.strftime('%Y-%m-%d')}"; out.mkdir(parents=True, exist_ok=True)
    (out / "speed_summary.txt").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
