"""Matrices, layout sets, batched TBR optimum and scoring.

Convention: for one target, the fields Ep [24, P] on the phantom pixels and cp = sigma / (2 rho).
  A = et^H-like Gram matrix: A[k, l] = mean_target( conj(E_k) E_l c ),  B the same over the healthy tissue.
For an excitation w the total field is E = w @ Ep and TBR(w) = (w^H A w) / (w^H B w). The largest generalized
eigenvector maximizes TBR. For a subset S, the optimum is found from the submatrices A[S, S], B[S, S].
Position indices are 0-based: row k has the angle 90 + 15 k degrees. The fixed uniform 8-antenna array = rows 0, 3, ..., 21.
"""
from __future__ import annotations
from itertools import combinations
import numpy as np
from scipy.linalg import eigh

NPOS = 24
OLD_ROWS = np.arange(0, NPOS, 3)
ANT_DEG = 90.0 + 15.0 * np.arange(NPOS)
HTQ_TOP = 0.01
REG = 1e-9


def matrices(Ep, cp, tum, hea):
    """Ep [K, P] complex, cp [P], tum/hea [P] bool -> A, B [K, K] complex128."""
    et = Ep[:, tum].astype(np.complex128) * np.sqrt(cp[tum]); eh = Ep[:, hea].astype(np.complex128) * np.sqrt(cp[hea])
    return (et.conj() @ et.T) / tum.sum(), (eh.conj() @ eh.T) / hea.sum()


def subsets(n=8, min_gap=1):
    """n-element subsets of the 24 positions with a circular spacing of at least min_gap steps (15 degrees each) between adjacent antennas. [M, n] int16."""
    idx = np.array(list(combinations(range(NPOS), n)), dtype=np.int16)
    gap = np.diff(np.concatenate([idx, idx[:, :1] + NPOS], 1), axis=1)
    return idx[gap.min(1) >= min_gap]


def ladder():
    """Layout sets Y0-Y4."""
    return {"Y0": OLD_ROWS[None].astype(np.int16),
            "Y1": subsets(8, 3),                       # = rotations of Y0 by 0, 15 and 30 degrees
            "Y2": subsets(8, 2),
            "Y3": subsets(8, 1),
            "Y4": np.arange(NPOS, dtype=np.int16)[None]}


def _reg(Bs, n):
    tr = np.trace(Bs, axis1=-2, axis2=-1).real / n
    return Bs + REG * np.maximum(tr, 1e-30)[..., None, None] * np.eye(n)


def lam_max(A, B, subs, chunk=20000):
    """Largest generalized eigenvalue for each subset (= the highest TBR reachable with that layout). [M]."""
    out = np.empty(len(subs))
    n = subs.shape[1]
    for s in range(0, len(subs), chunk):
        S = subs[s:s + chunk].astype(np.intp)
        As = A[S[:, :, None], S[:, None, :]]; Bs = _reg(B[S[:, :, None], S[:, None, :]], n)
        Lc = np.linalg.cholesky(Bs)
        X = np.linalg.solve(Lc, As)
        Y = np.linalg.solve(Lc, X.conj().transpose(0, 2, 1))
        out[s:s + chunk] = np.linalg.eigvalsh(Y)[:, -1]
    return out


def best_excitation(A, B, S):
    """TBR optimum for subset S: (eigenvalue, w [24] complex, inactive antennas 0, phase of the first active antenna 0)."""
    S = np.asarray(S, dtype=np.intp); n = len(S)
    vals, V = eigh(A[np.ix_(S, S)], _reg(B[np.ix_(S, S)], n))
    w = np.zeros(NPOS, np.complex128); v = V[:, -1]
    w[S] = v * np.exp(-1j * np.angle(v[0]))
    return float(vals[-1]), w


def score(w, Ep, cp, tum, hea, B=None, S=None, noskin=None):
    """Metrics of one excitation. Power proxy = mean SAR in the target / sum |w|^2 (heating per unit current).

    tc25, tc50: definition including the skin (maximum SAR over the whole phantom).
    tc25_ns, tc50_ns: maximum SAR over the phantom without skin (when noskin [P] bool is given).
    """
    E = w @ Ep.astype(np.complex128)
    sar = cp * (E.real ** 2 + E.imag ** 2)
    mu_t = sar[tum].mean(); sh = sar[hea]; nh = len(sh)
    k = max(int(np.ceil(HTQ_TOP * nh)), 1)
    hot = np.partition(sh, nh - k)[nh - k:].mean()
    smax = sar.max()
    act = np.abs(w)[np.abs(w) > 0]
    r = dict(tbr=mu_t / sh.mean(), htq=hot / mu_t,
             tc25=float((sar[tum] >= 0.25 * smax).mean()), tc50=float((sar[tum] >= 0.5 * smax).mean()),
             power=mu_t / float((np.abs(w) ** 2).sum()), amp_spread=float(act.max() / act.min()))
    if noskin is not None:
        smax_ns = sar[noskin].max()
        r["tc25_ns"] = float((sar[tum] >= 0.25 * smax_ns).mean()); r["tc50_ns"] = float((sar[tum] >= 0.5 * smax_ns).mean())
    if B is not None and S is not None:
        S = np.asarray(S, dtype=np.intp)
        r["cond_B"] = float(np.linalg.cond(B[np.ix_(S, S)]))
    return r
