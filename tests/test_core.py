"""Acceptance tests for ma/core.py. python -m pytest tests -q"""
import sys
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scipy.linalg import eigh

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from ma.core import matrices, ladder, lam_max, best_excitation, score, subsets, OLD_ROWS, NPOS, REG   # noqa: E402

S1 = HERE / "data" / "dataset_ali24_S1.npz"


def test_ladder_counts():
    lad = ladder()
    assert [len(lad[k]) for k in ("Y0", "Y1", "Y2", "Y3", "Y4")] == [1, 3, 19305, 735471, 1]
    rot = {tuple(sorted((OLD_ROWS + r) % NPOS)) for r in range(3)}
    assert {tuple(s) for s in lad["Y1"].tolist()} == rot
    assert tuple(lad["Y0"][0]) == tuple(OLD_ROWS)
    g = np.diff(np.concatenate([lad["Y2"], lad["Y2"][:, :1] + NPOS], 1), axis=1)
    assert g.min() >= 2


def test_lam_max_matches_eigh():
    rng = np.random.default_rng(0)
    Et = rng.standard_normal((NPOS, 81)) + 1j * rng.standard_normal((NPOS, 81))
    Eh = rng.standard_normal((NPOS, 5000)) + 1j * rng.standard_normal((NPOS, 5000))
    A = Et.conj() @ Et.T / 81; B = Eh.conj() @ Eh.T / 5000
    subs = subsets(8, 2)[rng.choice(19305, 200, replace=False)]
    lam = lam_max(A, B, subs)
    ref = []
    for s in subs.astype(int):
        Bs = B[np.ix_(s, s)]; Bs = Bs + REG * np.trace(Bs).real / len(s) * np.eye(len(s))   # regularization used in the core
        ref.append(eigh(A[np.ix_(s, s)], Bs, eigvals_only=True)[-1])
    assert np.abs(lam / np.array(ref) - 1).max() < 1e-10


@pytest.fixture(scope="module")
def s1():
    if not S1.exists():
        pytest.skip("dataset_ali24_S1.npz not available")
    from ma.masks import target_masks
    z = np.load(S1, allow_pickle=False)
    pids = z["pids"].tolist()
    tg_all = pd.read_csv(HERE / "pilot0" / "targets_all.csv")
    rows = tg_all.index[tg_all.pid.isin(pids)].to_numpy()
    X, Y = np.meshgrid(z["x_mm"], z["y_mm"]); out = []
    for r in rows:
        t = tg_all.loc[r]; j = pids.index(int(t.pid))
        pm = z["tissue"][j] > 0; skin = z["tissue"][j] == 3
        cp = (z["sigma"][j] / (2 * np.maximum(z["rho"][j], 1e-12)))[pm].astype(np.float64)
        tum, hea = target_masks(X, Y, pm, np.array([[t.cx, t.cy]]), r_tumor_mm=5.0, risk_margin_mm=3.0, excluded=skin)
        out.append((r, z["Ez"][j][:, pm], cp, tum[0][pm], hea[0][pm]))
    return out


def test_pilot0_reproduction(s1):
    """The 255 subsets of the fixed 8-antenna array reproduce the TBR stored in pilot0 (computed with the earlier 8-antenna fields)."""
    p0 = np.load(HERE / "pilot0" / "pilot0_subsets.npz")
    masks = p0["masks"]; bits = ((masks[:, None] >> np.arange(8)) & 1).astype(bool)
    worst = 0.0
    for r, Ep, cp, tum, hea in s1[:20]:
        A, B = matrices(Ep, cp, tum, hea)
        for n in range(1, 9):
            cols = np.flatnonzero(bits.sum(1) == n)
            subs = np.stack([OLD_ROWS[bits[c]] for c in cols]).astype(np.int16)
            lam = lam_max(A, B, subs)
            worst = max(worst, float(np.abs(lam / p0["tbr"][r, cols] - 1).max()))
    assert worst < 1e-4, worst          # new and earlier fields differ by ~1e-5 in tissue


def test_excitation_and_ladder(s1):
    lad = ladder()
    for r, Ep, cp, tum, hea in s1[:6]:
        A, B = matrices(Ep, cp, tum, hea)
        best = []
        for k in ("Y0", "Y1", "Y2", "Y4"):
            lam = lam_max(A, B, lad[k]); S = lad[k][lam.argmax()]
            l1, w = best_excitation(A, B, S)
            assert abs(l1 / lam.max() - 1) < 1e-8
            sc = score(w, Ep, cp, tum, hea)
            if k != "Y4":                      # Y4 is ill-conditioned, the summed field carries rounding error
                assert abs(sc["tbr"] / l1 - 1) < 1e-6
            best.append(l1)
        assert all(a <= b * (1 + 1e-9) for a, b in zip(best[:-1], best[1:]))
