"""Tests of search and pre-screening (internal code review item K9): branch-and-bound gives the same result as exhaustive
enumeration, greedy and swap return valid layouts, the TBR of eig_rewards agrees with lam_max and its reward agrees with
GradObjective, the development patients are fixed, and the E6 margin mask equals the disk rule for a disk target."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "experiments"))
from ma.core import matrices, lam_max, subsets, best_excitation, NPOS   # noqa: E402
from ma.grad import GradObjective, eig_rewards                          # noqa: E402
from layout_search import bnb, greedy_forward, swap_search, lam_set     # noqa: E402
from e2b_grad import dev_patients                                       # noqa: E402


def _case(seed, P=1500, nt=40):
    """Synthetic field with 24 positions: each source has a large amplitude at pixels near its own angle (a structure resembling real data)."""
    rng = np.random.default_rng(seed)
    th = rng.uniform(0, 2 * np.pi, P); r = rng.uniform(0, 1, P)
    a = 2 * np.pi * np.arange(NPOS) / NPOS
    dist = np.sqrt(1.3 ** 2 + r[None] ** 2 - 2 * 1.3 * r[None] * np.cos(th[None] - a[:, None]))
    E = np.exp(-2.0 * dist) * np.exp(1j * 9.0 * dist) + 0.02 * (rng.standard_normal((NPOS, P)) + 1j * rng.standard_normal((NPOS, P)))
    cp = rng.uniform(0.5, 1.5, P)
    c = rng.integers(P); d2 = r ** 2 + r[c] ** 2 - 2 * r * r[c] * np.cos(th - th[c])
    order = np.argsort(d2); tum = np.zeros(P, bool); tum[order[:nt]] = True
    hea = np.zeros(P, bool); hea[order[nt + 30:]] = True
    A, B = matrices(E, cp, tum, hea)
    return E, cp, tum, hea, A, B


def _valid(S, gap):
    S = np.sort(np.asarray(S)); d = np.diff(np.concatenate([S, S[:1] + NPOS]))
    return len(S) == 8 and len(set(S.tolist())) == 8 and d.min() >= gap


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_bnb_equals_exhaustive(seed):
    _, _, _, _, A, B = _case(seed)
    subs = subsets(8, 2); lam = lam_max(A, B, subs); m = int(np.argmax(lam))
    Sg, vg = greedy_forward(A, B, 2); assert _valid(Sg, 2)
    Ss, vs, _ = swap_search(A, B, Sg, vg, 2); assert _valid(Ss, 2) and vs >= vg * (1 - 1e-12)
    Sb, vb, _ = bnb(A, B, 2, Ss, vs)
    assert _valid(Sb, 2)
    assert abs(vb / lam[m] - 1) < 1e-8
    assert sorted(Sb) == sorted(subs[m].tolist()) or abs(lam_set(A, B, Sb) / lam[m] - 1) < 1e-10
    assert vg <= lam[m] * (1 + 1e-9) and vs <= lam[m] * (1 + 1e-9)


def test_eig_rewards_consistent():
    E, cp, tum, hea, A, B = _case(3)
    subs = subsets(8, 2)[::400]
    EhS = E[:, hea] * np.sqrt(cp[hea])[None]
    rew, tbr = eig_rewards(A, B, EhS, subs)
    assert np.allclose(tbr, lam_max(A, B, subs), rtol=1e-6)
    for m in (0, len(subs) // 2, len(subs) - 1):
        S = subs[m].astype(np.intp); _, w = best_excitation(A, B, S)
        obj = GradObjective(A[np.ix_(S, S)], B[np.ix_(S, S)], EhS[S])
        logr, _, t, _ = obj.value_grad(w[S])
        assert abs(np.exp(logr) / rew[m] - 1) < 1e-3 and abs(t / tbr[m] - 1) < 1e-6      # eig_rewards sums the field in float32


def test_dev_patients_fixed():
    f = HERE / "results" / "E1_2026-11-20" / "e1_targets.csv"
    if not f.exists():
        pytest.skip("E1 result not available")
    import pandas as pd
    pat = pd.read_csv(f, usecols=["patient"]).patient.to_numpy()
    assert sorted(dev_patients(pat)) == [2, 6, 10, 23, 31, 35, 55, 70, 90, 94]
    assert len(np.unique(pat)) == 104


def test_e6_margin_equals_disk_rule():
    """The E6 rule (distance to the nearest target pixel > 3 mm) equals the healthy region of target_masks for a disk target."""
    from ma.masks import target_masks
    from scipy import ndimage
    x = np.arange(-63.5, 64, 1.0); X, Y = np.meshgrid(x, x[::-1])
    pm = np.hypot(X, Y) <= 60; skin = pm & (np.hypot(X, Y) > 58)
    cen = np.array([[-9.5, 3.5], [20.5, -30.5], [0.5, 40.5]])
    tum, hea = target_masks(X, Y, pm, cen, r_tumor_mm=5.0, risk_margin_mm=3.0, excluded=skin)
    for t, h in zip(tum, hea):
        h6 = pm & (ndimage.distance_transform_edt(~t) > 3.0) & ~skin
        assert np.array_equal(h, h6)
