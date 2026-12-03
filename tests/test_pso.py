"""Tests of ma/pso.py: the fast evaluator gives the same result as the 64-bit reference, and PSO does not get worse than the warm start."""
import sys
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from ma.pso import Evaluator, FastEvaluator, run_pso   # noqa: E402


def _case(seed=0, K=8, P=3000, nt=60):
    rng = np.random.default_rng(seed)
    E = (rng.standard_normal((K, P)) + 1j * rng.standard_normal((K, P))) * np.exp(rng.uniform(-2, 2, P))[None]
    cp = rng.uniform(0.1, 2.0, P)
    tum = np.zeros(P, bool); tum[:nt] = True
    hea = np.zeros(P, bool); hea[nt + 40:] = True
    W = rng.uniform(0, 15, (50, K)) * np.exp(1j * rng.uniform(-np.pi, np.pi, (50, K)))
    return E, cp, tum, hea, W


def _ref(E, cp, tum, hea, W):
    sar = cp * np.abs(W @ E) ** 2
    ti = np.flatnonzero(tum); hi = np.flatnonzero(hea); k = int(np.ceil(0.01 * len(hi)))
    mu = sar[:, ti].mean(1); sh = sar[:, hi]
    return mu / sh.mean(1), np.sort(sh, 1)[:, -k:].mean(1) / mu


def test_fast_evaluator_matches_reference():
    for seed in range(3):
        E, cp, tum, hea, W = _case(seed)
        tbr, htq = _ref(E, cp, tum, hea, W)
        for ev in (Evaluator(E, cp, tum, hea), FastEvaluator(E, cp, tum, hea)):
            r, t, h = ev(W)
            assert np.max(np.abs(t / tbr - 1)) < 2e-5
            assert np.max(np.abs(h / htq - 1)) < 2e-5
            assert np.allclose(r, t / np.maximum(h, 1e-3))


def test_pso_not_worse_than_warm_start():
    E, cp, tum, hea, W = _case(1, P=1500)
    ev = FastEvaluator(E, cp, tum, hea)
    w0 = W[0]
    r0 = ev((w0 / np.abs(w0).max() * 15 * np.exp(-1j * np.angle(w0[0])))[None])[0][0]
    res = run_pso(ev, 8, w0=w0, seed=0, iters=60, patience=20)
    assert res["reward"] >= r0 * (1 - 1e-6)
