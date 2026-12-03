"""Tests of ma/grad.py: the analytic gradient agrees with finite differences, the reward equals that of FastEvaluator, and refinement does not get worse than the starting point."""
import sys
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from ma.core import matrices          # noqa: E402
from ma.grad import GradObjective, adam, lbfgs   # noqa: E402
from ma.pso import FastEvaluator      # noqa: E402


def _case(seed=0, K=8, P=2000, nt=50):
    rng = np.random.default_rng(seed)
    E = (rng.standard_normal((K, P)) + 1j * rng.standard_normal((K, P))) * np.exp(rng.uniform(-2, 2, P))[None]
    cp = rng.uniform(0.1, 2.0, P)
    tum = np.zeros(P, bool); tum[:nt] = True
    hea = np.zeros(P, bool); hea[nt + 30:] = True
    A, B = matrices(E, cp, tum, hea)
    obj = GradObjective(A, B, E[:, hea] * np.sqrt(cp[hea])[None])
    w = rng.standard_normal(K) + 1j * rng.standard_normal(K)
    return E, cp, tum, hea, obj, w


def test_gradient_matches_finite_difference():
    _, _, _, _, obj, w = _case()
    f0, G, _, _ = obj.value_grad(w)
    h = 1e-6
    for k in range(len(w)):
        for d, gk in ((1.0, G[k].real), (1j, G[k].imag)):
            e = np.zeros(len(w), complex); e[k] = d * h
            fd = (obj.value_grad(w + e)[0] - obj.value_grad(w - e)[0]) / (2 * h)
            assert abs(fd - gk) < 1e-4 * max(1.0, abs(gk))


def test_reward_matches_evaluator_and_refine_not_worse():
    E, cp, tum, hea, obj, w = _case(1)
    r, t, h = FastEvaluator(E, cp, tum, hea)(w[None])
    f0, _, tbr, htq = obj.value_grad(w)
    assert abs(tbr / t[0] - 1) < 1e-4 and abs(htq / h[0] - 1) < 1e-4 and abs(np.exp(f0) / r[0] - 1) < 1e-4
    for res in (adam(obj, w, steps=40, lr=0.05), lbfgs(obj, w, 50)):
        assert res["reward"] >= np.exp(f0) * (1 - 1e-9)
