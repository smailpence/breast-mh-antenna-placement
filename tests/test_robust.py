"""Tests of ma/robust.py: identical to GradObjective when s2 = 0, the gradient agrees with finite differences, and the loaded form agrees with the Monte Carlo expected value."""
import sys
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from ma.core import matrices                         # noqa: E402
from ma.grad import GradObjective                    # noqa: E402
from ma.robust import RobustObjective, loading, loaded   # noqa: E402


def _case(seed=0, K=8, P=2000, nt=50):
    rng = np.random.default_rng(seed)
    E = (rng.standard_normal((K, P)) + 1j * rng.standard_normal((K, P))) * np.exp(rng.uniform(-2, 2, P))[None]
    cp = rng.uniform(0.1, 2.0, P)
    tum = np.zeros(P, bool); tum[:nt] = True
    hea = np.zeros(P, bool); hea[nt + 30:] = True
    A, B = matrices(E, cp, tum, hea)
    Eh = E[:, hea] * np.sqrt(cp[hea])[None]
    w = rng.standard_normal(K) + 1j * rng.standard_normal(K)
    return A, B, Eh, w, rng


def test_zero_loading_equals_plain_objective():
    A, B, Eh, w, _ = _case()
    a = GradObjective(A, B, Eh).value_grad(w); b = RobustObjective(A, B, Eh, 0.0).value_grad(w)
    assert abs(a[0] - b[0]) < 1e-12 and np.allclose(a[1], b[1], rtol=1e-12, atol=0) and abs(a[2] / b[2] - 1) < 1e-12


def test_gradient_matches_finite_difference():
    A, B, Eh, w, _ = _case(1)
    obj = RobustObjective(A, B, Eh, loading(0.10, 10.0))
    _, G, _, _ = obj.value_grad(w)
    h = 1e-6
    for k in range(len(w)):
        for d, gk in ((1.0, G[k].real), (1j, G[k].imag)):
            e = np.zeros(len(w), complex); e[k] = d * h
            fd = (obj.value_grad(w + e)[0] - obj.value_grad(w - e)[0]) / (2 * h)
            assert abs(fd - gk) < 1e-4 * max(1.0, abs(gk))


def test_loaded_form_matches_monte_carlo_expectation():
    A, B, Eh, w, rng = _case(2)
    da, dp = 0.10, 10.0; s2 = loading(da, dp); n = 200000
    g = (1 + rng.uniform(-da, da, (n, len(w)))) * np.exp(1j * np.deg2rad(rng.uniform(-dp, dp, (n, len(w)))))
    W = g * w[None]
    m2 = (np.sin(np.deg2rad(dp)) / np.deg2rad(dp)) ** 2
    for M in (A, B):
        mc = np.real(np.einsum("ni,ij,nj->n", W.conj(), M, W)).mean()
        an = m2 * np.real(np.vdot(w, loaded(M, s2) @ w))
        assert abs(mc / an - 1) < 5e-3
    # expected SAR at a single pixel
    e = Eh[:, 7]; mc = (np.abs(W @ e) ** 2).mean()
    an = m2 * (abs(w @ e) ** 2 + s2 * ((np.abs(w) ** 2) @ (np.abs(e) ** 2)))
    assert abs(mc / an - 1) < 1e-2
