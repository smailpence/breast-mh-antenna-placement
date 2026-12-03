"""Gradient refinement of the excitation (an alternative to PSO), objective log(TBR/HTQ) = 2 log mu_t - log mu_h - log hot.

mu_t = w^H A w, mu_h = w^H B w (the same A, B as in ma.core.matrices), hot = mean SAR of the highest 1% of the healthy pixels.
For a Hermitian M, d(w^H M w)/d(Re w, Im w) = 2 (Re Mw, Im Mw). hot is piecewise quadratic: for the active top-k pixels,
H w = conj(E_top) (E_top^T w) / k. Each step therefore needs one field computation (K x Nh) and one partial sort.
The objective is independent of scale and common phase, so w is normalized to unit norm at every step. Because of this scale
invariance, the [0, 15] amplitude box of PSO gives the same search space (any direction can be scaled so that its largest amplitude is 15).
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize

HTQ_TOP = 0.01


class GradObjective:
    def __init__(self, A, B, EhS):
        """A, B: [K, K] target and healthy-tissue matrices (selected antennas). EhS: [K, Nh] healthy-tissue field scaled by sqrt(c)."""
        self.A = A; self.B = B; self.E = EhS; self.nh = EhS.shape[1]
        self.k = max(int(np.ceil(HTQ_TOP * self.nh)), 1)

    def value_grad(self, w):
        Aw = self.A @ w; Bw = self.B @ w
        mu_t = float(np.real(np.vdot(w, Aw))); mu_h = float(np.real(np.vdot(w, Bw)))
        f = w @ self.E; s = f.real ** 2 + f.imag ** 2
        top = np.argpartition(s, self.nh - self.k)[self.nh - self.k:]
        hot = float(s[top].mean())
        Hw = np.conj(self.E[:, top]) @ f[top] / self.k
        logr = 2 * np.log(mu_t) - np.log(mu_h) - np.log(hot)
        G = 2 * (2 * Aw / mu_t - Bw / mu_h - Hw / hot)
        return logr, G, mu_t / mu_h, hot / mu_t


def eig_rewards(A, B, EhS, subs, chunk=1000):
    """TBR/HTQ reward of each layout with its TBR eigenvector (for pre-screening before L-BFGS). A, B [24, 24], EhS [24, Nh]. Returns reward [M] and TBR [M]."""
    from ma.core import _reg
    M, n = subs.shape; nh = EhS.shape[1]; k = max(int(np.ceil(HTQ_TOP * nh)), 1)
    rew = np.empty(M); tbr = np.empty(M)
    E32 = EhS.astype(np.complex64)
    for s in range(0, M, chunk):
        S = subs[s:s + chunk].astype(np.intp); m = len(S)
        As = A[S[:, :, None], S[:, None, :]]; Bs = _reg(B[S[:, :, None], S[:, None, :]], n)
        Lc = np.linalg.cholesky(Bs)
        X = np.linalg.solve(Lc, As)
        Yc = np.linalg.solve(Lc, X.conj().transpose(0, 2, 1))
        vals, V = np.linalg.eigh(Yc)
        w = np.linalg.solve(Lc.conj().transpose(0, 2, 1), V[:, :, -1:])[:, :, 0]          # [m, n]
        W = np.zeros((m, A.shape[0]), np.complex64); np.put_along_axis(W, S, w.astype(np.complex64), 1)
        mu_t = np.einsum("mi,mij,mj->m", w.conj(), As, w).real
        mu_h = np.einsum("mi,mij,mj->m", w.conj(), B[S[:, :, None], S[:, None, :]], w).real
        f = W @ E32; sar = f.real ** 2 + f.imag ** 2
        hot = np.partition(sar, nh - k, axis=1)[:, nh - k:].astype(np.float64).mean(1)
        rew[s:s + m] = mu_t ** 2 / (mu_h * hot); tbr[s:s + m] = mu_t / mu_h
    return rew, tbr


def adam(obj, w0, steps=200, lr=0.05, b1=0.9, b2=0.999, eps=1e-8):
    w = w0 / np.linalg.norm(w0); m = np.zeros(2 * len(w)); v = np.zeros(2 * len(w))
    best = (-np.inf, w, 0.0, 0.0)
    for t in range(1, steps + 2):
        lr_, G, tbr, htq = obj.value_grad(w)
        if lr_ > best[0]:
            best = (lr_, w.copy(), tbr, htq)
        if t == steps + 1:
            break
        g = np.concatenate([G.real, G.imag])
        m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
        d = lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
        x = np.concatenate([w.real, w.imag]) + d
        K = len(w); w = x[:K] + 1j * x[K:]; w /= np.linalg.norm(w)
    return dict(w=best[1], reward=float(np.exp(best[0])), tbr=best[2], htq=best[3])


def lbfgs(obj, w0, maxiter=200):
    K = len(w0); n0 = np.linalg.norm(w0)

    def fg(x):
        w = x[:K] + 1j * x[K:]
        lr_, G, _, _ = obj.value_grad(w)
        return -lr_, -np.concatenate([G.real, G.imag])

    x0 = np.concatenate([w0.real, w0.imag]) / n0
    r = minimize(fg, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter))
    w = r.x[:K] + 1j * r.x[K:]; w /= np.linalg.norm(w)
    lr_, _, tbr, htq = obj.value_grad(w)
    lr0, _, t0, h0 = obj.value_grad(w0 / n0)
    if lr0 > lr_:
        w, lr_, tbr, htq = w0 / n0, lr0, t0, h0
    return dict(w=w, reward=float(np.exp(lr_)), tbr=tbr, htq=htq, nit=r.nit, nfev=r.nfev)
