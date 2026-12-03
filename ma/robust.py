"""Metrics that account for excitation error (expected values).

Error model (same as E5): an independent g = (1 + u) exp(j v) at each antenna, u ~ U(-da, da), v ~ U(-dp, dp). The excitation w -> g * w.
For a Hermitian M, E[(g w)^H M (g w)] = m^2 w^H M w + (q - m^2) sum_k |w_k|^2 M_kk,  m = E[g] = sin(dp) / dp,  q = E|g|^2 = 1 + da^2 / 3.
Dropping the common factor m^2, the expected value becomes w^H (M + s2 diag(M)) w, with s2 = q / m^2 - 1 (diagonal loading).
Expected TBR proxy: w^H (A + s2 D_A) w / w^H (B + s2 D_B) w. The largest generalized eigenvector maximizes it.
Expected SAR at a pixel: |f|^2 + s2 sum_k |w_k|^2 |E_k|^2. The HTQ hot spot is the highest 1% of this expected SAR.
Diagonal loading commutes with taking submatrices, so the inclusion principle (branch-and-bound) also holds for the loaded matrices.
"""
from __future__ import annotations
import numpy as np

HTQ_TOP = 0.01


def loading(da, dp_deg):
    """Diagonal loading coefficient s2. da: relative amplitude half-range, dp_deg: phase half-range (degrees)."""
    p = np.deg2rad(dp_deg); m = np.sin(p) / p if p > 0 else 1.0
    return float((1 + da ** 2 / 3) / m ** 2 - 1)


def loaded(M, s2):
    return M + s2 * np.diag(np.real(np.diag(M)))


class RobustObjective:
    """Same interface as ma.grad.GradObjective. Identical to it when s2 = 0."""

    def __init__(self, A, B, EhS, s2):
        self.A = loaded(A, s2); self.B = loaded(B, s2); self.E = EhS; self.s2 = float(s2)
        self.P = EhS.real ** 2 + EhS.imag ** 2
        self.nh = EhS.shape[1]; self.k = max(int(np.ceil(HTQ_TOP * self.nh)), 1)

    def value_grad(self, w):
        Aw = self.A @ w; Bw = self.B @ w
        mu_t = float(np.real(np.vdot(w, Aw))); mu_h = float(np.real(np.vdot(w, Bw)))
        f = w @ self.E
        s = f.real ** 2 + f.imag ** 2 + self.s2 * ((w.real ** 2 + w.imag ** 2) @ self.P)
        top = np.argpartition(s, self.nh - self.k)[self.nh - self.k:]
        hot = float(s[top].mean())
        Hw = (np.conj(self.E[:, top]) @ f[top] + self.s2 * w * self.P[:, top].sum(1)) / self.k
        logr = 2 * np.log(mu_t) - np.log(mu_h) - np.log(hot)
        G = 2 * (2 * Aw / mu_t - Bw / mu_h - Hw / hot)
        return logr, G, mu_t / mu_h, hot / mu_t
