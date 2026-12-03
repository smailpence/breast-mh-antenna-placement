"""PSO for the excitation (objective TBR/HTQ). Settings:
100 particles, w = 0.7, c1 = c2 = 2, at most 500 iterations, amplitude velocity limit 0.1 amp_max, phase velocity limit 0.2 rad,
reflection at the amplitude bounds, short-arc phase difference, patience of 70 iterations, minimum improvement 1e-4.

Implementation notes: it computes with numpy only on the phantom pixels and the K selected antennas (field [K, P]). The warm
start comes from the TBR eigenvector (a warm_fraction of the particles lies around it, one is an exact copy). The result
therefore cannot be worse than the eigenvector solution.
"""
from __future__ import annotations
import numpy as np

HTQ_TOP = 0.01


def _angle_diff(a, b):
    return np.mod(a - b + np.pi, 2 * np.pi) - np.pi


def _wrap(x):
    return np.mod(x + np.pi, 2 * np.pi) - np.pi


def _reflect(x, lo, hi):
    x = np.where(x < lo, 2 * lo - x, x)
    x = np.where(x > hi, 2 * hi - x, x)
    return np.clip(x, lo, hi)


class Evaluator:
    """TBR, HTQ and reward (TBR / max(HTQ, 1e-3)) for one target and one set of antennas, batched over the particle swarm."""

    def __init__(self, EpK, cp, tum, hea):
        self.E = EpK.astype(np.complex64); self.cp = cp.astype(np.float32)
        self.ti = np.flatnonzero(tum); self.hi = np.flatnonzero(hea)
        self.nh = len(self.hi); self.k = max(int(np.ceil(HTQ_TOP * self.nh)), 1)

    def __call__(self, W):
        E = W.astype(np.complex64) @ self.E
        sar = self.cp * (E.real ** 2 + E.imag ** 2)
        mu_t = sar[:, self.ti].mean(1); sh = sar[:, self.hi]
        hot = np.partition(sh, self.nh - self.k, axis=1)[:, self.nh - self.k:].mean(1)
        tbr = mu_t / sh.mean(1); htq = hot / mu_t
        return tbr / np.maximum(htq, 1e-3), tbr, htq


try:
    import numba as _nb
except ImportError:  # without numba, the slow version is used
    _nb = None


def _kernel_py(Wr, Wi, Er, Ei, nt, k):
    F_re = Wr @ Er - Wi @ Ei; F_im = Wr @ Ei + Wi @ Er
    sar = F_re.astype(np.float64) ** 2 + F_im.astype(np.float64) ** 2
    nh = sar.shape[1] - nt; mu_t = sar[:, :nt].mean(1); sh = sar[:, nt:]
    hot = np.partition(sh, nh - k, axis=1)[:, nh - k:].mean(1)
    return mu_t / sh.mean(1), hot / mu_t


if _nb is not None:
    @_nb.njit(fastmath=True, cache=False)
    def _kernel(Wr, Wi, Er, Ei, nt, k):
        N, K = Wr.shape; P = Er.shape[1]; nh = P - nt
        tbr = np.empty(N); htq = np.empty(N)
        re = np.empty(P, np.float32); im = np.empty(P, np.float32); buf = np.empty(nh, np.float32)
        for n in range(N):
            for p in range(P):
                re[p] = 0.0; im[p] = 0.0
            for j in range(K):
                a = Wr[n, j]; b = Wi[n, j]
                for p in range(P):
                    er = Er[j, p]; ei = Ei[j, p]
                    re[p] += a * er - b * ei
                    im[p] += a * ei + b * er
            st = 0.0
            for p in range(nt):
                st += re[p] * re[p] + im[p] * im[p]
            sh = 0.0
            for p in range(nt, P):
                s = re[p] * re[p] + im[p] * im[p]
                buf[p - nt] = s; sh += s
            top = np.partition(buf, nh - k)
            hot = 0.0
            for q in range(nh - k, nh):
                hot += top[q]
            mu_t = st / nt
            tbr[n] = mu_t / (sh / nh); htq[n] = (hot / k) / mu_t
        return tbr, htq
else:
    _kernel = _kernel_py


class FastEvaluator:
    """Same interface and result as Evaluator (relative difference ~1e-6), about 6 times faster with numba in a single loop.
    The field is reduced to the target + healthy pixels only and pre-scaled by sqrt(c)."""

    def __init__(self, EpK, cp, tum, hea):
        ti = np.flatnonzero(tum); hi = np.flatnonzero(hea); idx = np.concatenate([ti, hi])
        E = EpK[:, idx] * np.sqrt(cp[idx])[None]
        self.Er = np.ascontiguousarray(E.real, dtype=np.float32); self.Ei = np.ascontiguousarray(E.imag, dtype=np.float32)
        self.nt = len(ti); self.nh = len(hi); self.k = max(int(np.ceil(HTQ_TOP * self.nh)), 1)

    def __call__(self, W):
        tbr, htq = _kernel(np.ascontiguousarray(W.real, dtype=np.float32), np.ascontiguousarray(W.imag, dtype=np.float32),
                           self.Er, self.Ei, self.nt, self.k)
        return tbr / np.maximum(htq, 1e-3), tbr, htq


def to_w(X, K):
    ph = np.zeros((X.shape[0], K)); ph[:, 1:] = X[:, K:]
    return X[:, :K] * np.exp(1j * ph)


def run_pso(ev, K, w0=None, seed=0, swarm=100, iters=500, w=0.7, c1=2.0, c2=2.0, amp_max=15.0, vmax_amp_frac=0.1,
            vmax_phase=0.2, init_vel_std=0.1, patience=70, min_delta=1e-4, warm_fraction=0.2, warm_amp_std=0.1, warm_phase_std=0.3):
    rng = np.random.default_rng(seed); dim = 2 * K - 1
    X = np.empty((swarm, dim))
    X[:, :K] = rng.uniform(0.0, amp_max, (swarm, K)); X[:, K:] = rng.uniform(-np.pi, np.pi, (swarm, K - 1))
    V = rng.normal(scale=init_vel_std, size=(swarm, dim))
    if w0 is not None and warm_fraction > 0:
        a0 = np.abs(w0); a0 = a0 / a0.max() * amp_max; p0 = _wrap(np.angle(w0) - np.angle(w0[0]))
        ws = np.concatenate([a0, p0[1:]]); n_w = max(1, int(round(warm_fraction * swarm)))
        X[0] = ws
        X[1:n_w, :K] = _reflect(ws[:K] + rng.normal(scale=warm_amp_std * amp_max, size=(n_w - 1, K)), 0.0, amp_max)
        X[1:n_w, K:] = _wrap(ws[K:] + rng.normal(scale=warm_phase_std, size=(n_w - 1, K - 1)))
    rew, tbr, htq = ev(to_w(X, K))
    pbest, pbest_val = X.copy(), rew.copy()
    g = int(np.argmax(rew)); gbest, gbest_val = X[g].copy(), float(rew[g])
    vmax_amp = vmax_amp_frac * amp_max; best_seen, last_imp, it_done = gbest_val, 0, 0
    for it in range(1, iters + 1):
        r1 = rng.random((swarm, dim)); r2 = rng.random((swarm, dim))
        V[:, :K] = w * V[:, :K] + c1 * r1[:, :K] * (pbest[:, :K] - X[:, :K]) + c2 * r2[:, :K] * (gbest[:K] - X[:, :K])
        V[:, K:] = (w * V[:, K:] + c1 * r1[:, K:] * _angle_diff(pbest[:, K:], X[:, K:]) + c2 * r2[:, K:] * _angle_diff(gbest[K:], X[:, K:]))
        V[:, :K] = np.clip(V[:, :K], -vmax_amp, vmax_amp); V[:, K:] = np.clip(V[:, K:], -vmax_phase, vmax_phase)
        X = X + V
        X[:, :K] = _reflect(X[:, :K], 0.0, amp_max); X[:, K:] = _wrap(X[:, K:])
        rew, tbr, htq = ev(to_w(X, K))
        imp = rew > pbest_val; pbest[imp], pbest_val[imp] = X[imp], rew[imp]
        j = int(np.argmax(rew))
        if rew[j] > gbest_val:
            gbest, gbest_val = X[j].copy(), float(rew[j])
        it_done = it
        if gbest_val > best_seen + min_delta:
            best_seen, last_imp = gbest_val, it
        elif it - last_imp >= patience:
            break
    wb = to_w(gbest[None], K)
    r, t, h = ev(wb)
    return dict(w=wb[0], reward=float(r[0]), tbr=float(t[0]), htq=float(h[0]), iters=it_done)
