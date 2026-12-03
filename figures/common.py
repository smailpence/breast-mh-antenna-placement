# -*- coding: utf-8 -*-
"""Shared parts of the paper figures: colors, ring drawing, development/remaining split, patient-level bootstrap.

Design language: every layout type has the same color and marker in all figures.
Text is 8 pt, the smallest text 7.5 pt. Active antennas are large filled circles with a dark edge.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Circle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure_style as ss  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = Path(__file__).resolve().parent
C = dict(uniform="#3a3a3a", selected="#2a78d6", unconstrained="#eb6834", full="#6250d6", lit="#1baf7a", heur="#898781")
MK = dict(uniform="s", selected="o", unconstrained="^", full="D", lit="v", heur="P")
FS, FS_MIN = 8, 7.5
R_RING = 70.0
ANT_DEG = 90.0 + 15.0 * np.arange(24)
AX_, AY_ = R_RING * np.cos(np.deg2rad(ANT_DEG)), R_RING * np.sin(np.deg2rad(ANT_DEG))
TIS = {1: ("Fat", "#f4ecd9"), 4: ("Transitional", "#e3c49a"), 2: ("Fibroglandular", "#c9825c"), 3: ("Skin", "#7a6a5c")}


def dev_patients():
    """Development set: same as experiments/e2b_grad.dev_patients (seed 0, 10 patients)."""
    u = np.unique(pd.read_csv(RES / "E1_2026-11-20" / "e1_targets.csv", usecols=["patient"]).patient.to_numpy())
    return set(np.random.default_rng(0).choice(u, 10, replace=False).tolist())


def remaining(df):
    """Remaining 94 patients (3868 targets)."""
    d = df[~df.patient.isin(dev_patients())].reset_index(drop=True)
    assert len(d) == 3868 and d.patient.nunique() == 94, (len(d), d.patient.nunique())
    return d


def boot(values, patients, n=4000, seed=1):
    """Mean of the per-target values and the patient-level bootstrap 95% confidence interval."""
    v = np.asarray(values, float); pt = np.asarray(patients); ok = np.isfinite(v)
    g = pd.DataFrame({"p": pt[ok], "v": v[ok]}).groupby("p").v.agg(["sum", "count"]).to_numpy()
    ix = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    b = g[ix, 0].sum(1) / g[ix, 1].sum(1)
    return float(v[ok].mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def ring(ax, active=None, color=None, ms=7.0, candidates=True, marker="o", zorder=6):
    """Ring, 24 candidate positions (small empty circles) and active antennas (large filled markers with a dark edge)."""
    ax.add_patch(Circle((0, 0), R_RING, fill=False, ec="#c9c8c0", lw=0.7, zorder=1))
    if candidates:
        ax.plot(AX_, AY_, "o", ms=3.2, mfc="white", mec="#7d7c76", mew=0.7, zorder=3)
    if active is not None:
        ax.plot(AX_[active], AY_[active], marker, ms=ms, mfc=color, mec="#101010", mew=0.9, zorder=zorder, ls="none")


def frame(ax, lim=76.0, pad=0.0):
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim - pad, lim); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def target_mark(ax, cx, cy, on_map=True):
    if on_map:
        ax.add_patch(Circle((cx, cy), 5.0, fill=False, ec="white", lw=1.8, zorder=7))
    ax.add_patch(Circle((cx, cy), 5.0, fill=False, ec="#101010", lw=0.9, zorder=8))
