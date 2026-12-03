# -*- coding: utf-8 -*-
"""Fig. 2 of the paper: overview of the layout optimization workflow.

Four panels, each on a thin-framed card:
  (a) SAR matrix construction: breast model and target, target and healthy-tissue masks, FEM-computed electric fields,
      and the 24 x 24 matrices A (target) and B (healthy tissue).
  (b) TBR evaluation of a candidate layout S: principal submatrices of A and B for S, the generalized eigenvalue problem,
      the maximum TBR and the corresponding optimal excitation.
  (c) TBR optimization by branch-and-bound: initial feasible layout (greedy selection + swap search), initialization of the best TBR,
      branching on one candidate position at a time, and pruning by the upper bound.
  (d) TBR/HTQ optimization: 19 305 feasible layouts, ranking by TBR/HTQ with TBR-optimal excitations, the top 200 layouts,
      L-BFGS-B refinement of the excitations, and selection of the highest refined TBR/HTQ.
Arrows between the panels show the data flow (a -> b, b -> c and d). Everything is laid out on a millimeter grid (190 x 157 mm).

The data are real: the example target, its electric fields and its A and B matrices come from example_data.npz and
example_fields.npz. In (c), the explored path joins three actual states of the branch-and-bound search (rings), recorded
from the search on these stored A and B matrices (same rule as layout_search.bnb; the script asserts that it returns
the same layout and the same number of nodes). Pruned branches are drawn as dashed side lines.
Output: Fig2.pdf and Fig2.png.

"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Circle
import cmcrameri.cm as cmc

sys.stdout.reconfigure(encoding="utf-8")
sys.dont_write_bytecode = True
from common import ss, OUT, C, FS, TIS, AX_, AY_, R_RING, ROOT   # noqa: E402
sys.path.insert(0, str(Path(ROOT) / "experiments"))
from layout_search import lam_set, greedy_forward, swap_search, bnb as bnb_ref   # noqa: E402

INK, MUTED, EDGE, PRUNE, CARD, CARD_E = "#101010", "#52514e", "#8a8880", "#a9a8a0", "#fafaf8", "#d6d5cf"
BLUE = C["selected"]
ss.use("elsevier")
plt.rcParams.update({"axes.grid": False})
z = np.load(OUT / "example_data.npz"); zf = np.load(OUT / "example_fields.npz")
x, y = z["x"], z["y"]
ext = [x[0] - 0.5, x[-1] + 0.5, y[0] - 0.5, y[-1] + 0.5]
R = 1
assert int(zf["pid"]) == int(z[f"t{R}_meta"][0])
tis = z[f"t{R}_tissue"]; tum = z[f"t{R}_tumor"].astype(bool); hea = z[f"t{R}_hea"].astype(bool)
cx, cy = (float(v) for v in z[f"t{R}_meta"][2:4])
Ac, Bc = z["fig1_A"], z["fig1_B"]
XX, YY = np.meshgrid(x, y)
assert not (tum & hea).any() and not (hea & (tis == 3)).any()
A, B = np.abs(Ac), np.abs(Bc)
N, GAP, K = 24, 2, 8
LIM = float(np.ceil(max(np.abs(XX[tis > 0]).max(), np.abs(YY[tis > 0]).max()) + 3))


def ok(p, q):
    return min(abs(p - q), N - abs(p - q)) >= GAP


S0, V0 = greedy_forward(Ac, Bc, GAP); S0, V0, _ = swap_search(Ac, Bc, S0, V0, GAP)
S_REF, V_REF, N_REF = bnb_ref(Ac, Bc, GAP, S0, V0)
rec = []; best = [V0, list(S0)]; nn = [0]
order = list(np.argsort(-np.real(np.diag(Ac) / np.diag(Bc))))


def dfs(I, U):                                              # same rule as layout_search.bnb, but records the nodes
    nn[0] += 1
    if len(I) == K:
        v = lam_set(Ac, Bc, I)
        if v > best[0]:
            best[0], best[1] = v, sorted(I)
        return
    if len(I) + len(U) < K:
        return
    T = I + U; ub = lam_set(Ac, Bc, T); cut = ub <= best[0] * (1 - 1e-8)
    rec.append((tuple(I), tuple(U), ub, best[0], cut))
    if cut:
        return
    if len(T) == K and all(ok(p, q) for i_, p in enumerate(U) for q in U[i_ + 1:]):
        best[0], best[1] = ub, sorted(T); return
    p = U[0]
    dfs(I + [p], [q for q in U[1:] if ok(q, p)]); dfs(I, U[1:])


dfs([], order)
S_TBR = [int(k) for k in best[1]]
assert S_TBR == sorted(int(k) for k in S_REF) and nn[0] == N_REF
path = [r for r in rec if set(r[0]) <= set(S_TBR) and set(S_TBR) - set(r[0]) <= set(r[1])]
N0 = path[0]; N4 = [r for r in path if len(r[0]) == 4 and r[1]][0]
S_HTQ = sorted(np.flatnonzero(np.abs(z[f"t{R}_Y2_w"]) > 0).tolist())
for S in (S_TBR, S_HTQ):
    assert len(S) == 8 and all(ok(p, q) for i_, p in enumerate(S) for q in S[i_ + 1:])
cm_f = cmc.lajolla if sum(cmc.lajolla(0.0)[:3]) > sum(cmc.lajolla(1.0)[:3]) else cmc.lajolla.reversed()
cm_m = cmc.grayC if sum(cmc.grayC(0.0)[:3]) > sum(cmc.grayC(1.0)[:3]) else cmc.grayC.reversed()

# ------------------------------------------------------------------ canvas: millimeter grid
W, H = 190.0, 157.0
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
g = fig.add_axes([0, 0, 1, 1]); g.set_xlim(0, W); g.set_ylim(0, H); g.axis("off")


def iax(x0, y0, w, h, lim=None):
    a = fig.add_axes([x0 / W, y0 / H, w / W, h / H]); a.set_xticks([]); a.set_yticks([])
    if lim is not None:
        a.set_xlim(-lim, lim); a.set_ylim(-lim, lim); a.set_aspect("equal")
        for s in a.spines.values():
            s.set_visible(False)
        a.patch.set_alpha(0.0)
    return a


def txt(x0, y0, s, ha="center", va="center", color=INK, bold=False, size=FS, **kw):
    return g.text(x0, y0, s, ha=ha, va=va, color=color, fontsize=size, fontweight="bold" if bold else "normal", linespacing=1.25, zorder=6, **kw)


def arrow(p0, p1, color=MUTED, lw=0.8, ms=8, ls="-"):
    g.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color, shrinkA=0, shrinkB=0, zorder=5, linestyle=ls))


def card(x0, y0, w, h, letter, title):
    g.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=CARD, ec=CARD_E, lw=0.7, zorder=0))
    txt(x0 + 2.2, y0 + h - 5.0, f"({letter})", ha="left", size=FS + 2); txt(x0 + 9.2, y0 + h - 5.0, title, ha="left", bold=True)


def box(xc, yc, w, h, s, kind="set"):
    ec = BLUE if kind == "out" else MUTED
    g.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=ec, lw=1.2 if kind == "out" else 0.9, zorder=3))
    txt(xc, yc, s, color=BLUE if kind == "out" else INK, bold=kind == "out")


def mat(x0, y0, size, M, bands=None):
    a = iax(x0, y0, size, size)
    a.imshow(np.sqrt(M / M.max()), cmap=cm_m, vmin=0, vmax=1, interpolation="nearest")
    for s in a.spines.values():
        s.set_linewidth(0.6); s.set_color(MUTED)
    if bands is not None:
        n = M.shape[0]
        for k in bands:
            a.add_patch(Rectangle((-0.5, k - 0.5), n, 1, fc=BLUE, ec="none", alpha=0.30))
            a.add_patch(Rectangle((k - 0.5, -0.5), 1, n, fc=BLUE, ec="none", alpha=0.30))
            a.plot([-2.4, -0.9], [k, k], color=BLUE, lw=1.3, solid_capstyle="butt", clip_on=False)
            a.plot([k, k], [-2.4, -0.9], color=BLUE, lw=1.3, solid_capstyle="butt", clip_on=False)
        a.set_xlim(-0.5, n - 0.5); a.set_ylim(n - 0.5, -0.5)


def ring(x0, y0, size, sel, undecided=None, ms=4.0, numbers=False, result=False):
    """Selected: filled blue circle. Undecided: open circle. Excluded: gray cross. result: appearance used in the results figures (unselected positions are open circles with a black edge)."""
    a = iax(x0, y0, size, size, lim=106.0 if numbers else 84.0)
    a.add_patch(Circle((0, 0), R_RING, fill=False, ec="#9a9993" if result else "#c9c8c0", lw=0.7, zorder=1))
    sel = list(sel); rest = [k for k in range(N) if k not in sel]
    und = rest if undecided is None else [k for k in rest if k in undecided]
    exc = [] if undecided is None else [k for k in rest if k not in undecided]
    if und:
        a.plot(AX_[und], AY_[und], "o", ms=(0.62 if result else 0.70) * ms, mfc="white", mec=INK if result else MUTED, mew=0.7, zorder=3, ls="none")
    if exc:
        a.plot(AX_[exc], AY_[exc], "x", ms=0.72 * ms, mec=EDGE, mew=0.9, zorder=3, ls="none")
    if sel:
        a.plot(AX_[sel], AY_[sel], "o", ms=ms, mfc=BLUE, mec=INK, mew=0.7, zorder=5, ls="none")
    if numbers:
        for k in sel:
            ang = np.arctan2(AY_[k], AX_[k])
            a.text(1.33 * R_RING * np.cos(ang), 1.33 * R_RING * np.sin(ang), str(k + 1), ha="center", va="center", fontsize=FS, color=BLUE, fontweight="bold")


XA, XB, WC = 2.0, 98.5, 89.5                              # left edge and width of the panels
Y2R, H2R, Y1R, H1R = 2.0, 76.0, 85.0, 70.0                # bottom and top row: bottom edge and height

# ================================================================== (a)
ox, oy = XA, Y1R; card(ox, oy, WC, H1R, "a", "SAR matrix construction")
tis_cmap = ListedColormap([(1, 1, 1, 0), TIS[1][1], TIS[2][1], TIS[3][1], TIS[4][1]]); tis_norm = BoundaryNorm(np.arange(-0.5, 5.5), 5)
a = iax(ox + 2.5, oy + 19.5, 19, 26, lim=LIM + 4)
a.imshow(tis, origin="lower", extent=ext, cmap=tis_cmap, norm=tis_norm, interpolation="nearest")
a.add_patch(Circle((cx, cy), 5.0, fill=False, ec=INK, lw=1.0, zorder=5))
txt(ox + 12, oy + 50.5, "Breast model\nand target")
sil = (tis > 0).astype(float)
for v0, mask, col, lab in ((37.5, tum, INK, r"Target mask ($T$)"), (9.5, hea, "#8f8e88", r"Healthy tissue mask ($H$)")):
    a = iax(ox + 27, oy + v0, 15, 21, lim=LIM)
    rgba = np.zeros(mask.shape + (4,)); rgba[tis > 0] = (1.0, 1.0, 1.0, 1.0)
    rgba[mask] = tuple(int(col[i:i + 2], 16) / 255 for i in (1, 3, 5)) + (1.0,)
    a.imshow(rgba, origin="lower", extent=ext, interpolation="nearest")
    a.contour(x, y, sil, levels=[0.5], colors=[INK], linewidths=0.6)
    if mask is hea:
        a.add_patch(Circle((cx, cy), 5.0, fill=False, ec=INK, lw=0.6, zorder=5))
    txt(ox + 34.5, oy + v0 - 0.9, lab, va="top")
arrow((ox + 21.6, oy + 38.5), (ox + 26.6, oy + 45.5)); arrow((ox + 21.6, oy + 27.5), (ox + 26.6, oy + 21.5))
txt(ox + 58.2, oy + 41.9, "FEM-computed\nelectric fields", va="bottom")
for u0, k in zip((46.4, 55.0, 63.6), (0, 12, 23)):
    a = iax(ox + u0, oy + 30.0, 6.4, 11.0, lim=76)
    e = zf[f"E{k}"].astype(float); db = 20 * np.log10(e / np.nanmax(e))
    a.imshow(db, origin="lower", cmap=cm_f, vmin=-30, vmax=0, extent=ext, interpolation="bilinear", rasterized=True)
    a.plot(AX_[k], AY_[k], "o", ms=2.6, mfc=INK, mec="white", mew=0.4, clip_on=False)
    txt(ox + u0 + 3.2, oy + 28.6, rf"$E_{{{k + 1}}}$", va="top")
for u0 in (53.9, 62.5):
    txt(ox + u0, oy + 35.3, "…", size=FS)
mat(ox + 73, oy + 40, 14, A); mat(ox + 73, oy + 12, 14, B)
txt(ox + 80, oy + 54.8, r"$\mathbf{A}$ (target)" + "\n24 × 24", va="bottom")
tB = txt(ox + 80, oy + 10.3, r"$\mathbf{B}$ (healthy tissue)" + "\n24 × 24", va="top")
fig.canvas.draw()
_bb = tB.get_window_extent(renderer=fig.canvas.get_renderer()).transformed(g.transData.inverted())
if _bb.x1 > ox + WC - 1.8:                                   # keep at least 1.8 mm inside the right edge of the panel
    tB.set_x(ox + 80 - (_bb.x1 - (ox + WC - 1.8)))
arrow((ox + 43.2, oy + 49.5), (ox + 72.2, oy + 49.5)); arrow((ox + 43.2, oy + 20.5), (ox + 72.2, oy + 20.5))
arrow((ox + 70.3, oy + 39.8), (ox + 72.7, oy + 42.4)); arrow((ox + 70.3, oy + 31.2), (ox + 72.7, oy + 26.6))

# ================================================================== (b)
ox, oy = XB, Y1R; card(ox, oy, WC, H1R, "b", "TBR evaluation of a candidate layout")
ring(ox + 4.0, oy + 29.5, 30, S_TBR, numbers=True, result=True, ms=4.4)
txt(ox + 19, oy + 28.5, "Principal submatrices\nfor layout $S$", va="top")
for v0, M, nm in ((43.0, A, "A"), (19.5, B, "B")):
    mat(ox + 43, oy + v0, 14, M, bands=S_TBR); txt(ox + 50, oy + v0 - 1.1, rf"$\mathbf{{{nm}}}$ (24 × 24)", va="top")
    mat(ox + 72, oy + v0, 14, M[np.ix_(S_TBR, S_TBR)]); txt(ox + 79, oy + v0 - 1.1, rf"$\mathbf{{{nm}}}_S$ (8 × 8)", va="top")
    arrow((ox + 59, oy + v0 + 7), (ox + 70.5, oy + v0 + 7))
arrow((ox + 35.5, oy + 44.5), (ox + 40.6, oy + 44.5), color=BLUE)
txt(ox + WC / 2, oy + 11.6, r"$\mathbf{A}_S\,\mathbf{w}_S=\lambda\,\mathbf{B}_S\,\mathbf{w}_S$", size=FS + 1)
txt(ox + WC / 2, oy + 6.9, r"$\lambda_{\max}$: Maximum TBR for layout $S$")
txt(ox + WC / 2, oy + 3.0, "Corresponding eigenvector: Optimal excitation")

# ================================================================== (c) explored path = three actual states of the search
ox, oy = XA, Y2R; card(ox, oy, WC, H2R, "c", "TBR optimization by branch-and-bound")
RX, RS = 4.0, 17.0                                          # ring column: left edge and size
ring(ox + RX, oy + 50.5, RS, [], undecided=N0[1], ms=3.4)
ring(ox + RX, oy + 29.5, RS, N4[0], undecided=N4[1], ms=3.4)
ring(ox + RX - 3.0, oy + 1.5, 23, S_TBR, numbers=True, result=True, ms=3.8)
xc_ = ox + RX + RS / 2
txt(ox + 23.5, oy + 59.0, "All 24\npositions\nundecided", ha="left"); txt(ox + 23.5, oy + 38.0, "Intermediate\nselection", ha="left")
txt(ox + 25.5, oy + 13.0, "TBR-optimal\nlayout", ha="left", color=BLUE, bold=True)
for v_top, v_bot in ((51.6, 45.8), (30.6, 25.3)):                           # explored path: solid arrow; pruned branches: dashed side line and empty node
    arrow((xc_, oy + v_top), (xc_, oy + v_bot), lw=1.3, ms=9)
    vm = (v_top + v_bot) / 2 + 0.6
    for dv in (1.7, -1.3):
        g.plot([xc_, xc_ + 7.2], [oy + vm, oy + vm + dv], color=PRUNE, lw=1.0, ls=(0, (3, 2)), zorder=4)
        g.plot(xc_ + 7.9, oy + vm + dv * 1.08, "o", ms=4.6, mfc="white", mec=PRUNE, mew=1.0, zorder=5)
bx = ox + 67.0
box(bx, oy + 62.0, 42, 10, "Initial feasible layout:\ngreedy selection + swap search")
arrow((bx, oy + 56.6), (bx, oy + 52.6)); box(bx, oy + 49.3, 30, 6, "Initialize best TBR")
txt(ox + 45.0, oy + 38.5, "Each branch includes or\nexcludes one candidate position.", ha="left")
txt(ox + 45.0, oy + 28.0, "Branches are pruned based on the\nupper bound and current best TBR.", ha="left")
h1 = [Line2D([], [], color=MUTED, lw=1.3, marker=">", ms=4.0, mfc=MUTED, mec=MUTED, markevery=[1], label="Explored"),
      Line2D([], [], color=PRUNE, lw=1.0, ls=(0, (3, 2)), marker="o", ms=4.6, mfc="white", mec=PRUNE, mew=1.0, markevery=[1], label="Pruned")]
h2 = [Line2D([], [], marker="o", ms=3.6, mfc=BLUE, mec=INK, mew=0.7, ls="none", label="Selected"),
      Line2D([], [], marker="o", ms=2.6, mfc="white", mec=MUTED, mew=0.8, ls="none", label="Undecided"),
      Line2D([], [], marker="x", ms=2.8, mec=EDGE, mew=0.9, ls="none", label="Excluded")]
l1 = g.legend(handles=h1, loc="upper left", bbox_to_anchor=((ox + 44.6) / W, (oy + 19.0) / H), fontsize=FS, handlelength=2.2, handletextpad=0.5, labelspacing=0.4,
              borderpad=0, numpoints=2)
g.add_artist(l1)
g.legend(handles=h2, loc="upper left", bbox_to_anchor=((ox + 68.0) / W, (oy + 20.4) / H), fontsize=FS, handlelength=1.0, handletextpad=0.4, labelspacing=0.35, borderpad=0)

# ================================================================== (d) shrinking sets, operations written on the arrows
ox, oy = XB, Y2R; card(ox, oy, WC, H2R, "d", "TBR/HTQ optimization")
fx = ox + 30.5
box(fx, oy + 61.5, 56, 8, "19 305 feasible layouts"); box(fx, oy + 39.5, 46, 8, "Top 200 layouts"); box(fx, oy + 12.5, 44, 8, "TBR/HTQ-optimized layout", "out")
arrow((fx, oy + 57.0), (fx, oy + 44.0), lw=1.0); arrow((fx, oy + 35.0), (fx, oy + 17.0), lw=1.0)
for v0, s in ((50.5, "Rank by TBR/HTQ using\nTBR-optimal excitations"), (31.4, "Refine excitations using L-BFGS-B"), (26.2, "Select highest refined TBR/HTQ")):
    g.plot(fx, oy + v0, "o", ms=3.4, mfc=MUTED, mec="white", mew=0.6, zorder=6)
    txt(fx + 3.0, oy + v0, s, ha="left")
ring(ox + 62.5, oy + 0.0, 25, S_HTQ, numbers=True, result=True, ms=3.9)
arrow((fx + 22.6, oy + 12.5), (ox + 64.3, oy + 12.5), color=BLUE)

# ================================================================== data flow between panels
arrow((XA + WC + 0.6, Y1R + 35), (XB - 0.6, Y1R + 35), lw=1.2, ms=9); txt((XA + WC + XB) / 2, Y1R + 38.6, r"$\mathbf{A}$, $\mathbf{B}$", color=MUTED)
ym = (Y2R + H2R + Y1R) / 2                                  # middle of the horizontal gap between the two rows
xb1, xb2, xc1 = XB + 62.0, XB + 30.5, XA + 60.0
arrow((xb1, Y1R - 0.4), (xb1, Y2R + H2R + 0.4), lw=1.2, ms=9)
g.plot([xb2, xb2, xc1], [Y1R - 0.4, ym, ym], color=MUTED, lw=1.2, zorder=5, solid_joinstyle="round")
arrow((xc1, ym), (xc1, Y2R + H2R + 0.4), lw=1.2, ms=9)
txt(XB + 1.5, ym + 0.1, "", ha="left")
txt((xc1 + xb2) / 2, ym + 1.9, "evaluates each candidate layout", color=MUTED)
print("TBR-optimal:", [k + 1 for k in S_TBR], "| intermediate node selected:", [int(k) + 1 for k in N4[0]], "| TBR/HTQ:", [k + 1 for k in S_HTQ])
fig.canvas.draw()
_r = fig.canvas.get_renderer()
_panels = {"a": (XA, Y1R, WC, H1R), "b": (XB, Y1R, WC, H1R), "c": (XA, Y2R, WC, H2R), "d": (XB, Y2R, WC, H2R)}
_overflow = []
for t in g.texts:
    if not t.get_text().strip():
        continue
    bb = t.get_window_extent(renderer=_r).transformed(g.transData.inverted())
    xm, ym_ = (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2
    for k, (x0, y0, w, h) in _panels.items():
        if x0 <= xm <= x0 + w and y0 <= ym_ <= y0 + h:
            if bb.x0 < x0 + 0.8 or bb.x1 > x0 + w - 0.8 or bb.y0 < y0 + 0.4 or bb.y1 > y0 + h - 0.4:
                _overflow.append((k, t.get_text().replace("\n", " "), round(bb.x0, 1), round(bb.x1, 1), round(bb.y0, 1), round(bb.y1, 1)))
print("text outside panel:", _overflow if _overflow else "none")
assert not _overflow
ss.save(fig, OUT / "Fig2")
