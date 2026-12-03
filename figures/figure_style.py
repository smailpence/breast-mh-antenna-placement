"""Shared figure style helper.

One call applies a journal's figure rules, and save() checks the finished figure against them before
writing it: column width, height, font and size, line width, colour maps and content outside the canvas.
Colour maps are Crameri's Scientific Colour Maps (cmcrameri). The category cycle is a validated palette
(adjacent pairs pass the colour-blindness check). SciencePlots is used only for the
optional "science" look (boxed axes, inward ticks). Its "bright" cycle is not used because its yellow
and light blue reach only 1.9:1 and 1.8:1 contrast on white.

    import figure_style as ss                             # figures/ must be on sys.path (true when a script in it is run)
    ss.use("springer")                                   # or "elsevier", "ieee", "iop"; look="science"
    fig, axs = plt.subplots(1, 2, figsize=ss.figsize("double", 60), constrained_layout=True)
    axs[0].pcolormesh(x, y, Ez, cmap=ss.CMAP["signed"], **ss.sym(Ez))
    ss.panel_labels(axs)
    ss.save(fig, out_dir / "Fig2")                       # checks, then writes Fig2.pdf and Fig2.png

    python figure_style.py --demo <folder>                # self-test: a good and a bad figure

Journal values (read 15 Nov 2026; the target journal's own guide wins if it differs):
  springer  widths 39/84/129/174 mm, height <= 234 mm, Helvetica or Arial, 8-12 pt, lines >= 0.1 mm
  elsevier  widths 90/140/190 mm, text about 7 pt (sub/superscripts >= 6 pt), Arial, Times, Courier, Symbol
  ieee      widths 3.5/7.16 in (88.9/181.9 mm), type about 9-10 pt, Times, Helvetica or Arial
  iop       widths about 8.5/15 cm, 8-12 pt, Times, Helvetica, Courier or Symbol
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np

try:
    import cmcrameri.cm as cmc
except ImportError:                                   # pip install cmcrameri
    sys.exit("figure_style: cmcrameri is missing (pip install cmcrameri)")

MM = 1 / 25.4
JOURNALS = {
    "springer": dict(widths=dict(narrow=39, single=84, onehalf=129, double=174), max_height=234,
                     font="Arial", size=8, min_size=8, panel="{}", panel_bold=True),
    "elsevier": dict(widths=dict(single=90, onehalf=140, double=190), max_height=None,
                     font="Arial", size=8, min_size=7, panel="({})", panel_bold=False),
    "ieee": dict(widths=dict(single=88.9, double=181.9), max_height=None,
                 font="Times New Roman", size=9, min_size=8, panel="({})", panel_bold=False),
    "iop": dict(widths=dict(single=85, double=150), max_height=None,
                font="Arial", size=8, min_size=8, panel="({})", panel_bold=False),
}

# Category colours in this fixed order (light mode). Never cycle past 8: fold the
# rest into "other" or small multiples. Use MARKERS as well, so the figure still reads in black and white.
CYCLE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

# Colour map by the job it does. All are perceptually uniform and readable with colour blindness.
CMAP = {
    "magnitude": cmc.batlow,        # |E|, SAR, temperature: non-negative, the whole range matters
    "magnitude_light": cmc.devon_r,  # starts at white: errors, densities, where zero should fade out
    "signed": cmc.vik,              # real part of a field, signed error: use with sym() so 0 sits in the middle
    "cyclic": cmc.romaO,            # phase
    "grey": cmc.grayC_r,            # single-ink figures
}
BANNED = {"jet", "rainbow", "gist_rainbow", "hsv", "nipy_spectral", "gist_ncar", "turbo", "prism", "flag",
          "gist_stern", "Spectral"}
_J = dict(name="springer", **JOURNALS["springer"])


def use(journal="springer", look="clean", font=None, size=None):
    """Apply the journal's font, sizes, line widths, colour cycle and default colour map.

    look="clean": open axes (no top/right spine), light grid; the default look.
    look="science": SciencePlots "science" style without LaTeX (boxed axes, inward ticks, minor ticks).
    """
    global _J
    if journal not in JOURNALS:
        raise ValueError(f"unknown journal {journal!r}; known: {', '.join(JOURNALS)}")
    _J = dict(name=journal, **JOURNALS[journal])
    if font:
        _J["font"] = font
    if size:
        _J["size"] = size
    plt.rcdefaults()
    if look == "science":
        import scienceplots  # noqa: F401  (registers the styles)
        plt.style.use(["science", "no-latex"])
    elif look != "clean":
        raise ValueError("look must be 'clean' or 'science'")
    try:
        font_manager.findfont(font_manager.FontProperties(family=_J["font"]), fallback_to_default=False)
    except ValueError:
        print(f"figure_style WARNING: font {_J['font']!r} not found, matplotlib will substitute it", flush=True)
    serif = _J["font"] in ("Times New Roman", "Times")
    s = _J["size"]
    rc = {
        "font.family": "serif" if serif else "sans-serif",
        ("font.serif" if serif else "font.sans-serif"): [_J["font"], "Times" if serif else "Helvetica",
                                                         "DejaVu Serif" if serif else "DejaVu Sans"],
        "font.size": s, "axes.titlesize": s, "axes.labelsize": s, "xtick.labelsize": s, "ytick.labelsize": s,
        "legend.fontsize": s, "figure.titlesize": s,
        # variables italic, \mathrm{} upright, in the text font (LaTeX convention)
        "mathtext.fontset": "stix" if serif else "custom", "mathtext.default": "it",
        "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 3.5, "patch.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "axes.prop_cycle": matplotlib.cycler(color=CYCLE), "image.cmap": "cmc.batlow",
        "legend.frameon": False, "legend.handletextpad": 0.4, "legend.columnspacing": 1.0,
        "figure.figsize": figsize("single"), "figure.facecolor": "white", "savefig.facecolor": "white",
        "savefig.dpi": 600, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    }
    if not serif:
        rc.update({"mathtext.rm": _J["font"], "mathtext.it": f"{_J['font']}:italic",
                   "mathtext.bf": f"{_J['font']}:bold", "mathtext.sf": _J["font"]})
    if look == "clean":
        rc.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": AXIS,
                   "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 2.5,
                   "ytick.major.size": 2.5, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                   "axes.axisbelow": True})
    plt.rcParams.update(rc)
    return _J


def figsize(width="single", height=None, aspect=0.62):
    """Figure size in inches. width: a preset of the current journal (narrow, single, onehalf, double) or mm.
    height: mm, or None for width * aspect."""
    w = _J["widths"][width] if isinstance(width, str) else float(width)
    h = w * aspect if height is None else float(height)
    return (w * MM, h * MM)


def sym(data, q=0.995, mask=None):
    """vmin/vmax symmetric about zero for a signed map: ax.pcolormesh(..., cmap=CMAP['signed'], **sym(Ez))."""
    d = np.abs(np.asarray(data, dtype=float))
    if mask is not None:
        d = d[np.asarray(mask, dtype=bool)]
    v = float(np.nanquantile(d, q))
    return dict(vmin=-v, vmax=v)


def panel_labels(axes, labels="abcdefghijklmnop", x=-0.14, y=1.02, size=None):
    """Panel letters in the journal's form (Springer: bold a, b; others: (a), (b)) at the top left of each axes."""
    axes = np.atleast_1d(axes).ravel()
    for ax, lab in zip(axes, labels):
        ax.text(x, y, _J["panel"].format(lab), transform=ax.transAxes, fontsize=size or _J["size"] + 2,
                fontweight="bold" if _J["panel_bold"] else "normal", color=INK, va="bottom", ha="left")


def check(fig, name="figure"):
    """List the ways the figure breaks the current journal's rules. Call after the figure is complete."""
    fig.canvas.draw()
    out = []
    W, H = (v * 25.4 for v in fig.get_size_inches())
    widths = _J["widths"]
    if not any(abs(W - w) <= 0.6 for w in widths.values()):
        out.append(f"width {W:.1f} mm is not a {_J['name']} width ({', '.join(f'{k} {v:g}' for k, v in widths.items())} mm)")
    if _J["max_height"] and H > _J["max_height"] + 0.5:
        out.append(f"height {H:.1f} mm is above the {_J['max_height']} mm limit")
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    if tb.x0 < -0.005 or tb.y0 < -0.005 or tb.x1 > W * MM + 0.005 or tb.y1 > H * MM + 0.005:
        out.append(f"content outside the canvas: {tb.x0 * 25.4:.1f}..{tb.x1 * 25.4:.1f} x {tb.y0 * 25.4:.1f}..{tb.y1 * 25.4:.1f} mm "
                   f"(canvas {W:.1f} x {H:.1f} mm)")
    small = {}
    for t in fig.findobj(Text):
        txt = t.get_text().strip()
        if t.get_visible() and txt and t.get_fontsize() < _J["min_size"] - 0.05:
            small.setdefault(round(t.get_fontsize(), 1), []).append(txt.replace("\n", " ")[:24])
    for fs in sorted(small):
        ex = sorted(set(small[fs]))
        out.append(f"{len(small[fs])} text item(s) at {fs:g} pt, below {_J['min_size']} pt: "
                   + ", ".join(repr(e) for e in ex[:4]) + (" ..." if len(ex) > 4 else ""))
    thin = [ln for ln in fig.findobj(Line2D)
            if ln.get_visible() and 0 < ln.get_linewidth() < 0.28 and ln.get_linestyle() not in ("None", "")]
    if thin:
        out.append(f"{len(thin)} line(s) thinner than 0.1 mm (0.28 pt), e.g. {thin[0].get_linewidth():g} pt")
    bad = sorted({m.get_cmap().name for m in fig.findobj(lambda a: isinstance(a, ScalarMappable))
                  if m.get_cmap().name.removesuffix("_r") in BANNED})
    if bad:
        out.append(f"rainbow-type colour map(s) {', '.join(bad)}: use CMAP['magnitude'] or CMAP['signed']")
    print(f"check {name}: " + ("OK" if not out else f"{len(out)} warning(s)"), flush=True)
    for o in out:
        print("   -", o, flush=True)
    return out


def save(fig, path, formats=("pdf", "png"), png_dpi=600, close=True, run_check=True):
    """Check the figure, then save it at its exact canvas size (no tight bbox) in each format."""
    path = Path(path)
    stem = path.with_suffix("") if path.suffix.lower() in (".pdf", ".png", ".eps", ".svg", ".tif", ".tiff") else path
    stem.parent.mkdir(parents=True, exist_ok=True)
    warnings = check(fig, stem.name) if run_check else []
    for ext in formats:
        fig.savefig(stem.with_suffix(f".{ext}"), **({"dpi": png_dpi} if ext in ("png", "tif", "tiff") else {}))
    if close:
        plt.close(fig)
    return warnings


def _demo(folder):
    """Self-test: a figure that should pass and one that should fail on purpose."""
    matplotlib.use("Agg")
    folder = Path(folder)
    x = np.linspace(-60, 60, 241)
    X, Y = np.meshgrid(x, x)
    R = np.hypot(X, Y)
    Ez = np.cos(2 * np.pi * R / 25 + np.arctan2(Y, X)) * np.exp(-R / 70)
    Ez[R > 52] = np.nan
    err = np.where(R > 52, np.nan, 0.02 + 0.2 * np.exp(-((X - 20) ** 2 + (Y + 10) ** 2) / 200))

    use("springer")
    fig, axs = plt.subplots(1, 3, figsize=figsize("double", 58), constrained_layout=True)
    for a, Z, cm, lab, kw in ((axs[0], Ez, CMAP["signed"], r"Re $E_z$ (a.u.)", sym(Ez)),
                              (axs[1], err, CMAP["magnitude_light"], r"$e_\mathrm{loc}$", dict(vmin=0))):
        im = a.pcolormesh(x, x, Z, cmap=cm, shading="gouraud", rasterized=True, **kw)
        a.set_aspect("equal"); a.axis("off")
        fig.colorbar(im, ax=a, shrink=0.8, label=lab)
    K = np.arange(1, 9)
    for i, name in enumerate(["AFNO", "Transolver", "U-NO", "FNO"]):
        axs[2].plot(K, 0.4 / K ** (0.5 + 0.15 * i), marker=MARKERS[i], label=name)
    axs[2].set_xlabel("solved antennas $K$"); axs[2].set_ylabel("field error $e_S$"); axs[2].legend()
    panel_labels(axs)
    good = save(fig, folder / "demo_ok", close=False)
    fig.savefig(folder / "demo_ok_preview.png", dpi=200); plt.close(fig)

    fig, a = plt.subplots(figsize=(100 * MM, 60 * MM))
    a.imshow(err, cmap="jet"); a.set_title("6 pt title", fontsize=6); a.plot([0, 100], [0, 100], lw=0.15)
    bad = save(fig, folder / "demo_bad")
    assert not good, good
    assert len(bad) == 4, bad                     # width, small text, thin line, jet
    print("self-test passed", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--demo":
        _demo(sys.argv[2])
    else:
        print(__doc__)
