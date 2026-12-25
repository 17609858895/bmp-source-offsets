"""Layout and style of all figures (Fig. 1-7 and S1-S10).

The canvas has the width that the figures have in the manuscript (146 mm), so that every size below is the printed
size: 8 pt regular Arial for all text, 7 pt for numbers in matrices and 10 pt for the panel letters. Panels are placed
in millimetres from the upper left corner of the canvas. Each panel is a function draw(fig, subplotspec) -> list[Axes],
which is also used to draw the panel on its own canvas for `subfigures/`.
"""
from __future__ import annotations

import os
from itertools import combinations

import matplotlib.pyplot as plt
from matplotlib import _mathtext
from matplotlib.transforms import ScaledTranslation

from fig_common import (C, FAMILY_COL, FAMILY_LAB, FIG, GROUP_COL, INK, LIGHT, MUTED, RES, ROOT, box,  # noqa: F401
                        cmap_from, diverging_cmap, schematic_axes)

WIDTH, FS, FS_CELL, FS_LETTER, LW = 146.0, 8.0, 7.0, 10.0, 0.7


_mathtext.FontConstantsBase.sup1 = 0.45  # superscripts of Arial close to the letters


def setup():
    plt.rcParams.update({
        "font.family": "Arial", "font.size": FS, "font.weight": "normal", "axes.labelsize": FS, "axes.labelweight": "normal",
        "axes.titlesize": FS, "axes.titleweight": "normal", "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
        "axes.linewidth": LW, "xtick.major.width": LW, "ytick.major.width": LW, "xtick.major.size": 2.4, "ytick.major.size": 2.4,
        "xtick.major.pad": 2, "ytick.major.pad": 2, "legend.frameon": False, "axes.unicode_minus": True, "pdf.fonttype": 42, "hatch.linewidth": 0.5,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial", "mathtext.cal": "Arial"})


def sax(ax, xlabel=None, ylabel=None, pad=2.0):
    """Open axes with thin lines and regular 8 pt labels."""
    ax.grid(False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(LW); ax.spines[s].set_color(INK)
    ax.tick_params(axis="both", which="major", direction="out", length=2.4, width=LW, labelsize=FS, colors=INK, top=False, right=False)
    ax.tick_params(axis="both", which="minor", length=0)
    if xlabel is not None:
        ax.set_xlabel(xlabel, labelpad=pad)
    if ylabel is not None:
        ax.set_ylabel(ylabel, labelpad=pad)


def shifted(ax, dx=0.0, dy=0.0):
    """Axes coordinates moved by dx, dy millimetres."""
    return ax.transAxes + ScaledTranslation(dx / 25.4, dy / 25.4, ax.figure.dpi_scale_trans)


def leg(ax, handles, labels, loc="upper left", at=None, dx=0.0, dy=0.0, **kw):
    """Legend anchored at a corner of the axes (`at`, axes coordinates) and moved by dx, dy millimetres."""
    v, _, h = loc.partition(" ")
    at = at or ({"left": 0, "right": 1, "center": 0.5}[h], {"upper": 1, "lower": 0, "center": 0.5}[v])
    o = dict(handlelength=1.2, handletextpad=0.4, labelspacing=0.3, columnspacing=1.0, borderaxespad=0.0, borderpad=0.0)
    o.update(kw)
    return ax.legend(handles, labels, loc=loc, bbox_to_anchor=at, bbox_transform=shifted(ax, dx, dy), fontsize=FS, frameon=False, **o)


def note(ax, text, x=0.0, y=1.0, dx=1.0, dy=-0.5, ha="left", va="top", **kw):
    ax.text(x, y, text, transform=shifted(ax, dx, dy), ha=ha, va=va, fontsize=FS, linespacing=1.15, zorder=6, **kw)


def rect(fig, x, y, w, h):
    """Subplot specification for a rectangle given in millimetres from the upper left corner."""
    W, H = fig.get_size_inches() * 25.4
    return fig.add_gridspec(1, 1, left=x / W, right=(x + w) / W, top=1 - y / H, bottom=1 - (y + h) / H)[0]


def audit(fig, stem):
    """Report text outside the canvas, overlapping text and text on top of data symbols."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); W, H = fig.bbox.width, fig.bbox.height; T, D = [], []
    for t in fig.findobj(plt.Text):
        s = t.get_text().strip()
        if not s or not t.get_visible():
            continue
        ax = t.axes
        if ax is not None and not ax.get_visible():
            continue
        b = t.get_window_extent(r)
        if b.width > 0:
            T.append((s, b, t.get_rotation() % 90 != 0))
    for ax in fig.axes:
        for c in ax.collections:
            off = c.get_offsets()
            if len(off) and hasattr(c, "get_sizes") and len(c.get_sizes()):
                D += [tuple(p) for p in c.get_offset_transform().transform(off)]
    mm = lambda v: v / fig.dpi * 25.4; out = []
    for s, b, _ in T:
        if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > W + 0.5 or b.y1 > H + 0.5:
            out.append(f"outside canvas: {s!r} {mm(b.x0):.1f}-{mm(b.x1):.1f}, {mm(H - b.y1):.1f}-{mm(H - b.y0):.1f} mm")
        n = sum(b.x0 < x < b.x1 and b.y0 < y < b.y1 for x, y in D)
        if n:
            out.append(f"on {n} symbols: {s!r}")
    for (s, a, ra), (u, b, rb) in combinations(T, 2):
        if ra and rb:  # parallel slanted labels: the boxes overlap, the text does not
            continue
        w, h = min(a.x1, b.x1) - max(a.x0, b.x0), min(a.y1, b.y1) - max(a.y0, b.y0)
        if w > 0.6 and h > 0.6 and mm(w) > 0.15 and mm(h) > 0.45:
            out.append(f"overlap {mm(w):.1f} x {mm(h):.1f} mm: {s!r} / {u!r}")
    print(stem, "audit:", "clean" if not out else "\n  " + "\n  ".join(dict.fromkeys(out)))


def compose(stem, height, panels, dpi=600):
    """panels: letter -> (draw function, (x, y, w, h) of the axes, (x, y) of the letter), all in millimetres."""
    setup(); dpi = int(os.environ.get("FIG_DPI", dpi)); full = dpi >= 300
    folder = FIG / stem; sub = folder / "subfigures"; sub.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(WIDTH / 25.4, height / 25.4))
    for L, (fn, (x, y, w, h), (lx, ly)) in panels.items():
        fn(fig, rect(fig, x, y, w, h))
        fig.text(lx / WIDTH, 1 - ly / height, L, fontsize=FS_LETTER, ha="left", va="top", color=INK)
    audit(fig, stem); meta = {"Creator": None, "Producer": None}
    fig.savefig(folder / f"{stem}.png", dpi=dpi, facecolor="white"); fig.savefig(folder / f"{stem}.pdf", facecolor="white", metadata=meta); plt.close(fig)
    if full:
        for L, (fn, (x, y, w, h), _) in panels.items():
            f2 = plt.figure(figsize=((w + 90) / 25.4, (h + 70) / 25.4)); fn(f2, rect(f2, 50, 30, w, h))
            for ext, kw in (("png", {"dpi": dpi}), ("pdf", {"metadata": meta})):
                f2.savefig(sub / f"{stem}_{L}.{ext}", bbox_inches="tight", pad_inches=0.04, facecolor="white", **kw)
            plt.close(f2)
        (sub / "README.md").write_text("# Subfigures\n\nEach panel is drawn on its own canvas by the function used for the combined figure.\n\n"
                                       + "\n".join(f"- {L}: `{stem}_{L}.png`, `{stem}_{L}.pdf`" for L in panels) + "\n", encoding="utf-8")
    print("saved", stem, f"{WIDTH:.0f} x {height:.0f} mm")
