"""Shared figure infrastructure for the BMP manuscript. Fig. S1-S10 use render() below; the layout of Fig. 1-7 is in fig_main.py.

- Style helpers and palettes are in ml_publication_style.py and scientific_palettes.py.
- Every panel is a function draw(fig, subplotspec) -> list[Axes]. The same function renders the panel in the
  combined figure and, independently, on its own canvas for `subfigures/` (no cropping).
- Palette: `nature_new` (low-saturation categorical palette).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).parent))
from ml_publication_style import configure_publication_style, style_axis, numeric_ticks  # noqa: E402
from scientific_palettes import get_palette, STYLE_COLORS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
CACHE = RES / "fig_cache"
CACHE.mkdir(parents=True, exist_ok=True)

PALETTE_NAME = "nature_new"
_P = get_palette(PALETTE_NAME)  # DF9E9B, 99BADF, D8E7CA, 99CDCE, 999ACD, FFD0E9, F6D58B, C7A3CC
C = {"red": _P[0], "blue": _P[1], "green": _P[2], "teal": _P[3], "purple": _P[4], "pink": _P[5],
     "yellow": _P[6], "mauve": _P[7]}
INK, MUTED, LIGHT = STYLE_COLORS["ink"], STYLE_COLORS["muted"], STYLE_COLORS["light"]

# --- semantic role maps (shared by all figures) ---
FAMILY_COL = {"agroindustrial_lignocellulosic": C["teal"], "OFMSW_food": C["red"], "other": C["blue"],
              "manure": C["yellow"], "fish": C["purple"], "sludge": C["mauve"]}
FAMILY_LAB = {"agroindustrial_lignocellulosic": "Lignocellulosic", "OFMSW_food": "Food/OFMSW", "other": "Other",
              "manure": "Manure", "fish": "Fish", "sludge": "Sludge"}
GROUP_COL = {"Solids": C["yellow"], "Elemental": C["blue"], "Fibre": C["teal"], "Proximate": C["red"],
             "Protocol": C["mauve"], "Theoretical": C["purple"]}
ROLE = {"baseline": C["blue"], "ours": C["red"], "eb": C["teal"], "naive": C["purple"], "affine": C["yellow"],
        "random": C["blue"], "loso": C["red"]}


def cmap_from(c1, c2="#FFFFFF", name="seq"):
    return LinearSegmentedColormap.from_list(name, [c2, c1])


def diverging_cmap():
    return LinearSegmentedColormap.from_list("div", [C["blue"], "#FFFFFF", C["red"]])


def setup():
    configure_publication_style()
    plt.rcParams.update({"axes.titlesize": 13, "legend.fontsize": 11.5, "font.size": 12, "axes.unicode_minus": True, "pdf.fonttype": 42})


def sax(ax, xlabel=None, ylabel=None, tick=11, label=13):
    style_axis(ax, xlabel, ylabel, tick_size=tick, label_size=label)


def add_letters(fig, drawn, rows, cols=None, size=20, pad=0.010, dy=0.004):
    """Lower-case panel letters: one height per row and one left edge per group of vertically stacked panels."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
    ext = {}
    for L, axes in drawn.items():
        bb = [a.get_tightbbox(r) for a in axes if a.get_visible()]
        x0, y1 = inv.transform((min(b.x0 for b in bb), max(b.y1 for b in bb)))
        ext[L] = (x0, y1)
    cols = cols or [[row[0] for row in rows]]
    left = {L: min(ext[k][0] for k in c) for c in cols for L in c}
    for row in rows:
        y = max(ext[L][1] for L in row)
        for L in row:
            x = left.get(L, ext[L][0])
            fig.text(x - pad, y + dy, L, fontsize=size, fontweight="bold", ha="right", va="bottom", color=INK)


def render(stem, figsize, layout, panels, rows=None, cols=None, letters=True, dpi=600):
    """layout: callable(fig) -> dict letter->SubplotSpec; panels: dict letter->(draw_fn, standalone_size)."""
    import os
    setup()
    dpi = int(os.environ.get("FIG_DPI", dpi)); full = dpi >= 300
    folder = FIG / stem
    sub = folder / "subfigures"
    sub.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=figsize)
    specs = layout(fig)
    drawn = {L: fn(fig, specs[L]) for L, (fn, _) in panels.items()}
    if letters:
        add_letters(fig, drawn, rows or [list(panels)], cols)
    fig.savefig(folder / f"{stem}.png", dpi=dpi, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    fig.savefig(folder / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06, facecolor="white", metadata={"Creator": None, "Producer": None})
    plt.close(fig)
    if full:
        for L, (fn, size) in panels.items():
            f2 = plt.figure(figsize=size)
            fn(f2, f2.add_gridspec(1, 1, left=0.12, right=0.97, bottom=0.12, top=0.95)[0])
            f2.savefig(sub / f"{stem}_{L}.png", dpi=dpi, bbox_inches="tight", facecolor="white")
            f2.savefig(sub / f"{stem}_{L}.pdf", bbox_inches="tight", facecolor="white", metadata={"Creator": None, "Producer": None})
            plt.close(f2)
        (sub / "README.md").write_text("# Subfigures\n\nEach panel is drawn on its own canvas by the function used for the combined figure.\n\n"
                                       + "\n".join(f"- {L}: `{stem}_{L}.png`, `{stem}_{L}.pdf`" for L in panels) + "\n", encoding="utf-8")
    print("saved", stem)


def note(ax, text, loc="tl", size=10.5, **kw):
    x, ha = (0.03, "left") if loc[1] == "l" else (0.97, "right")
    y, va = (0.97, "top") if loc[0] == "t" else (0.04, "bottom")
    ax.text(kw.pop("x", x), kw.pop("y", y), text, transform=ax.transAxes, ha=ha, va=va, fontsize=size, fontweight="bold", color=INK, zorder=6,
            bbox=dict(fc="white", ec=MUTED, alpha=0.93, boxstyle="round,pad=0.28", lw=0.9))


# ---------------- small drawing utilities for schematic ribbons ----------------
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon, FancyArrowPatch  # noqa: E402


def box(ax, x, y, w, h, fc, ec=INK, lw=1.4, r=0.02, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))


def arrow(ax, x0, y0, x1, y1, color=INK, lw=2.0, ms=18):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color, zorder=3))


def doc_icon(ax, x, y, w, h, fc="#FFFFFF", lines=4):
    fold = 0.28 * w
    ax.add_patch(Polygon([[x, y], [x + w, y], [x + w, y + h - fold], [x + w - fold, y + h], [x, y + h]],
                         closed=True, fc=fc, ec=INK, lw=1.3, zorder=3))
    ax.add_patch(Polygon([[x + w - fold, y + h], [x + w - fold, y + h - fold], [x + w, y + h - fold]],
                         closed=True, fc=LIGHT, ec=INK, lw=1.1, zorder=4))
    for i in range(lines):
        yy = y + h * (0.72 - 0.15 * i)
        ax.plot([x + 0.15 * w, x + 0.8 * w], [yy, yy], color=MUTED, lw=1.1, zorder=4)


def table_icon(ax, x, y, w, h, rows=6, cols=5, colors=None):
    for i in range(rows):
        for j in range(cols):
            fc = colors[i % len(colors)] if colors is not None else "#FFFFFF"
            ax.add_patch(Rectangle((x + j * w / cols, y + (rows - 1 - i) * h / rows), w / cols, h / rows,
                                   fc=fc, ec=INK, lw=0.8, zorder=3))


def bottle_icon(ax, x, y, w, h, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, 0.78 * h, boxstyle="round,pad=0,rounding_size=0.012", fc=fc, ec=INK, lw=1.3, zorder=3))
    ax.add_patch(Rectangle((x + 0.3 * w, y + 0.78 * h), 0.4 * w, 0.22 * h, fc="#FFFFFF", ec=INK, lw=1.2, zorder=3))


def schematic_axes(fig, spec, xmax=10.0, ymax=2.0):
    """Equal-aspect drawing canvas (data units) so icons keep their shape in combined and standalone renders."""
    ax = fig.add_subplot(spec)
    ax.set_xlim(0, xmax); ax.set_ylim(0, ymax); ax.set_aspect("equal", adjustable="box", anchor="C"); ax.axis("off")
    return ax
