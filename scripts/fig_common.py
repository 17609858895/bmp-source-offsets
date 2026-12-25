"""Colours, paths and small drawing helpers shared by all figures; the layout and the text style are in fig_main.py.

Palette: `nature_new` (low-saturation categorical palette, scientific_palettes.py).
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


# ---------------- small drawing utilities for schematic ribbons ----------------
from matplotlib.patches import FancyBboxPatch  # noqa: E402


def box(ax, x, y, w, h, fc, ec=INK, lw=1.4, r=0.02, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))


def schematic_axes(fig, spec, xmax=10.0, ymax=2.0):
    """Equal-aspect drawing canvas (data units) so icons keep their shape in combined and standalone renders."""
    ax = fig.add_subplot(spec)
    ax.set_xlim(0, xmax); ax.set_ylim(0, ymax); ax.set_aspect("equal", adjustable="box", anchor="C"); ax.axis("off")
    return ax
