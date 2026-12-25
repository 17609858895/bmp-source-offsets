"""Fig. 6 | In-house references as anchors for a compilation model (fully nested validation)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from fig_main import C, INK, MUTED, RES, box, compose, leg, sax, schematic_axes
import fig_data as F

COL = {"None": C["blue"], "Naive": C["purple"], "EB-offset": C["teal"], "HGP": C["red"]}
LAB = {"None": "No references", "Naive": "Raw mean offset", "EB-offset": "Shrunken offset", "HGP": "Hierarchical GP"}


def draw_a(fig, spec):
    ax = schematic_axes(fig, spec, xmax=144.0, ymax=24.0)  # drawn in millimetres
    arrow = lambda x: ax.add_patch(FancyArrowPatch((x, 14), (x + 5, 14), arrowstyle="-|>", mutation_scale=8, lw=1, color=INK, shrinkA=0, shrinkB=0))
    word = lambda x, y, s: ax.text(x, y, s, ha="center", va="center")
    box(ax, 0.6, 7.5, 28, 13, C["blue"], lw=0.8, r=1.2)
    word(14.6, 16.6, "Published model"); word(14.6, 11.4, r"$f(\mathbf{x})$, 58 sources"); arrow(30)
    for i, fc in enumerate([C["red"], "#FFFFFF", C["red"], "#FFFFFF", "#FFFFFF"]):
        x = 37 + 5.3 * i; box(ax, x, 8.5, 3.8, 8.2, fc, lw=0.8, r=0.7, z=3); box(ax, x + 1.1, 16.7, 1.6, 2.6, "#FFFFFF", lw=0.8, r=0.05, z=3)
    word(49.5, 3.2, r"$k$ in-house references"); arrow(64.5)
    box(ax, 71, 6.5, 46, 15, "#FFFFFF", lw=0.8, r=1.2)
    word(94, 17.4, r"$r_{ij} = u_j + v_j(\mathbf{x}_{ij}) + e_{ij}$"); word(94, 11.2, r"$u_j \sim N(0,\tau^2),\ v_j \sim GP(0, s^2 k_\ell)$")
    word(94, 3.2, "Offset and local misfit"); arrow(118.2)
    xs = np.linspace(124.5, 143.5, 60); w = lambda x: 1.5 * np.sin((x - 124.5) * 0.33)
    ax.fill_between(xs, 9.3 + w(xs), 18.7 + w(xs), color=C["red"], alpha=0.35, lw=0); ax.plot(xs, 14 + w(xs), color=INK, lw=1.1)
    ax.plot([129, 138], [14 + w(129) + 1.3, 14 + w(138) - 1.1], "o", ms=4.2, mfc=C["red"], mec=INK, mew=0.6)
    word(129.3, 3.2, "Prediction and interval")
    return [ax]


def draw_b(fig, spec):
    N = pd.read_csv(RES / "23_nested_summary.csv", keep_default_na=False); ax = fig.add_subplot(spec); hs = []
    for m, mk in [("None", "o"), ("Naive", "v"), ("EB-offset", "D"), ("HGP", "o")]:
        q = N[N.method == m].sort_values("k")
        if m in ("HGP", "Naive"):
            ax.fill_between(q.k, q.R2 - q.R2_sd, q.R2 + q.R2_sd, color=COL[m], alpha=0.22, lw=0)
        hs += ax.plot(q.k, q.R2, color=COL[m], lw=1.2, marker=mk, ms=3.6 if mk == "D" else 4.2, mec=INK, mew=0.6, label=LAB[m])
    ax.axhline(0, color=INK, lw=0.5, ls=":"); ax.set_xticks([1, 2, 3, 5, 8]); ax.set_ylim(-0.56, 0.42); ax.set_yticks([-0.4, -0.2, 0, 0.2, 0.4])
    sax(ax, xlabel="In-house references, k", ylabel="R$^2$, remaining records")
    leg(ax, hs, [h.get_label() for h in hs], loc="lower left", at=(0, 1), dy=2, handlelength=1.8)
    return [ax]


def draw_c(fig, spec):
    b = pd.read_csv(RES / "23b_nested_bootstrap.csv"); ax = fig.add_subplot(spec); y = 0; ticks, labs = [], []
    for k in [1, 2, 3, 5, 8]:
        for m in ["Naive", "EB-offset", "HGP"]:
            r = b[(b.k == k) & (b.comparison == f"{m} - None")].iloc[0]
            ax.plot([r.dR2_lo, r.dR2_hi], [y, y], color=COL[m], lw=1.5, solid_capstyle="round")
            ax.scatter(r.dR2, y, s=15, color=COL[m] if r.dR2_lo * r.dR2_hi > 0 else "white", ec=INK, lw=0.6, zorder=3)
            if m == "EB-offset":
                ticks.append(y); labs.append(f"{k} ({int(r.n_sources)})")
            y += 1
        y += 0.7
    ax.axvline(0, color=INK, lw=0.6, ls=":"); ax.set_yticks(ticks); ax.set_yticklabels(labs); ax.set_ylim(y - 0.6, -0.8)
    ax.set_xlim(-0.6, 0.24); ax.set_xticks([-0.6, -0.4, -0.2, 0, 0.2]); ax.set_xticklabels(["−0.6", "−0.4", "−0.2", "0", "0.2"])
    sax(ax, xlabel="ΔR$^2$ against no references", ylabel="k (sources)")
    leg(ax, [Line2D([], [], marker="o", ls="", mfc=MUTED, mec=INK, mew=0.6, ms=4), Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=0.6, ms=4)], ["Interval excludes 0", "Interval includes 0"],
        loc="lower left", at=(0, 1), dy=2, handletextpad=0.1)
    return [ax]


def draw_d(fig, spec):
    d = pd.read_csv(RES / "26_design_bootstrap.csv"); ax = fig.add_subplot(spec)
    r = d[d.strategy == "Random"].sort_values("k")
    ax.fill_between(r.k, 100 * r.lo, 100 * r.hi, color=C["blue"], alpha=0.3, lw=0); ax.plot(r.k, 100 * r.reduction, color=C["blue"], lw=1.3, marker="o", ms=4, mec=INK, mew=0.6)
    hs = [Line2D([], [], color=C["blue"], lw=1.3, marker="o", mec=INK, mew=0.6, ms=4)]; ls = ["Random"]
    for s, lab, col, mk in [("Representative (k-medoids)", "Representative", C["yellow"], "s"), ("HGP-information", "Most informative", C["mauve"], "D"),
                            ("Coverage (k-center)", "Widest coverage", C["purple"], "^")]:
        q = d[d.strategy == s].sort_values("k"); ax.plot(q.k, 100 * q.reduction, color=col, lw=1, ls="--", zorder=2)
        sig = (q.hi < 0).values; o = dict(s=14, ec=INK, lw=0.6, marker=mk, zorder=3)
        ax.scatter(q.k[sig], 100 * q.reduction[sig], color=col, **o); ax.scatter(q.k[~sig], 100 * q.reduction[~sig], color="white", **o)
        hs.append(Line2D([], [], color=col, lw=1, ls="--", marker=mk, mec=INK, mew=0.6, ms=3.8)); ls.append(lab)
    ax.axhline(0, color=INK, lw=0.5, ls=":"); ax.set_xticks(range(1, 9)); ax.set_ylim(-20, 21); ax.set_yticks([-20, -10, 0, 10, 20])
    sax(ax, xlabel="In-house references, k", ylabel="Reduction in MAE (%)")
    leg(ax, hs, ls, loc="lower left", at=(0, 1), dy=2, handlelength=2.0)
    return [ax]


def draw_e(fig, spec):
    e = F.coverage_ecdf_bands(); ax = fig.add_subplot(spec); hs = []
    for rule, col in [("Records exchangeable", C["blue"]), ("Sources exchangeable", C["red"])]:
        q = e[e.rule == rule]; ax.fill_between(q.x * 100, q.lo * 100, q.hi * 100, step="post", color=col, alpha=0.28, lw=0)
        hs += ax.step(q.x * 100, q.ecdf * 100, where="post", color=col, lw=1.4, label=rule)
    ax.axvline(90, color=INK, lw=0.7, ls="--"); ax.set_xlim(0, 100); ax.set_ylim(0, 101); ax.set_xticks([0, 20, 40, 60, 80, 100]); ax.set_yticks([0, 25, 50, 75, 100])
    sax(ax, xlabel="Coverage achieved within a source (%)", ylabel="Cumulative share of sources (%)")
    leg(ax, hs, [h.get_label() for h in hs], dx=2, dy=-0.5, handlelength=1.5)
    return [ax]


def draw_f(fig, spec):
    n = pd.read_csv(RES / "27_intervals.csv"); ax = fig.add_subplot(spec); nest = n[n.model == "Average of three, nested"]; base = nest[nest.references == 0].iloc[0]; rec = n[(n.model == "Average of three") & (n.rule == "Records exchangeable")].iloc[0]
    for m, rule, mk in [("EB-offset", "Shrunken offset", "D"), ("HGP", "Hierarchical GP", "o")]:
        q = nest[nest.rule == rule].sort_values("references"); xs = [base.mean_width] + q.mean_width.tolist(); ys = [base.row_coverage * 100] + (q.row_coverage * 100).tolist()
        ax.plot(xs, ys, color=COL[m], lw=1.1, zorder=1); ax.scatter(xs[1:], ys[1:], s=18 if mk == "D" else 24, color=COL[m], ec=INK, lw=0.6, marker=mk, zorder=3)
        for k, x, yv in zip(q.references, xs[1:], ys[1:]):
            if m == "HGP":
                ax.annotate(f"{int(k)}", (x, yv), xytext=({1: 1, 3: 2, 5: -2}[int(k)], -12), textcoords="offset points", ha="center")
    ax.scatter(base.mean_width, base.row_coverage * 100, s=24, color=C["blue"], ec=INK, lw=0.6, zorder=3); ax.text(455, base.row_coverage * 100 + 0.8, "Sources exchangeable, k = 0", ha="right", va="bottom")
    ax.scatter(rec.mean_width, rec.row_coverage * 100, s=22, color=C["yellow"], ec=INK, lw=0.6, marker="s", zorder=3); ax.annotate("Records exchangeable,\nk = 0", (rec.mean_width, rec.row_coverage * 100), xytext=(6, 4), textcoords="offset points", va="top", linespacing=1.1)
    ax.axhline(90, color=INK, lw=0.7, ls="--"); ax.set_xlim(255, 455); ax.set_ylim(76, 97); ax.set_xticks([260, 300, 340, 380, 420]); ax.set_yticks([80, 85, 90, 95])
    sax(ax, xlabel="Mean width of 90% interval (mL g$^{-1}$ VS)", ylabel="Records covered (%)")
    leg(ax, [Line2D([], [], color=COL["HGP"], marker="o", mec=INK, mew=0.6, ms=4.2, lw=1.1), Line2D([], [], color=COL["EB-offset"], marker="D", mec=INK, mew=0.6, ms=3.6, lw=1.1)],
        ["Hierarchical GP, k = 1, 3, 5", "Shrunken offset, k = 1, 3, 5"], loc="lower right", dy=1, handlelength=1.8)
    return [ax]


PANELS = {"a": (draw_a, (1, 3, 144, 24), (0.5, 0.5)), "b": (draw_b, (13, 48, 32, 43), (0.5, 31)), "c": (draw_c, (64, 48, 32, 43), (51, 31)), "d": (draw_d, (112, 48, 33, 43), (100, 31)),
          "e": (draw_e, (13, 106, 56, 43), (0.5, 103)), "f": (draw_f, (89, 106, 56, 43), (77, 103))}

if __name__ == "__main__":
    compose("Fig6_anchored_inference", 159, PANELS)
