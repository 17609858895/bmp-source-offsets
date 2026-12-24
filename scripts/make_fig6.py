"""Fig. 6 | In-house references as anchors for a compilation model (fully nested validation)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from fig_common import C, INK, MUTED, RES, arrow, bottle_icon, box, render, sax, schematic_axes
import fig_data as F

COL = {"None": C["blue"], "Naive": C["purple"], "EB-offset": C["teal"], "HGP": C["red"]}
LAB = {"None": "No references", "Naive": "Raw mean offset", "EB-offset": "Shrunken offset", "HGP": "Hierarchical GP"}


def draw_a(fig, spec):
    ax = schematic_axes(fig, spec, xmax=15.0, ymax=2.35)
    box(ax, 0.05, 0.78, 2.9, 1.2, C["blue"], r=0.08)
    ax.text(1.5, 1.56, "Published model", ha="center", va="center", fontsize=11.5, fontweight="bold")
    ax.text(1.5, 1.14, r"$f(\mathbf{x})$, 58 sources", ha="center", va="center", fontsize=11.5); arrow(ax, 3.02, 1.38, 3.72, 1.38)
    for i, fc in enumerate([C["red"], "#FFFFFF", C["red"], "#FFFFFF", "#FFFFFF"]):
        bottle_icon(ax, 3.88 + 0.52 * i, 0.88, 0.38, 0.95, fc)
    ax.text(5.1, 0.42, r"$k$ in-house references", ha="center", va="center", fontsize=11.5); arrow(ax, 6.5, 1.38, 7.2, 1.38)
    box(ax, 7.28, 0.62, 3.9, 1.52, "#FFFFFF", r=0.08)
    ax.text(9.23, 1.76, r"$r_{ij} = u_j + v_j(\mathbf{x}_{ij}) + e_{ij}$", ha="center", va="center", fontsize=13)
    ax.text(9.23, 1.12, r"$u_j \sim N(0,\tau^2),\ v_j \sim GP(0, s^2 k_\ell)$", ha="center", va="center", fontsize=11.5)
    ax.text(9.23, 0.30, "Offset and local misfit", ha="center", va="center", fontsize=11.5); arrow(ax, 11.26, 1.38, 11.96, 1.38)
    xs = np.linspace(12.1, 14.95, 40); w = lambda x: 0.15 * np.sin((x - 12.1) * 2.1)
    ax.fill_between(xs, 0.88 + w(xs), 1.88 + w(xs), color=C["red"], alpha=0.35, lw=0); ax.plot(xs, 1.38 + w(xs), color=INK, lw=2)
    ax.plot([12.75, 14.1], [1.38 + w(12.75) + 0.12, 1.38 + w(14.1) - 0.1], "o", ms=8, mfc=C["red"], mec=INK)
    ax.text(13.52, 0.42, "Prediction and interval", ha="center", va="center", fontsize=11.5)
    return [ax]


def draw_b(fig, spec):
    N = pd.read_csv(RES / "23_nested_summary.csv", keep_default_na=False); ax = fig.add_subplot(spec)
    for m, mk in [("None", "o"), ("Naive", "v"), ("EB-offset", "D"), ("HGP", "o")]:
        q = N[N.method == m].sort_values("k")
        if m in ("HGP", "Naive"):
            ax.fill_between(q.k, q.R2 - q.R2_sd, q.R2 + q.R2_sd, color=COL[m], alpha=0.22, lw=0)
        ax.plot(q.k, q.R2, color=COL[m], lw=2.3, marker=mk, ms=7.5, mec=INK, mew=0.9, label=LAB[m])
    ax.axhline(0, color=INK, lw=0.8, ls=":"); ax.set_xticks([1, 2, 3, 5, 8]); ax.set_ylim(-0.56, 0.42); ax.set_yticks([-0.4, -0.2, 0, 0.2, 0.4])
    sax(ax, xlabel="In-house references, k", ylabel="R$^2$, remaining records")
    ax.legend(loc="lower right", fontsize=10.5, frameon=False, handlelength=1.5, borderaxespad=0.1)
    return [ax]


def draw_c(fig, spec):
    b = pd.read_csv(RES / "23b_nested_bootstrap.csv"); ax = fig.add_subplot(spec); y = 0; ticks, labs = [], []
    for k in [1, 2, 3, 5, 8]:
        for m in ["Naive", "EB-offset", "HGP"]:
            r = b[(b.k == k) & (b.comparison == f"{m} - None")].iloc[0]
            ax.plot([r.dR2_lo, r.dR2_hi], [y, y], color=COL[m], lw=2.8, solid_capstyle="round")
            ax.scatter(r.dR2, y, s=58, color=COL[m] if r.dR2_lo * r.dR2_hi > 0 else "white", ec=INK, lw=1, zorder=3)
            if m == "EB-offset":
                ticks.append(y); labs.append(f"{k} ({int(r.n_sources)})")
            y += 1
        y += 0.7
    ax.axvline(0, color=INK, lw=1, ls=":"); ax.set_yticks(ticks); ax.set_yticklabels(labs); ax.set_ylim(y - 0.4, -0.8)
    ax.set_xlim(-0.6, 0.24); ax.set_xticks([-0.6, -0.4, -0.2, 0, 0.2]); sax(ax, xlabel="ΔR$^2$ against no references", ylabel="k (sources)")
    ax.legend([Line2D([], [], marker="o", ls="", mfc=MUTED, mec=INK, ms=7), Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=7)], ["Interval excludes 0", "Interval includes 0"],
              loc="lower left", fontsize=10.5, frameon=False, handletextpad=0.2, borderaxespad=0.1)
    return [ax]


def draw_d(fig, spec):
    d = pd.read_csv(RES / "26_design_bootstrap.csv"); ax = fig.add_subplot(spec)
    r = d[d.strategy == "Random"].sort_values("k")
    ax.fill_between(r.k, 100 * r.lo, 100 * r.hi, color=C["blue"], alpha=0.3, lw=0); ax.plot(r.k, 100 * r.reduction, color=C["blue"], lw=2.4, marker="o", ms=7, mec=INK)
    hs = [Line2D([], [], color=C["blue"], lw=2.4, marker="o", mec=INK, ms=7)]; ls = ["Random"]
    for s, lab, col, mk in [("Representative (k-medoids)", "Representative", C["yellow"], "s"), ("HGP-information", "Most informative", C["mauve"], "D"),
                            ("Coverage (k-center)", "Widest coverage", C["purple"], "^")]:
        q = d[d.strategy == s].sort_values("k"); ax.plot(q.k, 100 * q.reduction, color=col, lw=1.9, ls="--", zorder=2)
        sig = (q.hi < 0).values
        ax.scatter(q.k[sig], 100 * q.reduction[sig], s=52, color=col, ec=INK, lw=1, marker=mk, zorder=3); ax.scatter(q.k[~sig], 100 * q.reduction[~sig], s=52, color="white", ec=INK, lw=1, marker=mk, zorder=3)
        hs.append(Line2D([], [], color=col, lw=1.9, ls="--", marker=mk, mec=INK, ms=7)); ls.append(lab)
    ax.axhline(0, color=INK, lw=0.9, ls=":"); ax.set_xticks(range(1, 9)); ax.set_ylim(-20, 33); ax.set_yticks([-20, -10, 0, 10, 20])
    sax(ax, xlabel="In-house references, k", ylabel="Reduction in MAE (%)")
    ax.legend(hs, ls, loc="upper left", fontsize=10.2, frameon=False, handlelength=1.7, ncol=2, columnspacing=0.7, handletextpad=0.4, borderaxespad=0.0)
    return [ax]


def draw_e(fig, spec):
    e = F.coverage_ecdf_bands(); ax = fig.add_subplot(spec)
    for rule, lab, col in [("Records exchangeable", "Records exchangeable", C["blue"]), ("Sources exchangeable", "Sources exchangeable", C["red"])]:
        q = e[e.rule == rule]; ax.fill_between(q.x * 100, q.lo * 100, q.hi * 100, step="post", color=col, alpha=0.28, lw=0)
        ax.step(q.x * 100, q.ecdf * 100, where="post", color=col, lw=2.6, label=lab)
    ax.axvline(90, color=INK, lw=1.2, ls="--"); ax.set_xlim(0, 100); ax.set_ylim(0, 101); ax.set_xticks([0, 20, 40, 60, 80, 100]); ax.set_yticks([0, 25, 50, 75, 100])
    sax(ax, xlabel="Coverage achieved within a source (%)", ylabel="Cumulative share of sources (%)")
    ax.legend(loc="upper left", fontsize=10.5, frameon=False, handlelength=1.5, borderaxespad=0.1)
    return [ax]


def draw_f(fig, spec):
    n = pd.read_csv(RES / "27_intervals.csv"); ax = fig.add_subplot(spec); nest = n[n.model == "Average of three, nested"]; base = nest[nest.references == 0].iloc[0]; rec = n[(n.model == "Average of three") & (n.rule == "Records exchangeable")].iloc[0]
    for m, rule, mk in [("EB-offset", "Shrunken offset", "D"), ("HGP", "Hierarchical GP", "o")]:
        q = nest[nest.rule == rule].sort_values("references"); xs = [base.mean_width] + q.mean_width.tolist(); ys = [base.row_coverage * 100] + (q.row_coverage * 100).tolist()
        ax.plot(xs, ys, color=COL[m], lw=2, zorder=1); ax.scatter(xs[1:], ys[1:], s=85, color=COL[m], ec=INK, lw=1, marker=mk, zorder=3)
        for k, x, yv in zip(q.references, xs[1:], ys[1:]):
            if m == "HGP":
                ax.annotate(f"{int(k)}", (x, yv), xytext=({1: 2, 3: 4, 5: -5}[int(k)], -20), textcoords="offset points", fontsize=10.5, ha="center")
    ax.scatter(base.mean_width, base.row_coverage * 100, s=85, color=C["blue"], ec=INK, lw=1, zorder=3); ax.annotate("Sources\nexchangeable, k = 0", (base.mean_width, base.row_coverage * 100), xytext=(6, -32), textcoords="offset points", fontsize=10.5, ha="center")
    ax.scatter(rec.mean_width, rec.row_coverage * 100, s=80, color=C["yellow"], ec=INK, lw=1, marker="s", zorder=3); ax.annotate("Records exchangeable,\nk = 0", (rec.mean_width, rec.row_coverage * 100), xytext=(10, -10), textcoords="offset points", fontsize=10.5)
    ax.axhline(90, color=INK, lw=1.1, ls="--"); ax.set_xlim(255, 455); ax.set_ylim(78, 97); ax.set_xticks([260, 300, 340, 380, 420]); ax.set_yticks([80, 85, 90, 95])
    sax(ax, xlabel="Mean width of 90% interval (mL g$^{-1}$ VS)", ylabel="Records covered (%)")
    ax.legend([Line2D([], [], color=COL["HGP"], marker="o", mec=INK, ms=7.5, lw=2), Line2D([], [], color=COL["EB-offset"], marker="D", mec=INK, ms=7, lw=2)],
              ["Hierarchical GP, k = 1, 3, 5", "Shrunken offset, k = 1, 3, 5"], loc="lower right", fontsize=10.5, frameon=False, handlelength=1.5, borderaxespad=0.1)
    return [ax]


def layout(fig):
    gs = fig.add_gridspec(2, 1, height_ratios=[1.5, 7.6], hspace=0.10); low = gs[1].subgridspec(2, 1, height_ratios=[3.5, 3.3], hspace=0.34)
    mid = low[0].subgridspec(1, 3, width_ratios=[1, 0.95, 1.1], wspace=0.34); bot = low[1].subgridspec(1, 2, width_ratios=[1, 1.1], wspace=0.22)
    return {"a": gs[0], "b": mid[0], "c": mid[1], "d": mid[2], "e": bot[0], "f": bot[1]}


if __name__ == "__main__":
    render("Fig6_anchored_inference", (12.6, 11.4), layout,
           {"a": (draw_a, (11, 1.9)), "b": (draw_b, (4.8, 4.4)), "c": (draw_c, (4.8, 4.6)), "d": (draw_d, (5.2, 4.4)), "e": (draw_e, (5.8, 4.2)), "f": (draw_f, (6.4, 4.2))},
           rows=[["a"], ["b", "c", "d"], ["e", "f"]])
