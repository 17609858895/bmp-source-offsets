"""Fig. 5 | Effect of pretreatment from pooled and from within-source comparisons."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Patch

from fig_common import C, INK, MUTED, RES, note, render, sax, schematic_axes
import fig_data as F

E04 = pd.read_csv(RES / "04_pretreatment_effects.csv"); RAW = pd.read_csv(RES / "27_recover.csv").set_index("item").loc["Pretreated vs untreated, %, raw"]
T = pd.read_csv(RES / "26_pretreatment_t_intervals.csv")
SHAP = pd.read_csv(RES / "12B_pretreatment_shap.csv")
JK = pd.read_csv(RES / "18_dml_jackknife.csv")
PL = (np.exp(pd.read_csv(RES / "18_dml_placebo.csv").placebo_theta) - 1) * 100


def pct(v):
    return f"{v:+.0f}%".replace("-", "−")


def draw_a(fig, spec):
    ax = schematic_axes(fig, spec, xmax=7.0, ymax=7.4)
    N = {"S": (3.5, 6.3, "Source", C["purple"]), "X": (1.05, 3.9, "Substrate", C["teal"]), "T": (3.5, 3.9, "Pre-\ntreatment", C["red"]),
         "P": (5.95, 3.9, "Test\nconditions", C["yellow"]), "Y": (3.5, 1.3, "BMP", C["blue"])}

    def edge(a, b, col=INK, ls="-", lw=1.8, rad=0.0):
        (x0, y0, *_), (x1, y1, *_) = N[a], N[b]; v = np.array([x1 - x0, y1 - y0]); u = v / np.linalg.norm(v)
        ax.add_patch(FancyArrowPatch((x0 + 0.95 * u[0], y0 + 0.95 * u[1]), (x1 - 0.95 * u[0], y1 - 0.95 * u[1]), arrowstyle="-|>", mutation_scale=16, lw=lw,
                                     color=col, ls=ls, zorder=2, connectionstyle=f"arc3,rad={rad}"))
    for a, b in [("S", "X"), ("S", "T"), ("S", "P")]:
        edge(a, b, col=MUTED, ls="--", lw=1.6)
    for a, b in [("X", "T"), ("X", "Y"), ("P", "Y")]:
        edge(a, b)
    edge("T", "Y", col=C["red"], lw=3.2)
    ax.add_patch(FancyArrowPatch((3.5 + 0.95 * np.cos(np.radians(-70)), 6.3 + 0.95 * np.sin(np.radians(-70))), (3.5 + 0.95 * np.cos(np.radians(68)), 1.3 + 0.95 * np.sin(np.radians(68))),
                                 arrowstyle="-|>", mutation_scale=16, lw=1.6, color=MUTED, ls="--", zorder=2, connectionstyle="arc3,rad=-0.56"))
    for x, y, lab, col in N.values():
        ax.add_patch(Circle((x, y), 0.9, fc=col, ec=INK, lw=1.4, zorder=3))
        ax.text(x, y, lab, ha="center", va="center", fontsize=10.5, fontweight="bold", zorder=4, linespacing=1.0)
    return [ax]


def draw_b(fig, spec):
    g = lambda a, l: T[(T.analysis == a) & (T.label.str.startswith(l))].iloc[0]
    rows = [("Pooled", "Raw difference", RAW.value, RAW.lo, RAW.hi, C["blue"]), ("", "SHAP contribution", SHAP.implied_effect_pct.iat[0], np.nan, np.nan, C["blue"])]
    r = g("script 04", "pooled DML"); rows.append(("", "Pooled DML", r.effect_pct, r.lo_t, r.hi_t, C["blue"]))
    for i, (k, lab) in enumerate([("LightGBM", "DML, LightGBM"), ("RandomForest", "DML, random forest"), ("LassoCV", "DML, lasso"), ("Ridge", "DML, ridge")]):
        r = g("learner", k); rows.append(("Within source" if i == 0 else "", lab, r.effect_pct, r.lo_t, r.hi_t, C["red"]))
    r = g("script 04", "paired"); rows.append(("", "Paired substrates (4)", r.effect_pct, r.lo_t, r.hi_t, C["red"]))
    for i, (k, lab) in enumerate([("mechanical", "Mechanical (8)"), ("alkaline", "Alkaline (3)"), ("thermal/other", "Thermal or other (4)")]):
        r = g("pretreatment type", k); rows.append(("Within source, by type" if i == 0 else "", lab, r.effect_pct, r.lo_t, r.hi_t, C["teal"]))
    ax = fig.add_subplot(spec); y = 0; ticks, labs = [], []; xmax = 122
    for i, (grp, lab, v, lo, hi, col) in enumerate(rows):
        if grp:
            y += 0.0 if i == 0 else 0.85
            ax.text(-58, y - 0.78, grp, fontsize=11, fontweight="bold", va="center", ha="left", bbox=dict(fc="white", ec="none", pad=0.8), zorder=4)
        if np.isfinite(lo):
            ax.plot([lo, min(hi, xmax)], [y, y], color=col, lw=3, solid_capstyle="butt" if hi > xmax else "round")
            if hi > xmax:
                ax.annotate("", (xmax + 5, y), (xmax - 2, y), arrowprops=dict(arrowstyle="-|>", color=col, lw=3))
        ax.scatter(v, y, s=85, color=col, ec=INK, lw=1, zorder=3, marker="o" if np.isfinite(lo) else "D")
        ax.text(150, y, pct(v), va="center", ha="right", fontsize=10.5); ticks.append(y); labs.append(lab); y += 1
    ax.axvline(0, color=INK, lw=1, ls=":"); ax.set_yticks(ticks); ax.set_yticklabels(labs); ax.set_ylim(y - 0.3, -1.25)
    ax.set_xlim(-60, 151); ax.set_xticks([-50, 0, 50, 100]); sax(ax, xlabel="Change in BMP with pretreatment (%)")
    return [ax]


def draw_c(fig, spec):
    obs = T[(T.analysis == "learner") & (T.label == "LightGBM")].effect_pct.iat[0]; ax = fig.add_subplot(spec)
    ax.hist(PL, bins=np.arange(-18, 24, 2), color=C["blue"], ec=INK, lw=0.6); ax.axvline(obs, color=C["red"], lw=3)
    ax.scatter(JK.effect_pct, np.full(len(JK), 2.2), marker="|", s=230, color=C["teal"], lw=2.4, zorder=4)
    ax.set_xlim(-22, 42); ax.set_xticks([-20, 0, 20, 40]); ax.set_ylim(0, 52); ax.set_yticks([0, 10, 20, 30, 40])
    sax(ax, xlabel="Estimated change (%)", ylabel="Permutations")
    ax.legend([Patch(fc=C["blue"], ec=INK), Line2D([], [], color=C["red"], lw=3), Line2D([], [], marker="|", ls="", mec=C["teal"], ms=12, mew=2.4)],
              ["Permuted labels", "Estimate", "One source left out"], loc="upper left", fontsize=10.5, frameon=False, handlelength=1.1, borderaxespad=0.1)
    return [ax]


def draw_d(fig, spec):
    q = T[T.analysis == "cross-fit seed"].sort_values("effect_pct").reset_index(drop=True); ax = fig.add_subplot(spec)
    for i, r in q.iterrows():
        sig = r.lo_t > 0
        ax.plot([r.lo_t, r.hi_t], [i, i], color=C["red"], lw=2.6, solid_capstyle="round", alpha=1 if sig else 0.5)
        ax.scatter(r.effect_pct, i, s=62, color=C["red"] if sig else "white", ec=INK, lw=1, zorder=3)
    ax.plot([0, 0], [-0.6, 9.8], color=INK, lw=1, ls=":"); ax.plot([q.effect_pct.median()] * 2, [-0.6, 9.8], color=MUTED, lw=1.4, ls="--")
    ax.set_yticks([0, 3, 6, 9]); ax.set_yticklabels(["1", "4", "7", "10"]); ax.set_ylim(-0.6, 12.4); ax.set_xlim(-18, 70); ax.set_xticks([0, 20, 40, 60])
    sax(ax, xlabel="Estimated change (%)", ylabel="Data split (ranked)")
    ax.legend([Line2D([], [], marker="o", ls="", mfc=C["red"], mec=INK, ms=7.5), Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=7.5)],
              ["Interval above 0", "Interval includes 0"], loc="upper left", fontsize=10.5, frameon=False, handletextpad=0.2, borderaxespad=0.0)
    return [ax]


def draw_e(fig, spec):
    p = F.paired_pretreatment(); pal = [C["teal"], C["red"], C["purple"], C["yellow"]]; ax = fig.add_subplot(spec); hs = []
    for i, s in enumerate(p.source.unique()):
        for _, r in p[p.source == s].iterrows():
            ax.plot([0, 1], [r.untreated, r.treated], color=pal[i], lw=2.1, marker="o", ms=7, mec=INK, mew=0.8)
        hs.append(Line2D([], [], color=pal[i], marker="o", mec=INK, lw=2.1, ms=6.5))
    p.to_csv(RES / "fig_cache" / "paired_pretreatment_fig5e.csv", index=False)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Untreated", "Pretreated"]); ax.set_xlim(-0.22, 1.22); ax.set_ylim(100, 520); ax.set_yticks([100, 200, 300, 400, 500])
    sax(ax, ylabel="Measured BMP (mL g$^{-1}$ VS)")
    ax.legend(hs, [f"Source {i + 1}" for i in range(len(hs))], loc="upper left", ncol=2, fontsize=10.5, frameon=False, handlelength=1.4, columnspacing=0.8, borderaxespad=0.1)
    return [ax]


def layout(fig):
    gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 1], hspace=0.27)
    top = gs[0].subgridspec(1, 2, width_ratios=[1, 1.62], wspace=0.44); bot = gs[1].subgridspec(1, 3, width_ratios=[1, 1, 1], wspace=0.34)
    return {"a": top[0], "b": top[1], "c": bot[0], "d": bot[1], "e": bot[2]}


if __name__ == "__main__":
    render("Fig5_pretreatment", (12.6, 9.8), layout,
           {"a": (draw_a, (4.6, 4.8)), "b": (draw_b, (7.0, 5.2)), "c": (draw_c, (4.6, 4.0)), "d": (draw_d, (4.6, 4.0)), "e": (draw_e, (4.6, 4.0))},
           rows=[["a", "b"], ["c", "d", "e"]])
