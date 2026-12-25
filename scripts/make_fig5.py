"""Fig. 5 | Effect of pretreatment from pooled and from within-source comparisons."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch
from matplotlib.path import Path

from fig_main import C, INK, MUTED, RES, box, compose, leg, sax, schematic_axes
import fig_data as F

E04 = pd.read_csv(RES / "04_pretreatment_effects.csv"); RAW = pd.read_csv(RES / "27_recover.csv").set_index("item").loc["Pretreated vs untreated, %, raw"]
T = pd.read_csv(RES / "26_pretreatment_t_intervals.csv")
SHAP = pd.read_csv(RES / "12B_pretreatment_shap.csv")
JK = pd.read_csv(RES / "18_dml_jackknife.csv")
PL = (np.exp(pd.read_csv(RES / "18_dml_placebo.csv").placebo_theta) - 1) * 100


def pct(v):
    return f"{v:+.0f}%".replace("-", "−")


def draw_a(fig, spec):
    ax = schematic_axes(fig, spec, xmax=132.0, ymax=40.0)  # drawn in millimetres
    for x, y, lab, col in [(66, 36, "Source", "purple"), (18, 20, "Substrate", "teal"), (66, 20, "Pretreatment", "red"), (114, 20, "Test conditions", "yellow"), (66, 4, "BMP", "blue")]:
        box(ax, x - 13, y - 3.6, 26, 7.2, C[col], lw=0.8, r=1.6, z=3); ax.text(x, y - 0.1, lab, ha="center", va="center", zorder=4)

    def edge(p, q, col=INK, ls="-", lw=0.9, **kw):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=lw, shrinkA=0, shrinkB=0, color=col, ls=ls, zorder=2, **kw))
    for p, q in [((52.5, 33.8), (24, 24.2)), ((66, 32), (66, 24.2)), ((79.5, 33.8), (108, 24.2))]:  # influence of the source
        edge(p, q, col=MUTED, ls="--")
    ax.add_patch(FancyArrowPatch(path=Path([(79.5, 32.9), (97, 29), (97, 9), (79.9, 5.6)], [Path.MOVETO] + [Path.CURVE4] * 3), arrowstyle="-|>", mutation_scale=8, lw=0.9, color=MUTED, ls="--", zorder=2))
    edge((31.5, 20), (52.3, 20)); edge((24, 16), (52.2, 5.4)); edge((108, 16), (79.9, 3.2)); edge((66, 16), (66, 8.2), col=C["red"], lw=2.2)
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
            y += 0.0 if i == 0 else 0.95
            ax.text(-58, y - 0.88, grp, va="center", ha="left", bbox=dict(fc="white", ec="none", pad=0.4), zorder=4)
        if np.isfinite(lo):
            ax.plot([lo, min(hi, xmax)], [y, y], color=col, lw=1.6, solid_capstyle="butt" if hi > xmax else "round")
            if hi > xmax:
                ax.annotate("", (xmax + 6, y), (xmax - 2, y), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, mutation_scale=8, shrinkA=0, shrinkB=0))
        ax.scatter(v, y, s=22, color=col, ec=INK, lw=0.6, zorder=3, marker="o" if np.isfinite(lo) else "D")
        ax.text(166, y, pct(v), va="center", ha="right"); ticks.append(y); labs.append(lab); y += 1
    ax.axvline(0, color=INK, lw=0.6, ls=":"); ax.set_yticks(ticks); ax.set_yticklabels(labs); ax.set_ylim(y - 0.4, -1.4)
    ax.set_xlim(-60, 166); ax.set_xticks([-50, 0, 50, 100]); sax(ax, xlabel="Change in BMP with pretreatment (%)")
    return [ax]


def draw_c(fig, spec):
    obs = T[(T.analysis == "learner") & (T.label == "LightGBM")].effect_pct.iat[0]; ax = fig.add_subplot(spec)
    ax.hist(PL, bins=np.arange(-18, 24, 2), color=C["blue"], ec=INK, lw=0.4); ax.plot([obs, obs], [0, 40], color=C["red"], lw=1.8)
    ax.scatter(JK.effect_pct, np.full(len(JK), 2.2), marker="|", s=60, color=C["teal"], lw=1.3, zorder=4)
    ax.set_xlim(-22, 42); ax.set_xticks([-20, 0, 20, 40]); ax.set_ylim(0, 49); ax.set_yticks([0, 10, 20, 30, 40])
    sax(ax, xlabel="Estimated change (%)", ylabel="Permutations")
    leg(ax, [Patch(fc=C["blue"], ec=INK, lw=0.5), Line2D([], [], color=C["red"], lw=1.8), Line2D([], [], marker="|", ls="", mec=C["teal"], ms=6.5, mew=1.4)],
        ["Permuted labels", "Estimate", "One source left out"], dx=1, dy=1)
    return [ax]


def draw_d(fig, spec):
    q = T[T.analysis == "cross-fit seed"].sort_values("effect_pct").reset_index(drop=True); ax = fig.add_subplot(spec)
    for i, r in q.iterrows():
        sig = r.lo_t > 0
        ax.plot([r.lo_t, r.hi_t], [i, i], color=C["red"], lw=1.4, solid_capstyle="round", alpha=1 if sig else 0.5)
        ax.scatter(r.effect_pct, i, s=17, color=C["red"] if sig else "white", ec=INK, lw=0.6, zorder=3)
    ax.plot([0, 0], [-0.6, 9.8], color=INK, lw=0.6, ls=":"); ax.plot([q.effect_pct.median()] * 2, [-0.6, 9.8], color=MUTED, lw=0.8, ls="--")
    ax.set_yticks([0, 3, 6, 9]); ax.set_yticklabels(["1", "4", "7", "10"]); ax.set_ylim(-0.6, 9.8); ax.set_xlim(-18, 70); ax.set_xticks([0, 20, 40, 60])
    sax(ax, xlabel="Estimated change (%)", ylabel="Data split (ranked)")
    leg(ax, [Line2D([], [], marker="o", ls="", mfc=C["red"], mec=INK, mew=0.6, ms=4), Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=0.6, ms=4)],
        ["Interval above 0", "Interval includes 0"], loc="lower left", at=(0, 1), dy=1.8, ncol=2, handletextpad=0.1)
    return [ax]


def draw_e(fig, spec):
    p = F.paired_pretreatment(); pal = [C["teal"], C["red"], C["purple"], C["yellow"]]; ax = fig.add_subplot(spec); hs = []
    for i, s in enumerate(p.source.unique()):
        for _, r in p[p.source == s].iterrows():
            ax.plot([0, 1], [r.untreated, r.treated], color=pal[i], lw=1.2, marker="o", ms=4, mec=INK, mew=0.5)
        hs.append(Line2D([], [], color=pal[i], marker="o", mec=INK, mew=0.5, lw=1.2, ms=4))
    p.to_csv(RES / "fig_cache" / "paired_pretreatment_fig5e.csv", index=False)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Untreated", "Pretreated"]); ax.set_xlim(-0.18, 1.18); ax.set_ylim(100, 480); ax.set_yticks([100, 200, 300, 400])
    sax(ax, ylabel="Measured BMP (mL g$^{-1}$ VS)")
    leg(ax, hs, [f"Source {i + 1}" for i in range(len(hs))], loc="lower left", at=(0, 1), dx=-8, dy=1.8, ncol=4, handlelength=1.1, columnspacing=0.7, handletextpad=0.25)
    return [ax]


PANELS = {"a": (draw_a, (7, 1, 132, 40), (0.5, 0.5)), "b": (draw_b, (31, 46, 60, 55), (0.5, 44)), "c": (draw_c, (107, 46, 38, 55), (96, 44)),
          "d": (draw_d, (13, 121, 55, 36), (0.5, 113)), "e": (draw_e, (87, 121, 58, 36), (75, 113))}

if __name__ == "__main__":
    compose("Fig5_pretreatment", 166, PANELS)
