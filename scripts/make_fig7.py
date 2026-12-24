"""Fig. 7 | Inter-laboratory tests: predictions, offsets between laboratories and corrections."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde

from fig_common import C, INK, MUTED, RES, ROOT, note, render, sax

SUBS = [("CEL", "Cellulose", C["blue"]), ("SA", "Pig feed", C["yellow"]), ("SB", "Animal feed", C["teal"]), ("SC", "Lipid-rich\nfeed", C["red"]), ("SD", "Wheat straw", C["purple"])]
EXT = ROOT / "data" / "hafner" / "BMP-data" / "data" / "BMP.csv"
ALL = "All sources, milled coded as mechanical"
COLM = {"Own references, raw mean": C["purple"], "Own references, shrunken": C["red"], "Shared, other substrates": C["yellow"], "Median of other laboratories": C["teal"]}
LABM = {"Own references, raw mean": "In-house, raw mean offset", "Own references, shrunken": "In-house, shrunken offset", "Shared, other substrates": "Shared correction", "Median of other laboratories": "Median of other laboratories"}


def draw_a(fig, spec):
    b = pd.read_csv(EXT); d = b[b.BMP > 0].groupby(["test_id", "substrate"], as_index=False).BMP.mean()
    p = pd.read_csv(RES / "26_ext_substrates.csv"); p = p[p.training == ALL].set_index("substrate"); ax = fig.add_subplot(spec); rng = np.random.default_rng(2)
    for i, (s, _, col) in enumerate(SUBS):
        v = d[d.substrate == s].BMP.values; ys = np.linspace(v.min(), v.max(), 300); kd = gaussian_kde(v, bw_method=0.35)(ys); kd = kd / kd.max() * 0.34
        ax.fill_betweenx(ys, i - kd, i + kd, color=col, alpha=0.55, lw=0); ax.plot(i - kd, ys, color=INK, lw=0.8); ax.plot(i + kd, ys, color=INK, lw=0.8)
        ax.scatter(i + rng.uniform(-0.08, 0.08, len(v)), v, s=13, color=col, ec=INK, lw=0.35, zorder=2); ax.plot([i - 0.3, i + 0.3], [p.loc[s, "consensus_BMP"]] * 2, color=INK, lw=2.6, zorder=3)
        for m, mk, c2, sz in [("LightGBM", "^", C["blue"], 62), ("ExtraTrees", "s", C["yellow"], 50), ("ElasticNet", "v", C["teal"], 62), ("Average of three", "D", C["red"], 80)]:
            ax.scatter([i + 0.45], [p.loc[s, m]], marker=mk, s=sz, color=c2, ec=INK, lw=1, zorder=4)
    ax.set_xticks(range(5)); ax.set_xticklabels([l for _, l, _ in SUBS]); ax.set_xlim(-0.5, 4.65); ax.set_ylim(0, 800); ax.set_yticks([0, 200, 400, 600, 800])
    sax(ax, ylabel="BMP (mL CH$_4$ g$^{-1}$ VS)")
    ax.legend([Line2D([], [], color=INK, lw=2.6)] + [Line2D([], [], marker=m, ls="", mfc=C[c], mec=INK, ms=7.5) for m, c in [("D", "red"), ("^", "blue"), ("s", "yellow"), ("v", "teal")]],
              ["Laboratory median", "Three-model average", "LightGBM", "Extra trees", "Elastic net"], loc="upper left", ncol=2, fontsize=10.5, frameon=False, handlelength=1.4, columnspacing=1.0, borderaxespad=0.1)
    return [ax]


def draw_b(fig, spec):
    t = pd.read_csv(RES / "26_tau.csv").set_index("setting").loc["Stacked model, all sources"]; e = pd.read_csv(RES / "21_external_variance.csv").set_index("grouping"); ax = fig.add_subplot(spec)
    x = pd.read_csv(RES / "26_tau.csv").set_index("setting").loc["Stacked model, lowest source removed"]; o = pd.read_csv(RES / "28_offset.csv").set_index("set")
    rows = [("Compiled\nsources (59)", t.tau, t.lo, t.hi, C["red"]), ("Lowest source\nremoved (58)", x.tau, x.lo, x.hi, C["yellow"]), ("Own procedures\n(31)", *o.loc["Test 1, all laboratories", ["tau", "lo", "hi"]], C["teal"]),
            ("Two extremes\nremoved (29)", *o.loc["Test 1, without the two extreme laboratories", ["tau", "lo", "hi"]], C["purple"]), ("Common protocol\n(37)", *e.loc["lab_id", ["tau_log", "tau_lo95", "tau_hi95"]], C["blue"])]
    for i, (_, v, lo, hi, col) in enumerate(rows):
        ax.plot([lo, hi], [i, i], color=col, lw=4, solid_capstyle="round"); ax.scatter(v, i, s=115, color=col, ec=INK, lw=1.1, zorder=3); ax.text(v, i - 0.24, f"{v:.2f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.set_ylim(len(rows) - 0.5, -0.6); ax.set_xlim(0, 0.88); ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    sax(ax, xlabel="Offset between groups, τ (ln units)")
    return [ax]


def draw_c(fig, spec):
    b = pd.read_csv(RES / "27_shared.csv"); b = b[b.training == ALL]; ax = fig.add_subplot(spec); y = 0; ticks, labs = [], []
    for dkey, dlab in [("cellulose", "Cellulose"), ("random k=1", "One random"), ("random k=2", "Two random")]:
        y0 = y
        for m in LABM:
            r = b[(b.design == dkey) & (b.method == m)].iloc[0]
            ax.plot([r.lo_none, r.hi_none], [y, y], color=COLM[m], lw=3, solid_capstyle="round"); ax.scatter(r.d_none, y, s=70, color=COLM[m], ec=INK, lw=1, zorder=3); y += 1
        ticks.append(y0 + 1.5); labs.append(dlab); y += 0.8
    ax.axvline(0, color=INK, lw=1, ls=":"); ax.set_yticks(ticks); ax.set_yticklabels(labs); ax.set_ylim(y + 3.6, -0.7); ax.set_xlim(-68, 3); ax.set_xticks([-60, -40, -20, 0])
    sax(ax, xlabel="Change in MAE (mL g$^{-1}$ VS)")
    ks = list(LABM)
    ax.legend([Line2D([], [], color=COLM[m], lw=3, marker="o", mec=INK, ms=7.5) for m in ks], [LABM[m] for m in ks], loc="lower left", fontsize=10.5, frameon=False, handlelength=1.6, borderaxespad=0.1)
    return [ax]


def draw_d(fig, spec):
    o = pd.read_csv(RES / "26_ext_per_lab.csv", keep_default_na=False); o = o[(o.training == ALL) & (o.design == "random k=2")]
    q = o.groupby(["lab", "method"])[["sae", "n"]].sum(); q = (q.sae / q.n).unstack().sort_values("None"); ax = fig.add_subplot(spec)
    a, e = q["None"].values, q["EB, compilation priors"].values
    for i in range(len(q)):
        ax.plot([a[i], e[i]], [i, i], color=C["red"] if e[i] < a[i] else C["blue"], lw=1.8, zorder=1)
    ax.scatter(a, range(len(q)), s=36, color=C["blue"], ec=INK, lw=0.8, zorder=3); ax.scatter(e, range(len(q)), s=36, color=C["red"], ec=INK, lw=0.8, zorder=3)
    ax.set_yticks([0, 12, 24, 36]); ax.set_yticklabels(["1", "13", "25", "37"]); ax.set_xlim(0, max(a.max(), e.max()) * 1.05); ax.set_xticks([0, 50, 100, 150, 200])
    sax(ax, xlabel="Laboratory MAE (mL g$^{-1}$ VS)", ylabel="Laboratories (ranked)")
    note(ax, f"{(e < a).sum()} of {len(q)} improved", loc="br")
    ax.legend([Line2D([], [], marker="o", ls="", mfc=C[c], mec=INK, ms=7) for c in ("blue", "red")], ["No references", "Two in-house references"], loc="lower right", bbox_to_anchor=(1.0, 0.13), fontsize=10.5, frameon=False,
              handletextpad=0.2, borderaxespad=0.1)
    return [ax]


def layout(fig):
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 1.12], hspace=0.30)
    top = gs[0].subgridspec(1, 2, width_ratios=[1.55, 1], wspace=0.38); bot = gs[1].subgridspec(1, 2, width_ratios=[1.12, 1], wspace=0.22)
    return {"a": top[0], "b": top[1], "c": bot[0], "d": bot[1]}


if __name__ == "__main__":
    render("Fig7_external_test", (12.6, 9.6), layout,
           {"a": (draw_a, (7.6, 4.6)), "b": (draw_b, (5.4, 4.2)), "c": (draw_c, (6.6, 5.0)), "d": (draw_d, (6.0, 5.0))}, rows=[["a", "b"], ["c", "d"]])
