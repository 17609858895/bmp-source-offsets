"""Fig. 7 | Inter-laboratory tests: predictions, offsets between laboratories and corrections."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

from fig_main import C, INK, RES, ROOT, compose, leg, note, sax

SUBS = [("CEL", "Cellulose", C["blue"]), ("SA", "Pig feed", C["yellow"]), ("SB", "Animal feed", C["teal"]), ("SC", "Lipid-rich feed", C["red"]), ("SD", "Wheat straw", C["purple"])]
EXT = ROOT / "data" / "hafner" / "BMP-data" / "data" / "BMP.csv"
ALL = "All sources, milled coded as mechanical"
COLM = {"Own references, raw mean": C["purple"], "Own references, shrunken": C["red"], "Shared, other substrates": C["yellow"], "Median of other laboratories": C["teal"]}
LABM = {"Own references, raw mean": "In-house, raw mean offset", "Own references, shrunken": "In-house, shrunken offset", "Shared, other substrates": "Shared correction", "Median of other laboratories": "Median of other laboratories"}


def draw_a(fig, spec):
    b = pd.read_csv(EXT); d = b[b.BMP > 0].groupby(["test_id", "substrate"], as_index=False).BMP.mean()
    p = pd.read_csv(RES / "26_ext_substrates.csv"); p = p[p.training == ALL].set_index("substrate"); ax = fig.add_subplot(spec); rng = np.random.default_rng(2)
    models = [("Average of three", "Three-model average", "D", "red", 17), ("LightGBM", "LightGBM", "^", "blue", 18), ("ExtraTrees", "Extra trees", "s", "yellow", 14), ("ElasticNet", "Elastic net", "v", "teal", 18)]
    for i, (s, _, col) in enumerate(SUBS):
        v = d[d.substrate == s].BMP.values; ys = np.linspace(v.min(), v.max(), 300); kd = gaussian_kde(v, bw_method=0.35)(ys); kd = kd / kd.max() * 0.34
        ax.fill_betweenx(ys, i - kd, i + kd, color=col, alpha=0.55, lw=0); ax.plot(i - kd, ys, color=INK, lw=0.5); ax.plot(i + kd, ys, color=INK, lw=0.5)
        ax.scatter(i + rng.uniform(-0.08, 0.08, len(v)), v, s=4.5, color=col, ec=INK, lw=0.25, zorder=2); ax.plot([i - 0.3, i + 0.3], [p.loc[s, "consensus_BMP"]] * 2, color=INK, lw=1.5, zorder=3)
        for k, (m, _, mk, c2, sz) in enumerate(models):
            ax.scatter([i + 0.41 + 0.055 * k], [p.loc[s, m]], marker=mk, s=sz, color=C[c2], ec=INK, lw=0.6, zorder=4)
    ax.set_xticks(range(5)); ax.set_xticklabels([l for _, l, _ in SUBS]); ax.set_xlim(-0.45, 4.68); ax.set_ylim(0, 760); ax.set_yticks([0, 200, 400, 600])
    sax(ax, ylabel="BMP (mL CH$_4$ g$^{-1}$ VS)")
    leg(ax, [Line2D([], [], color=INK, lw=1.5)] + [Line2D([], [], marker=mk, ls="", mfc=C[c], mec=INK, mew=0.6, ms=4) for _, _, mk, c, _ in models], ["Laboratory median"] + [l for _, l, *_ in models],
        loc="lower left", at=(0, 1), dy=1, ncol=5, handletextpad=0.3)
    return [ax]


def draw_b(fig, spec):
    t = pd.read_csv(RES / "26_tau.csv").set_index("setting").loc["Stacked model, all sources"]; e = pd.read_csv(RES / "21_external_variance.csv").set_index("grouping"); ax = fig.add_subplot(spec)
    x = pd.read_csv(RES / "26_tau.csv").set_index("setting").loc["Stacked model, lowest source removed"]; o = pd.read_csv(RES / "28_offset.csv").set_index("set")
    rows = [("Compiled\nsources (59)", t.tau, t.lo, t.hi, C["red"]), ("Lowest source\nremoved (58)", x.tau, x.lo, x.hi, C["yellow"]), ("Own procedures\n(31)", *o.loc["Test 1, all laboratories", ["tau", "lo", "hi"]], C["teal"]),
            ("Two extremes\nremoved (29)", *o.loc["Test 1, without the two extreme laboratories", ["tau", "lo", "hi"]], C["purple"]), ("Common protocol\n(37)", *e.loc["lab_id", ["tau_log", "tau_lo95", "tau_hi95"]], C["blue"])]
    for i, (_, v, lo, hi, col) in enumerate(rows):
        ax.plot([lo, hi], [i, i], color=col, lw=2.2, solid_capstyle="round"); ax.scatter(v, i, s=30, color=col, ec=INK, lw=0.7, zorder=3); ax.text(v, i - 0.17, f"{v:.2f}", ha="center", va="bottom")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], linespacing=1.05); ax.set_ylim(len(rows) - 0.5, -0.6); ax.set_xlim(0, 0.84); ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8]); ax.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8"])
    sax(ax, xlabel="Offset between groups, τ (ln units)")
    return [ax]


def draw_c(fig, spec):
    b = pd.read_csv(RES / "27_shared.csv"); b = b[b.training == ALL]; ax = fig.add_subplot(spec); y = 0; ticks, labs = [], []
    for dkey, dlab in [("cellulose", "Cellulose"), ("random k=1", "One\nrandom"), ("random k=2", "Two\nrandom")]:
        y0 = y
        for m in LABM:
            r = b[(b.design == dkey) & (b.method == m)].iloc[0]
            ax.plot([r.lo_none, r.hi_none], [y, y], color=COLM[m], lw=1.6, solid_capstyle="round"); ax.scatter(r.d_none, y, s=19, color=COLM[m], ec=INK, lw=0.6, zorder=3); y += 1
        ticks.append(y0 + 1.5); labs.append(dlab); y += 0.8
    ax.plot([0, 0], [-0.7, y - 0.8], color=INK, lw=0.6, ls=":"); ax.set_yticks(ticks); ax.set_yticklabels(labs, linespacing=1.05); ax.set_ylim(y + 4.4, -0.7); ax.set_xlim(-68, 3); ax.set_xticks([-60, -40, -20, 0])
    sax(ax, xlabel="Change in MAE (mL g$^{-1}$ VS)")
    leg(ax, [Line2D([], [], color=COLM[m], lw=1.6, marker="o", mec=INK, mew=0.6, ms=4) for m in LABM], [LABM[m] for m in LABM], loc="lower left", dx=2, dy=1, handlelength=1.8)
    return [ax]


def draw_d(fig, spec):
    o = pd.read_csv(RES / "26_ext_per_lab.csv", keep_default_na=False); o = o[(o.training == ALL) & (o.design == "random k=2")]
    q = o.groupby(["lab", "method"])[["sae", "n"]].sum(); q = (q.sae / q.n).unstack().sort_values("None"); ax = fig.add_subplot(spec)
    a, e = q["None"].values, q["EB, compilation priors"].values; xs = np.arange(len(q))
    for i in xs:
        ax.plot([i, i], [a[i], e[i]], color=C["red"] if e[i] < a[i] else C["blue"], lw=1.1, zorder=1)
    ax.scatter(xs, a, s=17, color=C["blue"], ec=INK, lw=0.6, zorder=3); ax.scatter(xs, e, s=17, color=C["red"], ec=INK, lw=0.6, zorder=3)
    ax.set_xticks([0, 9, 18, 27, 36]); ax.set_xticklabels(["1", "10", "19", "28", "37"]); ax.set_xlim(-1, len(q) - 0.2); ax.set_ylim(0, 215); ax.set_yticks([0, 50, 100, 150, 200])
    sax(ax, xlabel="Laboratories, ranked by MAE without references", ylabel="Laboratory MAE\n(mL g$^{-1}$ VS)")
    leg(ax, [Line2D([], [], marker="o", ls="", mfc=C[c], mec=INK, mew=0.6, ms=4) for c in ("blue", "red")], ["No references", "Two in-house references"], dx=2, dy=0.5, handletextpad=0.1)
    note(ax, f"{(e < a).sum()} of {len(q)} improved", dx=3, dy=-8.2)
    return [ax]


PANELS = {"a": (draw_a, (14, 7, 131, 43), (0.5, 0.5)), "b": (draw_b, (25, 62, 45, 52), (0.5, 59.5)), "c": (draw_c, (91, 62, 54, 52), (76, 59.5)), "d": (draw_d, (17, 129, 128, 33), (0.5, 126.5))}

if __name__ == "__main__":
    compose("Fig7_external_test", 172, PANELS)
