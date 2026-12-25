"""Fig. 3 | Size of the source offset and its share of the prediction error."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde

from fig_main import C, FAMILY_COL, FAMILY_LAB, INK, MUTED, RES, ROOT, cmap_from, compose, leg, note, sax
from bmp_common import GROUP, TARGET, load_data, regression_metrics

DF = load_data()
OFF = pd.read_csv(RES / "15_study_offsets.csv")
TAU = pd.read_csv(RES / "15_tau_summary.csv").iloc[0]
EXT = pd.read_csv(RES / "21_external_variance.csv")
PCT = [-90, -75, -50, -25, 0, 50, 100]


def draw_a(fig, spec):
    ax = fig.add_subplot(spec)
    d = OFF.copy(); mu = TAU.mu_log
    d["c"] = mu + d.blup_log; d["lo"] = np.log1p(d.lo_pct / 100); d["hi"] = np.log1p(d.hi_pct / 100)
    d = d.sort_values("c").reset_index(drop=True)
    te = EXT.loc[EXT.grouping == "lab_id", "tau_log"].iat[0]
    ax.axhspan(-2 * te, 2 * te, color=C["teal"], alpha=0.28, lw=0, zorder=0); ax.axhspan(-te, te, color=C["teal"], alpha=0.45, lw=0, zorder=0)
    for i, r in d.iterrows():
        ax.plot([i, i], [r.lo, r.hi], color=FAMILY_COL[r.family], lw=1.2, zorder=2)
    ax.scatter(d.index, d.c, s=6 + 2.2 * np.sqrt(d.n), color=[FAMILY_COL[f] for f in d.family], ec=INK, lw=0.5, zorder=3)
    ax.axhline(0, color=INK, lw=0.6, ls=":")
    ax.set_yticks(np.log1p(np.array(PCT) / 100)); ax.set_yticklabels([(f"+{t}" if t > 0 else str(t).replace("-", "−")) for t in PCT])
    ax.set_ylim(np.log1p(-0.946), np.log1p(1.3)); ax.set_xlim(-1, len(d)); ax.set_xticks([0, 9, 19, 29, 39, 49, 58]); ax.set_xticklabels(["1", "10", "20", "30", "40", "50", "59"])
    sax(ax, xlabel="Sources, ranked by offset", ylabel="Source offset (% of predicted BMP)")
    note(ax, f"Compiled sources: τ = {TAU.tau_log_REML:.2f}\nCommon protocol: τ = {te:.2f}", dx=2)
    hs = [Line2D([], [], marker="o", ls="", mfc=FAMILY_COL[k], mec=INK, mew=0.5, ms=4.4) for k in FAMILY_COL] + [Patch(fc=C["teal"], alpha=0.6), Patch(fc=C["teal"], alpha=0.28)]
    leg(ax, hs, [FAMILY_LAB[k] for k in FAMILY_COL] + ["±1 τ, common protocol", "±2 τ, common protocol"], loc="lower right", dy=1, ncol=2, columnspacing=1.6)
    return [ax]


def budget(ly, pred_log, groups):
    """Record-level variance budget (ln scale). The between-source part is corrected for the sampling noise of each
    source mean (sigma^2/n_j), which is moved to the within-source part."""
    tot = np.var(ly); r = ly - pred_log
    g = pd.Series(r).groupby(np.asarray(groups)); gm = g.transform("mean").values; n = g.transform("size").values
    within = np.mean((r - gm) ** 2); s2 = within * len(r) / max(len(r) - g.ngroups, 1)
    between = max(np.mean(gm ** 2) - np.mean(s2 / n), 0); resid = np.mean(r ** 2)
    return {"explained": 1 - resid / tot, "between": between / tot, "within": (resid - between) / tot}


def budgets():
    ly = np.log(DF[TARGET].values)
    pa = np.log(np.clip(pd.read_csv(RES / "16_avg3_loso_oof.csv").Avg3.values, 20, None))
    b = pd.read_csv(ROOT / "data" / "hafner" / "BMP-data" / "data" / "BMP.csv")
    b = b[b.BMP > 0].groupby(["test_id", "substrate"], as_index=False).BMP.mean(); lx = np.log(b.BMP.values)
    sub = b.groupby("substrate").BMP.transform(lambda s: np.log(s).mean()).values
    out = {"Compiled sources": budget(ly, pa, DF[GROUP].values), "Harmonised laboratories": budget(lx, sub, b.test_id.values)}
    pd.DataFrame(out).T.to_csv(RES / "fig_cache" / "variance_budget_fig3b.csv")
    return out


def draw_b(fig, spec):
    B = budgets(); ax = fig.add_subplot(spec)
    for i, lab in enumerate(["Compiled sources", "Harmonised laboratories"]):
        left = 0
        for k, c in [("explained", C["blue"]), ("between", C["red"]), ("within", C["teal"])]:
            v = B[lab][k] * 100
            ax.barh(i, v, left=left, color=c, ec=INK, lw=0.5, height=0.5); ax.text(left + v / 2, i, f"{v:.0f}%", ha="center", va="center")
            left += v
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Compiled\nsources", "Common\nprotocol"]); ax.set_ylim(1.5, -0.5)
    ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100])
    sax(ax, xlabel="Share of ln BMP variance (%)")
    leg(ax, [Patch(fc=C[c], ec=INK, lw=0.5) for c in ("blue", "red", "teal")], ["Explained", "Offset", "Within source"], loc="lower left", at=(0, 1), dy=1.8, ncol=3)
    return [ax]


def draw_c(fig, spec):
    f = pd.read_csv(RES / "19_funnel.csv"); fam = OFF.set_index("source_id").family
    ax = fig.add_subplot(spec); mu = f.pooled_mu.iat[0]; pr = np.linspace(1.1, 40, 300)
    ax.fill_betweenx(pr, mu - 1.96 / pr, mu + 1.96 / pr, color=C["green"], alpha=0.65, lw=0)
    for s in (-1, 1):
        ax.plot(mu + s * 1.96 / pr, pr, color=MUTED, lw=0.7, ls="--")
    ax.axvline(mu, color=INK, lw=0.6, ls=":")
    ax.scatter(f["mean"], f.precision, s=14, color=[FAMILY_COL[fam.get(g, "other")] for g in f.g], ec=INK, lw=0.5, zorder=3)
    V = pd.read_csv(RES / "19_variance_budget.csv").iloc[1]; out = np.mean(np.abs(f["mean"] - mu) > 1.96 / f.precision)
    note(ax, f"I$^2$ = {V.I2:.2f}\n{out * 100:.0f}% outside the\n95% funnel", dx=2)
    ax.set_xlim(-3.5, 1.1); ax.set_xticks([-3, -2, -1, 0, 1]); ax.set_xticklabels(["−3", "−2", "−1", "0", "1"]); ax.set_ylim(0, 40); ax.set_yticks([0, 10, 20, 30, 40])
    sax(ax, xlabel="Source mean residual (ln units)", ylabel="Precision (1/SE)")
    return [ax]


def draw_d(fig, spec):
    y = DF[TARGET].values; p = pd.read_csv(RES / "16_avg3_loso_oof.csv").Avg3.values
    r = y - p; po = p + pd.Series(r).groupby(DF[GROUP].values).transform("mean").values
    inner = spec.subgridspec(1, 3, width_ratios=[1, 1, 1], wspace=0.36); out = []
    for k, (pp, lab, col) in enumerate([(p, "Unseen source", C["blue"]), (po, "Offsets removed", C["red"])]):
        ax = fig.add_subplot(inner[k])
        ax.hexbin(pp, y, gridsize=(24, 14), extent=(0, 700, 0, 1000), bins="log", mincnt=1, cmap=cmap_from(col, "#F7F9FC"), linewidths=0.15, edgecolors=INK)
        ax.plot([0, 700], [0, 700], ls="--", color=MUTED, lw=0.8); m = regression_metrics(y, pp)
        note(ax, f"{lab}\nR$^2$ = {m['R2']:.2f}, RMSE = {m['RMSE']:.0f}", dx=1.2, dy=0.5)
        ax.set_xlim(0, 700); ax.set_ylim(0, 1330); ax.set_xticks([0, 200, 400, 600]); ax.set_yticks([0, 250, 500, 750, 1000])
        sax(ax, xlabel="Predicted BMP (mL g$^{-1}$ VS)", ylabel="Measured BMP (mL g$^{-1}$ VS)" if k == 0 else None); ax.yaxis.label.set_y(0.40); out.append(ax)
    ax3 = fig.add_subplot(inner[2]); xs = np.linspace(-450, 550, 400)
    for pp, col in [(p, C["blue"]), (po, C["red"])]:
        kd = gaussian_kde(y - pp)(xs) * 1000; ax3.fill_between(xs, kd, color=col, alpha=0.5, lw=0); ax3.plot(xs, kd, color=INK, lw=0.6)
    ax3.plot([0, 0], [0, 6.2], color=INK, lw=0.6, ls=":"); ax3.set_xlim(-450, 550); ax3.set_xticks([-400, 0, 400]); ax3.set_xticklabels(["−400", "0", "400"]); ax3.set_ylim(0, 8.2); ax3.set_yticks([0, 2, 4, 6])
    sax(ax3, xlabel="Residual (mL g$^{-1}$ VS)", ylabel="Density (×10$^{-3}$)"); ax3.yaxis.label.set_y(0.40)
    leg(ax3, [Patch(fc=C["blue"], alpha=0.7, ec=INK, lw=0.5), Patch(fc=C["red"], alpha=0.7, ec=INK, lw=0.5)], ["Unseen source", "Offsets removed"], dx=1.2, dy=0.5)
    return out + [ax3]


PANELS = {"a": (draw_a, (14, 3, 131, 54), (0.5, 0.5)), "b": (draw_b, (17, 79, 51, 35), (0.5, 71)), "c": (draw_c, (86, 73, 59, 41), (75, 71)),
          "d": (draw_d, (14, 129, 131, 35), (0.5, 126.5))}

if __name__ == "__main__":
    compose("Fig3_source_offsets", 174, PANELS)
