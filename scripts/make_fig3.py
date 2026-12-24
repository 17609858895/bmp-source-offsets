"""Fig. 3 | Size of the source offset and its share of the prediction error."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde

from fig_common import C, INK, MUTED, FAMILY_COL, FAMILY_LAB, RES, ROOT, cmap_from, note, render, sax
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
    ax.axvspan(-2 * te, 2 * te, color=C["teal"], alpha=0.28, lw=0, zorder=0); ax.axvspan(-te, te, color=C["teal"], alpha=0.45, lw=0, zorder=0)
    for i, r in d.iterrows():
        ax.plot([r.lo, r.hi], [i, i], color=FAMILY_COL[r.family], lw=1.9, zorder=2)
    ax.scatter(d.c, d.index, s=16 + 6 * np.sqrt(d.n), color=[FAMILY_COL[f] for f in d.family], ec=INK, lw=0.7, zorder=3)
    ax.axvline(0, color=INK, lw=1.0, ls=":")
    ax.set_xticks(np.log1p(np.array(PCT) / 100)); ax.set_xticklabels([(f"+{t}" if t > 0 else str(t).replace("-", "−")) for t in PCT])
    ax.set_xlim(np.log1p(-0.925), np.log1p(1.15)); ax.set_ylim(-1, len(d)); ax.set_yticks([0, 19, 39, 58]); ax.set_yticklabels(["1", "20", "40", "59"])
    sax(ax, xlabel="Source offset (% of predicted BMP)", ylabel="Sources, ranked by offset")
    note(ax, f"Compiled sources: τ = {TAU.tau_log_REML:.2f}\nCommon protocol: τ = {te:.2f}")
    hs = [Line2D([], [], marker="o", ls="", mfc=FAMILY_COL[k], mec=INK, ms=8) for k in FAMILY_COL] + [Patch(fc=C["teal"], alpha=0.45), Patch(fc=C["teal"], alpha=0.25)]
    ax.legend(hs, [FAMILY_LAB[k] for k in FAMILY_COL] + ["±1 τ, common protocol", "±2 τ, common protocol"], loc="upper left", bbox_to_anchor=(0.0, 0.86),
              fontsize=10.5, frameon=False, handletextpad=0.4, handlelength=1.2)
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
            ax.barh(i, v, left=left, color=c, ec=INK, lw=0.9, height=0.56); ax.text(left + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=11, fontweight="bold")
            left += v
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Compiled\nsources", "Common\nprotocol"]); ax.invert_yaxis(); ax.set_ylim(1.45, -0.95)
    ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100])
    sax(ax, xlabel="Share of ln BMP variance (%)")
    ax.legend([Patch(fc=C[c], ec=INK) for c in ("blue", "red", "teal")], ["Explained", "Offset", "Within source"], loc="upper center", ncol=3, fontsize=10.5,
              frameon=False, handlelength=1.1, columnspacing=1.0, borderaxespad=0.0)
    return [ax]


def draw_c(fig, spec):
    f = pd.read_csv(RES / "19_funnel.csv"); fam = OFF.set_index("source_id").family
    ax = fig.add_subplot(spec); mu = f.pooled_mu.iat[0]; pr = np.linspace(1.1, 40, 300)
    ax.fill_betweenx(pr, mu - 1.96 / pr, mu + 1.96 / pr, color=C["green"], alpha=0.65, lw=0)
    for s in (-1, 1):
        ax.plot(mu + s * 1.96 / pr, pr, color=MUTED, lw=1.2, ls="--")
    ax.axvline(mu, color=INK, lw=1.0, ls=":")
    ax.scatter(f["mean"], f.precision, s=46, color=[FAMILY_COL[fam.get(g, "other")] for g in f.g], ec=INK, lw=0.8, zorder=3)
    V = pd.read_csv(RES / "19_variance_budget.csv").iloc[1]; out = np.mean(np.abs(f["mean"] - mu) > 1.96 / f.precision)
    note(ax, f"I$^2$ = {V.I2:.2f}\n{out * 100:.0f}% outside the\n95% funnel", loc="tl")
    ax.set_xlim(-2.25, 1.05); ax.set_xticks([-2, -1, 0, 1]); ax.set_xticklabels(["−2", "−1", "0", "1"]); ax.set_ylim(0, 40); ax.set_yticks([0, 10, 20, 30, 40])
    sax(ax, xlabel="Source mean residual (ln units)", ylabel="Precision (1/SE)")
    return [ax]


def draw_d(fig, spec):
    y = DF[TARGET].values; p = pd.read_csv(RES / "16_avg3_loso_oof.csv").Avg3.values
    r = y - p; po = p + pd.Series(r).groupby(DF[GROUP].values).transform("mean").values
    inner = spec.subgridspec(1, 3, width_ratios=[1, 1, 1], wspace=0.30); out = []
    for k, (pp, lab, col) in enumerate([(p, "Unseen source", C["blue"]), (po, "Offsets removed", C["red"])]):
        ax = fig.add_subplot(inner[k])
        ax.hexbin(pp, y, gridsize=(26, 15), extent=(0, 700, 0, 1000), bins="log", mincnt=1, cmap=cmap_from(col, "#F7F9FC"), linewidths=0.3, edgecolors=INK)
        ax.plot([0, 700], [0, 700], ls="--", color=MUTED, lw=1.3); m = regression_metrics(y, pp)
        note(ax, f"{lab}\nR$^2$ = {m['R2']:.2f}, RMSE = {m['RMSE']:.0f}")
        ax.set_xlim(0, 700); ax.set_ylim(0, 1230); ax.set_xticks([0, 200, 400, 600]); ax.set_yticks([0, 250, 500, 750, 1000])
        sax(ax, xlabel="Predicted BMP (mL g$^{-1}$ VS)", ylabel="Measured BMP (mL g$^{-1}$ VS)" if k == 0 else None); out.append(ax)
    ax3 = fig.add_subplot(inner[2]); xs = np.linspace(-450, 550, 400)
    for pp, col in [(p, C["blue"]), (po, C["red"])]:
        kd = gaussian_kde(y - pp)(xs) * 1000; ax3.fill_between(xs, kd, color=col, alpha=0.5, lw=0); ax3.plot(xs, kd, color=INK, lw=1)
    ax3.axvline(0, color=INK, lw=1, ls=":"); ax3.set_xlim(-450, 550); ax3.set_xticks([-400, -200, 0, 200, 400]); ax3.set_ylim(0, 7); ax3.set_yticks([0, 2, 4, 6])
    sax(ax3, xlabel="Residual (mL g$^{-1}$ VS)", ylabel="Density (×10$^{-3}$)")
    ax3.legend([Patch(fc=C["blue"], alpha=0.7, ec=INK), Patch(fc=C["red"], alpha=0.7, ec=INK)], ["Unseen source", "Offsets removed"], loc="upper right", fontsize=10.5,
               frameon=False, handlelength=1.1, borderaxespad=0.1)
    return out + [ax3]


def layout(fig):
    gs = fig.add_gridspec(2, 1, height_ratios=[6.2, 3.1], hspace=0.24)
    top = gs[0].subgridspec(1, 2, width_ratios=[1.28, 1], wspace=0.33)
    r = top[1].subgridspec(2, 1, height_ratios=[1, 1.6], hspace=0.38)
    return {"a": top[0], "b": r[0], "c": r[1], "d": gs[1]}


if __name__ == "__main__":
    render("Fig3_source_offsets", (12.6, 11.0), layout,
           {"a": (draw_a, (6.6, 6.4)), "b": (draw_b, (5.6, 2.8)), "c": (draw_c, (5.4, 4.4)), "d": (draw_d, (12.0, 3.8))},
           rows=[["a", "b"], ["c"], ["d"]], cols=[["a", "d"], ["b", "c"]])
