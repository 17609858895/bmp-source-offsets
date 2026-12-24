"""Fig. 2 | How far models trained on the compiled literature travel."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from fig_common import C, INK, MUTED, RES, diverging_cmap, note, render, sax

LEVELS = [("Random rows", "Random\nsplit"), ("Leave-one-source-out", "Unseen\nsource"), ("Leave-one-family-out", "Unseen\nfamily"),
          ("Secondary -> primary", "Data\nsets →\narticles"), ("Primary -> secondary", "Articles\n→ data\nsets"),
          ("LLM-extracted -> mapped", "LLM →\nmapped"), ("Mapped -> LLM-extracted", "Mapped\n→ LLM")]
NAMES = {"RandomForest": "Random forest", "ExtraTrees": "Extra trees", "BayesianRidge": "Bayesian ridge", "KernelRidge": "Kernel ridge",
         "DecisionTree": "Decision tree", "ElasticNet": "Elastic net", "GPR": "Gaussian process", "SVR": "Support vector", "KNN": "k-nearest",
         "PLS": "Partial least sq.", "HistGB": "Hist. boosting", "GBDT": "Gradient boosting", "MLP": "Neural network", "Mean": "Global mean"}


def m2(v, d=2):
    return f"{v:.{d}f}".replace("-", "−")


def draw_a(fig, spec):
    b = pd.read_csv(RES / "01_benchmark_metrics.csv")
    P = b.pivot(index="model", columns="protocol", values="R2").sort_values("loso")
    ax = fig.add_subplot(spec); y = np.arange(len(P)); Q = P.drop("Mean")
    rk_r, rk_l = Q["random10"].rank(ascending=False), Q["loso"].rank(ascending=False)
    for i, (_, row) in enumerate(P.iterrows()):
        ax.plot([row.random10, row.loso], [i, i], color=MUTED, lw=1.6, zorder=1)
    ax.scatter(P.random10, y, s=60, color=C["blue"], ec=INK, lw=0.9, zorder=3)
    ax.scatter(P.loso, y, s=60, color=C["red"], ec=INK, lw=0.9, zorder=3)
    ax.plot([0, 0], [-0.8, len(P) - 0.5], color=INK, lw=1.0, ls=":")
    for i, m in enumerate(P.index):
        if m != "Mean":
            ax.text(0.80, i, f"{int(rk_r[m])} → {int(rk_l[m])}", va="center", ha="right", fontsize=10.5)
    ax.text(0.80, len(P) - 0.2, "Rank", va="bottom", ha="right", fontsize=10.5, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels([NAMES.get(m, m) for m in P.index])
    ax.set_xlim(-0.32, 0.82); ax.set_ylim(-0.7, len(P) + 0.9); ax.set_xticks([-0.2, 0, 0.2, 0.4, 0.6])
    sax(ax, xlabel="R$^2$")
    ax.legend([Line2D([], [], marker="o", ls="", mfc=C[c], mec=INK, ms=8) for c in ("red", "blue")], ["Unseen source", "Random split"], loc="upper left",
              bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=10.5, frameon=False, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.0)
    return [ax]


def draw_b(fig, spec):
    r = pd.read_csv(RES / "13_transfer_ladder.csv")
    models = [("Avg3", "Three-model average"), ("LightGBM", "LightGBM"), ("ExtraTrees", "Extra trees"), ("ElasticNet", "Elastic net"),
              ("Family mean", "Family mean"), ("Mean", "Global mean")]
    M = r.pivot(index="model", columns="level", values="R2").loc[[m for m, _ in models], [l for l, _ in LEVELS]]
    inner = spec.subgridspec(1, 2, width_ratios=[24, 0.8], wspace=0.05)
    ax = fig.add_subplot(inner[0]); cax = fig.add_subplot(inner[1])
    im = ax.imshow(M.values, cmap=diverging_cmap(), vmin=-0.6, vmax=0.6, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]; v = 0.0 if abs(v) < 0.005 else v
            ax.text(j, i, m2(v), ha="center", va="center", fontsize=11, fontweight="bold", color=INK)
    ax.set_xticks(range(len(LEVELS))); ax.set_xticklabels([l for _, l in LEVELS])
    ax.set_yticks(range(len(models))); ax.set_yticklabels([l for _, l in models])
    sax(ax, tick=10.5)
    for s_ in ["left", "bottom"]:
        ax.spines[s_].set_visible(False)
    cb = fig.colorbar(im, cax=cax, extend="both"); cb.set_label("R$^2$", fontsize=12, fontweight="bold")
    cb.set_ticks([-0.6, -0.3, 0, 0.3, 0.6]); cb.ax.tick_params(labelsize=10); cb.outline.set_linewidth(0.8)
    return [ax, cax]


def draw_c(fig, spec):
    d = pd.read_csv(RES / "26_curve.csv"); ax = fig.add_subplot(spec)
    for m, lab, col, mk in [("ElasticNet", "Elastic net", C["teal"], "v"), ("LightGBM", "LightGBM", C["blue"], "^"),
                            ("ExtraTrees", "Extra trees", C["yellow"], "s"), ("Average of three", "Three-model average", C["red"], "o")]:
        q = d[(d.model == m) & (d.n_train_sources >= (20 if m == "ElasticNet" else 10))].groupby("n_train_sources").MAE
        md, lo, hi = q.median(), q.quantile(0.25), q.quantile(0.75)
        if m == "Average of three":
            ax.fill_between(md.index, lo, hi, color=col, alpha=0.3, lw=0)
        ax.plot(md.index, md, color=col, lw=2.1, marker=mk, ms=7, mec=INK, mew=0.9, label=lab)
    ax.set_xticks([10, 20, 30, 40, 53]); ax.set_xlim(7, 56); ax.set_ylim(78, 122); ax.set_yticks([80, 90, 100, 110, 120])
    sax(ax, xlabel="Training sources", ylabel="MAE, unseen (mL g$^{-1}$ VS)")
    ax.legend(loc="upper right", fontsize=10, frameon=False, handlelength=1.5, borderaxespad=0.1)
    return [ax]


def draw_d(fig, spec):
    t = pd.read_csv(RES / "26_combo_triples.csv").R2; s = pd.read_csv(RES / "26_combo_summary.csv").set_index("combination").R2
    b = pd.read_csv(RES / "01_benchmark_metrics.csv"); best = b[b.protocol == "loso"].R2.max()
    nest = pd.read_csv(RES / "07_stacking_metrics.csv").set_index("model").R2["Stack-NNLS"]
    ax = fig.add_subplot(spec)
    n, bins, patches = ax.hist(t, bins=np.arange(-0.14, 0.23, 0.01), color=C["blue"], ec=INK, lw=0.5)
    top = 238; ax.set_ylim(0, top); ax.set_yticks([0, 50, 100, 150])
    for v, lab, col, yv in [(best, "Best single", C["yellow"], 128), (s["All learners"], "Mean of 21", C["teal"], 146), (nest, "Nested stack", C["purple"], None),
                            (s["ElasticNet+ExtraTrees+LightGBM"], "Three-model average", C["red"], 164)]:
        ax.plot([v, v], [0, 158], color=col, lw=2.6, zorder=3)
    ax.set_xlim(0, 0.235); ax.set_xticks([0, 0.05, 0.1, 0.15, 0.2])
    sax(ax, xlabel="R$^2$, unseen source", ylabel="Three-model averages")
    ax.legend([Line2D([], [], color=C[c], lw=3) for c in ("yellow", "teal", "purple", "red")],
              [f"Best single {best:.2f}", f"Mean of 21 {s['All learners']:.2f}", f"Nested stack {nest:.2f}", f"Three-model average {s['ElasticNet+ExtraTrees+LightGBM']:.2f}"],
              loc="upper left", fontsize=10, frameon=False, handlelength=1.2, borderaxespad=0.1)
    return [ax]


PRETTY = {"lignin_pct": "Lignin", "hc_atomic": "H/C", "duration_d": "Duration", "vs_ts": "VS/TS", "isr_vs": "ISR",
          "n_reported": "No. of variables", "temperature_c": "Temperature", "ts_pct": "TS", "lignocellulose_sum": "Lignocellulose",
          "inoculum_category_wwtp_sludge": "Sludge inoculum"}


def draw_e(fig, spec):
    imp = pd.read_csv(RES / "12B_pooled_shap_importance.csv", index_col=0).iloc[:, 0].head(10)[::-1]
    art = [n.startswith("missingindicator_") or n == "n_reported" for n in imp.index]
    names = [PRETTY.get(n.replace("missingindicator_", ""), n) + (" reported?" if n.startswith("missing") else "") for n in imp.index]
    ax = fig.add_subplot(spec)
    for i, (v, a) in enumerate(zip(imp.values, art)):
        ax.barh(i, v, color=C["purple"] if a else C["blue"], ec=INK, lw=0.8, height=0.7)
    ax.set_yticks(range(len(imp))); ax.set_yticklabels(names); ax.set_xticks([0, 0.05, 0.1]); ax.set_xlim(0, 0.14)
    sax(ax, xlabel="Mean |SHAP| (ln BMP)", tick=10.5)
    ax.legend([Patch(fc=C["blue"], ec=INK), Patch(fc=C["purple"], ec=INK)], ["Reported value", "Reporting pattern"], loc="lower right",
              fontsize=10.5, frameon=False, handlelength=1.1, borderaxespad=0.1)
    return [ax]


def layout(fig):
    gs = fig.add_gridspec(2, 1, height_ratios=[5.4, 3.5], hspace=0.27)
    top = gs[0].subgridspec(1, 2, width_ratios=[1, 1.28], wspace=0.42)
    bot = gs[1].subgridspec(1, 3, width_ratios=[1, 0.95, 0.82], wspace=0.58)
    return {"a": top[0], "b": top[1], "c": bot[0], "d": bot[1], "e": bot[2]}


if __name__ == "__main__":
    render("Fig2_transfer", (12.6, 10.4), layout,
           {"a": (draw_a, (5.6, 6.4)), "b": (draw_b, (7.4, 4.8)), "c": (draw_c, (4.8, 4.2)), "d": (draw_d, (4.8, 4.2)), "e": (draw_e, (4.8, 4.2))},
           rows=[["a", "b"], ["c", "d", "e"]])
