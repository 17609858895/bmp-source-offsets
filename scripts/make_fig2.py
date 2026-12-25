"""Fig. 2 | How far models trained on the compiled literature travel."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from fig_main import C, INK, MUTED, RES, compose, diverging_cmap, leg, sax

LEVELS = [("Random rows", "Random\nsplit"), ("Leave-one-source-out", "Unseen\nsource"), ("Leave-one-family-out", "Unseen\nfamily"),
          ("Secondary -> primary", "Data sets →\narticles"), ("Primary -> secondary", "Articles →\ndata sets"),
          ("LLM-extracted -> mapped", "LLM →\nmapped"), ("Mapped -> LLM-extracted", "Mapped →\nLLM")]
NAMES = {"RandomForest": "Random forest", "ExtraTrees": "Extra trees", "BayesianRidge": "Bayesian ridge", "KernelRidge": "Kernel ridge",
         "DecisionTree": "Decision tree", "ElasticNet": "Elastic net", "GPR": "Gaussian process", "SVR": "Support vector", "KNN": "k-nearest",
         "PLS": "Partial least sq.", "HistGB": "Hist. boosting", "GBDT": "Gradient boosting", "MLP": "Neural network", "Mean": "Global mean"}


def m2(v, d=2):
    return f"{v:.{d}f}".replace("-", "−")


def draw_a(fig, spec):
    b = pd.read_csv(RES / "01_benchmark_metrics.csv")
    P = b.pivot(index="model", columns="protocol", values="R2").sort_values("loso", ascending=False); Q = P.drop("Mean")
    rk_r, rk_l = Q["random10"].rank(ascending=False), Q["loso"].rank(ascending=False)
    inner = spec.subgridspec(1, 2, wspace=0.86); out = []; half = (len(P) + 1) // 2
    for k, S in enumerate([P.iloc[:half], P.iloc[half:]]):
        ax = fig.add_subplot(inner[k]); y = np.arange(len(S))
        for i, (_, row) in enumerate(S.iterrows()):
            ax.plot([row.random10, row.loso], [i, i], color=MUTED, lw=0.9, zorder=1)
        ax.scatter(S.random10, y, s=19, color=C["blue"], ec=INK, lw=0.6, zorder=3)
        ax.scatter(S.loso, y, s=19, color=C["red"], ec=INK, lw=0.6, zorder=3)
        ax.axvline(0, color=INK, lw=0.6, ls=":", zorder=0)
        for i, m in enumerate(S.index):
            if m != "Mean":
                ax.text(0.92, i, f"{int(rk_r[m])} → {int(rk_l[m])}", va="center", ha="right")
        ax.text(0.92, -0.75, "Rank", va="bottom", ha="right")
        ax.set_yticks(y); ax.set_yticklabels([NAMES.get(m, m) for m in S.index])
        ax.set_xlim(-0.36, 0.92); ax.set_ylim(half - 0.4, -0.6); ax.set_xticks([-0.2, 0, 0.2, 0.4, 0.6])
        sax(ax, xlabel="R$^2$"); out.append(ax)
    leg(out[0], [Line2D([], [], marker="o", ls="", mfc=C[c], mec=INK, mew=0.6, ms=4.4) for c in ("red", "blue")], ["Unseen source", "Random split"],
        loc="lower left", at=(0, 1), dx=-20, dy=1.6, ncol=2, handletextpad=0.1)
    return out


def draw_b(fig, spec):
    r = pd.read_csv(RES / "13_transfer_ladder.csv")
    models = [("Avg3", "Three-model average"), ("LightGBM", "LightGBM"), ("ExtraTrees", "Extra trees"), ("ElasticNet", "Elastic net"),
              ("Family mean", "Family mean"), ("Mean", "Global mean")]
    M = r.pivot(index="model", columns="level", values="R2").loc[[m for m, _ in models], [l for l, _ in LEVELS]]
    inner = spec.subgridspec(1, 2, width_ratios=[105, 1.8], wspace=0.03)
    ax = fig.add_subplot(inner[0]); cax = fig.add_subplot(inner[1])
    im = ax.imshow(M.values, cmap=diverging_cmap(), vmin=-0.6, vmax=0.6, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]; v = 0.0 if abs(v) < 0.005 else v
            ax.text(j, i, m2(v), ha="center", va="center", color=INK)
    sax(ax); ax.set_xticks(range(len(LEVELS))); ax.set_xticklabels([l for _, l in LEVELS], linespacing=1.05)
    ax.set_yticks(range(len(models))); ax.set_yticklabels([l for _, l in models])
    for s_ in ["left", "bottom"]:
        ax.spines[s_].set_visible(False)
    cb = fig.colorbar(im, cax=cax, extend="both"); cax.set_title("R$^2$", pad=3)
    cb.set_ticks([-0.6, 0, 0.6]); cb.set_ticklabels(["−0.6", "0", "0.6"]); cb.ax.tick_params(length=1.6, width=0.5); cb.outline.set_linewidth(0.5)
    return [ax, cax]


def draw_c(fig, spec):
    d = pd.read_csv(RES / "26_curve.csv"); ax = fig.add_subplot(spec); hs = {}
    for m, lab, col, mk in [("ElasticNet", "Elastic net", C["teal"], "v"), ("LightGBM", "LightGBM", C["blue"], "^"),
                            ("ExtraTrees", "Extra trees", C["yellow"], "s"), ("Average of three", "Three-model\naverage", C["red"], "o")]:
        q = d[(d.model == m) & (d.n_train_sources >= (20 if m == "ElasticNet" else 10))].groupby("n_train_sources").MAE
        md, lo, hi = q.median(), q.quantile(0.25), q.quantile(0.75)
        if m == "Average of three":
            ax.fill_between(md.index, lo, hi, color=col, alpha=0.3, lw=0)
        hs[lab], = ax.plot(md.index, md, color=col, lw=1.2, marker=mk, ms=4, mec=INK, mew=0.6)
    ax.set_xticks([10, 20, 30, 40, 53]); ax.set_xlim(7, 56); ax.set_ylim(78, 126); ax.set_yticks([80, 90, 100, 110, 120])
    sax(ax, xlabel="Training sources", ylabel="MAE, unseen (mL g$^{-1}$ VS)")
    leg(ax, list(hs.values()), list(hs), loc="upper right", dy=1.5, handlelength=1.6)
    return [ax]


def draw_d(fig, spec):
    t = pd.read_csv(RES / "26_combo_triples.csv").R2; s = pd.read_csv(RES / "26_combo_summary.csv").set_index("combination").R2
    b = pd.read_csv(RES / "01_benchmark_metrics.csv"); best = b[b.protocol == "loso"].R2.max()
    nest = pd.read_csv(RES / "07_stacking_metrics.csv").set_index("model").R2["Stack-NNLS"]
    ax = fig.add_subplot(spec)
    ax.hist(t, bins=np.arange(-0.14, 0.23, 0.01), color=C["blue"], ec=INK, lw=0.35)
    ax.set_ylim(0, 275); ax.set_yticks([0, 50, 100, 150])
    vals = [(best, "Best single", "yellow"), (s["All learners"], "Mean of 21", "teal"), (nest, "Nested stack", "purple"), (s["ElasticNet+ExtraTrees+LightGBM"], "Three-model\naverage", "red")]
    for v, _, col in vals:
        ax.plot([v, v], [0, 158], color=C[col], lw=1.6, zorder=3)
    ax.set_xlim(0, 0.235); ax.set_xticks([0, 0.1, 0.2]); ax.set_xticklabels(["0", "0.1", "0.2"])
    sax(ax, xlabel="R$^2$, unseen source", ylabel="Three-model averages")
    leg(ax, [Line2D([], [], color=C[c], lw=1.8) for *_, c in vals], [f"{lab} {v:.2f}" for v, lab, _ in vals], dx=1, dy=1.5)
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
        ax.barh(i, v, color=C["purple"] if a else C["blue"], ec=INK, lw=0.5, height=0.7)
    ax.set_yticks(range(len(imp))); ax.set_yticklabels(names); ax.set_xticks([0, 0.05, 0.1]); ax.set_xticklabels(["0", "0.05", "0.1"]); ax.set_xlim(0, 0.14); ax.set_ylim(-0.6, 9.6)
    sax(ax, xlabel="Mean |SHAP| (ln BMP)"); ax.xaxis.label.set(ha="right", x=1.0)
    leg(ax, [Patch(fc=C["blue"], ec=INK, lw=0.5), Patch(fc=C["purple"], ec=INK, lw=0.5)], ["Reported value", "Reporting pattern"], loc="lower right", at=(1, 1), dy=1.6)
    return [ax]


PANELS = {"a": (draw_a, (25, 7.5, 120, 47), (0.5, 0.5)), "b": (draw_b, (31, 68.5, 107.5, 32), (0.5, 65)),
          "c": (draw_c, (13, 120, 34, 41), (0.5, 112)), "d": (draw_d, (62, 120, 32, 41), (49.5, 112)), "e": (draw_e, (124, 120, 21, 41), (96, 112))}

if __name__ == "__main__":
    compose("Fig2_transfer", 171, PANELS)
