"""Supplementary figures S1-S10. usage: python make_figSI.py [S1 S2 ...]"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import spearmanr

from fig_common import C, INK, MUTED, FAMILY_COL, FAMILY_LAB, GROUP_COL, RES, ROOT, diverging_cmap, note, render, sax
from bmp_common import GROUP, TARGET, load_data

DF = load_data()
FRACS = ["cellulose_pct", "hemicellulose_pct", "lignin_pct", "protein_pct", "lipid_pct", "carbohydrate_pct"]


def boxes(ax, data, cols, seed=0, labels=None, w=0.55, s=14):
    rng = np.random.default_rng(seed)
    for i, (v, c) in enumerate(zip(data, cols)):
        bp = ax.boxplot([v], positions=[i], widths=w, patch_artist=True, showfliers=False)
        for p in bp["boxes"]:
            p.set_facecolor(c); p.set_edgecolor(INK)
        for el in ["whiskers", "caps", "medians"]:
            for l in bp[el]:
                l.set_color(INK); l.set_linewidth(1.2)
        ax.scatter(i + rng.uniform(-0.16, 0.16, len(v)), v, s=s, color=c, ec=INK, lw=0.4, zorder=3)
    ax.set_xticks(range(len(data)))
    if labels is not None:
        ax.set_xticklabels(labels)


def grid(ratios, wspace, axis="w"):
    def f(fig):
        gs = fig.add_gridspec(1, len(ratios), width_ratios=ratios, wspace=wspace)
        return {k: gs[i] for i, k in enumerate("abcdef"[:len(ratios)])}
    return f


# ---------------------------------------------------------------- S9 measured and theoretical BMP
def s1_scatter(sel, col, lab):
    def f(fig, spec):
        ax = fig.add_subplot(spec); d = DF[DF.bmp_theoretical.notna()]; comp = d[FRACS].sum(axis=1); mac = d.bmp_theoretical_source == "macromolecule"
        q = d[{"el": d.bmp_theoretical_source == "elemental", "hi": mac & comp.between(80, 120), "lo": mac & (comp < 80)}[sel]]
        ax.scatter(q.bmp_theoretical, q[TARGET], s=20, color=col, ec=INK, lw=0.35, alpha=0.85); ax.plot([0, 800], [0, 800], ls="--", color=MUTED, lw=1.3)
        note(ax, f"{lab}\nr = {q[TARGET].corr(q.bmp_theoretical):.2f}, n = {len(q)}\n{(q[TARGET] > q.bmp_theoretical).mean() * 100:.0f}% above theory", size=10.5)
        ax.set_xlim(0, 800); ax.set_ylim(0, 800); ax.set_xticks([0, 200, 400, 600, 800]); ax.set_yticks([0, 200, 400, 600, 800])
        sax(ax, xlabel="Theoretical BMP (mL g$^{-1}$ VS)", ylabel="Measured BMP (mL g$^{-1}$ VS)" if sel == "el" else None); return [ax]
    return f


def S9():
    render("FigS9_theoretical_BMP", (12.6, 4.1), grid([1, 1, 1], 0.24), {"a": (s1_scatter("el", C["blue"], "Elemental"), (4.8, 4.2)), "b": (s1_scatter("hi", C["red"], "Fractions 80–120%"), (4.8, 4.2)),
           "c": (s1_scatter("lo", C["yellow"], "Fractions below 80%"), (4.8, 4.2))})


# ---------------------------------------------------------------- S1 stacking
NM = {"ElasticNet": "Elastic net", "KernelRidge": "Kernel ridge", "ExtraTrees": "Extra trees", "GPR": "Gaussian process", "BayesianRidge": "Bayesian ridge", "RandomForest": "Random forest", "Average of three": "Three-model average"}


def s2a(fig, spec):
    W = pd.read_csv(RES / "07_stacking_weights_per_fold.csv", index_col=0); top = W.mean().sort_values(ascending=False).index[:6].tolist(); ax = fig.add_subplot(spec); b = np.zeros(len(W))
    for m, c in zip(top + ["o"], ["red", "blue", "teal", "purple", "yellow", "mauve", "green"]):
        v = 1 - b if m == "o" else W[m].values
        ax.bar(range(len(W)), v, bottom=b, color=C[c], ec=INK, lw=0.6, width=0.76, label="Other 15" if m == "o" else NM.get(m, m)); b = b + v
    ax.set_xticks(range(len(W))); ax.set_xticklabels([str(i + 1) for i in range(len(W))]); ax.set_ylim(0, 1); ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); sax(ax, xlabel="Held-out group of sources", ylabel="Stacking weight")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=10.5, frameon=False, handlelength=1.1); return [ax]


def s2b(fig, spec):
    m = pd.read_csv(RES / "07_stacking_metrics.csv").set_index("model"); s = pd.read_csv(RES / "26_combo_summary.csv").set_index("combination").R2; n = pd.read_csv(RES / "26_dup.csv")
    one = pd.read_csv(RES / "01_benchmark_metrics.csv").query("protocol == 'loso'").set_index("model").R2
    rows = [("Learner picked by inner validation", m.R2["Best-single(inner)"], C["purple"]), ("Median three-model average", s["Median triple"], C["yellow"]),
            ("Elastic net", one["ElasticNet"], C["blue"]), ("Mean of five best inner learners", m.R2["Top5-average"], C["teal"]), ("Mean of all 21 learners", s["All learners"], C["green"]), ("Stack, non-negative weights", m.R2["Stack-NNLS"], C["mauve"]), ("Three-model average", s["ElasticNet+ExtraTrees+LightGBM"], C["red"])]
    rows.sort(key=lambda r: r[1]); ax = fig.add_subplot(spec)
    for i, (l, v, c) in enumerate(rows):
        ax.barh(i, v, color=c, ec=INK, lw=0.9, height=0.62); ax.text(v + 0.004, i, f"{v:.2f}", va="center", fontsize=10.5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.set_xlim(0, 0.25); ax.set_xticks([0, 0.05, 0.1, 0.15, 0.2]); sax(ax, xlabel="R$^2$, unseen source"); return [ax]


def S1():
    render("FigS1_model_combination", (12.6, 4.2), grid([1, 0.72], 1.35), {"a": (s2a, (6.6, 4.0)), "b": (s2b, (6.4, 4.0))})


# ---------------------------------------------------------------- S2 sensitivity of accuracy on unseen sources
def s3(metric, lab, lim, ticks):
    def f(fig, spec):
        d = pd.read_csv(RES / "26_dup.csv"); g = pd.read_csv(RES / "26_family.csv"); ax = fig.add_subplot(spec)
        rows = [(d, "All records", "All records (59)"), (d, "Flagged records dropped", "Possible duplicates dropped (59)"), (d, "Largest source dropped", "Largest source dropped (58)"), (d, "Primary articles only", "Articles only (53)"),
                (g, "Leave one family out", "Unseen family"), (g, "Leave one family out, sources also removed", "Unseen family and source")]
        for m, c, mk, o in [("ElasticNet", "teal", "v", 0.18), ("ExtraTrees", "yellow", "s", 0.06), ("LightGBM", "blue", "^", -0.06), ("Average of three", "red", "D", -0.18)]:
            v = [t[(t.setting == s) & (t.model == m)][metric].iat[0] for t, s, _ in rows]
            ax.scatter(v, np.arange(len(rows)) - o, s=58, color=C[c], marker=mk, ec=INK, lw=0.9, zorder=3, label=NM.get(m, m))
        for i in range(len(rows)):
            ax.axhline(i, color=MUTED, lw=0.6, ls=":", zorder=0)
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[2] for r in rows] if metric == "R2" or fig.get_figwidth() < 8 else [""] * len(rows)); ax.set_ylim(len(rows) - 0.5, -0.5); ax.set_xlim(*lim); ax.set_xticks(ticks); sax(ax, xlabel=lab)
        if metric == "MAE":
            ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=10.5, frameon=False, handletextpad=0.2)
        return [ax]
    return f


def S2():
    render("FigS2_sensitivity", (11.0, 3.9), grid([1, 1], 0.12), {"a": (s3("R2", "R$^2$", (-0.03, 0.25), [0, 0.05, 0.1, 0.15, 0.2]), (6.4, 4.0)), "b": (s3("MAE", "MAE (mL g$^{-1}$ VS)", (78, 104), [80, 85, 90, 95, 100]), (6.0, 4.0))})


# ---------------------------------------------------------------- S3 source errors and offsets
def src():
    P = pd.read_csv(RES / "16_avg3_loso_oof.csv").Avg3.values; O = pd.read_csv(RES / "15_study_offsets.csv").set_index("source_id")
    s = DF.assign(ae=np.abs(DF[TARGET].values - P)).groupby(GROUP).agg(n=(TARGET, "size"), mae=("ae", "mean"), fam=("substrate_family", lambda v: v.mode().iat[0]), stype=("source_type", "first"),
                                                                   route=("extraction_method", lambda v: v.fillna("ns").mode().iat[0]), nrep=("n_reported", "mean"))
    return s.join(O[["offset_pct"]])


def s4a(fig, spec):
    m = pd.read_csv(RES / "27_same_name_means.csv"); m["r"] = 100 * (np.exp(m.m - m.groupby("name").m.transform("mean")) - 1); o = m.groupby("name").r.agg(np.ptp).sort_values(); ax = fig.add_subplot(spec)
    for i, k in enumerate(o.index):
        v = m[m.name == k].r.values; ax.plot([v.min(), v.max()], [i, i], color=MUTED, lw=1.4, zorder=1); ax.scatter(v, [i] * len(v), s=46, color=C["blue"], ec=INK, lw=0.8, zorder=3)
    s = pd.read_csv(RES / "27_same_name.csv").iloc[0]; h = 100 * (np.exp(s.sd_between_source_means_ln) - 1); l = 100 * (np.exp(-s.sd_between_source_means_ln) - 1); ax.axvspan(l, h, color=C["yellow"], alpha=0.35, lw=0, zorder=0); ax.axvline(0, color=INK, lw=0.9, ls=":")
    ax.set_yticks(range(len(o))); ax.set_yticklabels([k.capitalize() for k in o.index]); ax.set_ylim(-0.8, len(o) - 0.2); ax.set_xlim(-72, 84); ax.set_xticks([-50, 0, 50]); sax(ax, xlabel="Source mean against mean of the name (%)", tick=10.5); return [ax]


def s4b(fig, spec):
    s = src(); ax = fig.add_subplot(spec); g = [("Articles", s.stype == "primary_article", "blue"), ("Data sets", s.stype == "secondary_dataset", "teal"), ("LLM", s.route == "gemini_stage4", "purple"), ("Mapped", s.route == "mapping", "yellow")]
    boxes(ax, [s.loc[m, "offset_pct"].values for _, m, _ in g], [C[c] for *_, c in g], labels=[f"{l}" for l, *_ in g]); ax.axhline(0, color=INK, lw=0.9, ls=":"); ax.set_ylim(-95, 88); ax.set_yticks([-80, -40, 0, 40, 80])
    for i, (_, m, _) in enumerate(g):
        ax.text(i, 78, f"n = {m.sum()}", ha="center", fontsize=10.5)
    sax(ax, ylabel="Source offset (%)", tick=10.5); return [ax]


def s4c(fig, spec):
    s = src(); ax = fig.add_subplot(spec); v = np.abs(s.offset_pct); r, p = spearmanr(s.nrep, v); ax.scatter(s.nrep, v, s=52, color=C["blue"], ec=INK, lw=0.8); note(ax, f"ρ = {r:.2f}, P = {p:.2f}", loc="tr")
    ax.set_xlim(0, 20); ax.set_xticks([0, 5, 10, 15, 20]); ax.set_ylim(0, 105); ax.set_yticks([0, 25, 50, 75, 100]); sax(ax, xlabel="Variables reported per record", ylabel="Absolute offset (%)"); return [ax]


def s4d(fig, spec):
    t = pd.read_csv(RES / "26_tau.csv")[["tau", "lo", "hi"]]; z = pd.read_csv(RES / "27_offset.csv"); z = z[z.prediction == "Stacked model"].set_index("records").loc[["Lignin reported", "Lignin not reported, lowest source removed"], ["tau", "lo", "hi"]]; t = pd.concat([t, z], ignore_index=True); lab = ["Stacked model (59)", "Three-model average (59)", "Elastic net (59)", "LightGBM (59)", "Global mean (59)", "Lowest source removed (58)", "Five or more records (43)", "Articles only (53)", "Lignin reported (22)", "Lignin not reported (42)"]; ax = fig.add_subplot(spec)
    for i, r in t.iterrows():
        c = C["red"] if i < 5 else C["yellow"] if i < 8 else C["purple"]; ax.plot([r.lo, r.hi], [i, i], color=c, lw=2.8, solid_capstyle="round"); ax.scatter(r.tau, i, s=62, color=c, ec=INK, lw=1, zorder=3)
    te = pd.read_csv(RES / "21_external_variance.csv").set_index("grouping").tau_log["lab_id"]; ax.axvline(te, color=C["teal"], lw=2.4); ax.text(te + 0.02, -0.75, "Common protocol", fontsize=10.5, va="center")
    ax.set_yticks(range(len(t))); ax.set_yticklabels(lab); ax.set_ylim(len(t) - 0.5, -1.1); ax.set_xlim(0, 0.95); ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8]); sax(ax, xlabel="Source offset, τ (ln units)"); return [ax]


def S3():
    def lay(fig):
        gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.02], wspace=0.62); r = gs[1].subgridspec(3, 1, hspace=0.42, height_ratios=[1, 1, 1.35]); return {"a": gs[0], "b": r[0], "c": r[1], "d": r[2]}
    render("FigS3_source_errors", (12.4, 11.2), lay, {"a": (s4a, (6.2, 7.0)), "b": (s4b, (5.2, 4.2)), "c": (s4c, (5.2, 4.2)), "d": (s4d, (6.0, 4.6))}, rows=[["a", "b"], ["c"], ["d"]], cols=[["b", "c", "d"]])


# ---------------------------------------------------------------- S4 alternative model structures
def s5a(fig, spec):
    A = pd.read_csv(RES / "02A_target_parameterisation.csv"); A = A[A.subset == "all"].set_index(["model", "variant"]).R2; B = pd.read_csv(RES / "06B_invariant_learning.csv"); B = B[B.base == "LightGBM"].set_index("structure").R2_k0
    Q = pd.read_csv(RES / "09_invariance_learning.csv"); Q = Q[(Q.subset == "All rows") & (Q.features == "full features")].set_index("model").R2; X = pd.read_csv(RES / "10_substrate_text.csv").set_index("model").R2
    rows = [("Biodegradability target, CatBoost", A[("CatBoost", "direct_raw")], A[("CatBoost", "anchor_BD_log")]), ("Biodegradability target, LightGBM", A[("LightGBM", "direct_raw")], A[("LightGBM", "anchor_BD_log")]),
            ("Within-source target", B["Pooled"], B["Within (FE)"]), ("Source means as inputs", B["Pooled"], B["Mundlak (CRE)"]), ("Within-source target and source means", B["Pooled"], B["Within+Mundlak"]), ("Boosting with random intercept", B["Pooled"], B["GPBoost-RE"]),
            ("Source penalty, γ = 0.5", Q["AnchorLGBM_g1.0"], Q["AnchorLGBM_g0.5"]), ("Monotone constraints", Q["AnchorLGBM_g1.0"], Q["MonotoneLGBM"]), ("Substrate name as text input", X["Composition-LGBM"], X["Composition+TextSVD-LGBM"])]
    ax = fig.add_subplot(spec)
    for i, (_, r, a) in enumerate(rows):
        ax.plot([r, a], [i, i], color=MUTED, lw=1.8, zorder=1); ax.scatter(r, i, s=70, color=C["blue"], ec=INK, lw=0.9, zorder=3); ax.scatter(a, i, s=70, color=C["red"], ec=INK, lw=0.9, zorder=3); ax.text(0.235, i, f"{a - r:+.3f}".replace("-", "−"), va="center", ha="right", fontsize=10.5)
    ax.text(0.235, -0.85, "ΔR$^2$", va="center", ha="right", fontsize=10.5, fontweight="bold"); ax.plot([0, 0], [-0.5, len(rows) - 0.5], color=INK, lw=0.9, ls=":"); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.set_ylim(len(rows) - 0.5, -1.4)
    ax.set_xlim(-0.22, 0.24); ax.set_xticks([-0.2, -0.1, 0, 0.1]); sax(ax, xlabel="R$^2$, unseen source", tick=10.5)
    ax.legend([Line2D([], [], marker="o", ls="", mfc=C[c], mec=INK, ms=7.5) for c in ("blue", "red")], ["Matched reference", "Alternative"], loc="upper left", fontsize=10.5, frameon=False, ncol=2, handletextpad=0.1, columnspacing=0.6, borderaxespad=0.0); return [ax]


def s5b(fig, spec):
    R = pd.read_csv(RES / "06B_within_study_spearman.csv"); k = ["LightGBM|Pooled", "LightGBM|Within (FE)", "LightGBM|Mundlak (CRE)", "LightGBM|GPBoost-RE"]; ax = fig.add_subplot(spec)
    boxes(ax, [R[R.learner == x].rho.dropna().values for x in k], [C["blue"], C["red"], C["teal"], C["purple"]], labels=["Pooled", "Within\nsource", "Source\nmeans", "Random\nintercept"]); ax.axhline(0, color=INK, lw=0.9, ls=":")
    ax.set_ylim(-1.08, 1.08); ax.set_yticks([-1, -0.5, 0, 0.5, 1]); sax(ax, ylabel="Rank correlation within a source", tick=10.5); return [ax]


def S4():
    render("FigS4_alternative_models", (12.0, 4.7), grid([1.05, 1], 0.24), {"a": (s5a, (7.4, 4.6)), "b": (s5b, (5.4, 4.2))})


# ---------------------------------------------------------------- S5 nesting and hyperparameters
def s6a(fig, spec):
    N = pd.read_csv(RES / "23_nested_summary.csv", keep_default_na=False); O = pd.read_csv(RES / "11_lab_calibration_Stack-NNLS.csv", keep_default_na=False); ax = fig.add_subplot(spec); hs = []
    for m, mo, lab, c in [("None", "None", "No references", "blue"), ("Naive", "Naive", "Raw mean offset", "purple"), ("EB-offset", "EB-offset", "Shrunken offset", "teal"), ("HGP", "HGP (ours)", "Hierarchical GP", "red")]:
        q, r = N[N.method == m].sort_values("k"), O[O.method == mo].sort_values("k"); ax.plot(q.k, q.R2, color=C[c], lw=2.3, marker="o", ms=7, mec=INK); ax.plot(r.k, r.R2, color=C[c], lw=1.6, ls="--", marker="o", ms=5.5, mfc="white", mec=C[c]); hs.append((Line2D([], [], color=C[c], lw=2.3, marker="o", mec=INK, ms=7), lab))
    hs.append((Line2D([], [], color=MUTED, lw=1.6, ls="--", marker="o", mfc="white", mec=MUTED, ms=5.5), "Without nesting")); ax.axhline(0, color=INK, lw=0.8, ls=":"); ax.set_xticks([1, 2, 3, 5, 8]); ax.set_ylim(-0.42, 0.42); ax.set_yticks([-0.4, -0.2, 0, 0.2, 0.4])
    sax(ax, xlabel="In-house references, k", ylabel="R$^2$, remaining records"); ax.legend([h for h, _ in hs], [l for _, l in hs], loc="lower right", fontsize=10.5, frameon=False, handlelength=1.6, borderaxespad=0.1); return [ax]


def s6b(fig, spec):
    H = pd.read_csv(RES / "23_nested_hyper.csv"); ax = fig.add_subplot(spec); boxes(ax, [H[k].values for k in ["tau_EB", "sigma_EB", "tau_HGP", "s_HGP", "sigma_HGP"]], [C["teal"], C["teal"], C["red"], C["red"], C["red"]], labels=["τ", "σ", "τ", "s", "σ"])
    ax.set_ylim(-4, 118); ax.set_yticks([0, 25, 50, 75, 100]); sax(ax, ylabel="Estimate (mL g$^{-1}$ VS)", xlabel="Hyperparameter")
    ax.legend([Patch(fc=C["teal"], ec=INK), Patch(fc=C["red"], ec=INK)], ["Shrunken offset", "Hierarchical GP"], loc="upper left", ncol=2, fontsize=10.5, frameon=False, handlelength=1.1, columnspacing=0.8, borderaxespad=0.0); return [ax]


def S5():
    render("FigS5_nested_validation", (11.0, 4.3), grid([1.1, 1], 0.24), {"a": (s6a, (5.8, 4.4)), "b": (s6b, (5.4, 4.2))})


# ---------------------------------------------------------------- S7 interval coverage
def s7(which):
    def f(fig, spec):
        p = pd.read_csv(RES / "23_nested_conformal_per_source.csv"); fam = DF.groupby(GROUP).substrate_family.agg(lambda s: s.mode().iat[0]); ax = fig.add_subplot(spec)
        q = p.groupby(["source", "k", "rule"])[["coverage", "width", "n"]].mean().reset_index(); q["fam"] = q.source.map(fam)
        if which == "a":
            t = pd.read_csv(RES / "27_interval_coverage_by_source.csv").rename(columns={"Sources exchangeable": "coverage"}); t["fam"] = t.source.map(fam); order = [f for f in FAMILY_COL if (t.fam == f).sum() >= 2]; boxes(ax, [t[t.fam == f].coverage.values * 100 for f in order], [FAMILY_COL[f] for f in order], labels=[f"{FAMILY_LAB[f].replace('Lignocellulosic', 'Ligno-').replace('Food/OFMSW', 'Food/')}" + {"agroindustrial_lignocellulosic": "\ncellulosic", "OFMSW_food": "\nOFMSW"}.get(f, "") for f in order])
            for i, f_ in enumerate(order):
                ax.text(i, 107, f"{(t.fam == f_).sum()}", ha="center", fontsize=10.5)
            ax.axhline(90, color=INK, lw=1.1, ls="--"); ax.set_ylim(-4, 114); ax.set_yticks([0, 25, 50, 75, 100]); sax(ax, ylabel="Coverage within a source (%)", tick=10.5)
        else:
            lab = [("none", 0, "No refer-\nences", "blue"), ("HGP", 1, "k = 1", "red"), ("HGP", 3, "k = 3", "red"), ("HGP", 5, "k = 5", "red")]
            boxes(ax, [q[(q.rule == r) & (q.k == k)].width.values for r, k, *_ in lab], [C[c] for *_, c in lab], labels=[l for _, _, l, _ in lab]); ax.set_ylim(250, 520); ax.set_yticks([250, 300, 350, 400, 450, 500]); sax(ax, ylabel="Width of 90% interval (mL g$^{-1}$ VS)", tick=10.5)
        return [ax]
    return f


def S7():
    render("FigS7_interval_coverage", (11.0, 4.2), grid([1.25, 1], 0.24), {"a": (s7("a"), (6.0, 4.2)), "b": (s7("b"), (5.0, 4.2))})


# ---------------------------------------------------------------- S6 reference designs
def s8a(fig, spec):
    d = pd.read_csv(RES / "26_design_bootstrap.csv"); ax = fig.add_subplot(spec)
    for s, l, c, o in [("Representative (k-medoids)", "Representative", "yellow", -0.24), ("HGP-information", "Most informative", "mauve", 0), ("Coverage (k-center)", "Widest coverage", "purple", 0.24)]:
        q = d[d.strategy == s].sort_values("k")
        for _, r in q.iterrows():
            ax.plot([r.k + o] * 2, [r.lo * 100, r.hi * 100], color=C[c], lw=2.4, solid_capstyle="round")
        ax.scatter(q.k + o, q.minus_random * 100, s=48, color=[C[c] if h < 0 else "white" for h in q.hi], ec=INK, lw=1, zorder=3); ax.scatter([], [], s=48, color=C[c], ec=INK, lw=1, label=l)
    ax.axhline(0, color=INK, lw=1, ls=":"); ax.set_xticks(range(1, 9)); ax.set_ylim(-50, 34); ax.set_yticks([-40, -20, 0, 20]); sax(ax, xlabel="In-house references, k", ylabel="Difference from random (points)")
    ax.legend(loc="upper center", ncol=3, fontsize=10.5, frameon=False, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.0); return [ax]


def s8b(fig, spec):
    a = pd.concat([pd.read_csv(RES / "17_reference_selection_per_study.csv"), pd.read_csv(RES / "17b_reference_selection_per_study.csv")]); a = a[a.k == 5].drop_duplicates(["source", "strategy", "rep"]); g = a.groupby(["source", "strategy"])[["sae", "sae0"]].sum(); g = (100 * (1 - g.sae / g.sae0)).unstack(); ax = fig.add_subplot(spec)
    ks = [("Random", "Random", "blue"), ("Representative (k-medoids)", "Represen-\ntative", "yellow"), ("HGP-information", "Most in-\nformative", "mauve"), ("Coverage (k-center)", "Widest\ncoverage", "purple")]
    boxes(ax, [np.clip(g[k].dropna().values, -120, 100) for k, *_ in ks], [C[c] for *_, c in ks], labels=[l for _, l, _ in ks], s=18); ax.axhline(0, color=INK, lw=1, ls=":"); ax.set_ylim(-125, 80); ax.set_yticks([-100, -50, 0, 50]); sax(ax, ylabel="Reduction in source MAE (%), k = 5", tick=10.5); return [ax]


def S6():
    render("FigS6_reference_designs", (12.0, 4.4), grid([1.3, 1], 0.24), {"a": (s8a, (6.8, 4.2)), "b": (s8b, (5.4, 4.2))})


# ---------------------------------------------------------------- S8 external test, variants
TR = [("All sources, milled coded as mechanical", "All sources", "red"), ("Without the 2026 inter-laboratory records", "Records of the own-\nprocedure study removed", "yellow"), ("Without the 2026 records, coded as untreated", "Removed, substrates\ncoded as untreated", "teal")]


def s9a(fig, spec):
    d = pd.read_csv(RES / "26_ext_substrates.csv"); ax = fig.add_subplot(spec); sub = [("SD", "Wheat straw"), ("CEL", "Cellulose"), ("SA", "Pig feed"), ("SB", "Animal feed"), ("SC", "Lipid-rich feed")]; g = d.drop_duplicates("substrate").set_index("substrate").consensus_BMP
    for i, (s, _) in enumerate(sub):
        ax.plot([g[s]] * 2, [i - 0.3, i + 0.3], color=INK, lw=2.8)
        for (t, _, c), o in zip(TR, (-0.2, 0, 0.2)):
            ax.scatter(d[(d.training == t) & (d.substrate == s)]["Average of three"], i + o, s=58, color=C[c], ec=INK, lw=0.9, zorder=3)
    ax.set_yticks(range(5)); ax.set_yticklabels([l for _, l in sub]); ax.set_ylim(-3.6, 4.6); ax.set_xlim(220, 505); ax.set_xticks([250, 300, 350, 400, 450, 500]); sax(ax, xlabel="BMP (mL g$^{-1}$ VS)")
    ax.legend([Line2D([], [], color=INK, lw=2.8)] + [Line2D([], [], marker="o", ls="", mfc=C[c], mec=INK, ms=7.5) for *_, c in TR], ["Laboratory median"] + [l for _, l, _ in TR], loc="lower left", fontsize=10.5, frameon=False, handlelength=1.3, borderaxespad=0.1); return [ax]


def s9b(fig, spec):
    d = pd.read_csv(RES / "27_shared.csv"); d = d[d.design == "random k=2"]; ax = fig.add_subplot(spec); ms = [("Own references, raw mean", "In-house, raw mean"), ("Own references, shrunken", "In-house, shrunken"), ("Shared, other substrates", "Shared correction"), ("Median of other laboratories", "Median of others")]
    for i, (m, _) in enumerate(ms):
        for (t, _, c), o in zip(TR, (-0.2, 0, 0.2)):
            r = d[(d.training == t) & (d.method == m)].iloc[0]; ax.plot([r.lo_none, r.hi_none], [i + o] * 2, color=C[c], lw=2.6, solid_capstyle="round"); ax.scatter(r.d_none, i + o, s=52, color=C[c], ec=INK, lw=0.9, zorder=3)
    ax.axvline(0, color=INK, lw=1, ls=":"); ax.set_yticks(range(4)); ax.set_yticklabels([l for _, l in ms]); ax.set_ylim(3.6, -0.6); ax.set_xlim(-74, 5); ax.set_xticks([-60, -40, -20, 0]); sax(ax, xlabel="Change in MAE, k = 2 (mL g$^{-1}$ VS)"); return [ax]


def s9c(fig, spec):
    d = pd.read_csv(RES / "21_external_anchoring.csv", keep_default_na=False); d = d[(d.grouping == "lab_id") & (d.design != "random k=3")]; ax = fig.add_subplot(spec)
    for j, (m, l, c) in enumerate([("None", "No references", "blue"), ("Naive offset", "In-house, raw mean", "purple"), ("EB shrinkage", "In-house, shrunken", "red")]):
        v = [d[(d.design == k) & (d.method == m)].MAE.iat[0] for k in ["cellulose k=1", "random k=1", "random k=2"]]; ax.bar(np.arange(3) + (j - 1) * 0.26, v, width=0.25, color=C[c], ec=INK, lw=0.9, label=l)
    ax.set_xticks(range(3)); ax.set_xticklabels(["Cellulose", "One\nrandom", "Two\nrandom"]); ax.set_ylim(0, 48); ax.set_yticks([0, 10, 20, 30, 40]); sax(ax, ylabel="MAE from median (mL g$^{-1}$ VS)", tick=10.5); ax.legend(loc="upper left", fontsize=10.5, frameon=False, handlelength=1.1, borderaxespad=0.0); return [ax]


LAB2 = [("Cellulose", "Cellulose", "blue"), ("Rabbit feed", "Rabbit feed", "yellow"), ("Sunflower seeds", "Sunflower seeds", "red"), ("Wheat straw", "Wheat straw", "purple")]


def s9d(fig, spec):
    r = pd.read_csv(ROOT / "data" / "hafner2026" / "data" / "BMP_rep.csv"); M = r[r.test == 1].groupby(["lab_id", "file_id", "substrate"]).bmp_rep.mean().groupby(["lab_id", "substrate"]).mean().unstack(); R = 100 * M / M.median(); R = R.loc[np.log(R).mean(axis=1).sort_values().index]; ax = fig.add_subplot(spec); x = np.arange(1, len(R) + 1)
    for s, l, c in LAB2: ax.scatter(x, R[s], s=30, color=C[c], ec=INK, lw=0.6, zorder=2, label=l)
    ax.scatter(x, np.exp(np.log(R).mean(axis=1)), marker="_", s=60, color=INK, lw=2.4, zorder=3, label="Laboratory mean"); ax.axhline(100, color=INK, lw=1, ls=":")
    ax.set_xticks([1, 11, 21, 31]); ax.set_xlim(0, 32); ax.set_ylim(35, 262); ax.set_yticks([50, 100, 150, 200, 250]); sax(ax, xlabel="Laboratories (ranked)", ylabel="BMP (% of substrate median)", tick=10.5); ax.legend(loc="upper left", fontsize=10.5, frameon=False, handletextpad=0.3, borderaxespad=0.1); return [ax]


def s9e(fig, spec):
    d = pd.read_csv(RES / "28_correction.csv"); d = d[(d.inputs == "With theoretical BMP") & (d.laboratories == "all") & (d.design == "any two")]; ax = fig.add_subplot(spec); ms = [("Own references, raw mean", "In-house, raw mean"), ("Own references, shrunken", "In-house, shrunken"), ("Shared, other substrates", "Shared correction"), ("Median of other laboratories", "Median of others")]
    for i, (m, _) in enumerate(ms):
        for t, c, o in [("Test 1", "red", -0.14), ("Test 2", "blue", 0.14)]:
            r = d[(d.test == t) & (d.method == m)].iloc[0]; ax.plot([r.lo_none, r.hi_none], [i + o] * 2, color=C[c], lw=2.6, solid_capstyle="round"); ax.scatter(r.d_none, i + o, s=52, color=C[c], ec=INK, lw=0.9, zorder=3)
    ax.axvline(0, color=INK, lw=1, ls=":"); ax.set_yticks(range(4)); ax.set_yticklabels([l for _, l in ms]); ax.set_ylim(4.75, -0.6); ax.set_xlim(-72, 20); ax.set_xticks([-60, -40, -20, 0, 20]); sax(ax, xlabel="Change in MAE, k = 2 (mL g$^{-1}$ VS)")
    ax.legend([Line2D([], [], color=C[c], lw=2.6, marker="o", mec=INK, ms=7) for c in ("red", "blue")], ["First round (31)", "Second round (23)"], loc="lower left", fontsize=10.5, frameon=False, handlelength=1.6, borderaxespad=0.1); return [ax]


def s9f(fig, spec):
    d = pd.read_csv(RES / "28_correction.csv"); d = d[(d.inputs == "With theoretical BMP") & (d.design == "any two")]; ax = fig.add_subplot(spec); gr = [("Test 1", "all", "First\n(31)"), ("Test 1", "without the two extreme ones", "First\n(29)"), ("Test 2", "all", "Second\n(23)")]
    for j, (m, l, c) in enumerate([("Median of other laboratories", "No references", "blue"), ("Median of other laboratories, own references, raw mean", "In-house, raw mean", "purple"), ("Median of other laboratories, own references, shrunken", "In-house, shrunken", "red")]):
        v = [d[(d.test == t) & (d.laboratories == g) & (d.method == m)].MAE.iat[0] for t, g, _ in gr]; ax.bar(np.arange(3) + (j - 1) * 0.26, v, width=0.25, color=C[c], ec=INK, lw=0.9, label=l)
    ax.set_xticks(range(3)); ax.set_xticklabels([g[2] for g in gr]); ax.set_ylim(0, 74); ax.set_yticks([0, 20, 40, 60]); sax(ax, ylabel="MAE from median (mL g$^{-1}$ VS)", tick=10.5); ax.legend(loc="upper left", fontsize=10.5, frameon=False, handlelength=1.1, borderaxespad=0.0); return [ax]


def S8():
    def two(fig):
        g = fig.add_gridspec(2, 1, hspace=0.34); z = {}
        for i, k in enumerate(["abc", "def"]):
            h = g[i].subgridspec(1, 3, width_ratios=[1.1, 0.95, 0.85], wspace=0.68); z.update({a: h[j] for j, a in enumerate(k)})
        return z
    render("FigS8_external_variants", (13.4, 9.6), two, {"a": (s9a, (5.6, 4.6)), "b": (s9b, (6.2, 4.2)), "c": (s9c, (4.6, 4.2)), "d": (s9d, (5.6, 4.6)), "e": (s9e, (6.2, 4.2)), "f": (s9f, (4.8, 4.2))}, rows=[["a", "b", "c"], ["d", "e", "f"]], cols=[["a", "d"], ["b", "e"], ["c", "f"]])


# ---------------------------------------------------------------- S10 collinearity of the reported variables
VN = {"ts_pct": "TS", "vs_ts": "VS/TS", "ash_pct": "Ash", "c_pct": "C", "h_pct": "H", "o_pct": "O", "n_pct": "N", "s_pct": "S", "cn_ratio": "C/N", "cellulose_pct": "Cellulose", "hemicellulose_pct": "Hemicellulose", "lignin_pct": "Lignin", "non_lignocellulosic_pct": "Non-lignocellulosic",
      "protein_pct": "Protein", "lipid_pct": "Lipid", "carbohydrate_pct": "Carbohydrate", "soluble_saccharide_pct": "Soluble sugar", "isr_vs": "ISR", "temperature_c": "Temperature", "duration_d": "Duration"}


def s10a(fig, spec):
    v = list(VN); ax_ = spec.subgridspec(1, 2, width_ratios=[22, 0.8], wspace=0.04); ax = fig.add_subplot(ax_[0]); cax = fig.add_subplot(ax_[1]); M = DF[v].corr("spearman", min_periods=30); n = DF[v].notna().astype(int); n = n.T @ n; k = len(v)
    A = np.ma.array(M.values, mask=np.triu(np.ones((k, k), bool), 0) | np.isnan(M.values)); im = ax.imshow(A, cmap=diverging_cmap(), vmin=-1, vmax=1, aspect="auto")
    for i in range(k):
        for j in range(i):
            if np.isnan(M.values[i, j]):
                ax.text(j, i, "·", ha="center", va="center", fontsize=11, color=MUTED)
            else:
                ax.text(j, i, f"{M.values[i, j]:.1f}".replace("-0.0", "0.0").replace("-", "−"), ha="center", va="center", fontsize=8.5, color=INK, fontweight="bold" if abs(M.values[i, j]) >= 0.8 else "normal")
    ax.set_xticks(range(k - 1)); ax.set_xticklabels([VN[x] for x in v[:-1]], rotation=90); ax.set_yticks(range(1, k)); ax.set_yticklabels([VN[x] for x in v[1:]]); ax.set_xlim(-0.5, k - 1.5); ax.set_ylim(k - 0.5, 0.5); sax(ax, tick=10)
    cb = fig.colorbar(im, cax=cax); cb.set_label("Rank correlation", fontsize=12, fontweight="bold"); cb.set_ticks([-1, -0.5, 0, 0.5, 1]); cb.ax.tick_params(labelsize=10); return [ax, cax]


def s10b(fig, spec):
    d = pd.read_csv(RES / "24_vif_blocks.csv"); g = {"Solids": "Solids", "Elemental": "Elemental", "Fibre": "Fibre", "Proximate": "Proximate", "Protocol": "Protocol"}; ax = fig.add_subplot(spec); d = d.iloc[::-1].reset_index(drop=True)
    ax.barh(range(len(d)), d.VIF, color=[GROUP_COL.get(g.get(b, b), C["green"]) for b in d.block], ec=INK, lw=0.8, height=0.72); ax.set_yticks(range(len(d))); ax.set_yticklabels([VN.get(x, x) for x in d.descriptor]); ax.axvline(5, color=INK, lw=1.1, ls="--")
    ax.set_xlim(0, max(6, d.VIF.max() * 1.08)); ax.set_ylim(-0.6, len(d) - 0.4); sax(ax, xlabel="Variance inflation factor", tick=10); bl = list(dict.fromkeys(d.block[::-1])); ax.legend([Patch(fc=GROUP_COL.get(b, C["green"]), ec=INK) for b in bl], [{"Protocol": "Test conditions"}.get(b, b) for b in bl], loc="upper right", fontsize=10.5, frameon=False, handlelength=1.1); return [ax]


def S10():
    render("FigS10_collinearity", (12.6, 7.0), grid([1.75, 1], 0.52), {"a": (s10a, (8.4, 7.0)), "b": (s10b, (5.0, 6.0))})


if __name__ == "__main__":
    for k in sys.argv[1:] or [f"S{i}" for i in range(1, 11)]:
        globals()[k]()
