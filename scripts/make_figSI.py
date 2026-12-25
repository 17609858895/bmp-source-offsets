"""Supplementary figures S1-S10, in the style of the main figures. usage: python make_figSI.py [S1 S2 ...]"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import spearmanr

from fig_main import C, FAMILY_COL, FAMILY_LAB, FS_CELL, GROUP_COL, INK, LW, MUTED, RES, ROOT, WIDTH, compose, diverging_cmap, leg, note, sax
from bmp_common import GROUP, TARGET, load_data

DF = load_data()
FRACS = ["cellulose_pct", "hemicellulose_pct", "lignin_pct", "protein_pct", "lipid_pct", "carbohydrate_pct"]
MS = 4.2  # marker size of the legends


def dot(c, line=False, **kw):
    """Legend handle: a symbol, with the line of its interval if there is one."""
    o = dict(marker="o", mec=INK, mfc=C[c], mew=0.6, ms=MS); o.update(kw)
    return Line2D([], [], color=C[c], lw=1.6, **o) if line else Line2D([], [], ls="", **o)


def patch(c):
    return Patch(fc=C[c], ec=INK, lw=0.5)


def boxes(ax, data, cols, labels, seed=0, w=0.55, s=8, horizontal=False):
    """Box plots (median, quartiles, 1.5 interquartile ranges) with all values."""
    rng = np.random.default_rng(seed)
    for i, (v, c) in enumerate(zip(data, cols)):
        bp = ax.boxplot([v], positions=[i], widths=w, patch_artist=True, showfliers=False, **({"vert": False} if horizontal else {}))
        for p in bp["boxes"]:
            p.set_facecolor(c); p.set_edgecolor(INK); p.set_linewidth(0.6)
        for el in ["whiskers", "caps", "medians"]:
            for l in bp[el]:
                l.set_color(INK); l.set_linewidth(1.0 if el == "medians" else 0.6)
        u = i + rng.uniform(-0.16, 0.16, len(v)); x, y = (v, u) if horizontal else (u, v)
        ax.scatter(x, y, s=s, color=c, ec=INK, lw=0.35, zorder=3)
    if horizontal:
        ax.set_yticks(range(len(data))); ax.set_yticklabels(labels); ax.set_ylim(len(data) - 0.5, -0.5)
    else:
        ax.set_xticks(range(len(data))); ax.set_xticklabels(labels, linespacing=1.05); ax.set_xlim(-0.5, len(data) - 0.5)


def ticks(ax, v, axis="y"):
    lab = [f"{x:g}".replace("-", "−") for x in v]
    (ax.set_yticks if axis == "y" else ax.set_xticks)(v); (ax.set_yticklabels if axis == "y" else ax.set_xticklabels)(lab)


# ---------------------------------------------------------------- S1 combinations of learners
NM = {"ElasticNet": "Elastic net", "KernelRidge": "Kernel ridge", "ExtraTrees": "Extra trees", "GPR": "Gaussian process", "BayesianRidge": "Bayesian ridge", "RandomForest": "Random forest", "Average of three": "Three-model average"}


def s1a(fig, spec):
    W = pd.read_csv(RES / "07_stacking_weights_per_fold.csv", index_col=0); top = W.mean().sort_values(ascending=False).index[:6].tolist(); ax = fig.add_subplot(spec); b = np.zeros(len(W)); hs, ls = [], []
    for m, c in zip(top + ["o"], ["red", "blue", "teal", "purple", "yellow", "mauve", "green"]):
        v = 1 - b if m == "o" else W[m].values
        ax.bar(range(len(W)), v, bottom=b, color=C[c], ec=INK, lw=0.5, width=0.74); hs.append(patch(c)); ls.append("Other 15" if m == "o" else NM.get(m, m)); b = b + v
    ax.set_xticks(range(len(W))); ax.set_xticklabels([str(i + 1) for i in range(len(W))]); ax.set_xlim(-0.6, len(W) - 0.4); ax.set_ylim(0, 1); ticks(ax, [0, 0.25, 0.5, 0.75, 1])
    sax(ax, xlabel="Held-out group of sources", ylabel="Stacking weight"); leg(ax, hs, ls, loc="center left", at=(1, 0.5), dx=3, labelspacing=0.55); return [ax]


def s1b(fig, spec):
    m = pd.read_csv(RES / "07_stacking_metrics.csv").set_index("model"); s = pd.read_csv(RES / "26_combo_summary.csv").set_index("combination").R2
    one = pd.read_csv(RES / "01_benchmark_metrics.csv").query("protocol == 'loso'").set_index("model").R2
    rows = [("Learner picked by inner validation", m.R2["Best-single(inner)"], C["purple"]), ("Median three-model average", s["Median triple"], C["yellow"]),
            ("Elastic net", one["ElasticNet"], C["blue"]), ("Mean of five best inner learners", m.R2["Top5-average"], C["teal"]), ("Mean of all 21 learners", s["All learners"], C["green"]), ("Stack, non-negative weights", m.R2["Stack-NNLS"], C["mauve"]), ("Three-model average", s["ElasticNet+ExtraTrees+LightGBM"], C["red"])]
    rows.sort(key=lambda r: r[1]); ax = fig.add_subplot(spec)
    for i, (_, v, c) in enumerate(rows):
        ax.barh(i, v, color=c, ec=INK, lw=0.5, height=0.64); ax.text(v + 0.003, i, f"{v:.2f}", va="center")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.set_ylim(-0.6, len(rows) - 0.4); ax.set_xlim(0, 0.24); ticks(ax, [0, 0.05, 0.1, 0.15, 0.2], "x"); sax(ax, xlabel="R$^2$, unseen source"); return [ax]


def S1():
    compose("FigS1_model_combination", 107, {"a": (s1a, (14, 3, 92, 40), (0.5, 0.5)), "b": (s1b, (49, 61, 96, 36), (0.5, 58.5))})


# ---------------------------------------------------------------- S2 sensitivity of accuracy on unseen sources
def s2(metric, lab, lim, tk):
    def f(fig, spec):
        d = pd.read_csv(RES / "26_dup.csv"); g = pd.read_csv(RES / "26_family.csv"); ax = fig.add_subplot(spec)
        rows = [(d, "All records", "All records (59)"), (d, "Flagged records dropped", "Possible duplicates dropped (59)"), (d, "Largest source dropped", "Largest source dropped (58)"), (d, "Primary articles only", "Articles only (53)"),
                (g, "Leave one family out", "Unseen family"), (g, "Leave one family out, sources also removed", "Unseen family and source")]
        ms = [("ElasticNet", "teal", "v", 0.18), ("ExtraTrees", "yellow", "s", 0.06), ("LightGBM", "blue", "^", -0.06), ("Average of three", "red", "D", -0.18)]
        for i in range(len(rows)):
            ax.axhline(i, color=MUTED, lw=0.4, ls=":", zorder=0)
        for m, c, mk, o in ms:
            v = [t[(t.setting == s) & (t.model == m)][metric].iat[0] for t, s, _ in rows]
            ax.scatter(v, np.arange(len(rows)) - o, s=22, color=C[c], marker=mk, ec=INK, lw=0.6, zorder=3)
        combined = abs(fig.get_figwidth() * 25.4 - WIDTH) < 0.1  # the panels share their row labels in the combined figure
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[2] for r in rows] if metric == "R2" or not combined else []); ax.set_ylim(len(rows) - 0.5, -0.5); ax.set_xlim(*lim); ticks(ax, tk, "x"); sax(ax, xlabel=lab)
        if metric == "R2" or not combined:
            leg(ax, [dot(c, marker=mk) for _, c, mk, _ in ms], [NM.get(m, m) for m, *_ in ms], loc="lower left", at=(0, 1), dy=4.6, ncol=4, handletextpad=0.1)
        return [ax]
    return f


def S2():
    compose("FigS2_sensitivity", 59, {"a": (s2("R2", "R$^2$", (-0.03, 0.25), [0, 0.05, 0.1, 0.15, 0.2]), (47, 9, 46, 40), (0.5, 4.5)), "b": (s2("MAE", "MAE (mL g$^{-1}$ VS)", (78, 104), [80, 85, 90, 95, 100]), (99, 9, 46, 40), (95, 4.5))})


# ---------------------------------------------------------------- S3 source errors and offsets
def src():
    P = pd.read_csv(RES / "16_avg3_loso_oof.csv").Avg3.values; O = pd.read_csv(RES / "15_study_offsets.csv").set_index("source_id")
    s = DF.assign(ae=np.abs(DF[TARGET].values - P)).groupby(GROUP).agg(n=(TARGET, "size"), mae=("ae", "mean"), fam=("substrate_family", lambda v: v.mode().iat[0]), stype=("source_type", "first"),
                                                                   route=("extraction_method", lambda v: v.fillna("ns").mode().iat[0]), nrep=("n_reported", "mean"))
    return s.join(O[["offset_pct"]])


def s3a(fig, spec):
    m = pd.read_csv(RES / "27_same_name_means.csv"); m["r"] = 100 * (np.exp(m.m - m.groupby("name").m.transform("mean")) - 1); o = m.groupby("name").r.agg(np.ptp).sort_values(); ax = fig.add_subplot(spec)
    for i, k in enumerate(o.index):
        v = m[m.name == k].r.values; ax.plot([v.min(), v.max()], [i, i], color=MUTED, lw=0.8, zorder=1); ax.scatter(v, [i] * len(v), s=15, color=C["blue"], ec=INK, lw=0.5, zorder=3)
    s = pd.read_csv(RES / "27_same_name.csv").iloc[0]; h = 100 * (np.exp(s.sd_between_source_means_ln) - 1); l = 100 * (np.exp(-s.sd_between_source_means_ln) - 1); ax.axvspan(l, h, color=C["yellow"], alpha=0.35, lw=0, zorder=0); ax.axvline(0, color=INK, lw=0.6, ls=":")
    ax.set_yticks(range(len(o))); ax.set_yticklabels([k.capitalize() for k in o.index]); ax.set_ylim(-0.7, len(o) - 0.3); ax.set_xlim(-72, 80); ticks(ax, [-50, 0, 50], "x"); sax(ax, xlabel="Source mean against\nmean of the name (%)"); return [ax]


def s3b(fig, spec):
    s = src(); ax = fig.add_subplot(spec); g = [("Articles", s.stype == "primary_article", "blue"), ("Data sets", s.stype == "secondary_dataset", "teal"), ("LLM", s.route == "gemini_stage4", "purple"), ("Mapped", s.route == "mapping", "yellow")]
    boxes(ax, [s.loc[m, "offset_pct"].values for _, m, _ in g], [C[c] for *_, c in g], [l for l, *_ in g]); ax.axhline(0, color=INK, lw=0.6, ls=":"); ax.set_ylim(-97, 92); ticks(ax, [-80, -40, 0, 40, 80])
    for i, (_, m, _) in enumerate(g):
        ax.text(i, 80, f"n = {m.sum()}", ha="center", va="center")
    sax(ax, ylabel="Source offset (%)"); return [ax]


def s3c(fig, spec):
    s = src(); ax = fig.add_subplot(spec); v = np.abs(s.offset_pct); r, p = spearmanr(s.nrep, v); ax.scatter(s.nrep, v, s=15, color=C["blue"], ec=INK, lw=0.5, zorder=3); note(ax, f"ρ = {r:.2f}, P = {p:.2f}", x=1, dx=0, ha="right")
    ax.set_xlim(0, 20); ax.set_xticks([0, 5, 10, 15, 20]); ax.set_ylim(-2, 105); ax.set_yticks([0, 25, 50, 75, 100]); sax(ax, xlabel="Variables reported per record", ylabel="Absolute offset (%)"); return [ax]


def s3d(fig, spec):
    t = pd.read_csv(RES / "26_tau.csv")[["tau", "lo", "hi"]]; z = pd.read_csv(RES / "27_offset.csv"); z = z[z.prediction == "Stacked model"].set_index("records").loc[["Lignin reported", "Lignin not reported, lowest source removed"], ["tau", "lo", "hi"]]; t = pd.concat([t, z], ignore_index=True)
    lab = ["Stacked model (59)", "Three-model average (59)", "Elastic net (59)", "LightGBM (59)", "Global mean (59)", "Lowest source removed (58)", "Five or more records (43)", "Articles only (53)", "Lignin reported (22)", "Lignin not reported (42)"]; ax = fig.add_subplot(spec)
    for i, r in t.iterrows():
        c = C["red"] if i < 5 else C["yellow"] if i < 8 else C["purple"]; ax.plot([r.lo, r.hi], [i, i], color=c, lw=1.8, solid_capstyle="round"); ax.scatter(r.tau, i, s=24, color=c, ec=INK, lw=0.6, zorder=3)
    te = pd.read_csv(RES / "21_external_variance.csv").set_index("grouping").tau_log["lab_id"]; ax.axvline(te, color=C["teal"], lw=1.6); ax.text(te + 0.012, 4.5, "Common\nprotocol", va="center", linespacing=1.1)
    ax.set_yticks(range(len(t))); ax.set_yticklabels(lab); ax.set_ylim(len(t) - 0.5, -0.6); ax.set_xlim(0, 0.92); ticks(ax, [0, 0.2, 0.4, 0.6, 0.8], "x"); sax(ax, xlabel="Source offset, τ (ln units)"); return [ax]


def S3():
    compose("FigS3_source_errors", 170, {"a": (s3a, (36, 3, 38, 88), (0.5, 0.5)), "b": (s3b, (91, 3, 53, 36), (78, 0.5)), "c": (s3c, (91, 54, 53, 37), (78, 51.5)), "d": (s3d, (42, 113, 102, 46), (0.5, 109))})


# ---------------------------------------------------------------- S4 alternative model structures
def s4a(fig, spec):
    A = pd.read_csv(RES / "02A_target_parameterisation.csv"); A = A[A.subset == "all"].set_index(["model", "variant"]).R2; B = pd.read_csv(RES / "06B_invariant_learning.csv"); B = B[B.base == "LightGBM"].set_index("structure").R2_k0
    Q = pd.read_csv(RES / "09_invariance_learning.csv"); Q = Q[(Q.subset == "All rows") & (Q.features == "full features")].set_index("model").R2; X = pd.read_csv(RES / "10_substrate_text.csv").set_index("model").R2
    rows = [("Biodegradability target, CatBoost", A[("CatBoost", "direct_raw")], A[("CatBoost", "anchor_BD_log")]), ("Biodegradability target, LightGBM", A[("LightGBM", "direct_raw")], A[("LightGBM", "anchor_BD_log")]),
            ("Within-source target", B["Pooled"], B["Within (FE)"]), ("Source means as inputs", B["Pooled"], B["Mundlak (CRE)"]), ("Within-source target and source means", B["Pooled"], B["Within+Mundlak"]), ("Boosting with random intercept", B["Pooled"], B["GPBoost-RE"]),
            ("Source penalty, γ = 0.5", Q["AnchorLGBM_g1.0"], Q["AnchorLGBM_g0.5"]), ("Monotone constraints", Q["AnchorLGBM_g1.0"], Q["MonotoneLGBM"]), ("Substrate name as text input", X["Composition-LGBM"], X["Composition+TextSVD-LGBM"])]
    ax = fig.add_subplot(spec); right = ax.get_yaxis_transform()
    for i, (_, r, a) in enumerate(rows):
        ax.plot([r, a], [i, i], color=MUTED, lw=0.9, zorder=1); ax.scatter(r, i, s=24, color=C["blue"], ec=INK, lw=0.6, zorder=3); ax.scatter(a, i, s=24, color=C["red"], ec=INK, lw=0.6, zorder=3); ax.text(1.14, i, f"{a - r:+.3f}".replace("-", "−"), va="center", ha="right", transform=right)
    ax.text(1.14, -1.05, "ΔR$^2$", va="center", ha="right", transform=right); ax.axvline(0, color=INK, lw=0.6, ls=":"); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlim(-0.22, 0.17); ticks(ax, [-0.2, -0.1, 0, 0.1], "x"); sax(ax, xlabel="R$^2$, unseen source")
    leg(ax, [dot("blue"), dot("red")], ["Matched reference", "Alternative"], loc="lower left", at=(0, 1), dy=1, ncol=2, handletextpad=0.1); return [ax]


def s4b(fig, spec):
    R = pd.read_csv(RES / "06B_within_study_spearman.csv"); k = ["LightGBM|Pooled", "LightGBM|Within (FE)", "LightGBM|Mundlak (CRE)", "LightGBM|GPBoost-RE"]; ax = fig.add_subplot(spec)
    boxes(ax, [R[R.learner == x].rho.dropna().values for x in k], [C["blue"], C["red"], C["teal"], C["purple"]], ["Pooled", "Within-source target", "Source means as inputs", "Boosting with random intercept"], horizontal=True, s=9); ax.axvline(0, color=INK, lw=0.6, ls=":")
    ax.set_xlim(-1.06, 1.06); ticks(ax, [-1, -0.5, 0, 0.5, 1], "x"); sax(ax, xlabel="Rank correlation within a source"); return [ax]


def S4():
    compose("FigS4_alternative_models", 115, {"a": (s4a, (54, 7, 78, 46), (0.5, 0.5)), "b": (s4b, (54, 68, 78, 37), (0.5, 64.5))})


# ---------------------------------------------------------------- S5 nesting and hyperparameters
def s5a(fig, spec):
    N = pd.read_csv(RES / "23_nested_summary.csv", keep_default_na=False); O = pd.read_csv(RES / "11_lab_calibration_Stack-NNLS.csv", keep_default_na=False); ax = fig.add_subplot(spec); hs = []
    for m, mo, lab, c in [("None", "None", "No references", "blue"), ("Naive", "Naive", "Raw mean offset", "purple"), ("EB-offset", "EB-offset", "Shrunken offset", "teal"), ("HGP", "HGP (ours)", "Hierarchical GP", "red")]:
        q, r = N[N.method == m].sort_values("k"), O[O.method == mo].sort_values("k"); ax.plot(q.k, q.R2, color=C[c], lw=1.3, marker="o", ms=MS, mec=INK, mew=0.6); ax.plot(r.k, r.R2, color=C[c], lw=1.0, ls="--", marker="o", ms=3.4, mfc="white", mec=C[c], mew=0.8); hs.append((dot(c, line=True), lab))
    hs.append((Line2D([], [], color=MUTED, lw=1.0, ls="--", marker="o", mfc="white", mec=MUTED, mew=0.8, ms=3.4), "Without nesting")); ax.axhline(0, color=INK, lw=0.6, ls=":"); ax.set_xticks([1, 2, 3, 5, 8]); ax.set_ylim(-0.42, 0.42); ticks(ax, [-0.4, -0.2, 0, 0.2, 0.4])
    sax(ax, xlabel="In-house references, k", ylabel="R$^2$, remaining records"); leg(ax, [h for h, _ in hs], [l for _, l in hs], loc="lower left", at=(0, 1), dx=-6, dy=1.5, ncol=2, handlelength=2.0); return [ax]


def s5b(fig, spec):
    H = pd.read_csv(RES / "23_nested_hyper.csv"); ax = fig.add_subplot(spec); boxes(ax, [H[k].values for k in ["tau_EB", "sigma_EB", "tau_HGP", "s_HGP", "sigma_HGP"]], [C["teal"], C["teal"], C["red"], C["red"], C["red"]], ["τ", "σ", "τ", "s", "σ"])
    ax.set_ylim(-3, 111); ax.set_yticks([0, 25, 50, 75, 100]); sax(ax, ylabel="Estimate (mL g$^{-1}$ VS)", xlabel="Hyperparameter")
    leg(ax, [patch("teal"), patch("red")], ["Shrunken offset", "Hierarchical GP"], loc="lower left", at=(0, 1), dy=1.5, ncol=2); return [ax]


def S5():
    compose("FigS5_nested_validation", 71, {"a": (s5a, (14, 14, 56, 47), (0.5, 0.5)), "b": (s5b, (89, 14, 56, 47), (75, 0.5))})


# ---------------------------------------------------------------- S6 reference designs
def s6a(fig, spec):
    d = pd.read_csv(RES / "26_design_bootstrap.csv"); ax = fig.add_subplot(spec); S = [("Representative (k-medoids)", "Representative", "yellow", -0.24), ("HGP-information", "Most informative", "mauve", 0), ("Coverage (k-center)", "Widest coverage", "purple", 0.24)]
    for s, _, c, o in S:
        q = d[d.strategy == s].sort_values("k")
        for _, r in q.iterrows():
            ax.plot([r.k + o] * 2, [r.lo * 100, r.hi * 100], color=C[c], lw=1.5, solid_capstyle="round")
        ax.scatter(q.k + o, q.minus_random * 100, s=15, color=[C[c] if h < 0 else "white" for h in q.hi], ec=INK, lw=0.6, zorder=3)
    ax.axhline(0, color=INK, lw=0.6, ls=":"); ax.set_xticks(range(1, 9)); ax.set_xlim(0.45, 8.55); ax.set_ylim(-50, 24); ticks(ax, [-40, -20, 0, 20]); sax(ax, xlabel="In-house references, k", ylabel="Difference from random (points)")
    leg(ax, [dot(c, line=True) for *_, c, _ in S], [l for _, l, *_ in S], loc="lower left", at=(0, 1), dy=4.6, ncol=3, handlelength=1.6); return [ax]


def s6b(fig, spec):
    a = pd.concat([pd.read_csv(RES / "17_reference_selection_per_study.csv"), pd.read_csv(RES / "17b_reference_selection_per_study.csv")]); a = a[a.k == 5].drop_duplicates(["source", "strategy", "rep"]); g = a.groupby(["source", "strategy"])[["sae", "sae0"]].sum(); g = (100 * (1 - g.sae / g.sae0)).unstack(); ax = fig.add_subplot(spec)
    ks = [("Random", "Random", "blue"), ("Representative (k-medoids)", "Representative", "yellow"), ("HGP-information", "Most\ninformative", "mauve"), ("Coverage (k-center)", "Widest\ncoverage", "purple")]
    boxes(ax, [g[k].dropna().values for k, *_ in ks], [C[c] for *_, c in ks], [l for _, l, _ in ks], s=10, horizontal=True); ax.axvline(0, color=INK, lw=0.6, ls=":"); ax.set_xlim(-205, 70); ticks(ax, [-200, -150, -100, -50, 0, 50], "x"); sax(ax, xlabel="Reduction in MAE, k = 5 (%)"); return [ax]


def S6():
    compose("FigS6_reference_designs", 63, {"a": (s6a, (15, 9, 57, 44), (0.5, 4.5)), "b": (s6b, (99, 9, 46, 44), (77, 4.5))})


# ---------------------------------------------------------------- S7 interval coverage
def s7a(fig, spec):
    fam = DF.groupby(GROUP).substrate_family.agg(lambda s: s.mode().iat[0]); ax = fig.add_subplot(spec)
    t = pd.read_csv(RES / "27_interval_coverage_by_source.csv").rename(columns={"Sources exchangeable": "coverage"}); t["fam"] = t.source.map(fam); order = [f for f in FAMILY_COL if (t.fam == f).sum() >= 2]
    boxes(ax, [t[t.fam == f].coverage.values * 100 for f in order], [FAMILY_COL[f] for f in order], [{"agroindustrial_lignocellulosic": "Ligno-\ncellulosic", "OFMSW_food": "Food/\nOFMSW"}.get(f, FAMILY_LAB[f]) for f in order])
    for i, f_ in enumerate(order):
        ax.text(i, 108.5, f"{(t.fam == f_).sum()}", ha="center", va="center")
    ax.axhline(90, color=INK, lw=0.7, ls="--"); ax.set_ylim(-4, 113); ax.set_yticks([0, 25, 50, 75, 100]); sax(ax, ylabel="Coverage within a source (%)"); return [ax]


def s7b(fig, spec):
    p = pd.read_csv(RES / "23_nested_conformal_per_source.csv"); q = p.groupby(["source", "k", "rule"])[["coverage", "width", "n"]].mean().reset_index(); ax = fig.add_subplot(spec)
    lab = [("none", 0, "blue"), ("HGP", 1, "red"), ("HGP", 3, "red"), ("HGP", 5, "red")]
    boxes(ax, [q[(q.rule == r) & (q.k == k)].width.values for r, k, _ in lab], [C[c] for *_, c in lab], [str(k) for _, k, _ in lab]); ax.set_ylim(250, 520); ax.set_yticks([250, 300, 350, 400, 450, 500]); sax(ax, xlabel="In-house references, k", ylabel="Width of 90% interval (mL g$^{-1}$ VS)"); return [ax]


def S7():
    compose("FigS7_interval_coverage", 60, {"a": (s7a, (14, 3, 69, 47), (0.5, 0.5)), "b": (s7b, (102, 3, 43, 47), (87, 0.5))})


# ---------------------------------------------------------------- S8 external test, variants
TR = [("All sources, milled coded as mechanical", "All sources", "red"), ("Without the 2026 inter-laboratory records", "Records of the own-procedure study removed", "yellow"), ("Without the 2026 records, coded as untreated", "Removed, substrates coded as untreated", "teal")]
MO = [("Own references, raw mean", "In-house, raw mean"), ("Own references, shrunken", "In-house, shrunken"), ("Shared, other substrates", "Shared correction"), ("Median of other laboratories", "Median of others")]
DMAE = "Change in MAE with two\nreferences (mL g$^{-1}$ VS)"


def s8a(fig, spec):
    d = pd.read_csv(RES / "26_ext_substrates.csv"); ax = fig.add_subplot(spec); sub = [("SD", "Wheat straw"), ("CEL", "Cellulose"), ("SA", "Pig feed"), ("SB", "Animal feed"), ("SC", "Lipid-rich feed")]; g = d.drop_duplicates("substrate").set_index("substrate").consensus_BMP
    for i, (s, _) in enumerate(sub):
        ax.plot([g[s]] * 2, [i - 0.3, i + 0.3], color=INK, lw=1.8)
        for (t, _, c), o in zip(TR, (-0.2, 0, 0.2)):
            ax.scatter(d[(d.training == t) & (d.substrate == s)]["Average of three"], i + o, s=20, color=C[c], ec=INK, lw=0.6, zorder=3)
    ax.set_yticks(range(5)); ax.set_yticklabels([l for _, l in sub]); ax.set_ylim(-0.6, 4.6); ax.set_xlim(220, 505); ax.set_xticks([250, 300, 350, 400, 450, 500]); sax(ax, xlabel="BMP (mL g$^{-1}$ VS)")
    leg(ax, [Line2D([], [], color=INK, lw=1.8)] + [dot(c) for *_, c in TR], ["Laboratory median"] + [l for _, l, _ in TR], loc="lower left", at=(0, 1), dx=-18, dy=5, ncol=2, columnspacing=2.0); return [ax]


def s8b(fig, spec):
    d = pd.read_csv(RES / "27_shared.csv"); d = d[d.design == "random k=2"]; ax = fig.add_subplot(spec)
    for i, (m, _) in enumerate(MO):
        for (t, _, c), o in zip(TR, (-0.2, 0, 0.2)):
            r = d[(d.training == t) & (d.method == m)].iloc[0]; ax.plot([r.lo_none, r.hi_none], [i + o] * 2, color=C[c], lw=1.6, solid_capstyle="round"); ax.scatter(r.d_none, i + o, s=18, color=C[c], ec=INK, lw=0.6, zorder=3)
    ax.axvline(0, color=INK, lw=0.6, ls=":"); ax.set_yticks(range(4)); ax.set_yticklabels([l for _, l in MO]); ax.set_ylim(3.5, -0.5); ax.set_xlim(-74, 5); ticks(ax, [-60, -40, -20, 0], "x"); sax(ax, xlabel=DMAE); return [ax]


def bars(ax, V, labels, ylim, yt, series):
    for j, (v, c) in enumerate(zip(V, ["blue", "purple", "red"])):
        ax.bar(np.arange(3) + (j - 1) * 0.26, v, width=0.25, color=C[c], ec=INK, lw=0.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(labels, linespacing=1.05); ax.set_xlim(-0.55, 2.55); ax.set_ylim(*ylim); ax.set_yticks(yt); sax(ax, ylabel="MAE from median (mL g$^{-1}$ VS)")
    leg(ax, [patch(c) for c in ("blue", "purple", "red")], series, dx=1.5, dy=0.5)


SER = ["No references", "In-house, raw mean", "In-house, shrunken"]


def s8c(fig, spec):
    d = pd.read_csv(RES / "21_external_anchoring.csv", keep_default_na=False); d = d[(d.grouping == "lab_id") & (d.design != "random k=3")]; ax = fig.add_subplot(spec)
    bars(ax, [[d[(d.design == k) & (d.method == m)].MAE.iat[0] for k in ["cellulose k=1", "random k=1", "random k=2"]] for m in ("None", "Naive offset", "EB shrinkage")], ["Cellulose", "One\nrandom", "Two\nrandom"], (0, 50), [0, 10, 20, 30, 40], SER); return [ax]


LAB2 = [("Cellulose", "blue"), ("Rabbit feed", "yellow"), ("Sunflower seeds", "red"), ("Wheat straw", "purple")]


def s8d(fig, spec):
    r = pd.read_csv(ROOT / "data" / "hafner2026" / "data" / "BMP_rep.csv"); M = r[r.test == 1].groupby(["lab_id", "file_id", "substrate"]).bmp_rep.mean().groupby(["lab_id", "substrate"]).mean().unstack(); R = 100 * M / M.median(); R = R.loc[np.log(R).mean(axis=1).sort_values().index]; ax = fig.add_subplot(spec); x = np.arange(1, len(R) + 1)
    for s, c in LAB2:
        ax.scatter(x, R[s], s=11, color=C[c], ec=INK, lw=0.4, zorder=2)
    ax.scatter(x, np.exp(np.log(R).mean(axis=1)), marker="_", s=22, color=INK, lw=1.4, zorder=3); ax.axhline(100, color=INK, lw=0.6, ls=":")
    ax.set_xticks([1, 11, 21, 31]); ax.set_xlim(0, 32); ax.set_ylim(35, 262); ax.set_yticks([50, 100, 150, 200, 250]); sax(ax, xlabel="Laboratories, ranked by mean", ylabel="BMP (% of substrate median)")
    leg(ax, [dot(c, ms=3.4, mew=0.4) for _, c in LAB2] + [Line2D([], [], ls="", marker="_", color=INK, mew=1.4, ms=4.5)], [s for s, _ in LAB2] + ["Laboratory mean"], dx=1.5, dy=0.5, handletextpad=0.1); return [ax]


def s8e(fig, spec):
    d = pd.read_csv(RES / "28_correction.csv"); d = d[(d.inputs == "With theoretical BMP") & (d.laboratories == "all") & (d.design == "any two")]; ax = fig.add_subplot(spec)
    for i, (m, _) in enumerate(MO):
        for t, c, o in [("Test 1", "red", -0.14), ("Test 2", "blue", 0.14)]:
            r = d[(d.test == t) & (d.method == m)].iloc[0]; ax.plot([r.lo_none, r.hi_none], [i + o] * 2, color=C[c], lw=1.6, solid_capstyle="round"); ax.scatter(r.d_none, i + o, s=18, color=C[c], ec=INK, lw=0.6, zorder=3)
    ax.axvline(0, color=INK, lw=0.6, ls=":"); ax.set_yticks(range(4)); ax.set_yticklabels([l for _, l in MO]); ax.set_ylim(3.5, -0.5); ax.set_xlim(-72, 20); ticks(ax, [-60, -40, -20, 0, 20], "x"); sax(ax, xlabel=DMAE)
    leg(ax, [dot(c, line=True) for c in ("red", "blue")], ["First round (31)", "Second round (23)"], loc="lower left", at=(0, 1), dx=-20, dy=1.5, ncol=2, handlelength=1.6); return [ax]


def s8f(fig, spec):
    d = pd.read_csv(RES / "28_correction.csv"); d = d[(d.inputs == "With theoretical BMP") & (d.design == "any two")]; ax = fig.add_subplot(spec); gr = [("Test 1", "all", "First\n(31)"), ("Test 1", "without the two extreme ones", "First\n(29)"), ("Test 2", "all", "Second\n(23)")]
    bars(ax, [[d[(d.test == t) & (d.laboratories == g) & (d.method == m)].MAE.iat[0] for t, g, _ in gr] for m in ("Median of other laboratories", "Median of other laboratories, own references, raw mean", "Median of other laboratories, own references, shrunken")], [g[2] for g in gr], (0, 77), [0, 20, 40, 60], SER); return [ax]


def S8():
    compose("FigS8_external_variants", 177, {"a": (s8a, (24, 13, 47, 38), (0.5, 8.5)), "b": (s8b, (104, 13, 41, 38), (76, 8.5)), "c": (s8c, (14, 69, 57, 39), (0.5, 65)), "d": (s8d, (90, 69, 55, 39), (76, 65)),
                                             "e": (s8e, (30, 126, 41, 38), (0.5, 118.5)), "f": (s8f, (90, 126, 55, 38), (76, 118.5))})


# ---------------------------------------------------------------- S9 measured and theoretical BMP
def s9(sel, col, lab):
    def f(fig, spec):
        ax = fig.add_subplot(spec); d = DF[DF.bmp_theoretical.notna()]; comp = d[FRACS].sum(axis=1); mac = d.bmp_theoretical_source == "macromolecule"
        q = d[{"el": d.bmp_theoretical_source == "elemental", "hi": mac & comp.between(80, 120), "lo": mac & (comp < 80)}[sel]]
        ax.scatter(q.bmp_theoretical, q[TARGET], s=8, color=col, ec=INK, lw=0.3, alpha=0.85); ax.plot([0, 800], [0, 800], ls="--", color=MUTED, lw=0.8)
        note(ax, f"{lab}\nr = {q[TARGET].corr(q.bmp_theoretical):.2f}, n = {len(q)}\n{(q[TARGET] > q.bmp_theoretical).mean() * 100:.0f}% above theory", dx=0, dy=1.2, va="bottom")
        ax.set_xlim(0, 1050); ax.set_ylim(0, 800); ax.set_xticks([0, 250, 500, 750, 1000]); ax.set_yticks([0, 200, 400, 600, 800])
        sax(ax, xlabel="Theoretical BMP (mL g$^{-1}$ VS)", ylabel="Measured BMP (mL g$^{-1}$ VS)" if sel == "el" else None); return [ax]
    return f


def S9():
    compose("FigS9_theoretical_BMP", 63, {"a": (s9("el", C["blue"], "Elemental"), (13.5, 14, 38, 38), (0.5, 0.5)), "b": (s9("hi", C["red"], "Fractions 80–120%"), (59.5, 14, 38, 38), (53, 0.5)),
                                          "c": (s9("lo", C["yellow"], "Fractions below 80%"), (105, 14, 38, 38), (98.5, 0.5))})


# ---------------------------------------------------------------- S10 collinearity of the reported variables
VN = {"ts_pct": "TS", "vs_ts": "VS/TS", "ash_pct": "Ash", "c_pct": "C", "h_pct": "H", "o_pct": "O", "n_pct": "N", "s_pct": "S", "cn_ratio": "C/N", "cellulose_pct": "Cellulose", "hemicellulose_pct": "Hemicellulose", "lignin_pct": "Lignin", "non_lignocellulosic_pct": "Non-lignocellulosic",
      "protein_pct": "Protein", "lipid_pct": "Lipid", "carbohydrate_pct": "Carbohydrate", "soluble_saccharide_pct": "Soluble sugar", "isr_vs": "ISR", "temperature_c": "Temperature", "duration_d": "Duration"}


def s10a(fig, spec):
    v = list(VN); ax = fig.add_subplot(spec); M = DF[v].corr("spearman", min_periods=30); k = len(v)
    A = np.ma.array(M.values, mask=np.triu(np.ones((k, k), bool), 0) | np.isnan(M.values)); im = ax.imshow(A, cmap=diverging_cmap(), vmin=-1, vmax=1, aspect="auto")
    for i in range(k):
        for j in range(i):
            if np.isnan(M.values[i, j]):
                ax.plot(j, i, marker="o", ms=1.5, mec="none", color=MUTED)
            else:
                ax.text(j, i, f"{M.values[i, j]:.1f}".replace("-0.0", "0.0").replace("-", "−"), ha="center", va="center", fontsize=FS_CELL)
    ax.set_xticks(range(k - 1)); ax.set_xticklabels([VN[x] for x in v[:-1]], rotation=90); ax.set_yticks(range(1, k)); ax.set_yticklabels([VN[x] for x in v[1:]]); ax.set_xlim(-0.5, k - 1.5); ax.set_ylim(k - 0.5, 0.5); sax(ax)
    cax = ax.inset_axes([0.55, 0.88, 0.40, 0.03]); cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.set_label("Rank correlation", labelpad=2); cb.outline.set_linewidth(0.5); cax.xaxis.set_label_position("top"); ticks(cax, [-1, -0.5, 0, 0.5, 1], "x"); cax.tick_params(width=LW, length=2); return [ax]


def s10b(fig, spec):
    d = pd.read_csv(RES / "24_vif_blocks.csv"); ax = fig.add_subplot(spec); x = np.arange(len(d))
    ax.bar(x, d.VIF, color=[GROUP_COL.get(b, C["green"]) for b in d.block], ec=INK, lw=0.5, width=0.7); ax.set_xticks(x); ax.set_xticklabels([VN.get(n, n) for n in d.descriptor], rotation=90); ax.axhline(5, color=INK, lw=0.7, ls="--")
    ax.set_xlim(-0.7, len(d) - 0.3); ax.set_ylim(0, max(6, d.VIF.max() * 1.08)); sax(ax, ylabel="Variance inflation factor"); bl = list(dict.fromkeys(d.block))
    leg(ax, [Patch(fc=GROUP_COL.get(b, C["green"]), ec=INK, lw=0.5) for b in bl], [{"Protocol": "Test conditions"}.get(b, b) for b in bl], loc="lower left", at=(0, 1), dy=1.5, ncol=len(bl)); return [ax]


def S10():
    compose("FigS10_collinearity", 178, {"a": (s10a, (29, 2, 116, 82), (0.5, 0.5)), "b": (s10b, (14, 122, 131, 34), (0.5, 114.5))})


if __name__ == "__main__":
    for k in sys.argv[1:] or [f"S{i}" for i in range(1, 11)]:
        globals()[k]()
