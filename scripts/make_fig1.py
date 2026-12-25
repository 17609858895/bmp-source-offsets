"""Fig. 1 | What each source reported, and what the reporting pattern gives away."""
from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.stats import gaussian_kde, pearsonr

from fig_main import C, INK, MUTED, FAMILY_COL, FAMILY_LAB, GROUP_COL, LW, RES, cmap_from, compose, leg, sax
import fig_data as F
from bmp_common import TARGET

DF = F.data()
FAMS = ["agroindustrial_lignocellulosic", "OFMSW_food", "other", "manure", "fish", "sludge"]


def draw_a(fig, spec):
    M, meta, fam = F.fingerprint_matrix()
    cols = list(M.columns); groups = [g for g, vs in F.FP_VARS.items() for _ in vs]
    inner = spec.subgridspec(2, 3, width_ratios=[14, 4, 107], height_ratios=[9, 43], wspace=0.024, hspace=0.04)
    ax_top = fig.add_subplot(inner[0, 2]); ax_n = fig.add_subplot(inner[1, 0])
    ax_f = fig.add_subplot(inner[1, 1], sharey=ax_n); ax = fig.add_subplot(inner[1, 2], sharey=ax_n)
    nr, nc = M.shape
    img = np.ones((nr, nc, 3))
    for j, (c, g) in enumerate(zip(cols, groups)):
        col = np.array(to_rgb(GROUP_COL[g])); v = M[c].values[:, None]
        img[:, j, :] = (1 - v) + v * col
    ax.imshow(img, aspect="auto", interpolation="nearest", extent=(-0.5, nc - 0.5, nr - 0.5, -0.5))
    for j in range(nc + 1):
        ax.axvline(j - 0.5, color="white", lw=0.4)
    for i in range(nr + 1):
        ax.axhline(i - 0.5, color="white", lw=0.2)
    for b in np.cumsum([len(v) for v in F.FP_VARS.values()])[:-1]:
        ax.axvline(b - 0.5, color=INK, lw=0.6)
    sax(ax); ax.set_xticks(range(nc)); ax.set_xticklabels(["Theory" if c == "bmp_theoretical" else F.VAR_LABEL[c] for c in cols], rotation=90)
    ax.tick_params(axis="y", left=False, labelleft=False); ax.spines["left"].set_visible(False)
    cover = DF[cols].notna().mean().values * 100
    ax_top.bar(range(nc), cover, color=[GROUP_COL[g] for g in groups], ec=INK, lw=0.5, width=0.78)
    ax_top.set_xlim(-0.5, nc - 0.5); ax_top.set_ylim(0, 100); sax(ax_top)
    ax_top.spines["left"].set_visible(False); ax_top.spines["right"].set_visible(True); ax_top.yaxis.tick_right()
    ax_top.tick_params(axis="x", bottom=False, labelbottom=False); ax_top.tick_params(axis="y", right=True, left=False, labelright=True, labelleft=False)
    ax_top.set_yticks([0, 50, 100]); ax_top.set_yticklabels(["0", "50", "100%"])
    start = 0
    for g, vs in F.FP_VARS.items():
        if len(vs) > 1:
            ax_top.text(start + len(vs) / 2 - 0.5, 106, {"Protocol": "Test"}.get(g, g), ha="center", va="bottom")
        start += len(vs)
    yy = np.arange(nr)
    ax_n.barh(yy, meta.n.values, color=C["blue"], ec=INK, lw=0.3, height=0.8)
    ax_n.set_xscale("log"); ax_n.invert_xaxis(); ax_n.set_ylim(nr - 0.5, -0.5); sax(ax_n, xlabel="Records", ylabel="Sources (n = 59)")
    ax_n.set_xticks([1, 10, 100]); ax_n.set_xticklabels(["1", "", "100"]); ax_n.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax_n.tick_params(axis="y", left=False, labelleft=False)
    left = np.zeros(nr)
    for f_ in FAMS:
        v = fam[f_].values if f_ in fam else np.zeros(nr)
        ax_f.barh(yy, v, left=left, color=FAMILY_COL[f_], ec="none", height=0.86); left += v
    sax(ax_f); ax_f.set_xlim(0, 1); ax_f.set_xticks([0.5]); ax_f.set_xticklabels(["Family"], rotation=90)
    ax_f.tick_params(axis="x", length=0); ax_f.tick_params(axis="y", left=False, labelleft=False)
    for s in ["left", "bottom"]:
        ax_f.spines[s].set_visible(False)
    return [ax, ax_top, ax_n, ax_f]


def draw_b(fig, spec):
    ax = fig.add_subplot(spec)
    fams = DF.groupby("substrate_family")[TARGET].median().sort_values().index.tolist()
    rng = np.random.default_rng(1)
    for i, f_ in enumerate(fams):
        v = DF.loc[DF.substrate_family == f_, TARGET].values; col = FAMILY_COL[f_]
        xs = np.linspace(0, 1000, 300); kd = gaussian_kde(v, bw_method=0.25)(xs); kd = kd / kd.max() * 0.42
        ax.fill_between(xs, i + 0.1, i + 0.1 + kd, color=col, alpha=0.85, lw=0)
        ax.plot(xs, i + 0.1 + kd, color=INK, lw=0.5)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([q1, q3], [i, i], color=INK, lw=2.2, solid_capstyle="butt"); ax.plot(med, i, "o", ms=3.4, mfc="white", mec=INK, mew=0.7)
        ax.scatter(v, i - 0.24 + rng.uniform(-0.09, 0.09, len(v)), s=2.2, color=col, ec=INK, lw=0.1, alpha=0.8, zorder=2)
    ax.set_yticks(range(len(fams)))
    ax.set_yticklabels([f"{FAMILY_LAB[f_]} ({(DF.substrate_family == f_).sum()})" for f_ in fams])
    ax.set_xlim(0, 1000); ax.set_ylim(-0.5, len(fams) - 0.42); ax.set_xticks([0, 250, 500, 750, 1000])
    sax(ax, xlabel="Measured BMP (mL CH$_4$ g$^{-1}$ VS)")
    return [ax]


def draw_c(fig, spec):
    ax = fig.add_subplot(spec); d = DF.dropna(subset=["bmp_theoretical"]); hs = []
    for route, lab, col in [("macromolecule", "Macromolecular", C["red"]), ("elemental", "Elemental", C["blue"])]:
        q = d[d.bmp_theoretical_source.str.contains(route[:7])]
        r = pearsonr(q.bmp_theoretical, q[TARGET])[0]
        ax.scatter(q.bmp_theoretical, q[TARGET], s=6, color=col, ec=INK, lw=0.2, alpha=0.8, zorder=2)
        hs.append((Line2D([], [], marker="o", ls="", mfc=col, mec=INK, mew=0.5, ms=3.8), f"{lab}: r = {r:.2f}, n = {len(q)}".replace("-", "−")))
    ax.plot([0, 720], [0, 720], ls="--", color=MUTED, lw=0.8, zorder=1)
    ax.text(735, 690, "1:1", ha="left", va="center")
    ax.set_xlim(0, 1060); ax.set_ylim(0, 960); ax.set_xticks([0, 250, 500, 750, 1000]); ax.set_yticks([0, 200, 400, 600, 800])
    sax(ax, xlabel="Theoretical BMP (mL g$^{-1}$ VS)", ylabel="Measured BMP (mL g$^{-1}$ VS)")
    leg(ax, [h for h, _ in hs], [l for _, l in hs], dx=1.2, dy=0.5)
    return [ax]


def draw_d(fig, spec):
    c = F.confusion_fingerprint()
    order = c.groupby("true").n_source.first().sort_values(ascending=False).index.tolist()
    idx = {s: i for i, s in enumerate(order)}
    Mx = np.zeros((len(order), len(order)))
    for t, p in zip(c.true, c.pred):
        Mx[idx[t], idx[p]] += 1
    Mx = Mx / Mx.sum(1, keepdims=True)
    inner = spec.subgridspec(1, 2, width_ratios=[30, 1.6], wspace=0.08)
    ax = fig.add_subplot(inner[0]); cax = fig.add_subplot(inner[1])
    im = ax.imshow(Mx, cmap=cmap_from(C["red"]), vmin=0, vmax=1, interpolation="nearest", aspect="auto")
    ax.set_xticks([0, 10, 20, 30, 40]); ax.set_xticklabels(["1", "11", "21", "31", "41"])
    ax.set_yticks([0, 10, 20, 30, 40]); ax.set_yticklabels(["1", "11", "21", "31", "41"])
    sax(ax, xlabel="Predicted source", ylabel="True source")
    cb = fig.colorbar(im, cax=cax); cb.set_ticks([0, 0.5, 1]); cb.set_ticklabels(["0", "0.5", "1"]); cb.ax.tick_params(length=1.6, width=0.5); cb.outline.set_linewidth(0.5)
    return [ax, cax]


def draw_e(fig, spec):
    s = pd.read_csv(RES / "14_source_identifiability.csv").set_index("inputs")
    rows = [("Chance (majority class)", "Largest\nsource", C["yellow"]), ("Reporting fingerprint", "Reporting\npattern", C["purple"]),
            ("Reported values", "Reported\nvalues", C["blue"]), ("Fingerprint + values", "Pattern +\nvalues", C["teal"])]
    ax = fig.add_subplot(spec)
    for i, (k, lab, col) in enumerate(rows):
        v, b = s.loc[k, "top1_accuracy"] * 100, s.loc[k, "balanced_accuracy"] * 100
        ax.barh(i, v, color=col, ec=INK, lw=0.5, height=0.6)
        ax.plot(b, i, "o", ms=4, mfc="white", mec=INK, mew=0.7, zorder=3)
        ax.text(max(v, b) + 9, i, f"{v:.0f}", va="center", ha="left")
    ax.set_yticks(range(4)); ax.set_yticklabels([r[1] for r in rows], linespacing=1.0); ax.set_xlim(0, 126); ax.set_xticks([0, 50, 100])
    ax.set_ylim(-0.55, 3.55)
    sax(ax, xlabel="Sources identified (%)")
    leg(ax, [Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=0.7, ms=4)], ["Balanced accuracy"], loc="lower right", at=(1, 1), dy=1.4, handletextpad=0.1)
    return [ax]


def draw_f(fig, spec):
    s = pd.read_csv(RES / "06A_shortcut.csv")
    order = [("source-ID encoding", "Source\nlabel"), ("reporting fingerprint (missingness only)", "Reporting\npattern"),
             ("values only (no indicators)", "Reported\nvalues"), ("values + missingness indicators", "Pattern +\nvalues")]
    ax = fig.add_subplot(spec)
    for i, (k, _) in enumerate(order):
        a = s[(s.inputs == k) & (s.protocol == "random10")].R2.iat[0]; b = s[(s.inputs == k) & (s.protocol == "loso")].R2.iat[0]
        ax.plot([a, b], [i, i], color=MUTED, lw=1, zorder=1)
        ax.scatter([a], [i], s=22, color=C["blue"], ec=INK, lw=0.6, zorder=3); ax.scatter([b], [i], s=22, color=C["red"], ec=INK, lw=0.6, zorder=3)
        ax.text(a + 0.09, i, f"{a:.2f}", ha="left", va="center"); ax.text(b - 0.09, i, f"{b:.2f}".replace("-", "−"), ha="right", va="center", bbox=dict(fc="white", ec="none", pad=0.3), zorder=2)
    ax.axvline(0, color=INK, lw=0.6, ls=":", zorder=0.5)
    ax.set_yticks(range(4)); ax.set_yticklabels([l for _, l in order], linespacing=1.0); ax.set_ylim(-0.55, 3.55); ax.set_xlim(-0.6, 0.86); ax.set_xticks([-0.4, 0, 0.4, 0.8])
    sax(ax, xlabel="R$^2$ for BMP")
    leg(ax, [Line2D([], [], marker="o", ls="", mfc=C[c], mec=INK, mew=0.6, ms=4.4) for c in ("red", "blue")], ["Unseen source", "Random split"], loc="lower right", at=(1, 1),
        dy=1.4, ncol=2, handletextpad=0.0, columnspacing=0.5)
    return [ax]


PANELS = {"a": (draw_a, (8, 6, 128, 52.5), (0.5, 0.5)), "b": (draw_b, (30.5, 84.5, 43, 38), (0.5, 82.5)), "c": (draw_c, (88, 84.5, 56, 38), (77, 82.5)),
          "d": (draw_d, (11, 142, 32, 28), (0.5, 136)), "e": (draw_e, (66, 142, 28, 28), (50, 136)), "f": (draw_f, (113, 142, 32, 28), (97, 136))}

if __name__ == "__main__":
    compose("Fig1_reporting_fingerprint", 180, PANELS)
