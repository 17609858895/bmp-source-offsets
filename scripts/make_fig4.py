"""Fig. 4 | Which composition relationships hold within and between sources."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from fig_common import C, INK, MUTED, FAMILY_COL, FAMILY_LAB, GROUP_COL, RES, diverging_cmap, note, render, sax
from bmp_common import GROUP, TARGET, load_data

DF = load_data()
A = pd.read_csv(RES / "12A_within_between.csv")
DESC_GROUP = {"lignin_pct": "Fibre", "lignocellulose_sum": "Fibre", "cellulose_pct": "Fibre", "hemicellulose_pct": "Fibre",
              "protein_pct": "Proximate", "lipid_pct": "Proximate", "carbohydrate_pct": "Proximate",
              "c_pct": "Elemental", "h_pct": "Elemental", "n_pct": "Elemental", "o_pct": "Elemental", "hc_atomic": "Elemental",
              "oc_atomic": "Elemental", "cn_ratio": "Elemental", "vs_ts": "Solids", "ts_pct": "Solids", "ash_pct": "Solids",
              "bmp_theoretical": "Theoretical", "isr_vs": "Protocol", "temperature_c": "Protocol", "duration_d": "Protocol"}
NAME = {"lignin_pct": "Lignin", "lignocellulose_sum": "Lignocellulose", "cellulose_pct": "Cellulose",
        "hemicellulose_pct": "Hemicellulose", "protein_pct": "Protein", "lipid_pct": "Lipid", "carbohydrate_pct": "Carbohydrate",
        "c_pct": "C", "h_pct": "H", "n_pct": "N", "o_pct": "O", "hc_atomic": "H/C", "oc_atomic": "O/C", "cn_ratio": "C/N",
        "vs_ts": "VS/TS", "ts_pct": "TS", "ash_pct": "Ash", "bmp_theoretical": "Theoretical BMP", "isr_vs": "ISR",
        "temperature_c": "Temperature", "duration_d": "Duration"}


def draw_a(fig, spec):
    d = A[(A.sd_within_frac >= 0.15) & np.isfinite(A.lo_between) & ((A.hi_between - A.lo_between) < 400)]
    ax = fig.add_subplot(spec); lim = (-110, 110)
    ax.plot(lim, lim, ls="--", color=MUTED, lw=1.3, zorder=0); ax.axhline(0, color=INK, lw=0.8, ls=":"); ax.axvline(0, color=INK, lw=0.8, ls=":")
    lab = {"lignin_pct": (-9, 10), "h_pct": (9, 9), "protein_pct": (-9, 8), "cn_ratio": (9, -14), "lipid_pct": (9, 7), "lignocellulose_sum": (9, 9), "n_pct": (9, -15)}
    for _, r in d.iterrows():
        k = r.descriptor in lab; col = GROUP_COL[DESC_GROUP[r.descriptor]]
        ax.plot([r.lo_within, r.hi_within], [r.beta_between] * 2, color=col, lw=1.9 if k else 0.9, alpha=1 if k else 0.65, zorder=1)
        ax.plot([r.beta_within] * 2, [r.lo_between, r.hi_between], color=col, lw=1.9 if k else 0.9, alpha=1 if k else 0.65, zorder=1)
        ax.scatter(r.beta_within, r.beta_between, s=90 if k else 42, color=col, ec=INK, lw=1.0, zorder=3, marker="D" if r.p_diff < 0.1 else "o")
        if k:
            dx, dy = lab[r.descriptor]
            ax.annotate(NAME[r.descriptor], (r.beta_within, r.beta_between), xytext=(dx, dy), textcoords="offset points", fontsize=11, fontweight="bold",
                        color=INK, ha="left" if dx > 0 else "right", zorder=5)
    ax.set_xlim(-75, 72); ax.set_ylim(-112, 112); ax.set_xticks([-60, -30, 0, 30, 60]); ax.set_yticks([-100, -50, 0, 50, 100])
    sax(ax, xlabel="Within-source effect (mL g$^{-1}$ per SD)", ylabel="Between-source effect (mL g$^{-1}$ per SD)")
    gs = ["Fibre", "Elemental", "Proximate", "Solids", "Theoretical"]
    ax.legend([Line2D([], [], marker="o", ls="", mfc=GROUP_COL[g], mec=INK, ms=8) for g in gs] + [Line2D([], [], marker="D", ls="", mfc="white", mec=INK, ms=7)],
              gs + ["Slopes differ (P < 0.1)"], loc="upper left", fontsize=10.5, frameon=False, handletextpad=0.2, borderaxespad=0.1)
    return [ax]


def draw_b(fig, spec):
    ax = fig.add_subplot(spec); d = DF.dropna(subset=["lignin_pct"]); rows = []
    ax.scatter(d.lignin_pct, d[TARGET], s=11, color=MUTED, ec="none", alpha=0.28, zorder=1)
    for s, g in d.groupby(GROUP):
        if len(g) >= 4 and g.lignin_pct.max() - g.lignin_pct.min() >= 3:
            b1, b0 = np.polyfit(g.lignin_pct, g[TARGET], 1); xs = np.array([g.lignin_pct.min(), g.lignin_pct.max()]); fam = g.substrate_family.mode().iat[0]
            ax.plot(xs, b0 + b1 * xs, color=FAMILY_COL[fam], lw=2.0, zorder=2); rows.append({"source_id": s, "n": len(g), "slope": b1, "family": fam})
    t = pd.DataFrame(rows); t.to_csv(RES / "fig_cache" / "lignin_slopes_fig4b.csv", index=False)
    bw = A.loc[A.descriptor == "lignin_pct", "beta_within"].iat[0] / d.lignin_pct.std()
    xs = np.linspace(0, 46, 10); ax.plot(xs, d[TARGET].mean() + bw * (xs - d.lignin_pct.mean()), color=INK, lw=3.2, zorder=3)
    note(ax, f"{(t.slope < 0).sum()} of {len(t)} source slopes negative\nWithin-source slope {bw:.1f} mL g$^{{-1}}$ per %".replace("-5", "−5"), loc="tr")
    ax.set_xlim(0, 48); ax.set_ylim(0, 640); ax.set_xticks([0, 10, 20, 30, 40]); ax.set_yticks([0, 200, 400, 600])
    fams = [f for f in FAMILY_COL if f in set(t.family)]
    ax.legend([Line2D([], [], color=INK, lw=3.2)] + [Line2D([], [], color=FAMILY_COL[f], lw=2.4) for f in fams], ["Pooled within source"] + [FAMILY_LAB[f] for f in fams],
              loc="upper right", bbox_to_anchor=(1.0, 0.845), fontsize=10.5, frameon=False, handlelength=1.4, borderaxespad=0.1)
    sax(ax, xlabel="Lignin (% VS)", ylabel="Measured BMP (mL g$^{-1}$ VS)")
    return [ax]


def draw_c(fig, spec):
    s = pd.read_csv(RES / "08_signal_map.csv").set_index("subset")
    rows = [("All", "All records"), ("Lignin reported", "Lignin reported"), ("Fibre (C+H+L) reported", "Fibre reported"), ("Elemental CHNO reported", "Elements reported"),
            ("Proximate (protein+lipid) reported", "Proximate reported"), ("Lignocellulosic family", "Lignocellulosic"), ("Four non-lignocellulosic families", "Other families"),
            ("Single substrates (no mixture)", "Single substrates"), ("Primary articles only", "Articles only")]
    cols = [("FamilyMean_R2_loso", "Family\nmean"), ("LGBM_R2_loso", "Light-\nGBM"), ("LigninLinear_R2_loso", "Lignin\nonly")]
    M = s.loc[[r for r, _ in rows], [c for c, _ in cols]].values
    ax = fig.add_subplot(spec)
    ax.imshow(np.where(np.isnan(M), 0, M), cmap=diverging_cmap(), vmin=-0.35, vmax=0.35, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isnan(M[i, j]):
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc="white", ec=MUTED, hatch="////", lw=0.4))
            else:
                ax.text(j, i, f"{M[i, j]:.2f}".replace("-", "−"), ha="center", va="center", fontsize=10.5, fontweight="bold", color=INK)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([l for _, l in cols])
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{l} ({int(s.loc[r, 'n_sources'])})" for r, l in rows])
    sax(ax, tick=10.5)
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_visible(False)
    return [ax]


def draw_d(fig, spec):
    a = pd.read_csv(RES / "27_ablation.csv"); a = a[a.model == "Average of three"].set_index("setting")
    order = [("Without Fibre", "Fibre", "Fibre"), ("Without lignin", "Fibre", "Lignin"), ("Without Assay protocol", "Protocol", "Test conditions"), ("Without Theoretical BMP", "Theoretical", "Theoretical"), ("Without Solids", "Solids", "Solids"),
             ("Without Elemental", "Elemental", "Elemental"), ("Without Proximate", "Proximate", "Proximate")]
    ax = fig.add_subplot(spec)
    for i, (g, col, lab) in enumerate(order):
        r = a.loc[g]; ax.barh(i, r.dR2, color=GROUP_COL[col], ec=INK, lw=0.9, height=0.64); ax.plot([r.lo, r.hi], [i, i], color=INK, lw=1.4, zorder=3)
    ax.axvline(0, color=INK, lw=1); ax.set_yticks(range(len(order))); ax.set_yticklabels([l for *_, l in order]); ax.invert_yaxis()
    ax.set_xlim(-0.165, 0.055); ax.set_xticks([-0.15, -0.1, -0.05, 0, 0.05]); ax.set_xticklabels(["−0.15", "", "−0.05", "0", ""]); sax(ax, xlabel="ΔR$^2$ when removed", tick=10.5)
    return [ax]


def draw_e(fig, spec):
    d = A.sort_values("sd_within_frac"); ax = fig.add_subplot(spec)
    ax.barh(range(len(d)), d.sd_within_frac * 100, color=[GROUP_COL[DESC_GROUP[x]] for x in d.descriptor], ec=INK, lw=0.7, height=0.74)
    ax.set_yticks(range(len(d))); ax.set_yticklabels([NAME[x] for x in d.descriptor]); ax.set_ylim(-0.6, len(d) - 0.4)
    ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100]); sax(ax, xlabel="Within-source variance (%)", tick=10)
    ax.legend([Patch(fc=GROUP_COL["Protocol"], ec=INK)], ["Test conditions"], loc="lower right", fontsize=10.5, frameon=False, handlelength=1.1)
    return [ax]


def layout(fig):
    gs = fig.add_gridspec(2, 1, height_ratios=[1.12, 1], hspace=0.28)
    top = gs[0].subgridspec(1, 2, width_ratios=[1.12, 1], wspace=0.22); bot = gs[1].subgridspec(1, 3, width_ratios=[0.85, 0.95, 1.05], wspace=0.60)
    return {"a": top[0], "b": top[1], "c": bot[0], "d": bot[1], "e": bot[2]}


if __name__ == "__main__":
    render("Fig4_transferable_signals", (12.6, 10.8), layout,
           {"a": (draw_a, (6.4, 5.6)), "b": (draw_b, (6.0, 5.2)), "c": (draw_c, (4.4, 4.8)), "d": (draw_d, (4.8, 3.8)), "e": (draw_e, (4.8, 5.2))},
           rows=[["a", "b"], ["c", "d", "e"]])
