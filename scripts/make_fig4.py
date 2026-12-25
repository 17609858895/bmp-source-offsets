"""Fig. 4 | Which composition relationships hold within and between sources."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from fig_main import C, FAMILY_COL, FAMILY_LAB, GROUP_COL, INK, MUTED, RES, compose, diverging_cmap, leg, note, sax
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
    ax.plot(lim, lim, ls="--", color=MUTED, lw=0.8, zorder=0); ax.axhline(0, color=INK, lw=0.5, ls=":"); ax.axvline(0, color=INK, lw=0.5, ls=":")
    lab = {"lignin_pct": (-4, 5), "h_pct": (5, 5), "protein_pct": (-5, 5), "cn_ratio": (5, -9), "lipid_pct": (5, 4), "lignocellulose_sum": (0, 0), "n_pct": (5, -9)}
    for _, r in d.iterrows():
        k = r.descriptor in lab; col = GROUP_COL[DESC_GROUP[r.descriptor]]
        ax.plot([r.lo_within, r.hi_within], [r.beta_between] * 2, color=col, lw=1.2 if k else 0.6, alpha=1 if k else 0.65, zorder=1)
        ax.plot([r.beta_within] * 2, [r.lo_between, r.hi_between], color=col, lw=1.2 if k else 0.6, alpha=1 if k else 0.65, zorder=1)
        ax.scatter(r.beta_within, r.beta_between, s=26 if k else 13, color=col, ec=INK, lw=0.6, zorder=3, marker="D" if r.p_diff < 0.1 else "o")
        if k:
            dx, dy = lab[r.descriptor]; o = dict(color=INK, zorder=5, bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.2))
            if dx:
                ax.annotate(NAME[r.descriptor], (r.beta_within, r.beta_between), xytext=(dx, dy), textcoords="offset points", ha="left" if dx > 0 else "right", **o)
            else:
                ax.text(r.beta_within, r.hi_between + 4, NAME[r.descriptor], ha="center", va="bottom", **o)
    ax.set_xlim(-84, 74); ax.set_ylim(-112, 112); ax.set_xticks([-60, -30, 0, 30, 60]); ax.set_yticks([-100, -50, 0, 50, 100])
    sax(ax, xlabel="Within-source effect (mL g$^{-1}$ per SD)", ylabel="Between-source effect (mL g$^{-1}$ per SD)")
    gs = ["Fibre", "Elemental", "Proximate", "Solids", "Theoretical"]  # filled by columns
    leg(ax, [Line2D([], [], marker="o", ls="", mfc=GROUP_COL[g], mec=INK, mew=0.5, ms=4.4) for g in gs] + [Line2D([], [], marker="D", ls="", mfc="white", mec=INK, mew=0.6, ms=3.8)],
        gs + ["Slopes differ (P < 0.1)"], loc="lower left", at=(0, 1), dx=-9, dy=1.5, ncol=3, handletextpad=0.1)
    return [ax]


def draw_b(fig, spec):
    ax = fig.add_subplot(spec); d = DF.dropna(subset=["lignin_pct"]); rows = []
    ax.scatter(d.lignin_pct, d[TARGET], s=4, color=MUTED, ec="none", alpha=0.28, zorder=1)
    for s, g in d.groupby(GROUP):
        if len(g) >= 4 and g.lignin_pct.max() - g.lignin_pct.min() >= 3:
            b1, b0 = np.polyfit(g.lignin_pct, g[TARGET], 1); xs = np.array([g.lignin_pct.min(), g.lignin_pct.max()]); fam = g.substrate_family.mode().iat[0]
            ax.plot(xs, b0 + b1 * xs, color=FAMILY_COL[fam], lw=1.2, zorder=2); rows.append({"source_id": s, "n": len(g), "slope": b1, "family": fam})
    t = pd.DataFrame(rows); t.to_csv(RES / "fig_cache" / "lignin_slopes_fig4b.csv", index=False)
    bw = A.loc[A.descriptor == "lignin_pct", "beta_within"].iat[0] / d.lignin_pct.std()
    xs = np.linspace(0, 46, 10); ax.plot(xs, d[TARGET].mean() + bw * (xs - d.lignin_pct.mean()), color=INK, lw=1.9, zorder=3)
    note(ax, f"{(t.slope < 0).sum()} of {len(t)} source slopes negative\nWithin-source slope {bw:.1f} mL g$^{{-1}}$ per %".replace("-5", "−5"), x=1, dx=0, dy=1.6, ha="right", va="bottom")
    ax.set_xlim(0, 48); ax.set_ylim(0, 640); ax.set_xticks([0, 10, 20, 30, 40]); ax.set_yticks([0, 200, 400, 600])
    fams = [f for f in FAMILY_COL if f in set(t.family)]
    leg(ax, [Line2D([], [], color=INK, lw=1.9)] + [Line2D([], [], color=FAMILY_COL[f], lw=1.4) for f in fams], ["Pooled within source"] + [FAMILY_LAB[f] for f in fams],
        loc="upper right", dy=0)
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
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc="white", ec=MUTED, hatch="////", lw=0.3))
            else:
                ax.text(j, i, f"{M[i, j]:.2f}".replace("-", "−"), ha="center", va="center")
    sax(ax); ax.set_xticks(range(len(cols))); ax.set_xticklabels([l for _, l in cols], linespacing=1.05)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{l} ({int(s.loc[r, 'n_sources'])})" for r, l in rows])
    for sp in ["left", "bottom"]:
        ax.spines[sp].set_visible(False)
    return [ax]


def draw_d(fig, spec):
    a = pd.read_csv(RES / "27_ablation.csv"); a = a[a.model == "Average of three"].set_index("setting")
    order = [("Without Fibre", "Fibre", "Fibre"), ("Without lignin", "Fibre", "Lignin"), ("Without Assay protocol", "Protocol", "Test conditions"), ("Without Theoretical BMP", "Theoretical", "Theoretical"), ("Without Solids", "Solids", "Solids"),
             ("Without Elemental", "Elemental", "Elemental"), ("Without Proximate", "Proximate", "Proximate")]
    ax = fig.add_subplot(spec)
    for i, (g, col, lab) in enumerate(order):
        r = a.loc[g]; ax.barh(i, r.dR2, color=GROUP_COL[col], ec=INK, lw=0.5, height=0.62); ax.plot([r.lo, r.hi], [i, i], color=INK, lw=0.8, zorder=3)
    ax.axvline(0, color=INK, lw=0.6); ax.set_yticks(range(len(order))); ax.set_yticklabels([l for *_, l in order]); ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(-0.165, 0.055); ax.set_xticks([-0.15, -0.1, -0.05, 0, 0.05]); ax.set_xticklabels(["−0.15", "−0.10", "−0.05", "0", "0.05"]); sax(ax, xlabel="ΔR$^2$ when removed")
    return [ax]


def draw_e(fig, spec):
    d = A.sort_values("sd_within_frac", ascending=False); ax = fig.add_subplot(spec)
    ax.bar(range(len(d)), d.sd_within_frac * 100, color=[GROUP_COL[DESC_GROUP[x]] for x in d.descriptor], ec=INK, lw=0.5, width=0.74)
    ax.set_xticks(range(len(d))); ax.set_xticklabels([NAME[x] for x in d.descriptor], rotation=45, ha="right", rotation_mode="anchor"); ax.set_xlim(-0.7, len(d) - 0.3)
    ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100]); sax(ax, ylabel="Within-source\nvariance (%)")
    leg(ax, [Patch(fc=GROUP_COL["Protocol"], ec=INK, lw=0.5)], ["Test conditions"], loc="upper right")
    return [ax]


PANELS = {"a": (draw_a, (14, 11, 57, 49), (0.5, 0.5)), "b": (draw_b, (87, 11, 58, 49), (75, 0.5)),
          "c": (draw_c, (33.5, 77, 37, 42), (0.5, 75)), "d": (draw_d, (99, 77, 43, 42), (75, 75)), "e": (draw_e, (16, 133.5, 129, 24), (0.5, 131.5))}

if __name__ == "__main__":
    compose("Fig4_transferable_signals", 176, PANELS)
