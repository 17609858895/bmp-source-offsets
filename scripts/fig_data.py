"""Figure data preparation (cached in results/fig_cache). Every number plotted comes from results/*.csv
or from the cached tables written here."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import load_data, NUM_RAW, THEORY, TARGET, GROUP, SEED, RESULTS  # noqa: E402

CACHE = RESULTS / "fig_cache"; CACHE.mkdir(parents=True, exist_ok=True)

FP_VARS = {  # fingerprint matrix columns, grouped
    "Solids": ["ts_pct", "vs_ts", "ash_pct"],
    "Elemental": ["c_pct", "h_pct", "o_pct", "n_pct", "s_pct", "cn_ratio"],
    "Fibre": ["cellulose_pct", "hemicellulose_pct", "lignin_pct", "non_lignocellulosic_pct"],
    "Proximate": ["protein_pct", "lipid_pct", "carbohydrate_pct", "soluble_saccharide_pct"],
    "Protocol": ["isr_vs", "temperature_c", "duration_d", "inoculum_known", "stp_known"],
    "Theoretical": ["bmp_theoretical"],
}
VAR_LABEL = {"ts_pct": "TS", "vs_ts": "VS/TS", "ash_pct": "Ash", "c_pct": "C", "h_pct": "H", "o_pct": "O",
             "n_pct": "N", "s_pct": "S", "cn_ratio": "C/N", "cellulose_pct": "Cellulose",
             "hemicellulose_pct": "Hemicellulose", "lignin_pct": "Lignin", "non_lignocellulosic_pct": "Non-LC",
             "protein_pct": "Protein", "lipid_pct": "Lipid", "carbohydrate_pct": "Carbohydrate",
             "soluble_saccharide_pct": "Soluble sugar", "isr_vs": "ISR", "temperature_c": "Temperature",
             "duration_d": "Duration", "inoculum_known": "Inoculum", "stp_known": "STP basis",
             "bmp_theoretical": "Theoretical BMP"}


def data():
    df = load_data()
    df["inoculum_known"] = np.where(df.inoculum_category != "not_stated", 1.0, np.nan)
    df["stp_known"] = np.where(df.stp_normalized.isin(["yes"]), 1.0, np.nan)
    return df


def fingerprint_matrix():
    f = CACHE / "fp_matrix.csv"
    df = data()
    cols = [c for g in FP_VARS.values() for c in g]
    M = df[cols].notna().groupby(df[GROUP]).mean()
    meta = df.groupby(GROUP).agg(n=(TARGET, "size"), family=("substrate_family", lambda s: s.mode().iat[0]),
                                 stype=("source_type", "first"),
                                 route=("extraction_method", lambda s: s.fillna("unknown").mode().iat[0]))
    fam = pd.crosstab(df[GROUP], df.substrate_family, normalize="index")
    # order rows: hierarchical clustering on reporting fractions
    from scipy.cluster.hierarchy import linkage, leaves_list
    order = M.index[leaves_list(linkage(M.values, "average", metric="cityblock"))]
    M, meta, fam = M.loc[order], meta.loc[order], fam.loc[order]
    M.to_csv(f)
    return M, meta, fam


def confusion_fingerprint():
    f = CACHE / "confusion_fingerprint.csv"
    if f.exists():
        return pd.read_csv(f)
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    df = data(); cnt = df[GROUP].value_counts(); d = df[df[GROUP].map(cnt) >= 5].reset_index(drop=True)
    fp = d[NUM_RAW + THEORY].notna().astype(int)
    pred = cross_val_predict(RandomForestClassifier(300, n_jobs=2, random_state=SEED, class_weight="balanced"),
                             fp, d[GROUP].values, cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    out = pd.DataFrame({"true": d[GROUP].values, "pred": pred, "n_source": d[GROUP].map(cnt).values})
    out.to_csv(f, index=False)
    return out


def paired_pretreatment():
    df = data()

    def stem(s):
        s = s.lower(); s = re.sub(r"\(.*?\)", "", s)
        s = re.sub(r"pretreated|untreated|treated|raw|phase \d|test \d|#\d", "", s)
        return re.sub(r"[^a-z ]", "", s).strip()[:18]
    d = df.assign(stem=df.substrate_raw.map(stem), T=(df.pretreatment_category != "none").astype(int))
    rows = []
    for (s, st), g in d.groupby([GROUP, "stem"]):
        if g["T"].nunique() == 2:
            rows.append({"source": s, "stem": st, "untreated": g[g["T"] == 0][TARGET].mean(),
                         "treated": g[g["T"] == 1][TARGET].mean(),
                         "type": g[g["T"] == 1].pretreatment_category.mode().iat[0]})
    return pd.DataFrame(rows)


def coverage_ecdf_bands(B=2000):
    f = CACHE / "coverage_ecdf.csv"
    if f.exists():
        return pd.read_csv(f)
    per = pd.read_csv(RESULTS / "27_interval_coverage_by_source.csv").melt(id_vars="source", var_name="rule", value_name="coverage")
    grid = np.linspace(0, 1, 101); rng = np.random.default_rng(SEED); rows = []
    for rule, g in per.groupby("rule"):
        v = g.coverage.values
        ec = np.array([(v <= x).mean() for x in grid])
        bs = np.array([[(s <= x).mean() for x in grid] for s in (rng.choice(v, len(v)) for _ in range(B))])
        for x, e, lo, hi in zip(grid, ec, np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)):
            rows.append({"rule": rule, "x": x, "ecdf": e, "lo": lo, "hi": hi})
    out = pd.DataFrame(rows); out.to_csv(f, index=False)
    return out


def external_per_lab():
    O = pd.read_csv(RESULTS / "22_external_pipeline_per_lab.csv")
    q = O[O.design == "random k=2"].groupby(["lab", "method"])[["sae", "n"]].mean()
    q = (q.sae / q.n).unstack()
    return q
