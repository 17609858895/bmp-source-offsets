"""Shared data preparation, model zoo and cross-validation helpers.

Dataset: Duarte et al. (2026) compiled BMP dataset (Mendeley Data, CC BY 4.0).
Target: measured BMP, mL CH4 g-1 VS (`bmp_ml_g_vs`).
Leakage columns (target-derived) are never used as inputs.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "duarte2026" / "dataset_v1_theoretical.csv"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
SEED = 2026

TARGET = "bmp_ml_g_vs"
GROUP = "source_id"
# Target-derived or post-hoc columns: never used as model inputs.
LEAKAGE = [
    "biodegradability_factor", "biodegradability_pct", "biodegradability_plausible",
    "bmp_raw_value", "bmp_ml_g_vs_precheck", "bmp_sd", "degradability_vs_reported_theoretical",
    "bmp_relative_pct", "bmp_relative_reference", "bmp_relative_resolved",
]

NUM_RAW = [
    "ts_pct", "vs_ts", "cn_ratio", "c_pct", "h_pct", "o_pct", "n_pct", "s_pct",
    "cellulose_pct", "hemicellulose_pct", "lignin_pct", "non_lignocellulosic_pct",
    "protein_pct", "lipid_pct", "carbohydrate_pct", "soluble_saccharide_pct", "ash_pct",
    "isr_vs", "temperature_c", "duration_d",
]
NUM_ENG = ["hc_atomic", "oc_atomic", "nc_atomic", "lignocellulose_sum", "lignin_frac_lc",
           "anchor_coverage", "n_reported"]
THEORY = ["bmp_theoretical", "bmp_theoretical_elemental", "bmp_theoretical_macromolecule"]
CAT = ["substrate_family", "is_mixture", "pretreatment_category", "inoculum_category",
       "stp_normalized", "bmp_theoretical_source"]

# Feature groups used for assay-value analyses
FEATURE_GROUPS = {
    "Family/context": ["substrate_family", "is_mixture", "pretreatment_category"],
    "Solids": ["ts_pct", "vs_ts", "ash_pct"],
    "Elemental": ["c_pct", "h_pct", "o_pct", "n_pct", "s_pct", "cn_ratio", "hc_atomic", "oc_atomic", "nc_atomic"],
    "Fibre": ["cellulose_pct", "hemicellulose_pct", "lignin_pct", "non_lignocellulosic_pct",
              "lignocellulose_sum", "lignin_frac_lc"],
    "Proximate": ["protein_pct", "lipid_pct", "carbohydrate_pct", "soluble_saccharide_pct"],
    "Assay protocol": ["isr_vs", "temperature_c", "duration_d", "inoculum_category", "stp_normalized"],
    "Theoretical BMP": THEORY + ["bmp_theoretical_source", "anchor_coverage"],
}


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA, na_values=["NR"])
    # VS/TS is reported either as a fraction or as a percentage; harmonise to fraction.
    df["vs_ts"] = np.where(df["vs_ts"] > 1.0, df["vs_ts"] / 100.0, df["vs_ts"])
    df["hc_atomic"] = (df["h_pct"] / 1.008) / (df["c_pct"] / 12.011)
    df["oc_atomic"] = (df["o_pct"] / 15.999) / (df["c_pct"] / 12.011)
    df["nc_atomic"] = (df["n_pct"] / 14.007) / (df["c_pct"] / 12.011)
    lc = df[["cellulose_pct", "hemicellulose_pct", "lignin_pct"]]
    df["lignocellulose_sum"] = lc.sum(axis=1, min_count=1)
    df["lignin_frac_lc"] = df["lignin_pct"] / df["lignocellulose_sum"].replace(0, np.nan)
    comp = df[["cellulose_pct", "hemicellulose_pct", "lignin_pct", "protein_pct", "lipid_pct",
               "carbohydrate_pct"]].sum(axis=1, min_count=1)
    # Fraction of VS covered by measured organic fractions (completeness of the stoichiometric anchor)
    df["anchor_coverage"] = np.where(df["bmp_theoretical_source"] == "elemental", 1.0,
                                     np.clip(comp / 100.0, 0, 1.5))
    df.loc[df["bmp_theoretical"].isna(), "anchor_coverage"] = np.nan
    df["n_reported"] = df[NUM_RAW].notna().sum(axis=1)
    for c in CAT:
        df[c] = df[c].fillna("unknown").astype(str)
    df = df.reset_index(drop=True)
    return df


def feature_lists(include_theory: bool = True):
    num = NUM_RAW + NUM_ENG + (THEORY if include_theory else [])
    cat = CAT if include_theory else [c for c in CAT if c != "bmp_theoretical_source"]
    return num, cat


def make_preprocessor(num, cat, scale=True, indicators=True):
    num_steps = [("imp", SimpleImputer(strategy="median", add_indicator=indicators))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=5, sparse_output=False), cat),
    ], verbose_feature_names_out=False)


def regression_metrics(y, p) -> dict:
    y = np.asarray(y, float); p = np.asarray(p, float)
    return {"R2": r2_score(y, p), "RMSE": mean_squared_error(y, p) ** 0.5,
            "MAE": mean_absolute_error(y, p)}


def source_macro_metrics(df, pred, col="pred") -> dict:
    d = df[[GROUP, TARGET]].copy(); d[col] = pred
    per = d.groupby(GROUP).apply(lambda g: pd.Series({
        "n": len(g), "RMSE": mean_squared_error(g[TARGET], g[col]) ** 0.5,
        "MAE": mean_absolute_error(g[TARGET], g[col]),
        "bias": float((g[col] - g[TARGET]).mean())}))
    return {"src_median_MAE": per["MAE"].median(), "src_mean_RMSE": per["RMSE"].mean(),
            "abs_bias_median": per["bias"].abs().median()}, per


def splitter(kind: str, df: pd.DataFrame, seed=SEED):
    if kind == "random10":
        return list(KFold(10, shuffle=True, random_state=seed).split(df))
    if kind == "loso":
        g = df[GROUP].values
        return [(np.where(g != s)[0], np.where(g == s)[0]) for s in np.unique(g)]
    if kind == "group10":
        return list(GroupKFold(10).split(df, groups=df[GROUP]))
    raise ValueError(kind)


def oof_predict(model, X, y, folds, fit_kw_fn=None, n_jobs=1):
    """Out-of-fold predictions. model: sklearn-like estimator (cloned per fold)."""
    from joblib import Parallel, delayed

    def _one(tr, te):
        m = clone(model)
        kw = fit_kw_fn(tr) if fit_kw_fn else {}
        m.fit(X.iloc[tr], y[tr], **kw)
        return te, m.predict(X.iloc[te])

    out = Parallel(n_jobs=n_jobs)(delayed(_one)(tr, te) for tr, te in folds)
    pred = np.full(len(y), np.nan)
    for te, p in out:
        pred[te] = p
    return pred
