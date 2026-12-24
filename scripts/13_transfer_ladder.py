"""Step 13: transfer ladder -- how far can a literature-trained BMP model travel?

Levels (increasing distance between training and test records):
  Random rows (10-fold) -> Leave-one-source-out -> Leave-one-family-out ->
  Secondary compilations -> primary articles, Primary -> secondary,
  LLM-extracted -> manually mapped, Mapped -> LLM-extracted
Light learners only (machine is shared): Mean, Family mean, ElasticNet, ExtraTrees, LightGBM, Avg3.
Outputs: results/13_transfer_ladder.csv
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import ExtraTreesRegressor
from lightgbm import LGBMRegressor

sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import *  # noqa

df = load_data(); y = df[TARGET].values
num, cat = feature_lists(True)
X = df[num + cat]


def models():
    return {
        "ElasticNet": Pipeline([("pre", make_preprocessor(num, cat, True)), ("m", ElasticNet(alpha=0.5, l1_ratio=0.5, max_iter=20000))]),
        "ExtraTrees": Pipeline([("pre", make_preprocessor(num, cat, False)), ("m", ExtraTreesRegressor(200, min_samples_leaf=3, max_features=0.5, n_jobs=2, random_state=SEED))]),
        "LightGBM": Pipeline([("pre", make_preprocessor(num, cat, False)), ("m", LGBMRegressor(n_estimators=300, learning_rate=0.04, num_leaves=15, min_child_samples=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=2.0, verbose=-1, n_jobs=2, random_state=SEED))]),
    }


def split_masks():
    out = {"Random rows": splitter("random10", df), "Leave-one-source-out": splitter("loso", df)}
    fam = df.substrate_family.values
    out["Leave-one-family-out"] = [(np.where(fam != f)[0], np.where(fam == f)[0]) for f in np.unique(fam)]
    st = df.source_type.values
    out["Secondary -> primary"] = [(np.where(st == "secondary_dataset")[0], np.where(st == "primary_article")[0])]
    out["Primary -> secondary"] = [(np.where(st == "primary_article")[0], np.where(st == "secondary_dataset")[0])]
    ex = df.extraction_method.fillna("unknown").values
    out["LLM-extracted -> mapped"] = [(np.where(ex == "gemini_stage4")[0], np.where(ex == "mapping")[0])]
    out["Mapped -> LLM-extracted"] = [(np.where(ex == "mapping")[0], np.where(ex == "gemini_stage4")[0])]
    return out


rows = []
for level, folds in split_masks().items():
    P = {k: np.full(len(y), np.nan) for k in ["Mean", "Family mean", "ElasticNet", "ExtraTrees", "LightGBM"]}
    for tr, te in folds:
        P["Mean"][te] = y[tr].mean()
        fm = pd.Series(y[tr]).groupby(df.substrate_family.values[tr]).mean()
        P["Family mean"][te] = df.substrate_family.iloc[te].map(fm).fillna(y[tr].mean()).values
        for n, m in models().items():
            P[n][te] = m.fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    P["Avg3"] = (P["ElasticNet"] + P["ExtraTrees"] + P["LightGBM"]) / 3
    ev = np.where(~np.isnan(P["Mean"]))[0]
    for n, p in P.items():
        rows.append({"level": level, "model": n, "n_test": len(ev), **regression_metrics(y[ev], p[ev])})
    print(level, {n: round(regression_metrics(y[ev], p[ev])["R2"], 3) for n, p in P.items()}, flush=True)
r = pd.DataFrame(rows); r.to_csv(RESULTS / "13_transfer_ladder.csv", index=False)
pd.set_option("display.width", 220)
print(r.pivot(index="model", columns="level", values="R2").round(3).to_string())
