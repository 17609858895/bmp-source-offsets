"""Step 6A: study confounding -- shortcut diagnosis (Part B moved to 06b_invariant_learning.py).

A. Shortcut diagnosis under random 10-fold CV vs LOSO:
   - source-ID target encoding (upper bound of 'recognise the study')
   - reporting fingerprint: missingness indicators only (no measured values)
   - values only (no indicators) vs values + indicators
B. Learners for a new study (LOSO), all CatBoost on log BMP:
   - Pooled            : fit on log y
   - Within (FE)       : fit on log y minus training-study mean (study-invariant contrasts)
   - Mundlak (CRE)     : pooled + study means of key composition features (label-free, transductive)
   - Within+Mundlak    : within contrasts + between part learned from study means (two-stage)
   Metrics: absolute R2 (k=0), within-study Spearman / pairwise concordance, and k-shot EB R2.
Outputs: results/06A_shortcut.csv, results/06B_invariant_learning.csv, results/06B_oof.csv
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import ElasticNet
from catboost import CatBoostRegressor
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import *  # noqa

df = load_data()
y = df[TARGET].values; ly = np.log(y)
G = df[GROUP].values
num, cat = feature_lists(True)
MEAS = [c for c in NUM_RAW + THEORY]
rng = np.random.default_rng(SEED)


def cb(threads=1, it=600):
    return CatBoostRegressor(iterations=it, learning_rate=0.04, depth=5, l2_leaf_reg=5, verbose=0,
                             random_seed=SEED, thread_count=threads)


# ---------------- A. shortcut diagnosis ----------------
miss = df[MEAS].isna().astype(int).add_prefix("miss_")
XA = {
    "source-ID encoding": None,
    "reporting fingerprint (missingness only)": pd.concat([miss, df[["substrate_family"]]], axis=1),
    "values only (no indicators)": df[num + cat],
    "values + missingness indicators": pd.concat([df[num + cat], miss], axis=1),
}


def fit_pred(Xdf, tr, te):
    catc = [c for c in Xdf.columns if Xdf[c].dtype == object]
    m = cb(); m.fit(Xdf.iloc[tr], ly[tr], cat_features=catc)
    return te, m.predict(Xdf.iloc[te])


rowsA = []
for proto in ["random10", "loso"]:
    folds = splitter(proto, df)
    for name, Xd in XA.items():
        if Xd is None:
            p = np.full(len(y), np.nan)
            for tr, te in folds:
                mu = pd.Series(ly[tr]).groupby(G[tr]).mean()
                p[te] = pd.Series(G[te]).map(mu).fillna(ly[tr].mean()).values
        else:
            out = Parallel(n_jobs=16)(delayed(fit_pred)(Xd, tr, te) for tr, te in folds)
            p = np.full(len(y), np.nan)
            for te, pp in out:
                p[te] = pp
        met = regression_metrics(y, np.exp(p))
        rowsA.append({"protocol": proto, "inputs": name, **met})
        print(proto, name, round(met["R2"], 3), flush=True)
pd.DataFrame(rowsA).to_csv(RESULTS / "06A_shortcut.csv", index=False)
# Part B (study-invariant learners) lives in 06b_invariant_learning.py (lighter LightGBM implementation).
