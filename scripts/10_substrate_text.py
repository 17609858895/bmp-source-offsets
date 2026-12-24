"""Step 10: does the substrate *name* carry transferable knowledge? (LOSO)

Representation: TF-IDF over word (1-2) and character (3-5) n-grams of substrate_raw + mixture_components,
fitted inside each training fold only. Learners: Ridge on text; kNN (cosine) on text;
LightGBM on [composition + text SVD]; stacking of text-ridge and composition-LGBM by inner grouped CV.
Outputs: results/10_substrate_text.csv, results/10_oof.csv
"""
import os, sys, re
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from pathlib import Path
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import GroupKFold
from lightgbm import LGBMRegressor
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import *  # noqa

df = load_data(); y = df[TARGET].values; G = df[GROUP].values
num, cat = feature_lists(True)


def clean(s):
    s = str(s).lower()
    s = re.sub(r"\(.*?\)", " ", s)            # drop parenthetical codes/conditions
    s = re.sub(r"#\d+|\d+(\.\d+)?\s*(%|mm|rpm|kg/m2|h|c)\b", " ", s)
    s = re.sub(r"[^a-z ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


TEXT = (df.substrate_raw.map(clean) + " " + df.mixture_components.fillna("").map(clean) + " " +
        df.substrate_family.str.replace("_", " ")).values


def vec():
    w = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)
    return w, c


def text_fit(tr, te):
    w, c = vec()
    Tw = w.fit_transform(TEXT[tr]); Tc = c.fit_transform(TEXT[tr])
    return hstack([Tw, Tc]).tocsr(), hstack([w.transform(TEXT[te]), c.transform(TEXT[te])]).tocsr()


def lgb():
    return LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=15, subsample=0.8,
                         subsample_freq=1, colsample_bytree=0.7, reg_lambda=2.0, verbose=-1, n_jobs=1, random_state=SEED)


def base_preds(tr, te):
    """Return dict of predictions on te from models trained on tr."""
    out = {}
    Ttr, Tte = text_fit(tr, te)
    out["Text-Ridge"] = Ridge(alpha=1.0).fit(Ttr, y[tr]).predict(Tte)
    out["Text-kNN"] = KNeighborsRegressor(n_neighbors=7, metric="cosine", weights="distance").fit(Ttr, y[tr]).predict(Tte)
    pre = make_preprocessor(num, cat, scale=False)
    A = pre.fit_transform(df.iloc[tr][num + cat]); B = pre.transform(df.iloc[te][num + cat])
    out["Composition-LGBM"] = lgb().fit(A, y[tr]).predict(B)
    k = min(30, Ttr.shape[1] - 1)
    svd = TruncatedSVD(k, random_state=SEED).fit(Ttr)
    out["Composition+TextSVD-LGBM"] = lgb().fit(np.hstack([A, svd.transform(Ttr)]), y[tr]).predict(np.hstack([B, svd.transform(Tte)]))
    return out


def fold(tr, te):
    out = base_preds(tr, te)
    # stacking weights from inner grouped CV on the training studies
    Z = {k: np.full(len(tr), np.nan) for k in ["Text-Ridge", "Text-kNN", "Composition-LGBM"]}
    for itr, ite in GroupKFold(5).split(tr, groups=G[tr]):
        o = base_preds(tr[itr], tr[ite])
        for k in Z:
            Z[k][ite] = o[k]
    from scipy.optimize import nnls
    M = np.column_stack([Z[k] for k in Z]); w, _ = nnls(M, y[tr]); w = w / w.sum()
    out["Stack(Text+Composition)"] = np.column_stack([out[k] for k in Z]) @ w
    out["_w"] = w
    return te, out


folds = splitter("loso", df)
res = Parallel(n_jobs=8, prefer="threads")(delayed(fold)(tr, te) for tr, te in folds)
names = [k for k in res[0][1] if not k.startswith("_")]
rows, P = [], {}
for n in names:
    p = np.full(len(y), np.nan)
    for te, o in res:
        p[te] = o[n]
    P[n] = p
    rows.append({"model": n, **regression_metrics(y, p), **source_macro_metrics(df, p)[0]})
W = np.mean([o["_w"] for _, o in res], axis=0)
r = pd.DataFrame(rows); r.to_csv(RESULTS / "10_substrate_text.csv", index=False)
pd.DataFrame(P).assign(row_id=df.row_id).to_csv(RESULTS / "10_oof.csv", index=False)
print(r.round(3).to_string()); print("mean stack weights [TextRidge, TextkNN, CompLGBM]:", W.round(3))
