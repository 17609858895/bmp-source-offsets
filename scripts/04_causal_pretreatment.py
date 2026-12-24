"""Step 4: does pooled literature ML recover the pretreatment effect?

Estimands (outcome = log BMP, treatment = any reported pretreatment vs none):
  naive      : difference in mean log BMP, all rows
  pooled DML : partially linear DML, composition/protocol controls, no study adjustment
  within DML : DML after within-study demeaning (study fixed effects), studies with both arms only
  paired     : within-study log-ratio of pretreated vs untreated records of the same substrate stem
Outputs: results/04_pretreatment_effects.csv
"""
import sys, re
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold
from lightgbm import LGBMRegressor, LGBMClassifier
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import *  # noqa

df = load_data()
ly = np.log(df[TARGET].values)
T = (df["pretreatment_category"] != "none").astype(float).values
G = df[GROUP].values
num, cat = feature_lists(True)
ctrl_cat = [c for c in cat if c != "pretreatment_category"]
Xc = make_preprocessor(num, ctrl_cat, scale=False).fit_transform(df[num + ctrl_cat])


def dml_plr(y, t, X, groups, n_folds=5, demean=False, seed=SEED):
    y = y.copy(); t = t.copy()
    if demean:
        gy = pd.Series(y).groupby(groups).transform("mean").values
        gt = pd.Series(t).groupby(groups).transform("mean").values
        y, t = y - gy, t - gt
    ry = np.zeros_like(y); rt = np.zeros_like(t)
    for tr, te in GroupKFold(n_folds).split(X, groups=groups):
        my = LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=10,
                           verbose=-1, random_state=seed).fit(X[tr], y[tr])
        mt = LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=10,
                           verbose=-1, random_state=seed).fit(X[tr], t[tr])
        ry[te] = y[te] - my.predict(X[te]); rt[te] = t[te] - mt.predict(X[te])
    ols = sm.OLS(ry, rt).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(groups)[0]})
    return float(ols.params[0]), float(ols.bse[0]), len(y)


rows = []
d_naive = ly[T == 1].mean() - ly[T == 0].mean()
rows.append({"estimator": "naive pooled difference", "theta": d_naive, "se": np.nan, "n": len(ly),
             "n_studies": len(np.unique(G))})
th, se, n = dml_plr(ly, T, Xc, G)
rows.append({"estimator": "pooled DML (no study adjustment)", "theta": th, "se": se, "n": n,
             "n_studies": len(np.unique(G))})
both = pd.Series(T).groupby(G).agg(lambda s: 0 < s.mean() < 1)
keep = np.isin(G, both[both].index)
th, se, n = dml_plr(ly[keep], T[keep], Xc[keep], G[keep], n_folds=min(5, both.sum()), demean=True)
rows.append({"estimator": "within-study DML (study FE)", "theta": th, "se": se, "n": n,
             "n_studies": int(both.sum())})

# paired within-study contrasts (same substrate stem)
def stem(s):
    s = s.lower()
    s = re.sub(r"\(.*?\)", "", s)
    s = re.sub(r"pretreated|untreated|treated|raw|phase \d|test \d|#\d", "", s)
    return re.sub(r"[^a-z ]", "", s).strip()[:18]
d = df.assign(stem=df.substrate_raw.map(stem), ly=ly, T=T)
pairs = []
for (s, st), g in d.groupby([GROUP, "stem"]):
    if g["T"].nunique() == 2:
        pairs.append({"source": s, "stem": st, "lr": g[g["T"] == 1].ly.mean() - g[g["T"] == 0].ly.mean(),
                      "cat": g[g["T"] == 1].pretreatment_category.mode().iat[0]})
pairs = pd.DataFrame(pairs)
pairs.to_csv(RESULTS / "04_paired_contrasts.csv", index=False)
if len(pairs):
    st = pairs.groupby("source").lr.mean()
    rows.append({"estimator": "paired within-study (study-averaged)", "theta": st.mean(),
                 "se": st.std(ddof=1) / np.sqrt(len(st)) if len(st) > 1 else np.nan,
                 "n": len(pairs), "n_studies": len(st)})
res = pd.DataFrame(rows)
res["effect_pct"] = (np.exp(res.theta) - 1) * 100
res["lo95_pct"] = (np.exp(res.theta - 1.96 * res.se) - 1) * 100
res["hi95_pct"] = (np.exp(res.theta + 1.96 * res.se) - 1) * 100
res.to_csv(RESULTS / "04_pretreatment_effects.csv", index=False)
print(res.round(3).to_string())
print(pairs.groupby(["source", "cat"]).lr.agg(["mean", "size"]).round(3))
