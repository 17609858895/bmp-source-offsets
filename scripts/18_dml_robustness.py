"""Step 18: robustness of the within-study pretreatment effect (outcome log BMP).

Within-study DML (study fixed effects by demeaning, cross-fitted nuisance models, study-clustered SE),
restricted to studies that contain both treated and untreated records.
  - nuisance learners: LightGBM, RandomForest, LassoCV, Ridge
  - cross-fitting seeds (repeated sample splits)
  - leave-one-study-out jackknife
  - placebo: treatment permuted within each study (null distribution)
  - random-common-cause refutation (adds a noise covariate)
  - by pretreatment type (mechanical / alkaline / thermal-or-other vs untreated)
Outputs: results/18_dml_robustness.csv, results/18_dml_placebo.csv, results/18_dml_jackknife.csv
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV, Ridge
from lightgbm import LGBMRegressor
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import *  # noqa

df = load_data(); ly = np.log(df[TARGET].values); G = df[GROUP].values
T_all = (df["pretreatment_category"] != "none").astype(float).values
num, cat = feature_lists(True)
ctrl_cat = [c for c in cat if c != "pretreatment_category"]
X_all = make_preprocessor(num, ctrl_cat, scale=True).fit_transform(df[num + ctrl_cat])
both = pd.Series(T_all).groupby(G).agg(lambda s: 0 < s.mean() < 1); KEEP = np.isin(G, both[both].index)
rng = np.random.default_rng(SEED)

LEARNERS = {
    "LightGBM": lambda: LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=7, min_child_samples=8, verbose=-1, n_jobs=2, random_state=SEED),
    "RandomForest": lambda: RandomForestRegressor(200, min_samples_leaf=3, max_features=0.5, n_jobs=2, random_state=SEED),
    "LassoCV": lambda: LassoCV(cv=5, max_iter=20000, n_jobs=1),
    "Ridge": lambda: Ridge(alpha=10.0),
}


def within_dml(mask, T, learner="LightGBM", seed=SEED, extra=None):
    y = ly[mask]; t = T[mask]; X = X_all[mask]; g = G[mask]
    if extra is not None:
        X = np.hstack([X, extra[mask][:, None]])
    y = y - pd.Series(y).groupby(g).transform("mean").values
    t = t - pd.Series(t).groupby(g).transform("mean").values
    ry = np.zeros_like(y); rt = np.zeros_like(t)
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(X):
        ry[te] = y[te] - LEARNERS[learner]().fit(X[tr], y[tr]).predict(X[te])
        rt[te] = t[te] - LEARNERS[learner]().fit(X[tr], t[tr]).predict(X[te])
    o = sm.OLS(ry, rt).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(g)[0]})
    return float(o.params[0]), float(o.bse[0])


rows = []
def add(label, group, th, se, n_st):
    rows.append({"analysis": group, "label": label, "theta": th, "se": se, "n_studies": n_st,
                 "effect_pct": (np.exp(th) - 1) * 100, "lo_pct": (np.exp(th - 1.96 * se) - 1) * 100,
                 "hi_pct": (np.exp(th + 1.96 * se) - 1) * 100})

nst = int(both.sum())
for L in LEARNERS:
    th, se = within_dml(KEEP, T_all, L); add(L, "learner", th, se, nst)
for sd in range(10):
    th, se = within_dml(KEEP, T_all, "LightGBM", seed=100 + sd); add(f"seed{sd}", "cross-fit seed", th, se, nst)
th, se = within_dml(KEEP, T_all, extra=rng.normal(size=len(ly))); add("random common cause", "refutation", th, se, nst)
# by type: each type vs untreated within studies holding both
for typ, cats in [("mechanical", ["mechanical"]), ("alkaline", ["alkaline"]),
                  ("thermal/other", ["thermal", "ultrasonic", "biological_fungal", "oxidative", "dark_fermentation"])]:
    sel = df.pretreatment_category.isin(cats + ["none"]).values
    Tt = df.pretreatment_category.isin(cats).astype(float).values
    bt = pd.Series(Tt[sel]).groupby(G[sel]).agg(lambda s: 0 < s.mean() < 1)
    m = sel & np.isin(G, bt[bt].index)
    if bt.sum() >= 2:
        th, se = within_dml(m, Tt); add(typ, "pretreatment type", th, se, int(bt.sum()))
R = pd.DataFrame(rows); R.to_csv(RESULTS / "18_dml_robustness.csv", index=False)

# jackknife over studies
jk = []
for s in both[both].index:
    m = KEEP & (G != s); th, se = within_dml(m, T_all); jk.append({"left_out": s, "theta": th, "effect_pct": (np.exp(th) - 1) * 100})
pd.DataFrame(jk).to_csv(RESULTS / "18_dml_jackknife.csv", index=False)
# placebo: permute treatment within study
pl = []
for rep in range(200):
    Tp = T_all.copy()
    for s in both[both].index:
        i = np.where(G == s)[0]; Tp[i] = rng.permutation(Tp[i])
    th, _ = within_dml(KEEP, Tp, seed=rep); pl.append(th)
pl = np.array(pl); obs = R.loc[R.label == "LightGBM", "theta"].iat[0]
pd.DataFrame({"placebo_theta": pl}).to_csv(RESULTS / "18_dml_placebo.csv", index=False)
print(R.round(3).to_string())
print("jackknife effect % range:", np.round(pd.DataFrame(jk).effect_pct.agg(["min", "median", "max"]).values, 1))
print("placebo two-sided p =", np.mean(np.abs(pl) >= abs(obs)).round(4), " placebo SD =", pl.std().round(3))
