"""Step 9: causal-invariance learning across studies (studies = environments / anchors).

Anchor regression (Rothenhaeusler et al. 2021) with study indicators as anchors A:
    loss_gamma(f) = ||(I - P_A)(y - f)||^2 + gamma * ||P_A (y - f)||^2
P_A projects onto study indicators, i.e. replaces a vector by its study means.
gamma = 1 -> pooled least squares; gamma -> 0 -> within-study (fixed-effects) fit;
gamma > 1 -> penalises residual structure aligned with studies (robustness to study shifts).
Implemented (i) linearly by data transformation and (ii) for gradient boosting by a custom objective:
    grad = r - (1 - gamma) * groupmean(r),  r = f - y ;  hess = 1 - (1 - gamma) / n_g
Also: monotone-constrained boosting on mechanistic composition features.
Outputs: results/09_invariance_learning.csv, results/09_oof.csv
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge, LinearRegression
from lightgbm import LGBMRegressor
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import *  # noqa

df = load_data(); y_all = df[TARGET].values; G_all = df[GROUP].values
num_full, cat_full = feature_lists(True)
MECH_NUM = ["lignin_pct", "cellulose_pct", "hemicellulose_pct", "protein_pct", "lipid_pct", "carbohydrate_pct",
            "c_pct", "h_pct", "n_pct", "o_pct", "vs_ts", "ash_pct", "hc_atomic", "oc_atomic", "cn_ratio"]
MECH_CAT = ["substrate_family", "is_mixture", "pretreatment_category"]
# expected sign of the effect on BMP (monotone constraints), 0 = unconstrained
MONO = {"lignin_pct": -1, "lipid_pct": +1, "ash_pct": -1, "hc_atomic": +1, "oc_atomic": -1, "vs_ts": +1}


def anchor_objective(groups, gamma):
    g = pd.factorize(groups)[0]; n_g = np.bincount(g)
    def obj(y_true, y_pred):
        r = y_pred - y_true
        gm = (np.bincount(g, weights=r) / n_g)[g]
        grad = r - (1 - gamma) * gm
        hess = np.clip(1 - (1 - gamma) / n_g[g], 1e-3, None)
        return grad, hess
    return obj


def lgb(**kw):
    base = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=15, subsample=0.8,
                subsample_freq=1, colsample_bytree=0.7, reg_lambda=2.0, verbose=-1, n_jobs=1, random_state=SEED)
    base.update(kw); return LGBMRegressor(**base)


def fold(d, tr, te, num, cat, gammas):
    y = d[TARGET].values; G = d[GROUP].values
    pre = make_preprocessor(num, cat, scale=True)
    A = pre.fit_transform(d.iloc[tr][num + cat]); B = pre.transform(d.iloc[te][num + cat])
    names = list(pre.get_feature_names_out())
    ytr = y[tr]; mu = ytr.mean(); out = {}
    for gm in gammas:
        m = lgb(objective=anchor_objective(G[tr], gm)).fit(A, ytr - mu)
        out[f"AnchorLGBM_g{gm}"] = m.predict(B) + mu
        # linear anchor (ridge) by transformation
        c = 1 - np.sqrt(gm)
        gid = pd.factorize(G[tr])[0]; cnt = np.bincount(gid)
        Am = np.vstack([np.bincount(gid, weights=A[:, j]) / cnt for j in range(A.shape[1])]).T[gid]
        ym = (np.bincount(gid, weights=ytr) / cnt)[gid]
        r = Ridge(alpha=10.0, fit_intercept=False).fit(A - c * Am, (ytr - mu) - c * (ym - mu))
        b0 = mu - A.mean(0) @ r.coef_        # level fixed by the pooled mean (unidentified when gamma = 0)
        out[f"AnchorRidge_g{gm}"] = B @ r.coef_ + b0
    mono = [MONO.get(n, 0) for n in names]
    out["MonotoneLGBM"] = lgb(monotone_constraints=mono, monotone_constraints_method="advanced").fit(A, ytr - mu).predict(B) + mu
    out["MonotoneAnchorLGBM_g5"] = lgb(monotone_constraints=mono, monotone_constraints_method="advanced",
                                       objective=anchor_objective(G[tr], 5.0)).fit(A, ytr - mu).predict(B) + mu
    return te, out


GAMMAS = [0.0, 0.5, 1.0, 2.0, 5.0, 20.0]
SETTINGS = {
    ("All rows", "full features"): (np.ones(len(df), bool), num_full, cat_full),
    ("All rows", "mechanistic features"): (np.ones(len(df), bool), MECH_NUM, MECH_CAT),
    ("Lignin reported", "full features"): (df.lignin_pct.notna().values, num_full, cat_full),
    ("Lignin reported", "mechanistic features"): (df.lignin_pct.notna().values, MECH_NUM, MECH_CAT),
}
rows, oofs = [], {}
for (sub, fs), (mask, num, cat) in SETTINGS.items():
    d = df[mask].reset_index(drop=True); y = d[TARGET].values
    folds = splitter("loso", d)
    res = Parallel(n_jobs=8, prefer="threads")(delayed(fold)(d, tr, te, num, cat, GAMMAS) for tr, te in folds)
    for name in res[0][1]:
        p = np.full(len(y), np.nan)
        for te, o in res:
            p[te] = o[name]
        met = regression_metrics(y, p); mac, per = source_macro_metrics(d, p)
        worst = per.sort_values("n", ascending=False)  # study-level worst-case MAE among studies with n>=5
        rows.append({"subset": sub, "features": fs, "model": name, **met, **mac,
                     "worst_src_MAE_n5": per[per.n >= 5].MAE.max(), "n": len(y)})
        oofs[f"{sub}|{fs}|{name}"] = pd.Series(p, index=d.row_id)
    print(sub, fs, "done", flush=True)
r = pd.DataFrame(rows); r.to_csv(RESULTS / "09_invariance_learning.csv", index=False)
pd.DataFrame(oofs).to_csv(RESULTS / "09_oof.csv")
pd.set_option("display.width", 250)
print(r.pivot_table(index="model", columns=["subset", "features"], values="R2").round(3).to_string())
