"""Step 6B: study-invariant learners for a new study (LOSO), log-BMP scale.

  Pooled          : ordinary pooled learner
  GPBoost-RE      : boosting + study random intercept, jointly estimated (closest implemented method)
  Within (FE)     : learner fitted to within-study contrasts (target minus training-study mean)
  Mundlak (CRE)   : pooled learner + study means of composition (label-free, transductive)
  Within+Mundlak  : within contrasts + study-level intercept regressed on study means (two-stage)
Each structure is run with LightGBM and ElasticNet.
Metrics: absolute R2 (k = 0), within-study Spearman / pairwise concordance, k-shot EB R2 (k = 1, 3, 5).
Outputs: results/06B_invariant_learning.csv, results/06B_oof.csv
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.pipeline import Pipeline
from sklearn.linear_model import ElasticNet, RidgeCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import *  # noqa

df = load_data()
y = df[TARGET].values; ly = np.log(y)
G = df[GROUP].values
num, cat = feature_lists(True)
pre = make_preprocessor(num, cat, scale=True)
XB = pre.fit_transform(df[num + cat])          # unsupervised preprocessing (median/scale) -- refit per fold below
KEY = ["lignin_pct", "cellulose_pct", "hemicellulose_pct", "c_pct", "n_pct", "cn_ratio", "vs_ts",
       "protein_pct", "lipid_pct", "bmp_theoretical"]
fam_dum = pd.get_dummies(df["substrate_family"], prefix="fam").astype(float)
MUND = pd.concat([df[KEY], fam_dum], axis=1).groupby(G).transform("mean").add_prefix("sm_")
MUND["sm_logn"] = np.log(pd.Series(G).map(pd.Series(G).value_counts()).values)
MUND = MUND.values
rng = np.random.default_rng(SEED)


def learner(kind):
    if kind == "LightGBM":
        return LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=15,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=2.0,
                             verbose=-1, n_jobs=1, random_state=SEED)
    return ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=50000)


def prep(tr, te, extra=None):
    p = make_preprocessor(num, cat, scale=True)
    A = p.fit_transform(df.iloc[tr][num + cat]); B = p.transform(df.iloc[te][num + cat])
    if extra is not None:
        imp = Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())])
        A = np.hstack([A, imp.fit_transform(extra[tr])]); B = np.hstack([B, imp.transform(extra[te])])
    return A, B


def fold(tr, te, kind):
    out = {}
    A, B = prep(tr, te)
    m = learner(kind).fit(A, ly[tr]); out["Pooled"] = m.predict(B)
    gm = pd.Series(ly[tr]).groupby(G[tr]).transform("mean").values
    mw = learner(kind).fit(A, ly[tr] - gm); fw_te = mw.predict(B); fw_tr = mw.predict(A)
    out["Within (FE)"] = fw_te + ly[tr].mean()
    AM, BM = prep(tr, te, MUND)
    mm = learner(kind).fit(AM, ly[tr]); out["Mundlak (CRE)"] = mm.predict(BM)
    st = pd.DataFrame({"g": G[tr], "r": ly[tr] - fw_tr}).groupby("g")["r"].mean()
    S = pd.DataFrame(MUND[tr]).groupby(G[tr]).first().loc[st.index].values
    sm = Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler()),
                   ("r", RidgeCV(alphas=np.logspace(-1, 3, 20)))]).fit(S, st.values)
    out["Within+Mundlak"] = fw_te + sm.predict(MUND[te][:1])[0]
    if kind == "LightGBM":
        import gpboost as gpb
        gp = gpb.GPModel(group_data=G[tr], likelihood="gaussian")
        ds = gpb.Dataset(A, ly[tr])
        bst = gpb.train(params={"learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 15,
                                "feature_fraction": 0.7, "lambda_l2": 2.0, "verbose": -1, "num_threads": 1},
                        train_set=ds, gp_model=gp, num_boost_round=300)
        pr = bst.predict(data=B, group_data_pred=np.array(["__new__"] * len(te)), predict_var=False,
                         pred_latent=False)
        out["GPBoost-RE"] = pr["response_mean"]
    return te, out


def within_rank(p):
    rhos, conc = [], []
    for s in np.unique(G):
        i = np.where(G == s)[0]
        if len(i) < 4 or np.std(ly[i]) == 0:
            continue
        rhos.append(spearmanr(p[i], ly[i]).correlation)
        a, b = np.triu_indices(len(i), 1)
        d1 = np.sign(p[i][a] - p[i][b]); d2 = np.sign(ly[i][a] - ly[i][b]); ok = d2 != 0
        conc.append(np.mean(d1[ok] == d2[ok]))
    return np.nanmedian(rhos), np.nanmean(conc), len(rhos), rhos


def var_comp(res, groups):
    d = pd.DataFrame({"g": groups, "r": res}).groupby("g")["r"].agg(["mean", "var", "size"]).dropna()
    sig2 = np.average(d["var"], weights=d["size"] - 1)
    tau2 = max(np.var(d["mean"], ddof=1) - np.mean(sig2 / d["size"]), 1e-6)
    return tau2, sig2


folds = splitter("loso", df)
rows, allp, rho_rows = [], {}, []
elig = [s for s in np.unique(G) if (G == s).sum() >= 8]
for kind in ["LightGBM", "ElasticNet"]:
    res = Parallel(n_jobs=8, prefer="threads")(delayed(fold)(tr, te, kind) for tr, te in folds)
    names = list(res[0][1].keys())
    for n in names:
        p = np.full(len(y), np.nan)
        for te, o in res:
            p[te] = o[n]
        allp[f"{kind}|{n}"] = p
        met = regression_metrics(y, np.exp(p)); rho, conc, ns, rh = within_rank(p)
        rho_rows += [{"learner": f"{kind}|{n}", "rho": r} for r in rh]
        row = {"base": kind, "structure": n, "R2_k0": met["R2"], "RMSE_k0": met["RMSE"], "MAE_k0": met["MAE"],
               "within_spearman_median": rho, "pairwise_concordance": conc, "n_rank_studies": ns}
        r = ly - p
        for k in [1, 3, 5]:
            r2s, maes = [], []
            for rep in range(20):
                yy, pp = [], []
                for s in elig:
                    i = np.where(G == s)[0]; oth = G != s
                    tau2, sig2 = var_comp(r[oth], G[oth])
                    lab = rng.choice(i, k, replace=False); tt = np.setdiff1d(i, lab)
                    off = k * tau2 / (k * tau2 + sig2) * r[lab].mean()
                    yy.append(y[tt]); pp.append(np.exp(p[tt] + off))
                yy = np.concatenate(yy); pp = np.concatenate(pp)
                r2s.append(1 - np.sum((yy - pp) ** 2) / np.sum((yy - yy.mean()) ** 2)); maes.append(np.mean(np.abs(yy - pp)))
            row[f"R2_k{k}_EB"] = np.mean(r2s); row[f"MAE_k{k}_EB"] = np.mean(maes)
        rows.append(row)
        print(kind, n, {k: round(v, 3) for k, v in row.items() if isinstance(v, float)}, flush=True)
resB = pd.DataFrame(rows)
resB.to_csv(RESULTS / "06B_invariant_learning.csv", index=False)
pd.DataFrame(allp).assign(row_id=df.row_id, source_id=G, ly=ly).to_csv(RESULTS / "06B_oof.csv", index=False)
pd.DataFrame(rho_rows).to_csv(RESULTS / "06B_within_study_spearman.csv", index=False)
print(resB.round(3).to_string())
