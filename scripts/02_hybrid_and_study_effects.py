"""Step 2: test candidate mechanisms under leave-one-source-out (LOSO).

A. Stoichiometry-anchored targets (biodegradability learning) vs direct BMP learning.
B. Target scale (raw vs log) -- is the study effect additive or multiplicative?
C. Variance decomposition of LOSO error into between-study and within-study parts.
D. Few-shot study calibration: k labelled records from the new study estimate its offset
   (naive mean vs empirical-Bayes shrinkage / BLUP).
Outputs: results/02_*.csv
"""
import sys
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import *  # noqa

df = load_data()
y = df[TARGET].values
num, cat = feature_lists(True)
X = df[num + cat]
folds = splitter("loso", df)
rng = np.random.default_rng(SEED)


def cat_model():
    return Pipeline([("pre", make_preprocessor(num, cat, scale=False)),
                     ("m", CatBoostRegressor(iterations=800, learning_rate=0.03, depth=5, l2_leaf_reg=5,
                                             verbose=0, random_seed=SEED, thread_count=4))])


def lgb_model():
    return Pipeline([("pre", make_preprocessor(num, cat, scale=False)),
                     ("m", LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=15,
                                         subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=2.0,
                                         verbose=-1, n_jobs=4, random_state=SEED))])


rows = []
# ---------- A/B: target parameterisations ----------
has_th = df["bmp_theoretical"].notna().values
th = df["bmp_theoretical"].values
for mname, mk in [("CatBoost", cat_model), ("LightGBM", lgb_model)]:
    p_raw = oof_predict(mk(), X, y, folds, n_jobs=12)
    p_log = np.exp(oof_predict(mk(), X, np.log(y), folds, n_jobs=12))
    # Biodegradability target on rows with theoretical BMP; fallback to direct model otherwise
    bd = np.where(has_th, np.log(np.clip(y / th, 1e-3, None)), np.nan)

    def _bd_fold(tr, te):
        from sklearn.base import clone
        tr2 = tr[has_th[tr]]
        m = mk(); m.fit(X.iloc[tr2], bd[tr2])
        return np.exp(m.predict(X.iloc[te])) * th[te]
    p_bd = p_raw.copy()
    for tr, te in folds:
        te_th = te[has_th[te]]
        if len(te_th):
            p_bd[te_th] = _bd_fold(tr, te_th)
    for lab, p in [("direct_raw", p_raw), ("direct_log", p_log), ("anchor_BD_log", p_bd)]:
        for subset, mask in [("all", np.ones(len(y), bool)), ("with_theory", has_th),
                             ("elemental", (df.bmp_theoretical_source == "elemental").values),
                             ("macromolecule", (df.bmp_theoretical_source == "macromolecule").values)]:
            rows.append({"model": mname, "variant": lab, "subset": subset, "n": mask.sum(),
                         **regression_metrics(y[mask], p[mask])})
    if mname == "CatBoost":
        base_pred = {"raw": p_raw, "log": p_log}
resA = pd.DataFrame(rows)
resA.to_csv(RESULTS / "02A_target_parameterisation.csv", index=False)
print(resA.pivot_table(index=["model", "variant"], columns="subset", values="R2").round(3))

# ---------- C: decomposition of LOSO error ----------
dec = []
for scale, p in base_pred.items():
    e = (np.log(y) - np.log(p)) if scale == "log" else (y - p)
    d = pd.DataFrame({"g": df[GROUP], "e": e})
    gm = d.groupby("g")["e"].transform("mean")
    mse = np.mean(e ** 2); between = np.mean(gm ** 2); within = np.mean((e - gm) ** 2)
    dec.append({"scale": scale, "MSE": mse, "between_study_MSE": between, "within_study_MSE": within,
                "between_share": between / mse})
    if scale == "raw":
        r2_ceiling = 1 - within / np.var(y)
        print(f"LOSO R2 = {1-mse/np.var(y):.3f}; if study offsets were known: R2 = {r2_ceiling:.3f}")
dec = pd.DataFrame(dec); dec.to_csv(RESULTS / "02C_error_decomposition.csv", index=False)
print(dec.round(4))

# ---------- D: few-shot study calibration ----------
# Fit base model per LOSO fold once (CatBoost, log target -> multiplicative study effect).
# For each held-out study with n_j >= k+3, draw k labelled records (20 reps), estimate offset from their
# residuals, and score the remaining records of that study.
logy = np.log(y)
plog = np.log(base_pred["log"])
praw = base_pred["raw"]
# Variance components estimated from the training-fold OOF residuals (approximation: use global LOSO residuals
# excluding the held-out study when calibrating it).
res_log = logy - plog
res_raw = y - praw


def var_components(res, groups):
    d = pd.DataFrame({"g": groups, "r": res})
    gstat = d.groupby("g")["r"].agg(["mean", "var", "size"]).dropna()
    sigma2 = np.average(gstat["var"], weights=gstat["size"] - 1)
    tau2 = max(np.var(gstat["mean"], ddof=1) - np.mean(sigma2 / gstat["size"]), 1e-6)
    return tau2, sigma2


out = []
G = df[GROUP].values
for k in [0, 1, 2, 3, 5, 8]:
    for s in np.unique(G):
        idx = np.where(G == s)[0]
        if len(idx) < k + 3:
            continue
        others = G != s
        tau2_l, sig2_l = var_components(res_log[others], G[others])
        tau2_r, sig2_r = var_components(res_raw[others], G[others])
        for rep in range(20 if k > 0 else 1):
            lab = rng.choice(idx, k, replace=False) if k > 0 else np.array([], int)
            te = np.setdiff1d(idx, lab)
            if k == 0:
                off_l_naive = off_l_eb = off_r_naive = off_r_eb = 0.0
            else:
                ml = res_log[lab].mean(); mr = res_raw[lab].mean()
                off_l_naive, off_r_naive = ml, mr
                off_l_eb = k * tau2_l / (k * tau2_l + sig2_l) * ml
                off_r_eb = k * tau2_r / (k * tau2_r + sig2_r) * mr
            for meth, pred in [("none", np.exp(plog[te])),
                               ("naive_log", np.exp(plog[te] + off_l_naive)),
                               ("EB_log", np.exp(plog[te] + off_l_eb)),
                               ("naive_raw", praw[te] + off_r_naive),
                               ("EB_raw", praw[te] + off_r_eb)]:
                out.append({"k": k, "source": s, "rep": rep, "method": meth, "n_test": len(te),
                            "sse": float(np.sum((y[te] - pred) ** 2)), "sae": float(np.sum(np.abs(y[te] - pred))),
                            "idx": te})
fs = pd.DataFrame(out)
# pooled metrics per (k, method) over the common evaluation rows (studies eligible at k=8 for comparability)
elig = fs[fs.k == 8].source.unique()
summ = []
for (k, meth), g in fs[fs.source.isin(elig)].groupby(["k", "method"]):
    # average over reps of pooled metrics
    per_rep = []
    for rep, gr in g.groupby("rep"):
        idx = np.concatenate(gr.idx.values)
        n = gr.n_test.sum(); sse = gr.sse.sum(); sae = gr.sae.sum()
        r2 = 1 - sse / np.sum((y[idx] - y[idx].mean()) ** 2)
        per_rep.append((r2, np.sqrt(sse / n), sae / n))
    per_rep = np.array(per_rep)
    summ.append({"k": k, "method": meth, "R2": per_rep[:, 0].mean(), "R2_sd": per_rep[:, 0].std(),
                 "RMSE": per_rep[:, 1].mean(), "MAE": per_rep[:, 2].mean(), "n_studies": len(elig)})
summ = pd.DataFrame(summ)
summ.to_csv(RESULTS / "02D_fewshot_calibration.csv", index=False)
print(summ.pivot(index="k", columns="method", values="R2").round(3))
print(summ.pivot(index="k", columns="method", values="MAE").round(1))
