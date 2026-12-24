"""Step 23: fully nested laboratory-anchored inference (no second-order leakage) + HGP-based study-level intervals.

For every held-out source s (outer leave-one-source-out):
  1. Base model (Avg3 = mean of ElasticNet, ExtraTrees, LightGBM) trained on the other 58 sources -> f(x) for s.
  2. Inner study-grouped 5-fold CV on the 58 training sources -> inner residuals that never used s.
  3. Hyper-parameters (EB: tau2, sig2 by moments; HGP: tau2, s2, ell, sig2 by marginal likelihood) from inner residuals.
  4. k random in-house records of s (k = 1, 2, 3, 5, 8; 30 draws): None / Naive / EB-offset / HGP on the rest.
  5. Study-level split-conformal intervals (nominal 90%) whose calibration scores are generated on the inner
     sources with the same k-shot rule (k = 0, 1, 3, 5), each inner source weighted equally.
Outputs: results/23_nested_per_source.csv, results/23_nested_summary.csv, results/23_nested_conformal.csv,
         results/23_nested_hyper.csv
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, pandas as pd
from pathlib import Path
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.pipeline import Pipeline
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from lightgbm import LGBMRegressor

sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import *  # noqa

ALPHA = 0.10
KS = [1, 2, 3, 5, 8]; KS_CP = [0, 1, 3, 5]; REPS = 30
df = load_data(); y = df[TARGET].values; G = df[GROUP].values
num, cat = feature_lists(True); X = df[num + cat]
KCOLS = ["lignin_pct", "cellulose_pct", "hemicellulose_pct", "protein_pct", "lipid_pct", "c_pct", "n_pct",
         "vs_ts", "cn_ratio", "bmp_theoretical"]
Z = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df[KCOLS]))
Z = np.hstack([Z, pd.get_dummies(df.substrate_family).values * 1.0])
rng = np.random.default_rng(SEED)


def avg3_fit_predict(tr, te):
    ms = [Pipeline([("pre", make_preprocessor(num, cat, True)), ("m", ElasticNet(alpha=0.5, l1_ratio=0.5, max_iter=20000))]),
          Pipeline([("pre", make_preprocessor(num, cat, False)), ("m", ExtraTreesRegressor(150, min_samples_leaf=3, max_features=0.5, n_jobs=2, random_state=SEED))]),
          Pipeline([("pre", make_preprocessor(num, cat, False)), ("m", LGBMRegressor(n_estimators=250, learning_rate=0.04, num_leaves=15, min_child_samples=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=2.0, verbose=-1, n_jobs=2, random_state=SEED))])]
    return np.mean([m.fit(X.iloc[tr], y[tr]).predict(X.iloc[te]) for m in ms], axis=0)


def blocks_of(idx):
    return [idx[G[idx] == s] for s in np.unique(G[idx])]


def nll(theta, r, blocks):
    tau2, s2, ell, sig2 = np.exp(theta); out = 0.0
    for b in blocks:
        K = tau2 + s2 * np.exp(-0.5 * cdist(Z[b], Z[b], "sqeuclidean") / ell ** 2) + sig2 * np.eye(len(b))
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e12
        a = np.linalg.solve(L, r[b]); out += 0.5 * a @ a + np.log(np.diag(L)).sum()
    return out


def fit_hgp(r, idx):
    v = np.var(r[idx]); x0 = np.log([0.3 * v, 0.3 * v, 2.0, 0.4 * v])
    res = minimize(nll, x0, args=(r, blocks_of(idx)), method="L-BFGS-B",
                   bounds=[(np.log(v * 1e-4), np.log(v * 5))] * 2 + [(np.log(0.3), np.log(20))] + [(np.log(v * 1e-3), np.log(v * 5))])
    return np.exp(res.x)


def mom(r, idx):
    st = pd.DataFrame({"g": G[idx], "r": r[idx]}).groupby("g")["r"].agg(["mean", "var", "size"]).dropna()
    s2 = np.average(st["var"], weights=st["size"] - 1); t2 = max(np.var(st["mean"], ddof=1) - np.mean(s2 / st["size"]), 1e-6)
    return t2, s2


def hgp_post(lab, te, r, h):
    tau2, s2, ell, sig2 = h
    Kkk = tau2 + s2 * np.exp(-0.5 * cdist(Z[lab], Z[lab], "sqeuclidean") / ell ** 2) + sig2 * np.eye(len(lab))
    Ktk = tau2 + s2 * np.exp(-0.5 * cdist(Z[te], Z[lab], "sqeuclidean") / ell ** 2)
    return Ktk @ np.linalg.solve(Kkk, r[lab])


def wq(scores, w, q):
    o = np.argsort(scores); cw = np.cumsum(w[o]) / w.sum(); return scores[o][np.searchsorted(cw, q)]


rows, cps, hyp = [], [], []
sources = np.unique(G)
for si, s in enumerate(sources):
    te_all = np.where(G == s)[0]; tr = np.where(G != s)[0]
    f_s = avg3_fit_predict(tr, te_all)
    f_in = np.full(len(y), np.nan)
    for itr, ite in GroupKFold(5).split(tr, groups=G[tr]):
        f_in[tr[ite]] = avg3_fit_predict(tr[itr], tr[ite])
    r_in = y - f_in
    t2, s2e = mom(r_in, tr); h = fit_hgp(r_in, tr)
    hyp.append({"source": s, "tau_EB": np.sqrt(t2), "sigma_EB": np.sqrt(s2e), "tau_HGP": np.sqrt(h[0]), "s_HGP": np.sqrt(h[1]),
                "ell_HGP": h[2], "sigma_HGP": np.sqrt(h[3])})
    f = np.full(len(y), np.nan); f[te_all] = f_s; r = y - f
    rows.append({"source": s, "k": 0, "rep": 0, "method": "None", "n": len(te_all), "sse": float(np.sum(r[te_all] ** 2)),
                 "sae": float(np.sum(np.abs(r[te_all]))), "sum_y": float(y[te_all].sum()), "sum_y2": float((y[te_all] ** 2).sum())})
    for k in KS:
        if len(te_all) < k + 3:
            continue
        for rep in range(REPS):
            lab = rng.choice(te_all, k, replace=False); te = np.setdiff1d(te_all, lab); rk = r[lab]
            preds = {"None": f[te], "Naive": f[te] + rk.mean(), "EB-offset": f[te] + k * t2 / (k * t2 + s2e) * rk.mean(),
                     "HGP": f[te] + hgp_post(lab, te, r, h)}
            for m, p in preds.items():
                rows.append({"source": s, "k": k, "rep": rep, "method": m, "n": len(te), "sse": float(np.sum((y[te] - p) ** 2)),
                             "sae": float(np.sum(np.abs(y[te] - p))), "sum_y": float(y[te].sum()), "sum_y2": float((y[te] ** 2).sum())})
    # study-level conformal with k-shot-consistent scores (HGP and EB anchoring), raw scale
    for k in KS_CP:
        for rule in (["none"] if k == 0 else ["EB", "HGP"]):
            sc, w = [], []
            for s2_ in np.unique(G[tr]):
                idx2 = np.where(G == s2_)[0]
                if len(idx2) < k + 1:
                    continue
                for _ in range(1 if k == 0 else 5):
                    lab = rng.choice(idx2, k, replace=False) if k else np.array([], int); rest = np.setdiff1d(idx2, lab)
                    if k == 0:
                        post = 0.0
                    elif rule == "EB":
                        post = k * t2 / (k * t2 + s2e) * r_in[lab].mean()
                    else:
                        post = hgp_post(lab, rest, r_in, h)
                    e = np.abs(r_in[rest] - post); sc.append(e); w.append(np.full(len(e), 1.0 / len(e)))
            q = wq(np.concatenate(sc), np.concatenate(w), 1 - ALPHA)
            if len(te_all) < k + 2:
                continue
            for rep in range(1 if k == 0 else 10):
                lab = rng.choice(te_all, k, replace=False) if k else np.array([], int); te = np.setdiff1d(te_all, lab)
                post = 0.0 if k == 0 else (k * t2 / (k * t2 + s2e) * r[lab].mean() if rule == "EB" else hgp_post(lab, te, r, h))
                cov = np.mean(np.abs(r[te] - post) <= q)
                cps.append({"source": s, "k": k, "rule": rule, "rep": rep, "n": len(te), "coverage": cov, "width": 2 * q})
    print(f"{si + 1}/{len(sources)} {s[:30]} tau={np.sqrt(t2):.0f} HGP(tau,s,ell,sig)=({np.sqrt(h[0]):.0f},{np.sqrt(h[1]):.0f},{h[2]:.1f},{np.sqrt(h[3]):.0f})", flush=True)

per = pd.DataFrame(rows); per.to_csv(RESULTS / "23_nested_per_source.csv", index=False)
pd.DataFrame(hyp).to_csv(RESULTS / "23_nested_hyper.csv", index=False)
CP = pd.DataFrame(cps); CP.to_csv(RESULTS / "23_nested_conformal_per_source.csv", index=False)
# overall nested LOSO metrics (k = 0, all sources)
k0 = per[per.k == 0]; n = k0.n.sum(); sst = k0.sum_y2.sum() - k0.sum_y.sum() ** 2 / n
print("Nested Avg3 LOSO R2 =", round(1 - k0.sse.sum() / sst, 3), " MAE =", round(k0.sae.sum() / n, 1))
# few-shot summary on the common set (sources eligible at k = 8)
elig = per[per.k == 8].source.unique(); out = []
for (k, m), g in per[per.source.isin(elig) & (per.k > 0)].groupby(["k", "method"]):
    rr = []
    for rep, q in g.groupby("rep"):
        nn = q.n.sum(); sst = q.sum_y2.sum() - q.sum_y.sum() ** 2 / nn
        rr.append((1 - q.sse.sum() / sst, q.sae.sum() / nn))
    rr = np.array(rr); out.append({"k": k, "method": m, "R2": rr[:, 0].mean(), "R2_sd": rr[:, 0].std(), "MAE": rr[:, 1].mean(), "n_sources": len(elig)})
S = pd.DataFrame(out); S.to_csv(RESULTS / "23_nested_summary.csv", index=False)
print(S.pivot(index="k", columns="method", values="R2").round(3)); print(S.pivot(index="k", columns="method", values="MAE").round(1))
agg = CP.groupby(["k", "rule", "source"]).agg(n=("n", "first"), coverage=("coverage", "mean"), width=("width", "mean")).reset_index()
C2 = agg.groupby(["k", "rule"]).apply(lambda g: pd.Series({"row_coverage": np.average(g.coverage, weights=g.n),
     "frac_sources_cov>=0.8": np.mean(g.coverage >= 0.8), "mean_width": np.average(g.width, weights=g.n), "n_sources": len(g)})).reset_index()
C2.to_csv(RESULTS / "23_nested_conformal.csv", index=False); print(C2.round(3).to_string())
