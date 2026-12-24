"""Step 11: few-shot laboratory calibration rules for a new study (LOSO base predictions).

Residual model inside a study j:  r_ij = y_ij - f(x_ij) = b_j + u_j(x_ij) + e_ij
  b_j ~ N(0, tau2)                      laboratory/study offset
  u_j ~ GP(0, s2 * RBF(ell))            substrate-specific misfit, smooth in composition
  e_ij ~ N(0, sig2)
Rules compared with k labelled records from the new study:
  None        : f(x)
  Naive       : f(x) + mean(r_k)
  EB-offset   : f(x) + k tau2 / (k tau2 + sig2) * mean(r_k)            (s2 = 0 special case)
  EB-affine   : hierarchical Bayesian intercept + slope on f(x)
  HGP (ours)  : f(x) + posterior mean of b_j + u_j given r_k (residual kriging with a lab offset)
Hyper-parameters are estimated from the LOSO residuals of the *other* studies (marginal likelihood).
Outputs: results/11_lab_calibration.csv, results/11_lab_calibration_per_study.csv
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, pandas as pd
from pathlib import Path
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import *  # noqa

BASES = sys.argv[1].split(",") if len(sys.argv) > 1 else ["CatBoost", "ElasticNet", "ExtraTrees"]
KS = [1, 2, 3, 5, 8]
REPS = 30
df = load_data(); y = df[TARGET].values; G = df[GROUP].values
oof = pd.read_csv(RESULTS / "01_oof_predictions.csv")
assert (oof.row_id.values == df.row_id.values).all()
_stk = pd.read_csv(RESULTS / "07_stacking_oof.csv")      # study-grouped nested-CV predictions
assert (_stk.row_id.values == df.row_id.values).all()
oof["loso|Stack-NNLS"] = _stk["Stack-NNLS"].values       # held-out studies never seen by the stack
# composition space for the residual kernel (unsupervised scaling; missing -> median)
KCOLS = ["lignin_pct", "cellulose_pct", "hemicellulose_pct", "protein_pct", "lipid_pct", "c_pct", "n_pct",
         "vs_ts", "cn_ratio", "bmp_theoretical"]
Z = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df[KCOLS]))
Z = np.hstack([Z, pd.get_dummies(df.substrate_family).values * 1.0])
rng = np.random.default_rng(SEED)


def study_blocks(idx):
    return [idx[G[idx] == s] for s in np.unique(G[idx])]


def neg_marglik(theta, r, blocks):
    tau2, s2, ell, sig2 = np.exp(theta)
    nll = 0.0
    for b in blocks:
        D = cdist(Z[b], Z[b], "sqeuclidean")
        K = tau2 + s2 * np.exp(-0.5 * D / ell ** 2) + sig2 * np.eye(len(b))
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e12
        a = np.linalg.solve(L, r[b])
        nll += 0.5 * a @ a + np.log(np.diag(L)).sum()
    return nll


def fit_hyper(r, idx):
    blocks = study_blocks(idx)
    v = np.var(r[idx])
    x0 = np.log([0.3 * v, 0.3 * v, 2.0, 0.4 * v])
    res = minimize(neg_marglik, x0, args=(r, blocks), method="L-BFGS-B",
                   bounds=[(np.log(v * 1e-4), np.log(v * 5))] * 2 + [(np.log(0.3), np.log(20))] + [(np.log(v * 1e-3), np.log(v * 5))])
    return np.exp(res.x)


def affine_prior(r, f, idx):
    """Study-level OLS of residual on centred prediction -> prior mean/cov of (intercept, slope)."""
    co = []
    fc = f - f[idx].mean()
    for b in study_blocks(idx):
        if len(b) >= 5 and np.std(fc[b]) > 1e-6:
            X = np.column_stack([np.ones(len(b)), fc[b]]); co.append(np.linalg.lstsq(X, r[b], rcond=None)[0])
    co = np.array(co)
    return co.mean(0) * 0, np.cov(co.T) + 1e-6 * np.eye(2), f[idx].mean()


rows = []
for base in BASES:
    f = oof[f"loso|{base}"].values.astype(float)
    r = y - f
    for s in np.unique(G):
        idx_s = np.where(G == s)[0]
        if len(idx_s) < min(KS) + 3:
            continue
        oth = np.where(G != s)[0]
        tau2, s2, ell, sig2 = fit_hyper(r, oth)
        # EB-offset uses the same tau2/sig2 with s2 folded into the noise
        sig2_off = sig2 + s2
        m0, S0, fbar = affine_prior(r, f, oth)
        for k in KS:
            if len(idx_s) < k + 3:
                continue
            for rep in range(REPS):
                lab = rng.choice(idx_s, k, replace=False); te = np.setdiff1d(idx_s, lab)
                rk = r[lab]
                preds = {"None": f[te], "Naive": f[te] + rk.mean(),
                         "EB-offset": f[te] + k * tau2 / (k * tau2 + sig2_off) * rk.mean()}
                # EB-affine (Bayesian linear regression with prior N(m0,S0), noise sig2_off)
                Xk = np.column_stack([np.ones(k), f[lab] - fbar]); Xt = np.column_stack([np.ones(len(te)), f[te] - fbar])
                Sinv = np.linalg.inv(S0); A = Sinv + Xk.T @ Xk / sig2_off
                mpost = np.linalg.solve(A, Sinv @ m0 + Xk.T @ rk / sig2_off)
                preds["EB-affine"] = f[te] + Xt @ mpost
                # HGP residual kriging
                Kkk = tau2 + s2 * np.exp(-0.5 * cdist(Z[lab], Z[lab], "sqeuclidean") / ell ** 2) + sig2 * np.eye(k)
                Ktk = tau2 + s2 * np.exp(-0.5 * cdist(Z[te], Z[lab], "sqeuclidean") / ell ** 2)
                preds["HGP (ours)"] = f[te] + Ktk @ np.linalg.solve(Kkk, rk)
                for meth, p in preds.items():
                    rows.append({"base": base, "source": s, "k": k, "rep": rep, "method": meth,
                                 "sse": float(np.sum((y[te] - p) ** 2)), "sae": float(np.sum(np.abs(y[te] - p))),
                                 "n": len(te), "sum_y": float(y[te].sum()), "sum_y2": float((y[te] ** 2).sum())})
        print(base, s, "hyper(tau,s,ell,sig)=", np.round([np.sqrt(tau2), np.sqrt(s2), ell, np.sqrt(sig2)], 2), flush=True)
per = pd.DataFrame(rows)
TAG = "_" + "_".join(BASES) if len(sys.argv) > 1 else ""
per.to_csv(RESULTS / f"11_lab_calibration_per_study{TAG}.csv", index=False)
# pooled metrics on a common set of studies (eligible at the largest k)
elig = per[per.k == max(KS)].source.unique()
out = []
for (base, k, meth), g in per[per.source.isin(elig)].groupby(["base", "k", "method"]):
    rr = []
    for rep, gr in g.groupby("rep"):
        n = gr.n.sum(); sst = gr.sum_y2.sum() - gr.sum_y.sum() ** 2 / n
        rr.append((1 - gr.sse.sum() / sst, np.sqrt(gr.sse.sum() / n), gr.sae.sum() / n))
    rr = np.array(rr)
    out.append({"base": base, "k": k, "method": meth, "R2": rr[:, 0].mean(), "R2_sd": rr[:, 0].std(),
                "RMSE": rr[:, 1].mean(), "MAE": rr[:, 2].mean(), "n_studies": len(elig)})
out = pd.DataFrame(out); out.to_csv(RESULTS / f"11_lab_calibration{TAG}.csv", index=False)
pd.set_option("display.width", 250)
print(out.pivot_table(index=["base", "k"], columns="method", values="R2").round(3).to_string())
print(out.pivot_table(index=["base", "k"], columns="method", values="MAE").round(1).to_string())
