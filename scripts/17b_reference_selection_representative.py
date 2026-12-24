"""Step 17b (adds a representative design): which k substrates should a new laboratory measure as references?

Base predictions: study-grouped stacked model (07). Residual prior: HGP from script 11
  r = b_j + u_j(x) + e,  hyper-parameters from other studies' residuals.
Selection strategies (k = 1..8, studies with n >= 11):
  Random            : 50 random draws (median and 95% range reported)
  Coverage (k-center): greedy farthest-point in composition space, starting at the medoid
  HGP-information   : greedy maximal reduction of total posterior variance of the study's other records
                      (uses only x, never y -> can be planned before any test is run)
Each design is scored with HGP anchoring on the records not selected.
Outputs: results/17_reference_selection.csv, results/17b_reference_selection_per_study.csv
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

df = load_data(); y = df[TARGET].values; G = df[GROUP].values
stk = pd.read_csv(RESULTS / "07_stacking_oof.csv"); assert (stk.row_id.values == df.row_id.values).all()
f = stk["Stack-NNLS"].values; r = y - f
KCOLS = ["lignin_pct", "cellulose_pct", "hemicellulose_pct", "protein_pct", "lipid_pct", "c_pct", "n_pct",
         "vs_ts", "cn_ratio", "bmp_theoretical"]
Z = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df[KCOLS]))
Z = np.hstack([Z, pd.get_dummies(df.substrate_family).values * 1.0])
rng = np.random.default_rng(SEED)
KS = list(range(1, 9))


def neg_marglik(theta, blocks):
    tau2, s2, ell, sig2 = np.exp(theta); nll = 0.0
    for b in blocks:
        K = tau2 + s2 * np.exp(-0.5 * cdist(Z[b], Z[b], "sqeuclidean") / ell ** 2) + sig2 * np.eye(len(b))
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return 1e12
        a = np.linalg.solve(L, r[b]); nll += 0.5 * a @ a + np.log(np.diag(L)).sum()
    return nll


def fit_hyper(idx):
    blocks = [idx[G[idx] == s] for s in np.unique(G[idx])]
    v = np.var(r[idx]); x0 = np.log([0.3 * v, 0.3 * v, 2.0, 0.4 * v])
    res = minimize(neg_marglik, x0, args=(blocks,), method="L-BFGS-B",
                   bounds=[(np.log(v * 1e-4), np.log(v * 5))] * 2 + [(np.log(0.3), np.log(20))] + [(np.log(v * 1e-3), np.log(v * 5))])
    return np.exp(res.x)


def kern(A, B, h):
    tau2, s2, ell, _ = h
    return tau2 + s2 * np.exp(-0.5 * cdist(Z[A], Z[B], "sqeuclidean") / ell ** 2)


def anchor(lab, te, h):
    sig2 = h[3]
    Kkk = kern(lab, lab, h) + sig2 * np.eye(len(lab))
    return f[te] + kern(te, lab, h) @ np.linalg.solve(Kkk, r[lab])


def greedy_info(idx, kmax, h):
    sig2 = h[3]; chosen = []
    Kall = kern(idx, idx, h)
    for _ in range(kmax):
        best, bestv = None, np.inf
        for c in idx:
            if c in chosen:
                continue
            S = chosen + [c]; si = [np.where(idx == s)[0][0] for s in S]
            Kss = Kall[np.ix_(si, si)] + sig2 * np.eye(len(S)); Kas = Kall[:, si]
            post = np.trace(Kall) - np.trace(Kas @ np.linalg.solve(Kss, Kas.T))
            if post < bestv:
                bestv, best = post, c
        chosen.append(best)
    return chosen


def greedy_medoid(idx, kmax):
    """Facility-location greedy: add the record that most reduces the summed distance to the nearest chosen record."""
    D = cdist(Z[idx], Z[idx]); chosen = []; cur = np.full(len(idx), np.inf)
    for _ in range(kmax):
        gains = [np.minimum(cur, D[:, j]).sum() if idx[j] not in chosen else np.inf for j in range(len(idx))]
        j = int(np.argmin(gains)); chosen.append(idx[j]); cur = np.minimum(cur, D[:, j])
    return chosen


def greedy_cover(idx, kmax):
    D = cdist(Z[idx], Z[idx]); chosen = [idx[np.argmin(D.sum(1))]]
    while len(chosen) < kmax:
        ci = [np.where(idx == c)[0][0] for c in chosen]
        chosen.append(idx[np.argmax(D[:, ci].min(1))])
    return chosen


rows = []
studies = [s for s in np.unique(G) if (G == s).sum() >= 11]
for s in studies:
    idx = np.where(G == s)[0]; h = fit_hyper(np.where(G != s)[0])
    designs = {"Representative (k-medoids)": greedy_medoid(idx, max(KS))}
    for k in KS:
        for name, seq in designs.items():
            lab = np.array(seq[:k]); te = np.setdiff1d(idx, lab); p = anchor(lab, te, h)
            rows.append({"source": s, "k": k, "strategy": name, "rep": 0, "n": len(te),
                         "sae": np.abs(y[te] - p).sum(), "sse": ((y[te] - p) ** 2).sum(),
                         "sae0": np.abs(y[te] - f[te]).sum()})
        for rep in range(50):
            lab = rng.choice(idx, k, replace=False); te = np.setdiff1d(idx, lab); p = anchor(lab, te, h)
            rows.append({"source": s, "k": k, "strategy": "Random", "rep": rep, "n": len(te),
                         "sae": np.abs(y[te] - p).sum(), "sse": ((y[te] - p) ** 2).sum(),
                         "sae0": np.abs(y[te] - f[te]).sum()})
    print(s, "done", flush=True)
per = pd.DataFrame(rows); per.to_csv(RESULTS / "17b_reference_selection_per_study.csv", index=False)
# pooled MAE reduction relative to no anchoring on the same unlabelled records
out = []
for (k, strat), g in per.groupby(["k", "strategy"]):
    vals = g.groupby("rep").apply(lambda q: 1 - q.sae.sum() / q.sae0.sum()).values
    mae = g.groupby("rep").apply(lambda q: q.sae.sum() / q.n.sum()).values
    out.append({"k": k, "strategy": strat, "MAE_reduction_median": np.median(vals),
                "MAE_reduction_lo": np.percentile(vals, 2.5), "MAE_reduction_hi": np.percentile(vals, 97.5),
                "MAE_median": np.median(mae), "n_studies": len(studies)})
out = pd.DataFrame(out); out.to_csv(RESULTS / "17b_reference_selection.csv", index=False)
print(out.pivot(index="k", columns="strategy", values="MAE_reduction_median").round(3))
print(out.pivot(index="k", columns="strategy", values="MAE_median").round(1))
