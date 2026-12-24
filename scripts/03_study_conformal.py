"""Step 3: prediction intervals under study shift.

Compare interval rules for a *new study* (LOSO):
  RandomCP   : split-conformal quantile from random-CV residuals (assumes row exchangeability)
  StudyCP    : quantile of LOSO residuals from the other studies, each study weighted equally
               (study-level exchangeability)
  StudyCP-N  : normalised scores |r| / s(x), s(x) learned from other studies' LOSO residuals
  StudyCP+k  : as StudyCP after k-shot empirical-Bayes offset correction (scores also k-shot)
Inputs: results/01_oof_predictions.csv (CatBoost random10 and loso columns)
Outputs: results/03_conformal_summary.csv, results/03_conformal_per_study.csv
"""
import sys
import numpy as np, pandas as pd
from pathlib import Path
from lightgbm import LGBMRegressor

sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import *  # noqa

ALPHA = 0.10
MODEL = sys.argv[1] if len(sys.argv) > 1 else "CatBoost"
df = load_data()
oof = pd.read_csv(RESULTS / "01_oof_predictions.csv")
assert (oof.row_id.values == df.row_id.values).all()
y = df[TARGET].values
G = df[GROUP].values
ly = np.log(y)
p_loso = np.clip(oof[f"loso|{MODEL}"].values, 5, None)
p_rand = np.clip(oof[f"random10|{MODEL}"].values, 5, None)
# Work on log scale: multiplicative intervals respect positivity and heteroscedasticity
r_loso = ly - np.log(p_loso)
r_rand = ly - np.log(p_rand)
rng = np.random.default_rng(SEED)
studies = np.unique(G)


def wquantile(scores, weights, q):
    o = np.argsort(scores); s = scores[o]; w = weights[o]
    cw = np.cumsum(w) / w.sum()
    return s[np.searchsorted(cw, q)]


def study_weights(g):
    cnt = pd.Series(g).map(pd.Series(g).value_counts()).values
    return 1.0 / cnt


num, cat = feature_lists(True)
Xall = make_preprocessor(num, cat, scale=False).fit_transform(df[num + cat])

per = []
for s in studies:
    te = np.where(G == s)[0]; cal = np.where(G != s)[0]
    if len(te) < 2:
        continue
    yhat = np.log(p_loso[te])
    # RandomCP (calibrated on random-CV residuals of other rows)
    qR = np.quantile(np.abs(r_rand[cal]), 1 - ALPHA)
    # StudyCP (equal study weights)
    qS = wquantile(np.abs(r_loso[cal]), study_weights(G[cal]), 1 - ALPHA)
    # Normalised StudyCP: difficulty model on other studies' |residual|
    dm = LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=20,
                       verbose=-1, random_state=SEED)
    dm.fit(Xall[cal], np.log(np.abs(r_loso[cal]) + 0.02))
    s_cal = np.exp(dm.predict(Xall[cal])); s_te = np.exp(dm.predict(Xall[te]))
    qN = wquantile(np.abs(r_loso[cal]) / s_cal, study_weights(G[cal]), 1 - ALPHA)
    rules = {"RandomCP": (yhat - qR, yhat + qR), "StudyCP": (yhat - qS, yhat + qS),
             "StudyCP-N": (yhat - qN * s_te, yhat + qN * s_te)}
    for name, (lo, hi) in rules.items():
        cov = np.mean((ly[te] >= lo) & (ly[te] <= hi))
        width = np.mean(np.exp(hi) - np.exp(lo))
        per.append({"source": s, "n": len(te), "rule": name, "k": 0, "coverage": cov, "width": width})

# k-shot: offset by EB shrinkage, calibration scores generated the same way on other studies
def eb_offsets(res, groups, k, reps=1):
    d = pd.DataFrame({"g": groups, "r": res})
    st = d.groupby("g")["r"].agg(["mean", "var", "size"]).dropna()
    sig2 = np.average(st["var"], weights=st["size"] - 1)
    tau2 = max(np.var(st["mean"], ddof=1) - np.mean(sig2 / st["size"]), 1e-6)
    return tau2, sig2


for k in [1, 3, 5]:
    for s in studies:
        te_all = np.where(G == s)[0]; cal = np.where(G != s)[0]
        if len(te_all) < k + 2:
            continue
        tau2, sig2 = eb_offsets(r_loso[cal], G[cal], k)
        shrink = k * tau2 / (k * tau2 + sig2)
        # k-shot calibration scores on the other studies (one random draw per study, 5 repeats pooled)
        cal_scores, cal_w = [], []
        for s2 in np.unique(G[cal]):
            idx2 = np.where(G == s2)[0]
            if len(idx2) < k + 1:
                continue
            for _ in range(5):
                lab = rng.choice(idx2, k, replace=False); rest = np.setdiff1d(idx2, lab)
                off = shrink * r_loso[lab].mean()
                sc = np.abs(r_loso[rest] - off)
                cal_scores.append(sc); cal_w.append(np.full(len(sc), 1.0 / (len(sc) * 5)))
        cs = np.concatenate(cal_scores); cw = np.concatenate(cal_w)
        q = wquantile(cs, cw, 1 - ALPHA)
        for rep in range(10):
            lab = rng.choice(te_all, k, replace=False); te = np.setdiff1d(te_all, lab)
            off = shrink * r_loso[lab].mean()
            yhat = np.log(p_loso[te]) + off
            cov = np.mean(np.abs(ly[te] - yhat) <= q)
            width = np.mean(np.exp(yhat + q) - np.exp(yhat - q))
            per.append({"source": s, "n": len(te), "rule": f"StudyCP+k{k}", "k": k, "rep": rep,
                        "coverage": cov, "width": width})

per = pd.DataFrame(per)
per.to_csv(RESULTS / f"03_conformal_per_study_{MODEL}.csv", index=False)
agg = per.groupby(["rule", "source"]).agg(n=("n", "first"), coverage=("coverage", "mean"), width=("width", "mean")).reset_index()
summ = agg.groupby("rule").apply(lambda g: pd.Series({
    "row_coverage": np.average(g.coverage, weights=g.n),
    "study_median_coverage": g.coverage.median(),
    "frac_studies_cov>=0.8": np.mean(g.coverage >= 0.8),
    "mean_width": np.average(g.width, weights=g.n), "n_studies": len(g)})).reset_index()
summ.to_csv(RESULTS / f"03_conformal_summary_{MODEL}.csv", index=False)
print(summ.round(3).to_string())
