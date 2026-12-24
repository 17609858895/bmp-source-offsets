"""Step 16: paired cluster bootstrap over studies (5,000 resamples) for the key comparisons.

  A. LOSO: Avg3 (ElasticNet + ExtraTrees + LightGBM mean) vs ElasticNet, CatBoost, Mean baseline
  B. Few-shot anchoring on the stacked base (k = 2, 5, 8): HGP and EB-offset vs None; HGP vs EB
  C. Study-level conformal (CatBoost): StudyCP vs RandomCP per-study coverage
Outputs: results/16_bootstrap_significance.csv, results/16_avg3_loso_oof.csv
"""
import sys
import numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import *  # noqa

B = 5000; rng = np.random.default_rng(SEED)
df = load_data(); y = df[TARGET].values; G = df[GROUP].values
oof = pd.read_csv(RESULTS / "01_oof_predictions.csv")
P = {m: oof[f"loso|{m}"].values for m in ["ElasticNet", "ExtraTrees", "LightGBM", "CatBoost", "Mean"]}
P["Avg3"] = (P["ElasticNet"] + P["ExtraTrees"] + P["LightGBM"]) / 3
pd.DataFrame({"row_id": df.row_id, "Avg3": P["Avg3"]}).to_csv(RESULTS / "16_avg3_loso_oof.csv", index=False)
studies = np.unique(G); idx_of = {s: np.where(G == s)[0] for s in studies}
rows = []


def boot_r2_diff(pa, pb):
    out = []
    for _ in range(B):
        pick = rng.choice(studies, len(studies), replace=True)
        ii = np.concatenate([idx_of[s] for s in pick]); yy = y[ii]; sst = ((yy - yy.mean()) ** 2).sum()
        out.append((((yy - pb[ii]) ** 2).sum() - ((yy - pa[ii]) ** 2).sum()) / sst)
    return np.array(out)


for a, b in [("Avg3", "ElasticNet"), ("Avg3", "CatBoost"), ("Avg3", "Mean"), ("ElasticNet", "Mean")]:
    d = boot_r2_diff(P[a], P[b]); est = regression_metrics(y, P[a])["R2"] - regression_metrics(y, P[b])["R2"]
    rows.append({"comparison": f"LOSO R2: {a} - {b}", "estimate": est, "lo95": np.percentile(d, 2.5),
                 "hi95": np.percentile(d, 97.5), "p_one_sided": np.mean(d <= 0)})
rows.append({"comparison": "LOSO R2 of Avg3", "estimate": regression_metrics(y, P["Avg3"])["R2"]})

# B. few-shot anchoring
per = pd.read_csv(RESULTS / "11_lab_calibration_per_study_Stack-NNLS.csv", keep_default_na=False)
for k in [2, 5, 8]:
    q = per[per.k == k]
    elig = q.source.unique()
    agg = q.groupby(["source", "method"])[["sse", "sae", "n", "sum_y", "sum_y2"]].mean().reset_index()
    def pooled(sub, meth):
        s = sub[sub.method == meth]; n = s.n.sum(); sst = s.sum_y2.sum() - s.sum_y.sum() ** 2 / n
        return 1 - s.sse.sum() / sst, s.sae.sum() / n
    for a, b in [("HGP (ours)", "None"), ("EB-offset", "None"), ("HGP (ours)", "EB-offset"), ("Naive", "None")]:
        est_r2 = pooled(agg, a)[0] - pooled(agg, b)[0]; est_mae = pooled(agg, a)[1] - pooled(agg, b)[1]
        dr2, dmae = [], []
        for _ in range(B):
            pick = rng.choice(elig, len(elig), replace=True)
            sub = pd.concat([agg[agg.source == s] for s in pick])
            dr2.append(pooled(sub, a)[0] - pooled(sub, b)[0]); dmae.append(pooled(sub, a)[1] - pooled(sub, b)[1])
        rows.append({"comparison": f"k={k} anchoring R2: {a} - {b}", "estimate": est_r2,
                     "lo95": np.percentile(dr2, 2.5), "hi95": np.percentile(dr2, 97.5), "p_one_sided": np.mean(np.array(dr2) <= 0),
                     "n_studies": len(elig)})
        rows.append({"comparison": f"k={k} anchoring MAE: {a} - {b}", "estimate": est_mae,
                     "lo95": np.percentile(dmae, 2.5), "hi95": np.percentile(dmae, 97.5), "p_one_sided": np.mean(np.array(dmae) >= 0),
                     "n_studies": len(elig)})

# C. conformal coverage
cp = pd.read_csv(RESULTS / "03_conformal_per_study_CatBoost.csv")
w = cp[cp.k == 0].pivot(index="source", columns="rule", values="coverage").dropna()
d = (w["StudyCP"] - w["RandomCP"]).values
bs = [rng.choice(d, len(d), replace=True).mean() for _ in range(B)]
rows.append({"comparison": "Per-study coverage: StudyCP - RandomCP", "estimate": d.mean(),
             "lo95": np.percentile(bs, 2.5), "hi95": np.percentile(bs, 97.5), "p_one_sided": np.mean(np.array(bs) <= 0),
             "n_studies": len(d)})
R = pd.DataFrame(rows); R.to_csv(RESULTS / "16_bootstrap_significance.csv", index=False)
pd.set_option("display.width", 220); print(R.round(4).to_string())
