"""Step 12: which composition effects are transferable? + what does pooled SHAP say about pretreatment?

A. Within/between (Mundlak) decomposition per descriptor, linear mixed model on rows reporting it:
     y_ij = a + bW (x_ij - xbar_j) + bB xbar_j + u_j + e_ij      (x standardised; y in mL CH4 g-1 VS)
   bW ~ bB  -> effect is invariant across levels (transferable); bW != bB -> study-level confounding.
B. Pooled CatBoost SHAP for pretreatment_category (one-hot) vs within-study DML estimate (script 04).
Outputs: results/12A_within_between.csv, results/12B_pretreatment_shap.csv
"""
import os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "2")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import *  # noqa

df = load_data(); G = df[GROUP].values
DESC = ["lignin_pct", "cellulose_pct", "hemicellulose_pct", "lignocellulose_sum", "protein_pct", "lipid_pct",
        "carbohydrate_pct", "c_pct", "h_pct", "n_pct", "o_pct", "hc_atomic", "oc_atomic", "cn_ratio", "vs_ts",
        "ash_pct", "ts_pct", "bmp_theoretical", "isr_vs", "temperature_c", "duration_d"]
rows = []
for v in DESC:
    d = df[[TARGET, GROUP, v]].dropna().copy()
    nst = d[GROUP].nunique()
    if nst < 6 or len(d) < 40:
        continue
    d["x"] = (d[v] - d[v].mean()) / d[v].std()
    d["xb"] = d.groupby(GROUP)["x"].transform("mean"); d["xw"] = d["x"] - d["xb"]
    if d["xw"].std() < 1e-6:
        continue
    try:
        m = smf.mixedlm(f"{TARGET} ~ xw + xb", d, groups=d[GROUP]).fit(reml=True, method="lbfgs")
        ci = m.conf_int()
        diff = smf.mixedlm(f"{TARGET} ~ x + xb", d, groups=d[GROUP]).fit(reml=True, method="lbfgs")
        rows.append({"descriptor": v, "n": len(d), "n_studies": nst,
                     "beta_within": m.params["xw"], "lo_within": ci.loc["xw", 0], "hi_within": ci.loc["xw", 1],
                     "beta_between": m.params["xb"], "lo_between": ci.loc["xb", 0], "hi_between": ci.loc["xb", 1],
                     "contextual_diff": diff.params["xb"], "p_diff": diff.pvalues["xb"],
                     "sd_within_frac": d["xw"].var() / d["x"].var()})
    except Exception as e:
        print(v, "failed", e)
A = pd.DataFrame(rows).sort_values("beta_within")
A.to_csv(RESULTS / "12A_within_between.csv", index=False)
pd.set_option("display.width", 250)
print(A.round(2).to_string())

# ---- B. pooled SHAP for pretreatment ----
import shap
from catboost import CatBoostRegressor
num, cat = feature_lists(True)
pre = make_preprocessor(num, cat, scale=False)
X = pre.fit_transform(df[num + cat]); names = list(pre.get_feature_names_out())
m = CatBoostRegressor(iterations=800, learning_rate=0.03, depth=5, l2_leaf_reg=5, verbose=0, random_seed=SEED,
                      thread_count=2).fit(X, np.log(df[TARGET].values))
sv = shap.TreeExplainer(m).shap_values(X)
pcols = [i for i, n in enumerate(names) if n.startswith("pretreatment_category")]
treated = (df.pretreatment_category != "none").values
tot = sv[:, pcols].sum(1)
B = pd.DataFrame({"group": ["pretreated", "untreated"],
                  "mean_shap_log": [tot[treated].mean(), tot[~treated].mean()]})
B["implied_effect_pct"] = (np.exp(B.mean_shap_log.iloc[0] - B.mean_shap_log.iloc[1]) - 1) * 100
B.to_csv(RESULTS / "12B_pretreatment_shap.csv", index=False)
imp = pd.Series(np.abs(sv).mean(0), index=names).sort_values(ascending=False)
imp.to_csv(RESULTS / "12B_pooled_shap_importance.csv")
print(B.round(3)); print(imp.head(15).round(3))
