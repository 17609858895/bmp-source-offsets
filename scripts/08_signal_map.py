"""Step 8: where is transferable signal? LOSO performance on characterisation-defined subsets.
Outputs: results/08_signal_map.csv
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LinearRegression
from lightgbm import LGBMRegressor
from joblib import Parallel, delayed
sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import *  # noqa

df = load_data(); y = df[TARGET].values; G = df[GROUP].values
num, cat = feature_lists(True)
subsets = {
    "All": np.ones(len(df), bool),
    "Lignin reported": df.lignin_pct.notna().values,
    "Fibre (C+H+L) reported": df[["cellulose_pct", "hemicellulose_pct", "lignin_pct"]].notna().all(1).values,
    "Elemental CHNO reported": df[["c_pct", "h_pct", "n_pct", "o_pct"]].notna().all(1).values,
    "Proximate (protein+lipid) reported": df[["protein_pct", "lipid_pct"]].notna().all(1).values,
    "Lignocellulosic family": (df.substrate_family == "agroindustrial_lignocellulosic").values,
    "Four non-lignocellulosic families": df.substrate_family.isin(["OFMSW_food", "fish", "manure", "sludge"]).values,
    "Single substrates (no mixture)": (df.is_mixture == "no").values,
    "Primary articles only": (df.source_type == "primary_article").values,
}


def lgb():
    return LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=10, subsample=0.8,
                         subsample_freq=1, colsample_bytree=0.7, reg_lambda=2.0, verbose=-1, n_jobs=1, random_state=SEED)


def run_subset(name, mask):
    d = df[mask].reset_index(drop=True); yy = d[TARGET].values; g = d[GROUP].values
    out = {"subset": name, "n": len(d), "n_sources": len(np.unique(g))}
    for proto in ["random10", "loso"]:
        folds = splitter(proto, d)
        p = np.full(len(yy), np.nan); pl = np.full(len(yy), np.nan); pf = np.full(len(yy), np.nan)
        for tr, te in folds:
            pre = make_preprocessor(num, cat, scale=False)
            A = pre.fit_transform(d.iloc[tr][num + cat]); B = pre.transform(d.iloc[te][num + cat])
            p[te] = lgb().fit(A, yy[tr]).predict(B)
            fm = pd.Series(yy[tr]).groupby(d.substrate_family.values[tr]).mean()
            pf[te] = d.substrate_family.iloc[te].map(fm).fillna(yy[tr].mean()).values
            if d.lignin_pct.notna().all():
                pl[te] = LinearRegression().fit(d.iloc[tr][["lignin_pct"]], yy[tr]).predict(d.iloc[te][["lignin_pct"]])
        out[f"LGBM_R2_{proto}"] = regression_metrics(yy, p)["R2"]
        out[f"LGBM_RMSE_{proto}"] = regression_metrics(yy, p)["RMSE"]
        out[f"FamilyMean_R2_{proto}"] = regression_metrics(yy, pf)["R2"]
        if d.lignin_pct.notna().all():
            out[f"LigninLinear_R2_{proto}"] = regression_metrics(yy, pl)["R2"]
    print(out, flush=True)
    return out


rows = Parallel(n_jobs=5, prefer="threads")(delayed(run_subset)(k, v) for k, v in subsets.items())
r = pd.DataFrame(rows); r.to_csv(RESULTS / "08_signal_map.csv", index=False)
pd.set_option("display.width", 250); print(r.round(3).to_string())
