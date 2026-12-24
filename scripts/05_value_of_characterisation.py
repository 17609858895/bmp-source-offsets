"""Step 5: value of characterisation -- which assays buy cross-study accuracy?

Feature-group ablation under LOSO with the same learner and budget:
  (i) cumulative: start from family/context and add one assay group at a time (greedy order fixed a priori:
      Solids -> Proximate -> Fibre -> Elemental -> Theoretical BMP -> Assay protocol)
  (ii) leave-one-group-out from the full set
Outputs: results/05_feature_group_ablation.csv
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from lightgbm import LGBMRegressor

sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import *  # noqa

df = load_data()
y = df[TARGET].values
folds = splitter("loso", df)
num_all, cat_all = feature_lists(True)
CATSET = set(cat_all)


def run(cols, label):
    num = [c for c in cols if c not in CATSET and c in num_all]
    cat = [c for c in cols if c in CATSET]
    m = Pipeline([("pre", make_preprocessor(num, cat, scale=False)),
                  ("m", LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=15,
                                      subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=2.0,
                                      verbose=-1, n_jobs=1, random_state=SEED))])
    p = oof_predict(m, df[num + cat], y, folds, n_jobs=6)
    met = regression_metrics(y, p)
    print(f"{label:40s} R2={met['R2']:.3f} RMSE={met['RMSE']:.1f}", flush=True)
    return {"setting": label, "n_features": len(num) + len(cat), **met}


rows = []
order = ["Family/context", "Solids", "Proximate", "Fibre", "Elemental", "Theoretical BMP", "Assay protocol"]
cols = []
for gname in order:
    cols = cols + [c for c in FEATURE_GROUPS[gname] if c not in cols]
    r = run(cols, f"+ {gname}"); r.update(mode="cumulative", group=gname); rows.append(r)
full = cols + ["n_reported"]
r = run(full, "Full (+ characterisation count)"); r.update(mode="full", group="all"); rows.append(r)
for gname in order[1:]:
    keep = [c for c in full if c not in FEATURE_GROUPS[gname]]
    r = run(keep, f"Full - {gname}"); r.update(mode="drop_one", group=gname); rows.append(r)
pd.DataFrame(rows).to_csv(RESULTS / "05_feature_group_ablation.csv", index=False)
