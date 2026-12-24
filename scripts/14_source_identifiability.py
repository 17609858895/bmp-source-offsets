"""Step 14: can the source paper be identified from what was reported?

Random-forest classifier predicting source_id (sources with >= 5 records) from
  (a) reporting fingerprint only (which variables are non-missing) and
  (b) reported values only (median-imputed, no indicators),
under stratified 5-fold CV. Chance levels: majority class and uniform.
Outputs: results/14_source_identifiability.csv
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import *  # noqa

df = load_data()
cnt = df[GROUP].value_counts(); keep = df[GROUP].map(cnt) >= 5
d = df[keep].reset_index(drop=True); ysrc = d[GROUP].values
MEAS = NUM_RAW + THEORY
fp = d[MEAS].notna().astype(int)
vals = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(d[MEAS]), columns=MEAS)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
rows = []
for name, Xd in [("Reporting fingerprint", fp), ("Reported values", vals), ("Fingerprint + values", pd.concat([fp.add_prefix("m_"), vals], axis=1))]:
    clf = RandomForestClassifier(300, min_samples_leaf=1, n_jobs=2, random_state=SEED, class_weight="balanced")
    pred = cross_val_predict(clf, Xd, ysrc, cv=cv)
    rows.append({"inputs": name, "top1_accuracy": accuracy_score(ysrc, pred),
                 "balanced_accuracy": balanced_accuracy_score(ysrc, pred)})
n_cls = len(np.unique(ysrc))
rows.append({"inputs": "Chance (majority class)", "top1_accuracy": cnt[cnt >= 5].max() / keep.sum(), "balanced_accuracy": 1 / n_cls})
r = pd.DataFrame(rows); r["n_records"] = len(d); r["n_sources"] = n_cls
n_patterns = fp.astype(str).agg("".join, axis=1)
r["n_unique_patterns"] = n_patterns.nunique()
r["patterns_unique_to_one_source"] = (n_patterns.groupby(n_patterns).apply(lambda s: d.loc[s.index, GROUP].nunique() == 1)).mean()
r.to_csv(RESULTS / "14_source_identifiability.csv", index=False)
print(r.round(3).to_string())
