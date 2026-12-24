"""Step 7: stacking of the base learners under study-grouped nested CV.

Outer: GroupKFold(10) by source. Inner: GroupKFold(5) by source within the outer-training set.
Meta-learners: non-negative least squares (NNLS, weights normalised) and top-5 inner-ranked average.
Outputs: results/07_stacking_metrics.csv, results/07_stacking_weights.csv
"""
import os, sys, importlib.util
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from pathlib import Path
from scipy.optimize import nnls
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from joblib import Parallel, delayed

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from bmp_common import *  # noqa
spec = importlib.util.spec_from_file_location("bench", HERE / "01_benchmark_models.py")
bench = importlib.util.module_from_spec(spec); spec.loader.exec_module(bench)

df = load_data(); y = df[TARGET].values; G = df[GROUP].values
X = bench.X
MODELS = bench.MODELS
for m in MODELS.values():  # single-threaded base learners; parallelism over jobs
    est = m.named_steps["m"]
    for attr in ["n_jobs", "thread_count"]:
        if hasattr(est, attr):
            try: est.set_params(**{attr: 1})
            except Exception: pass
outer = list(GroupKFold(10).split(X, y, G))


def job(fi, name):
    tr, te = outer[fi]
    inner = list(GroupKFold(5).split(X.iloc[tr], y[tr], G[tr]))
    z = np.full(len(tr), np.nan)
    for itr, ite in inner:
        m = clone(MODELS[name]); m.fit(X.iloc[tr[itr]], y[tr[itr]]); z[ite] = np.ravel(m.predict(X.iloc[tr[ite]]))
    m = clone(MODELS[name]); m.fit(X.iloc[tr], y[tr])
    return fi, name, z, np.ravel(m.predict(X.iloc[te]))


out = Parallel(n_jobs=6, verbose=0)(delayed(job)(fi, n) for fi in range(len(outer)) for n in MODELS)
names = list(MODELS)
Z = {fi: np.zeros((len(outer[fi][0]), len(names))) for fi in range(len(outer))}
T = {fi: np.zeros((len(outer[fi][1]), len(names))) for fi in range(len(outer))}
for fi, n, z, t in out:
    j = names.index(n); Z[fi][:, j] = z; T[fi][:, j] = t

pred = {k: np.full(len(y), np.nan) for k in ["Stack-NNLS", "Top5-average", "Best-single(inner)"] + names}
W = []
for fi, (tr, te) in enumerate(outer):
    for j, n in enumerate(names):
        pred[n][te] = T[fi][:, j]
    w, _ = nnls(Z[fi], y[tr]); w = w / w.sum() if w.sum() > 0 else np.ones(len(names)) / len(names)
    pred["Stack-NNLS"][te] = T[fi] @ w
    W.append(pd.Series(w, index=names, name=fi))
    inner_rmse = np.sqrt(((Z[fi] - y[tr][:, None]) ** 2).mean(0))
    top = np.argsort(inner_rmse)[:5]
    pred["Top5-average"][te] = T[fi][:, top].mean(1)
    pred["Best-single(inner)"][te] = T[fi][:, top[0]]
rows = []
for k, p in pred.items():
    rows.append({"model": k, **regression_metrics(y, p), **source_macro_metrics(df, p)[0]})
res = pd.DataFrame(rows).sort_values("R2", ascending=False)
res.to_csv(RESULTS / "07_stacking_metrics.csv", index=False)
pd.DataFrame(W).mean().sort_values(ascending=False).to_csv(RESULTS / "07_stacking_weights.csv")
pd.DataFrame(W).to_csv(RESULTS / "07_stacking_weights_per_fold.csv")          # rows = outer folds
_sel = []
for fi, (tr, te) in enumerate(outer):
    inner_rmse = np.sqrt(((Z[fi] - y[tr][:, None]) ** 2).mean(0))
    _sel.append({"fold": fi, "inner_best": names[int(np.argmin(inner_rmse))],
                 "outer_rmse_best": float(np.sqrt(np.mean((y[te] - T[fi][:, int(np.argmin(inner_rmse))]) ** 2)))})
pd.DataFrame(_sel).to_csv(RESULTS / "07_inner_selected_per_fold.csv", index=False)
pd.DataFrame(pred).assign(row_id=df.row_id).to_csv(RESULTS / "07_stacking_oof.csv", index=False)
print(res.round(3).to_string())
print(pd.DataFrame(W).mean().sort_values(ascending=False).round(3).head(10))
