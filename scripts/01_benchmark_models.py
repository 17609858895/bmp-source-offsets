"""Step 1: benchmark of 21 learners + stacking under random 10-fold CV vs leave-one-source-out (LOSO).

Outputs: results/01_benchmark_metrics.csv, results/01_oof_predictions.csv
"""
import sys, time
import numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, Lasso, ElasticNet, BayesianRidge, HuberRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
                              HistGradientBoostingRegressor, AdaBoostRegressor, BaggingRegressor)
from sklearn.neural_network import MLPRegressor
from sklearn.dummy import DummyRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from bmp_common import *  # noqa

df = load_data()
y = df[TARGET].values
num, cat = feature_lists(include_theory=True)
X = df[num + cat]


def P(est, scale=True):
    return Pipeline([("pre", make_preprocessor(num, cat, scale=scale)), ("m", est)])


MODELS = {
    "Ridge": P(Ridge(alpha=10)),
    "Lasso": P(Lasso(alpha=1.0, max_iter=20000)),
    "ElasticNet": P(ElasticNet(alpha=0.5, l1_ratio=0.5, max_iter=20000)),
    "BayesianRidge": P(BayesianRidge()),
    "Huber": P(HuberRegressor(alpha=1e-2, max_iter=2000, epsilon=1.5)),
    "PLS": P(PLSRegression(n_components=8)),
    "KNN": P(KNeighborsRegressor(n_neighbors=10, weights="distance")),
    "SVR": P(SVR(C=300, epsilon=10, gamma="scale")),
    "KernelRidge": P(KernelRidge(alpha=1.0, kernel="rbf", gamma=0.01)),
    "GPR": P(GaussianProcessRegressor(ConstantKernel(1.0) * RBF(5.0) + WhiteKernel(0.5),
                                      normalize_y=True, random_state=SEED)),
    "DecisionTree": P(DecisionTreeRegressor(max_depth=6, min_samples_leaf=10, random_state=SEED), False),
    "RandomForest": P(RandomForestRegressor(500, min_samples_leaf=3, max_features=0.5, n_jobs=4, random_state=SEED), False),
    "ExtraTrees": P(ExtraTreesRegressor(500, min_samples_leaf=3, max_features=0.5, n_jobs=4, random_state=SEED), False),
    "Bagging": P(BaggingRegressor(DecisionTreeRegressor(min_samples_leaf=5), n_estimators=200, n_jobs=4, random_state=SEED), False),
    "AdaBoost": P(AdaBoostRegressor(DecisionTreeRegressor(max_depth=4), n_estimators=200, learning_rate=0.05, random_state=SEED), False),
    "GBDT": P(GradientBoostingRegressor(n_estimators=400, learning_rate=0.03, max_depth=3, subsample=0.8, random_state=SEED), False),
    "HistGB": P(HistGradientBoostingRegressor(max_iter=400, learning_rate=0.04, max_depth=4, min_samples_leaf=15, l2_regularization=1.0, random_state=SEED), False),
    "XGBoost": P(XGBRegressor(n_estimators=500, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.7, min_child_weight=5, reg_lambda=2.0, n_jobs=4, random_state=SEED), False),
    "LightGBM": P(LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=2.0, verbose=-1, n_jobs=4, random_state=SEED), False),
    "CatBoost": P(CatBoostRegressor(iterations=800, learning_rate=0.03, depth=5, l2_leaf_reg=5, verbose=0, random_seed=SEED, thread_count=4), False),
    "MLP": P(MLPRegressor((64, 32), alpha=1e-2, learning_rate_init=1e-3, max_iter=2000, early_stopping=True, random_state=SEED)),
}
BASELINES = {"Mean": P(DummyRegressor())}


def run(protocol):
    folds = splitter(protocol, df)
    rows, preds = [], {}
    for name, m in {**BASELINES, **MODELS}.items():
        t = time.time()
        p = oof_predict(m, X, y, folds, n_jobs=8).ravel()
        met = regression_metrics(y, p); mac, _ = source_macro_metrics(df, p)
        rows.append({"protocol": protocol, "model": name, **met, **mac, "sec": time.time() - t})
        preds[f"{protocol}|{name}"] = p
        print(f"{protocol:9s} {name:14s} R2={met['R2']:.3f} RMSE={met['RMSE']:.1f} MAE={met['MAE']:.1f}  ({time.time()-t:.0f}s)", flush=True)
    return rows, preds


if __name__ == "__main__":
    allrows, allpreds = [], {}
    for proto in ["random10", "loso"]:
        r, p = run(proto); allrows += r; allpreds.update(p)
    res = pd.DataFrame(allrows)
    res.to_csv(RESULTS / "01_benchmark_metrics.csv", index=False)
    pd.DataFrame(allpreds).assign(row_id=df.row_id, source_id=df.source_id, y=y).to_csv(
        RESULTS / "01_oof_predictions.csv", index=False)
    print(res.pivot(index="model", columns="protocol", values="R2").sort_values("loso", ascending=False))
