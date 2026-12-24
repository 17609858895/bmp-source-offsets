"""Step 22: external test of the full pipeline on the inter-laboratory substrates (IIS-BMP).

Substrate descriptors from Hafner et al. (2020) Table 1 (empirical formula, TS, VS/TS, elemental theoretical BMP):
  SA pig feed C17H30O12N (TS 88.8, VS 93.3 %TS, theo 440); SB animal feed C23H37O16N (89.1, 97.2, 448);
  SC lipid-rich feed C18H31O8N (92.8, 87.9, 606); SD wheat straw C59H88O38N (92.2, 93.8, 481);
  CEL microcrystalline cellulose C6H10O5 (94.9, 100, 414).
A. Substrate level: models trained on the full Duarte compilation predict the five substrates
   (consensus = median of laboratory BMP values).
B. Laboratory level (lab-held-out): base prediction f(substrate) from the compilation model, anchored with
   k laboratory measurements: None | Naive | EB with compilation priors (tau=0.48, sigma=0.44, log) |
   EB with inter-laboratory priors (tau, sigma estimated on the other labs).
Outputs: results/22_external_substrate_level.csv, results/22_external_pipeline.csv
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import ExtraTreesRegressor
from lightgbm import LGBMRegressor

sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import *  # noqa

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data" / "hafner" / "BMP-data" / "data"
rng = np.random.default_rng(SEED)

# ---------- substrate descriptors ----------
SUBS = {  # key: (C, H, O, N, TS %FM, VS %TS, theoretical BMP, family, isr)
    "SA": (17, 30, 12, 1, 88.8, 93.3, 440, "other", 2.0),
    "SB": (23, 37, 16, 1, 89.1, 97.2, 448, "other", 2.0),
    "SC": (18, 31, 8, 1, 92.8, 87.9, 606, "other", 4.0),
    "SD": (59, 88, 38, 1, 92.2, 93.8, 481, "agroindustrial_lignocellulosic", 1.0),
    "CEL": (6, 10, 5, 0, 94.9, 100.0, 414, "other", 2.0),
}
rows = []
for k, (c, h, o, n, ts, vs, theo, fam, isr) in SUBS.items():
    M = 12.011 * c + 1.008 * h + 15.999 * o + 14.007 * n
    f = vs / 100.0
    rows.append({"substrate": k, "c_pct": 100 * 12.011 * c / M * f, "h_pct": 100 * 1.008 * h / M * f,
                 "o_pct": 100 * 15.999 * o / M * f, "n_pct": 100 * 14.007 * n / M * f, "ts_pct": ts, "vs_ts": f,
                 "bmp_theoretical": theo, "bmp_theoretical_elemental": theo, "substrate_family": fam,
                 "is_mixture": "no", "pretreatment_category": "mechanical", "inoculum_category": "not_stated",
                 "stp_normalized": "yes", "bmp_theoretical_source": "elemental", "isr_vs": isr,
                 "temperature_c": 37.0})
S = pd.DataFrame(rows)
S["cn_ratio"] = np.where(S.n_pct > 0, S.c_pct / S.n_pct.replace(0, np.nan), np.nan)
S["hc_atomic"] = (S.h_pct / 1.008) / (S.c_pct / 12.011); S["oc_atomic"] = (S.o_pct / 15.999) / (S.c_pct / 12.011)
S["nc_atomic"] = (S.n_pct / 14.007) / (S.c_pct / 12.011)
S["anchor_coverage"] = 1.0
for col in NUM_RAW + NUM_ENG + THEORY:
    if col not in S:
        S[col] = np.nan
S["n_reported"] = S[NUM_RAW].notna().sum(axis=1)

df = load_data(); y = df[TARGET].values
num, cat = feature_lists(True)
MODELS = {
    "ElasticNet": Pipeline([("pre", make_preprocessor(num, cat, True)), ("m", ElasticNet(alpha=0.5, l1_ratio=0.5, max_iter=20000))]),
    "ExtraTrees": Pipeline([("pre", make_preprocessor(num, cat, False)), ("m", ExtraTreesRegressor(300, min_samples_leaf=3, max_features=0.5, n_jobs=2, random_state=SEED))]),
    "LightGBM": Pipeline([("pre", make_preprocessor(num, cat, False)), ("m", LGBMRegressor(n_estimators=300, learning_rate=0.04, num_leaves=15, min_child_samples=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=2.0, verbose=-1, n_jobs=2, random_state=SEED))]),
}
P = {}
for n_, m in MODELS.items():
    P[n_] = m.fit(df[num + cat], y).predict(S[num + cat])
P["Avg3"] = (P["ElasticNet"] + P["ExtraTrees"] + P["LightGBM"]) / 3

b = pd.read_csv(EXT / "BMP.csv"); b = b[b.BMP > 0]
d = b.groupby(["test_id", "lab_id", "substrate"], as_index=False).BMP.mean()
cons = d.groupby("substrate").BMP.median()
A = S[["substrate"]].copy(); A["consensus_BMP"] = A.substrate.map(cons).values
for k_, v in P.items():
    A[f"pred_{k_}"] = v
A.to_csv(RESULTS / "22_external_substrate_level.csv", index=False)
pd.set_option("display.width", 220); print(A.round(1).to_string())
for k_ in P:
    e = A[f"pred_{k_}"] - A.consensus_BMP
    print(f"{k_:42s} MAE={np.abs(e).mean():6.1f}  MAPE={100*np.mean(np.abs(e)/A.consensus_BMP):5.1f}%  bias={e.mean():6.1f}")

# ---------- B. laboratory-level pipeline ----------
base = dict(zip(A.substrate, np.log(A["pred_Avg3"])))
d["ly"] = np.log(d.BMP); d["f"] = d.substrate.map(base)
TAU_C, SIG_C = 0.479, 0.436        # compilation priors (scripts 15/19)
out = []
for lab in d.lab_id.unique():
    q = d[d.lab_id == lab].groupby("substrate", as_index=False).agg(ly=("ly", "mean"), f=("f", "first"))
    if len(q) < 3:
        continue
    oth = d[d.lab_id != lab]
    r_o = oth.ly - oth.f
    st = pd.DataFrame({"g": oth.lab_id, "r": r_o - oth.groupby("substrate").ly.transform("mean") + oth.groupby("substrate").f.transform("mean")}).groupby("g")["r"].agg(["mean", "var", "size"])
    st = st[st["size"] >= 2]; s2 = np.average(st["var"], weights=st["size"] - 1)
    t2 = max(np.var(st["mean"], ddof=1) - np.mean(s2 / st["size"]), 1e-8)
    designs = [("cellulose k=1", 1, ["CEL"])] if "CEL" in q.substrate.values else []
    designs += [("random k=1", 1, None), ("random k=2", 2, None)]
    for name, k, fixed in designs:
        for rep in range(1 if fixed else 30):
            labs = fixed or list(rng.choice(q.substrate.values, k, replace=False))
            if len(q) - len(labs) < 1:
                continue
            L = q[q.substrate.isin(labs)]; T = q[~q.substrate.isin(labs)]
            r = (L.ly - L.f).mean()
            preds = {"None (compilation model)": T.f, "Naive offset": T.f + r,
                     "EB, compilation priors": T.f + k * TAU_C ** 2 / (k * TAU_C ** 2 + SIG_C ** 2) * r,
                     "EB, inter-lab priors": T.f + k * t2 / (k * t2 + s2) * r}
            for meth, p in preds.items():
                err = np.exp(T.ly.values) - np.exp(p.values)
                out.append({"lab": lab, "design": name, "rep": rep, "method": meth, "n": len(T),
                            "sae": np.abs(err).sum(), "sare": np.abs(err / np.exp(T.ly.values)).sum()})
O = pd.DataFrame(out)
summ = O.groupby(["design", "method", "rep"])[["sae", "sare", "n"]].sum().reset_index()
summ = summ.assign(MAE=summ.sae / summ.n, MAPE=100 * summ.sare / summ.n).groupby(["design", "method"])[["MAE", "MAPE"]].mean().reset_index()
summ["n_labs"] = O.lab.nunique()
summ.to_csv(RESULTS / "22_external_pipeline.csv", index=False)
print(summ.pivot(index="design", columns="method", values="MAPE").round(2).to_string())
print(summ.pivot(index="design", columns="method", values="MAE").round(1).to_string())

O.to_csv(RESULTS / "22_external_pipeline_per_lab.csv", index=False)
# cluster bootstrap over laboratories: MAE / MAPE change vs. no anchoring
rows_b = []
labs_all = O.lab.unique()
agg = O.groupby(["lab", "design", "method"])[["sae", "sare", "n"]].mean().reset_index()   # average over reps
for des in agg.design.unique():
    for meth in ["EB, compilation priors", "Naive offset", "EB, inter-lab priors"]:
        A1 = agg[(agg.design == des) & (agg.method == meth)].set_index("lab")
        A0 = agg[(agg.design == des) & (agg.method == "None (compilation model)")].set_index("lab")
        labs = A1.index.intersection(A0.index)
        def stat(ls):
            a, b0 = A1.loc[ls], A0.loc[ls]
            return a.sae.sum() / a.n.sum() - b0.sae.sum() / b0.n.sum(), 100 * (a.sare.sum() / a.n.sum() - b0.sare.sum() / b0.n.sum())
        est = stat(labs); bs = np.array([stat(rng.choice(labs, len(labs), replace=True)) for _ in range(5000)])
        rows_b.append({"design": des, "method": meth, "dMAE": est[0], "dMAE_lo": np.percentile(bs[:, 0], 2.5),
                       "dMAE_hi": np.percentile(bs[:, 0], 97.5), "dMAPE_pp": est[1], "dMAPE_lo": np.percentile(bs[:, 1], 2.5),
                       "dMAPE_hi": np.percentile(bs[:, 1], 97.5), "n_labs": len(labs)})
Bt = pd.DataFrame(rows_b); Bt.to_csv(RESULTS / "22_external_pipeline_bootstrap.csv", index=False)
print(Bt.round(2).to_string())
