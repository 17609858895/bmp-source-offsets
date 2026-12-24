"""Step 19: variance budget of log BMP and heterogeneity statistics (I2) for the funnel plot.
Outputs: results/19_variance_budget.csv, results/19_funnel.csv
"""
import sys
import numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import *  # noqa
df = load_data(); ly = np.log(df[TARGET].values); G = df[GROUP].values
avg3 = pd.read_csv(RESULTS / "16_avg3_loso_oof.csv").Avg3.values if (RESULTS / "16_avg3_loso_oof.csv").exists() else None
stk = pd.read_csv(RESULTS / "07_stacking_oof.csv")["Stack-NNLS"].values
rows = []
for name, p in [("Stack-NNLS (grouped CV)", stk)] + ([("Avg3 (LOSO)", avg3)] if avg3 is not None else []):
    d = ly - np.log(np.clip(p, 20, None)); tot = np.var(ly)
    st = pd.DataFrame({"g": G, "d": d}).groupby("g")["d"].agg(["mean", "var", "size"])
    s2 = np.average(st["var"].dropna(), weights=st["size"][st["var"].notna()] - 1)
    t2 = max(np.var(st["mean"], ddof=1) - np.mean(s2 / st["size"]), 0)
    mse = np.mean(d ** 2)
    gm = pd.Series(d).groupby(G).transform("mean").values      # row-weighted budget: MSE = between + within
    between = np.mean(gm ** 2); within = np.mean((d - gm) ** 2)
    rows.append({"model": name, "var_logBMP": tot, "explained_share": 1 - mse / tot,
                 "between_study_share": between / tot, "within_study_share": within / tot,
                 "tau_log_MoM_unweighted": np.sqrt(t2), "sigma_log": np.sqrt(s2),
                 "R2_log_if_offsets_known": 1 - within / tot})
    # funnel: study mean residual with SE; Cochran Q / I2
    f = st[st["size"] >= 2].copy(); f["se"] = np.sqrt(s2 / f["size"]); w = 1 / f["se"] ** 2
    mu = np.sum(w * f["mean"]) / w.sum(); Q = np.sum(w * (f["mean"] - mu) ** 2); dfree = len(f) - 1
    rows[-1].update({"cochran_Q": Q, "I2": max(0, (Q - dfree) / Q), "n_studies_funnel": len(f)})
    if name.startswith("Stack"):
        f.assign(precision=1 / f["se"], pooled_mu=mu).to_csv(RESULTS / "19_funnel.csv")
R = pd.DataFrame(rows); R.to_csv(RESULTS / "19_variance_budget.csv", index=False); print(R.round(3).T.to_string())
