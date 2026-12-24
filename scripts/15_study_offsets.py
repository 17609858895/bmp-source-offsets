"""Step 15: laboratory/study offsets -- caterpillar, funnel and comparison with inter-laboratory RSD.

Residual on log scale against the study-grouped stacked prediction: d_ij = log(y_ij) - log(yhat_ij).
Random-intercept model d_ij = mu + b_j + e_ij  (method of moments + REML via statsmodels MixedLM).
tau (SD of b_j on log scale) ~ relative between-study SD; bootstrap over studies for its CI.
Outputs: results/15_study_offsets.csv (BLUPs), results/15_tau_summary.csv
"""
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import *  # noqa

df = load_data(); y = df[TARGET].values
stk = pd.read_csv(RESULTS / "07_stacking_oof.csv"); assert (stk.row_id.values == df.row_id.values).all()
p = np.clip(stk["Stack-NNLS"].values, 20, None)
d = pd.DataFrame({"g": df[GROUP].values, "d": np.log(y) - np.log(p), "fam": df.substrate_family.values,
                  "stype": df.source_type.values})
m = smf.mixedlm("d ~ 1", d, groups=d["g"]).fit(reml=True)
tau = float(np.sqrt(m.cov_re.iloc[0, 0])); sig = float(np.sqrt(m.scale)); mu = float(m.params["Intercept"])
re = m.random_effects
rows = []
for g, eff in re.items():
    sub = d[d.g == g]; n = len(sub)
    post_var = 1.0 / (1.0 / tau ** 2 + n / sig ** 2)          # conditional variance of BLUP
    b = float(eff.iloc[0])
    rows.append({"source_id": g, "n": n, "family": sub.fam.mode().iat[0], "source_type": sub.stype.iat[0],
                 "blup_log": b, "lo_log": b - 1.96 * np.sqrt(post_var), "hi_log": b + 1.96 * np.sqrt(post_var),
                 "offset_pct": (np.exp(mu + b) - 1) * 100, "lo_pct": (np.exp(mu + b - 1.96 * np.sqrt(post_var)) - 1) * 100,
                 "hi_pct": (np.exp(mu + b + 1.96 * np.sqrt(post_var)) - 1) * 100,
                 "raw_mean_log_resid": sub.d.mean()})
B = pd.DataFrame(rows).sort_values("blup_log"); B.to_csv(RESULTS / "15_study_offsets.csv", index=False)

# bootstrap tau over studies (method of moments for speed)
def mom_tau(dd):
    st = dd.groupby("g")["d"].agg(["mean", "var", "size"]).dropna()
    s2 = np.average(st["var"], weights=st["size"] - 1)
    t2 = max(np.var(st["mean"], ddof=1) - np.mean(s2 / st["size"]), 0)
    return np.sqrt(t2)
rng = np.random.default_rng(SEED); gs = d.g.unique(); boots = []
for _ in range(2000):
    pick = rng.choice(gs, len(gs), replace=True)
    dd = pd.concat([d[d.g == g].assign(g=f"{g}#{i}") for i, g in enumerate(pick)])
    boots.append(mom_tau(dd))
boots = np.array(boots)
S = pd.DataFrame([{"tau_log_REML": tau, "sigma_log_within": sig, "mu_log": mu, "tau_log_MoM": mom_tau(d),
                   "tau_lo95": np.percentile(boots, 2.5), "tau_hi95": np.percentile(boots, 97.5),
                   "between_study_relSD_pct": (np.exp(tau) - 1) * 100,
                   "ICC_of_residual": tau ** 2 / (tau ** 2 + sig ** 2),
                   "share_studies_offset_beyond_20pct": np.mean(np.abs(B.offset_pct) > 20),
                   "n_studies": len(B),
                   "hafner2026_round1_eval_labs_RSD_pct": "21-33", "hafner2026_round2_RSD_pct": "9-19",
                   "hafner2026_reference_labs_RSD_pct": "5-12"}])
S.to_csv(RESULTS / "15_tau_summary.csv", index=False)
print(S.T.to_string()); print(B[["source_id", "n", "offset_pct", "lo_pct", "hi_pct"]].round(1).head(5).to_string()); print(B[["source_id", "n", "offset_pct"]].round(1).tail(5).to_string())
