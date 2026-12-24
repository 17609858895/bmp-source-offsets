"""Step 24: collinearity diagnostics for the measured descriptors.

A. VIF on the median-imputed, standardised design actually seen by the models (raw descriptors only;
   engineered ratios/sums are deterministic functions of them and are reported separately).
B. Complete-case VIF within each assay block (elemental, fibre, proximate, solids, protocol).
C. Pairwise-complete Spearman correlations with the number of jointly reported records; |rho| >= 0.8 flagged.
Outputs: results/24_vif_imputed.csv, results/24_vif_blocks.csv, results/24_spearman_pairs.csv
"""
import sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import *  # noqa

df = load_data()
RAW = ["ts_pct", "vs_ts", "ash_pct", "c_pct", "h_pct", "o_pct", "n_pct", "s_pct", "cn_ratio", "cellulose_pct",
       "hemicellulose_pct", "lignin_pct", "protein_pct", "lipid_pct", "carbohydrate_pct", "isr_vs", "temperature_c",
       "duration_d", "bmp_theoretical"]
BLOCKS = {"Elemental": ["c_pct", "h_pct", "o_pct", "n_pct", "cn_ratio"], "Fibre": ["cellulose_pct", "hemicellulose_pct", "lignin_pct"],
          "Proximate": ["protein_pct", "lipid_pct", "carbohydrate_pct"], "Solids": ["ts_pct", "vs_ts", "ash_pct"],
          "Protocol": ["isr_vs", "temperature_c", "duration_d"]}


def vif_table(M, names):
    M = np.column_stack([np.ones(len(M)), M])
    return pd.Series([variance_inflation_factor(M, i + 1) for i in range(len(names))], index=names)


Xi = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df[RAW]))
A = vif_table(Xi, RAW).rename("VIF_imputed").to_frame()
A["reported_frac"] = df[RAW].notna().mean().values
A.to_csv(RESULTS / "24_vif_imputed.csv")
rows = []
for b, cols in BLOCKS.items():
    d = df[cols].dropna()
    if len(d) < 30:
        continue
    v = vif_table(StandardScaler().fit_transform(d), cols)
    for c in cols:
        rows.append({"block": b, "descriptor": c, "n_complete": len(d), "n_sources": df.loc[d.index, GROUP].nunique(), "VIF": v[c]})
B = pd.DataFrame(rows); B.to_csv(RESULTS / "24_vif_blocks.csv", index=False)
pairs = []
for i, a in enumerate(RAW):
    for b in RAW[i + 1:]:
        d = df[[a, b]].dropna()
        if len(d) >= 30:
            rho = spearmanr(d[a], d[b]).correlation
            pairs.append({"var1": a, "var2": b, "n_pairs": len(d), "spearman": rho, "flag_|rho|>=0.8": abs(rho) >= 0.8})
P = pd.DataFrame(pairs).sort_values("spearman", key=np.abs, ascending=False); P.to_csv(RESULTS / "24_spearman_pairs.csv", index=False)
pd.set_option("display.width", 200)
print(A.round(2).sort_values("VIF_imputed", ascending=False).to_string()); print(B.round(2).to_string()); print(P.head(12).round(2).to_string())
