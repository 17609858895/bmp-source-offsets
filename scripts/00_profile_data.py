"""Data profile for the Duarte et al. (2026) compiled BMP dataset."""
from pathlib import Path
import pandas as pd, numpy as np
ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "duarte2026" / "dataset_v1_theoretical.csv", na_values=["NR"])
out = ROOT / "results"
print(df.shape, df.source_id.nunique())
miss = df.isna().mean().sort_values()
num = df.select_dtypes("number").columns
prof = pd.DataFrame({"missing_frac": df.isna().mean(), "n_unique": df.nunique(),
                     "dtype": df.dtypes.astype(str)})
prof.loc[num, "mean"] = df[num].mean(); prof.loc[num, "min"] = df[num].min(); prof.loc[num, "max"] = df[num].max()
prof.sort_values("missing_frac").to_csv(out / "00_column_profile.csv")
pd.set_option("display.width", 220, "display.max_rows", 200)
print(prof.sort_values("missing_frac").to_string())
for c in ["source_type","substrate_family","is_mixture","pretreatment_category","inoculum_category","standardized_protocol","bmp_theoretical_source","biodegradability_plausible","extraction_method","cn_ratio_source","stp_normalized","incomplete_characterization","figure_only","bmp_basis_raw"]:
    print("\n==", c); print(df[c].value_counts(dropna=False).head(12).to_string())
print("\nBMP target:", df.bmp_ml_g_vs.describe().to_string())
g = df.groupby("source_id").agg(n=("row_id","size"), fam=("substrate_family", lambda s: s.mode().iat[0]), nfam=("substrate_family","nunique"), stype=("source_type","first"), bmp=("bmp_ml_g_vs","mean"))
print(g.sort_values("n", ascending=False).to_string())
g.to_csv(out / "00_source_summary.csv")
print(pd.crosstab(df.source_type, df.substrate_family))
