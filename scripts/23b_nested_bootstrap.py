"""Step 23b: paired cluster bootstrap (5,000 resamples of sources) for the fully nested anchoring results.
Input: results/23_nested_per_source.csv. Output: results/23b_nested_bootstrap.csv
"""
import sys
import numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import RESULTS, SEED  # noqa

B = 5000; rng = np.random.default_rng(SEED)
per = pd.read_csv(RESULTS / "23_nested_per_source.csv", keep_default_na=False)
rows = []
for k in [1, 2, 3, 5, 8]:
    q = per[per.k == k]
    agg = q.groupby(["source", "method"])[["sse", "sae", "n", "sum_y", "sum_y2"]].mean().reset_index()
    elig = agg.source.unique()
    piv = {m: agg[agg.method == m].set_index("source").loc[elig] for m in agg.method.unique()}

    def pooled(m, srcs):
        s = piv[m].loc[srcs]; n = s.n.sum(); sst = s.sum_y2.sum() - s.sum_y.sum() ** 2 / n
        return 1 - s.sse.sum() / sst, s.sae.sum() / n
    boots = [rng.choice(elig, len(elig), replace=True) for _ in range(B)]
    for a, b in [("HGP", "None"), ("EB-offset", "None"), ("Naive", "None"), ("HGP", "EB-offset")]:
        est = np.subtract(pooled(a, elig), pooled(b, elig))
        bs = np.array([np.subtract(pooled(a, s), pooled(b, s)) for s in boots])
        rows.append({"k": k, "comparison": f"{a} - {b}", "n_sources": len(elig), "dR2": est[0],
                     "dR2_lo": np.percentile(bs[:, 0], 2.5), "dR2_hi": np.percentile(bs[:, 0], 97.5),
                     "dMAE": est[1], "dMAE_lo": np.percentile(bs[:, 1], 2.5), "dMAE_hi": np.percentile(bs[:, 1], 97.5)})
R = pd.DataFrame(rows); R.to_csv(RESULTS / "23b_nested_bootstrap.csv", index=False)
pd.set_option("display.width", 200); print(R.round(3).to_string())
