"""Step 21: external validation of laboratory anchoring on an independent inter-laboratory dataset.

Data (downloaded, read-only): Hafner et al. inter-laboratory study (IIS-BMP; Water 2020, 12, 1752),
GitHub sashahafner/BMP-data (data/BMP.csv: one BMP value per test x substrate; 5 shared substrates incl.
microcrystalline cellulose CEL). A "test" = one laboratory at one set-up time = the analogue of a "study".

Model on log scale: log y_ts = mu_s + b_t + e_ts. Because all tests measure the same substrates, mu_s (the
consensus substrate value from the *other* tests) plays the role of a perfect substrate model.
A. Variance components: tau (between-test offset SD) and sigma (within-test), vs. the compilation (tau = 0.48).
B. Leave-one-test-out anchoring: k labelled substrates of the held-out test predict its remaining substrates.
   None | Naive offset | EB-shrinkage offset (tau, sigma from other tests)
   k = 1 random substrate, k = 1 cellulose only (positive-control anchoring, as in common practice),
   k = 2 random, k = 3 random.
C. Same analysis grouped by laboratory (all tests of a lab pooled) as sensitivity.
Outputs: results/21_external_variance.csv, results/21_external_anchoring.csv, results/21_external_per_test.csv
"""
import sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "hafner"
RES = ROOT / "results"
SEED = 2026
rng = np.random.default_rng(SEED)

b = pd.read_csv(D / "BMP-data" / "data" / "BMP.csv")
t = pd.read_csv(D / "BMP-data" / "data" / "tests.csv")
b = b.merge(t[["test_id", "notes", "method_biogas"]], on="test_id", how="left")
b = b[(b.BMP > 0) & b.BMP.notna()].copy()
# one value per test x substrate (mean if duplicated conditions)
d = b.groupby(["test_id", "lab_id", "substrate"], as_index=False).agg(BMP=("BMP", "mean"), round=("notes", "first"))
d["ly"] = np.log(d.BMP)


def var_comp(df, group):
    """Two-way (substrate fixed, group random) moments on log scale."""
    r = df.ly - df.groupby("substrate").ly.transform("mean")
    st = pd.DataFrame({"g": df[group], "r": r}).groupby("g")["r"].agg(["mean", "var", "size"])
    st = st[st["size"] >= 2]
    s2 = np.average(st["var"], weights=st["size"] - 1)
    t2 = max(np.var(st["mean"], ddof=1) - np.mean(s2 / st["size"]), 1e-8)
    return t2, s2, len(st)


rows_v = []
for group in ["test_id", "lab_id"]:
    t2, s2, n = var_comp(d, group)
    # bootstrap groups
    gs = d[group].unique(); boots = []
    for _ in range(2000):
        pick = rng.choice(gs, len(gs), replace=True)
        dd = pd.concat([d[d[group] == g].assign(**{group: f"{g}#{i}"}) for i, g in enumerate(pick)])
        boots.append(np.sqrt(var_comp(dd, group)[0]))
    rows_v.append({"grouping": group, "n_groups": n, "tau_log": np.sqrt(t2), "tau_lo95": np.percentile(boots, 2.5),
                   "tau_hi95": np.percentile(boots, 97.5), "sigma_log": np.sqrt(s2),
                   "offset_share": t2 / (t2 + s2), "compilation_tau_log": 0.479})
V = pd.DataFrame(rows_v); V.to_csv(RES / "21_external_variance.csv", index=False)
print(V.round(3).to_string())


def anchoring(group):
    rows = []
    for g in d[group].unique():
        te_all = d[d[group] == g]
        if te_all.substrate.nunique() < 3:
            continue
        oth = d[d[group] != g]
        mu = oth.groupby("substrate").ly.median()                     # consensus from other tests/labs
        t2, s2, _ = var_comp(oth, group)
        te_all = te_all.assign(base=te_all.substrate.map(mu)).dropna(subset=["base"])
        te_all = te_all.groupby("substrate", as_index=False).agg(ly=("ly", "mean"), base=("base", "first"))
        subs = te_all.substrate.values
        designs = []
        for k in [1, 2, 3]:
            if len(subs) >= k + 1:
                for rep in range(30):
                    designs.append((f"random k={k}", k, list(rng.choice(subs, k, replace=False)), rep))
        if "CEL" in subs:
            designs.append(("cellulose k=1", 1, ["CEL"], 0))
        for name, k, lab, rep in designs:
            L = te_all[te_all.substrate.isin(lab)]; T = te_all[~te_all.substrate.isin(lab)]
            r = (L.ly - L.base).mean()
            preds = {"None": T.base, "Naive offset": T.base + r,
                     "EB shrinkage": T.base + k * t2 / (k * t2 + s2) * r}
            for meth, p in preds.items():
                err = np.exp(T.ly.values) - np.exp(p.values)
                rows.append({"grouping": group, "group": g, "design": name, "k": k, "rep": rep, "method": meth,
                             "n": len(T), "sae": np.abs(err).sum(), "sse": (err ** 2).sum(),
                             "sare": np.abs(err / np.exp(T.ly.values)).sum()})
    return pd.DataFrame(rows)


per = pd.concat([anchoring("test_id"), anchoring("lab_id")])
per.to_csv(RES / "21_external_per_test.csv", index=False)
out = []
for (grp, des, meth), q in per.groupby(["grouping", "design", "method"]):
    a = q.groupby("rep")[["sae", "sse", "sare", "n"]].sum()
    out.append({"grouping": grp, "design": des, "method": meth, "MAE": (a.sae / a.n).mean(),
                "RMSE": np.sqrt(a.sse / a.n).mean(), "MAPE_pct": 100 * (a.sare / a.n).mean(),
                "n_groups": q.group.nunique()})
O = pd.DataFrame(out); O.to_csv(RES / "21_external_anchoring.csv", index=False)
pd.set_option("display.width", 220)
print(O.pivot_table(index=["grouping", "design"], columns="method", values="MAPE_pct").round(2).to_string())
print(O.pivot_table(index=["grouping", "design"], columns="method", values="MAE").round(1).to_string())
