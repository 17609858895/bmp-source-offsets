"""Step 27: additional checks of the transfer analyses.

usage: python 27_transfer_checks.py <part>    part in {shared, intervals, ablation, conditions, offset, names, family, within, recover}
  shared     inter-laboratory data: correction shared by the other laboratories, estimated without the substrate that is predicted
  intervals  record- and source-exchangeable intervals for the average of three; effect of references on the same sources
  ablation   removal of variable groups with intervals from resampled sources
  conditions removal of the inoculum-to-substrate ratio alone, or of temperature and duration
  offset     size of the offset where lignin is reported and by type of source; share explained by recorded method details
  names      spread between sources for substrates that carry the same name
  family     effect of the assigned substrate family on the predictions for the largest article
  within     ranking within sources, accuracy by substrate family, bias against measured BMP, the largest article
  recover    share of the loss due to the offset, upper limit of a correction, single references, raw difference of pretreated samples
Outputs: results/27_<part>*.csv
"""
import os, sys, re, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
from joblib import Parallel, delayed
from sklearn.pipeline import Pipeline
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import ExtraTreesRegressor
from lightgbm import LGBMRegressor
sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import *  # noqa

df = load_data(); y = df[TARGET].values; G = df[GROUP].values
TRIO = ["ElasticNet", "ExtraTrees", "LightGBM"]
O = pd.read_csv(RESULTS / "01_oof_predictions.csv"); LEARN = [c[5:] for c in O.columns if c.startswith("loso|") and c != "loso|Mean"]
RND = O[["random10|" + m for m in TRIO]].mean(1).values; UNS = pd.read_csv(RESULTS / "16_avg3_loso_oof.csv").Avg3.values


def reml(d, g):
    import statsmodels.api as sm
    f = sm.MixedLM(np.asarray(d), np.ones((len(d), 1)), groups=np.asarray(g)).fit(reml=True); return float(np.asarray(f.cov_re)[0, 0]) ** .5, float(f.scale) ** .5


def tau_boot(d, g, B=4000):
    q = pd.DataFrame({"g": g, "d": d}).groupby("g").d.agg(["mean", "var", "size"]); v, n, m = q["var"].values, q["size"].values, q["mean"].values; rng = np.random.default_rng(SEED); bs = []
    for _ in range(B):
        i = rng.integers(0, len(q), len(q)); k = n[i] > 1; s = (v[i][k] * (n[i][k] - 1)).sum() / (n[i][k] - 1).sum(); bs.append(max(np.var(m[i], ddof=1) - np.mean(s / n[i]), 0) ** .5)
    return np.percentile(bs, [2.5, 97.5])


def part_shared():
    ext = ROOT / "data" / "hafner" / "BMP-data" / "data" / "BMP.csv"; b = pd.read_csv(ext); b = b[b.BMP > 0]
    d = b.groupby(["test_id", "lab_id", "substrate"], as_index=False).BMP.mean(); d["ly"] = np.log(d.BMP); S = pd.read_csv(RESULTS / "26_ext_substrates.csv"); ts = pd.read_csv(RESULTS / "26_tau.csv").iloc[0]
    rows, per, out = [], [], []
    for lab_, s in S.groupby("training", sort=False):
        d["f"] = d.substrate.map(dict(zip(s.substrate, np.log(s["Average of three"])))); rng = np.random.default_rng(SEED); out = []
        for lab in [l for l in d.lab_id.unique() if d[d.lab_id == l].substrate.nunique() >= 3]:
            q = d[d.lab_id == lab].groupby("substrate").agg(ly=("ly", "mean"), f=("f", "first")); oth = d[d.lab_id != lab]; ro = (oth.ly - oth.f).groupby(oth.substrate).mean(); mu = oth.groupby("substrate").ly.median()
            for k, fixed in [(1, ["CEL"]), (1, None), (2, None)]:
                if fixed and "CEL" not in q.index: continue
                for rep in range(1 if fixed else 30):
                    L = fixed or list(rng.choice(q.index.values, k, replace=False)); r = (q.ly - q.f)[L].mean(); w = k * ts.tau ** 2 / (k * ts.tau ** 2 + ts.sigma ** 2); T = q.drop(L)
                    c = {"No correction": T.f, "Own references, raw mean": T.f + r, "Own references, shrunken": T.f + w * r,
                         "Shared, other substrates": T.f + np.array([ro.drop(x).mean() for x in T.index]),
                         "Shared, same reference substrates": T.f + ro[L].mean(),
                         "Shared, all substrates": T.f + ro.mean(), "Median of other laboratories": T.index.map(mu), "Mean of the other substrates, no model": np.array([mu.drop(x).mean() for x in T.index])}
                    for m, p in c.items(): out.append((lab, "cellulose" if fixed else f"random k={k}", m, len(T), np.abs(np.exp(T.ly.values) - np.exp(np.asarray(p, float))).sum()))
        A = pd.DataFrame(out, columns=["lab", "design", "method", "n", "sae"]).groupby(["design", "method", "lab"])[["sae", "n"]].mean().reset_index(); A["training"] = lab_; per.append(A); rg = np.random.default_rng(SEED)
        for des, a in A.groupby("design"):
            P = a.pivot(index="lab", columns="method", values="sae"); N = a[a.method == "No correction"].set_index("lab").n.loc[P.index].values; I = rg.integers(0, len(P), (5000, len(P))); mae = P.sum() / N.sum(); bt = {m: P[m].values[I].sum(1) / N[I].sum(1) for m in P}
            for m in P:
                z = {"training": lab_, "design": des, "method": m, "n_labs": len(P), "MAE": mae[m], "share_labs_improved": np.mean(P[m] < P["No correction"])}
                for ref, t in [("No correction", "none"), ("Own references, shrunken", "own")]:
                    e = bt[m] - bt[ref]; z.update({f"d_{t}": mae[m] - mae[ref], f"lo_{t}": np.percentile(e, 2.5), f"hi_{t}": np.percentile(e, 97.5)})
                rows.append(z)
    R = pd.DataFrame(rows); R.to_csv(RESULTS / "27_shared.csv", index=False); pd.concat(per).to_csv(RESULTS / "27_shared_per_lab.csv", index=False); print(R.round(2).to_string())


def wq(s, w, q):
    i = np.argsort(s); c = np.cumsum(w[i]) / (w.sum() + w.max()); j = np.searchsorted(c, q); return s[i][min(j, len(s) - 1)]


def part_intervals():
    rr, ru = np.abs(y - RND), np.abs(y - UNS); ns = pd.Series(G).map(pd.Series(G).value_counts()).values; rows, cov = [], {}
    for lab, res, w in [("Records exchangeable", rr, np.ones(len(y))), ("Sources exchangeable", ru, 1 / ns)]:
        c = np.zeros(len(y)); W = np.zeros(len(y))
        for g in np.unique(G):
            m = G == g; q = wq(res[~m], w[~m], 0.9); c[m] = ru[m] <= q; W[m] = 2 * q
        s = pd.Series(c).groupby(G).mean(); rows.append({"model": "Average of three", "rule": lab, "references": 0, "n_sources": len(s), "row_coverage": c.mean(), "share_sources_cov80": (s >= .8).mean(), "median_source_coverage": s.median(), "mean_width": W.mean()}); cov[lab] = s
    p = pd.read_csv(RESULTS / "23_nested_conformal_per_source.csv"); five = p[p.k == 5].source.unique()
    for k, r in [(0, "none"), (1, "EB"), (3, "EB"), (5, "EB"), (1, "HGP"), (3, "HGP"), (5, "HGP")]:
        a = p[(p.k == k) & (p.rule == r) & p.source.isin(five)]; g = a.groupby("source").agg(n=("n", "mean"), c=("coverage", "mean"), w=("width", "mean")); rows.append({"model": "Average of three, nested", "rule": {"none": "Sources exchangeable", "HGP": "Hierarchical GP", "EB": "Shrunken offset"}[r], "references": k, "n_sources": len(g), "row_coverage": np.average(g.c, weights=g.n), "share_sources_cov80": (g.c >= .8).mean(), "median_source_coverage": g.c.median(), "mean_width": np.average(g.w, weights=g.n)})
    R = pd.DataFrame(rows); R.to_csv(RESULTS / "27_intervals.csv", index=False); pd.DataFrame(cov).rename_axis("source").to_csv(RESULTS / "27_interval_coverage_by_source.csv"); print(R.round(3).to_string())


def three(cols, tr, te, seed):
    n_, c_ = feature_lists(True); n_ = [c for c in n_ if c in cols]; c_ = [c for c in c_ if c in cols]; X = df[n_ + c_]
    ms = [Pipeline([("pre", make_preprocessor(n_, c_, True)), ("m", ElasticNet(alpha=0.5, l1_ratio=0.5, max_iter=20000))]),
          Pipeline([("pre", make_preprocessor(n_, c_, False)), ("m", ExtraTreesRegressor(200, min_samples_leaf=3, max_features=0.5, n_jobs=1, random_state=seed))]),
          Pipeline([("pre", make_preprocessor(n_, c_, False)), ("m", LGBMRegressor(n_estimators=300, learning_rate=0.04, num_leaves=15, min_child_samples=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=2.0, verbose=-1, n_jobs=1, random_state=seed))])]
    return te, np.column_stack([m.fit(X.iloc[tr], y[tr]).predict(X.iloc[te]) for m in ms])


def part_ablation():
    full = sum(FEATURE_GROUPS.values(), []) + ["n_reported"]; sets = {"All variables": full}
    for g in FEATURE_GROUPS: sets["Without " + g] = [c for c in full if c not in FEATURE_GROUPS[g]]
    sets["Without lignin"] = [c for c in full if c not in ("lignin_pct", "lignocellulose_sum", "lignin_frac_lc", "non_lignocellulosic_pct")]
    jobs = [(s, sd, np.where(G != g)[0], np.where(G == g)[0]) for s in sets for sd in (2026, 2027, 2028) for g in np.unique(G)]
    R = Parallel(n_jobs=5)(delayed(three)(sets[s], tr, te, sd) for s, sd, tr, te in jobs); P = {s: np.zeros((len(y), 3)) for s in sets}
    for (s, sd, _, _), (te, p) in zip(jobs, R): P[s][te] += p / 3
    lab = np.unique(G); idx = [np.where(G == g)[0] for g in lab]; rng = np.random.default_rng(SEED); I = rng.integers(0, len(lab), (5000, len(lab)))
    n = np.array([len(i) for i in idx]); sy = np.array([y[i].sum() for i in idx]); sy2 = np.array([(y[i] ** 2).sum() for i in idx]); sst = lambda J: sy2[J].sum(1) - sy[J].sum(1) ** 2 / n[J].sum(1)
    rows = []; out = pd.DataFrame({"row_id": df["row_id"].values if "row_id" in df else np.arange(len(y))})
    for name, f in [("Average of three", lambda p: p.mean(1))] + [(m, (lambda j: lambda p: p[:, j])(j)) for j, m in enumerate(TRIO)]:
        E = {s: np.array([((y[i] - f(P[s])[i]) ** 2).sum() for i in idx]) for s in sets}; tot = ((y - y.mean()) ** 2).sum(); T = sst(I)
        for s in sets:
            b = -(E[s] - E["All variables"])[I].sum(1) / T; rows.append({"model": name, "setting": s, **regression_metrics(y, f(P[s])), "dR2": -(E[s].sum() - E["All variables"].sum()) / tot, "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5)})
    R = pd.DataFrame(rows); R.to_csv(RESULTS / "27_ablation.csv", index=False); print(R.round(3).to_string())


def part_conditions():
    """which of the test conditions the average of three needs: the ISR alone, or temperature and duration"""
    full = sum(FEATURE_GROUPS.values(), []) + ["n_reported"]; sets = {"All variables": full, "Without ISR": [c for c in full if c != "isr_vs"], "Without temperature and duration": [c for c in full if c not in ("temperature_c", "duration_d")]}
    jobs = [(s, sd, np.where(G != g)[0], np.where(G == g)[0]) for s in sets for sd in (2026, 2027, 2028) for g in np.unique(G)]
    R = Parallel(n_jobs=5)(delayed(three)(sets[s], tr, te, sd) for s, sd, tr, te in jobs); P = {s: np.zeros((len(y), 3)) for s in sets}
    for (s, sd, _, _), (te, p) in zip(jobs, R): P[s][te] += p / 3
    idx = [np.where(G == g)[0] for g in np.unique(G)]; rng = np.random.default_rng(SEED); I = rng.integers(0, len(idx), (5000, len(idx))); n = np.array([len(i) for i in idx]); sy = np.array([y[i].sum() for i in idx]); sy2 = np.array([(y[i] ** 2).sum() for i in idx]); T = sy2[I].sum(1) - sy[I].sum(1) ** 2 / n[I].sum(1); rows = []
    E = {s: np.array([((y[i] - P[s].mean(1)[i]) ** 2).sum() for i in idx]) for s in sets}; tot = ((y - y.mean()) ** 2).sum()
    for s in sets:
        b = -(E[s] - E["All variables"])[I].sum(1) / T; rows.append({"model": "Average of three", "setting": s, **regression_metrics(y, P[s].mean(1)), "dR2": -(E[s].sum() - E["All variables"].sum()) / tot, "lo": np.percentile(b, 2.5), "hi": np.percentile(b, 97.5)})
    R = pd.DataFrame(rows); R.to_csv(RESULTS / "27_conditions.csv", index=False); print(R.round(3).to_string())


def part_offset():
    ld = lambda p: np.log(y) - np.log(np.clip(p, 20, None)); L = df.lignin_pct.notna().values; nf = df.groupby(GROUP).substrate_family.transform("nunique").values; ns = df.groupby(GROUP)[TARGET].transform("size").values
    oL = pd.read_csv(RESULTS / "07_stacking_oof.csv")["Stack-NNLS"].values; stp = df.stp_normalized.astype(str).values; rows = []
    one = G == "ART_064"; art = (df.source_type == "primary_article").values
    for lab, m in [("All records", np.ones(len(y), bool)), ("Lignin reported", L), ("Lignin not reported", ~L), ("Lignin not reported, lowest source removed", ~L & ~one), ("Sources with one substrate family", nf == 1), ("Sources with one substrate family, lowest source removed", (nf == 1) & ~one), ("Sources with several substrate families", nf > 1), ("Articles with one substrate family, lowest source removed", (nf == 1) & ~one & art), ("Articles with several substrate families", (nf > 1) & art)] + [("Volume basis: " + s, stp == s) for s in np.unique(stp)]:
        for pn, p in [("Global mean", O["loso|Mean"].values), ("Average of three", UNS), ("Stacked model", oL)]:
            q = ld(p)[m]; t, s = reml(q, G[m]); lo, hi = tau_boot(q, G[m]); rows.append({"records": lab, "prediction": pn, "n": m.sum(), "n_sources": len(np.unique(G[m])), "tau": t, "lo": lo, "hi": hi, "sigma": s})
    R = pd.DataFrame(rows); R.to_csv(RESULTS / "27_offset.csv", index=False); print(R.round(3).to_string())
    import patsy, statsmodels.api as sm, statsmodels.formula.api as smf
    from scipy.stats import chi2
    d = pd.DataFrame({"d": ld(oL), "g": G, "stp": stp, "inoc": df.inoculum_category.fillna("none").astype(str).values, "type": df.source_type.values, "route": df.extraction_method.fillna("none").astype(str).values, "fam": df.substrate_family.values}); d["isr"] = np.where(df.isr_vs.notna(), "reported", "not reported")
    d = d[d.g != "ART_064"]; b = smf.mixedlm("d ~ 1", d, groups=d.g).fit(reml=False); rows = [{"moderator": "none", "tau": float(b.cov_re.iloc[0, 0]) ** .5, "P": np.nan, "df": 0}]
    for v, f in [("Gas volume basis", "C(stp)"), ("Inoculum", "C(inoc)"), ("Inoculum-to-substrate ratio reported", "C(isr)"), ("Type of source and route of entry", "C(route)"), ("Substrate family", "C(fam)"), ("All method details", "C(stp)+C(inoc)+C(isr)+C(route)")]:
        X = patsy.dmatrix(f, d, return_type="dataframe"); keep = [X.columns[0]]
        for c in X.columns[1:]:                                                      # drop columns that repeat others
            if np.linalg.matrix_rank(X[keep + [c]].values) > len(keep): keep.append(c)
        q = sm.MixedLM(d.d.values, X[keep].values, groups=d.g.values).fit(reml=False); k = len(keep) - 1; rows.append({"moderator": v, "tau": float(np.asarray(q.cov_re)[0, 0]) ** .5, "P": chi2.sf(2 * (q.llf - b.llf), k), "df": k})
    R = pd.DataFrame(rows); R.to_csv(RESULTS / "27_offset_moderators.csv", index=False); print(R.round(3).to_string())


NAMES = {"wheat straw": r"wheat.*straw|straw.*wheat", "rice straw": r"rice.*straw|straw.*rice", "maize stover": r"(corn|maize).*(stover|stalk|straw)", "maize silage": r"(corn|maize).*silage", "sorghum": r"sorghum", "miscanthus": r"miscanthus", "switchgrass": r"switch\s?grass",
         "grass": r"^(grass|meadow grass|grassland|lawn.*|grass (silage|clippings))$", "triticale": r"triticale", "rye": r"^rye\b", "barley": r"^barley\b", "sunflower stalk": r"sunflower.*(stalk|stem)|(stalk|stem).*sunflower", "alfalfa": r"alfalfa|lucerne", "clover": r"^clover\b", "bagasse": r"bagasse",
         "cattle manure": r"(cattle|cow|dairy).*(manure|dung|slurry)|^cattle$", "pig manure": r"(pig|swine).*(manure|slurry|dung)", "poultry manure": r"(poultry|chicken|hen).*(manure|litter|dropping)|^poultry$", "horse manure": r"horse", "activated sludge": r"(waste|excess|secondary).*(activated|sludge)|^was$|activated sludge", "primary sludge": r"primary sludge", "food waste": r"^(food waste|fw|food wastes|household food waste|kitchen waste)$",
         "municipal organic waste": r"^of-?msw", "potato": r"^potato(es)?( peel.*| waste)?$", "tomato": r"^tomato(es)?$", "cabbage": r"cabbage", "carrot": r"^carrots?$", "lettuce": r"lettuce", "apple": r"^apples?( pomace| waste)?$", "banana peel": r"banana", "orange peel": r"^(orange|citrus).*", "grape pomace": r"grape.*(pomace|marc)", "cellulose": r"cellulose", "coffee grounds": r"coffee", "avocado": r"avocado", "onion": r"^onions?$", "sugar beet": r"sugar\s?beet", "newspaper or paper": r"paper|cardboard"}


def part_names():
    raw = df["substrate_raw"].astype(str).str.lower().str.strip().str.replace("_", " "); ok = (df.pretreatment_category == "none") & ~df.is_mixture.astype(str).str.lower().isin(["true", "1", "yes", "1.0"]) & ~raw.str.contains(r"\+|:|/| and |mix"); lab = pd.Series("", index=df.index)
    for k, p in NAMES.items(): lab[(lab == "") & ok & raw.str.contains(p, regex=True)] = k
    d = pd.DataFrame({"name": lab, "g": G, "ly": np.log(y), "raw": raw, "p": np.log(UNS)})[lab != ""]; n = d.groupby("name").g.nunique(); d = d[d.name.map(n) >= 2]; print(d.groupby("name").agg(n=("g", "size"), sources=("g", "nunique"), raw=("raw", lambda s: "; ".join(sorted(set(s))[:6]))).to_string())
    m = d.groupby(["name", "g"]).agg(m=("ly", "mean"), n=("ly", "size"), v=("ly", "var")).reset_index(); J = m.groupby("name").g.transform("size"); ss = ((m.m - m.groupby("name").m.transform("mean")) ** 2).sum(); dfree = len(m) - m.name.nunique(); within = (m.v.fillna(0) * (m.n - 1)).sum() / (m.n - 1).sum()
    sd = (ss / dfree) ** .5; rng = np.random.default_rng(SEED); nm = m.name.unique(); parts = {a: m[m.name == a].m.values for a in nm}; bs = []
    for _ in range(4000):
        z = [parts[a] for a in rng.choice(nm, len(nm))]; bs.append((sum(((q - q.mean()) ** 2).sum() for q in z) / sum(len(q) - 1 for q in z)) ** .5)
    tw = max(sd ** 2 - np.mean(within / m.n), 0) ** .5; R = pd.DataFrame([{"n_names": len(nm), "n_sources": m.g.nunique(), "n_records": len(d), "source_by_name_means": len(m), "sd_between_source_means_ln": sd, "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5), "sd_without_replicate_scatter": tw, "sd_within_source_same_name_ln": within ** .5, "relative_sd_pct": 100 * (np.exp(sd ** 2) - 1) ** .5}])
    R.to_csv(RESULTS / "27_same_name.csv", index=False); m.drop(columns="v").to_csv(RESULTS / "27_same_name_means.csv", index=False); print(R.round(3).T.to_string())


def part_family():
    """largest article (157 lignocellulosic wastes): effect of the family that the compilers assigned, predicted from the other sources"""
    s = "56_ML_prediction_methane_lignocellulosic_wastes"; tr, te = np.where(G != s)[0], np.where(G == s)[0]; old = df["substrate_family"].copy(); rows = []
    for lab, v in [("Family as assigned by the compilers", None), ("All samples coded as lignocellulosic", "agroindustrial_lignocellulosic")]:
        if v: df.loc[df.index[te], "substrate_family"] = v
        p = np.mean([three(sum(FEATURE_GROUPS.values(), []) + ["n_reported"], tr, te, sd)[1].mean(1) for sd in (2026, 2027, 2028)], 0); df["substrate_family"] = old
        rows.append({"setting": lab, "n": len(te), **regression_metrics(y[te], p), "bias": (p - y[te]).mean()})
    R = pd.DataFrame(rows); R.to_csv(RESULTS / "27_family_label.csv", index=False); print(R.round(3).to_string())


def part_within():
    from scipy.stats import spearmanr
    rows = []; n = pd.Series(G).value_counts()
    for g in n[n >= 5].index:
        m = G == g; rows.append({"source": g, "n": m.sum(), "rho_average_of_three": spearmanr(y[m], UNS[m])[0], "rho_lignin": -spearmanr(y[m], df.lignin_pct[m], nan_policy="omit")[0] if df.lignin_pct[m].nunique() > 2 else np.nan})
    W = pd.DataFrame(rows); W.to_csv(RESULTS / "27_within_source_rank.csv", index=False); r = W.rho_average_of_three; print("rank: sources", len(W), "median", r.median(), "share>0", (r > 0).mean(), "share>=0.5", (r >= .5).mean(), "q25,q75", r.quantile([.25, .75]).tolist())
    out = [{"set": "All records", "n": len(y), "model": m, "random_R2": regression_metrics(y, a)["R2"], "random_MAE": regression_metrics(y, a)["MAE"], "unseen_R2": regression_metrics(y, b)["R2"], "unseen_MAE": regression_metrics(y, b)["MAE"]} for m, a, b in
           [("Average of three", RND, UNS), ("Mean of 21 learners", O[["random10|" + l for l in LEARN]].mean(1).values, O[["loso|" + l for l in LEARN]].mean(1).values), ("Global mean", O["random10|Mean"].values, O["loso|Mean"].values)]]
    for f in df.substrate_family.unique():
        m = (df.substrate_family == f).values; a, b = regression_metrics(y[m], RND[m]), regression_metrics(y[m], UNS[m]); out.append({"set": "Family: " + f, "n": m.sum(), "model": "Average of three", "random_R2": a["R2"], "random_MAE": a["MAE"], "unseen_R2": b["R2"], "unseen_MAE": b["MAE"]})
    for s in ["56_ML_prediction_methane_lignocellulosic_wastes", "EXT_Lallement2023", "ART_031"]:
        m = G == s; a, b = regression_metrics(y[m], RND[m]), regression_metrics(y[m], UNS[m]); out.append({"set": "Source: " + s, "n": m.sum(), "model": "Average of three", "random_R2": a["R2"], "random_MAE": a["MAE"], "unseen_R2": b["R2"], "unseen_MAE": b["MAE"], "unseen_bias": (UNS - y)[m].mean(), "rho": spearmanr(y[m], UNS[m])[0]})
    q = pd.qcut(y, 5, labels=False)
    for k in range(5): m = q == k; out.append({"set": f"BMP fifth {k + 1}", "n": m.sum(), "model": "Average of three", "unseen_MAE": np.abs(UNS - y)[m].mean(), "unseen_bias": (UNS - y)[m].mean(), "random_MAE": np.abs(RND - y)[m].mean()})
    R = pd.DataFrame(out); R.to_csv(RESULTS / "27_accuracy_by_group.csv", index=False); print(R.round(3).to_string()); print("range of unseen-source predictions", np.percentile(UNS, [0, 1, 5, 50, 95, 99, 100]).round(0))


def part_recover():
    """Share of the loss and of the error that belongs to the offset; upper limit of any offset correction on the sources that supply references;
    which substrate serves as the only reference in the inter-laboratory data; raw difference of pretreated samples."""
    from scipy.spatial.distance import cdist
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    import statsmodels.formula.api as smf
    r2 = lambda a, p: 1 - np.sum((a - p) ** 2) / np.sum((a - a.mean()) ** 2)
    e = pd.Series(y - UNS); known = UNS + e.groupby(G).transform("mean").values; rng = np.random.default_rng(SEED); out = []
    ix = {g: np.where(G == g)[0] for g in np.unique(G)}; keys = list(ix)
    def stat(i): a, b, c = r2(y[i], RND[i]), r2(y[i], UNS[i]), r2(y[i], known[i]); return a, b, c, (c - b) / (a - b), (c - b) / (1 - b)
    s = stat(np.arange(len(y))); bs = np.array([stat(np.concatenate([ix[keys[j]] for j in rng.integers(0, len(keys), len(keys))])) for _ in range(5000)]); lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
    for n, v, l, h in zip(["R2 random split", "R2 unseen sources", "R2 unseen sources, mean error of each source removed", "share of the loss due to the offset", "share of the squared error due to the offset"], s, lo, hi):
        out.append({"item": n, "value": v, "lo": l, "hi": h, "n_sources": len(keys)})
    per = pd.read_csv(RESULTS / "23_nested_per_source.csv", keep_default_na=False)
    for k in (5, 8):
        el = [g for g in keys if len(ix[g]) >= k + 3]; a = []
        for rep in range(200):
            te = np.concatenate([np.setdiff1d(ix[g], rng.choice(ix[g], k, replace=False)) for g in el]); a.append((r2(y[te], UNS[te]), r2(y[te], known[te]), np.abs(y[te] - UNS[te]).mean(), np.abs(y[te] - known[te]).mean()))
        a = np.mean(a, 0); q = per[(per.k == k) & per.source.isin(el)]; mt = {}
        for m, g in q.groupby("method"):
            z = g.groupby("rep")[["n", "sse", "sae", "sum_y", "sum_y2"]].sum(); mt[m] = ((1 - z.sse / (z.sum_y2 - z.sum_y ** 2 / z.n)).mean(), (z.sae / z.n).mean())
        for n, v in [("R2 none", mt["None"][0]), ("R2 hierarchical GP", mt["HGP"][0]), ("R2 shrunken offset", mt["EB-offset"][0]), ("R2 offset known", a[1]), ("R2 none, non-nested check", a[0]), ("share of the possible gain, GP", (mt["HGP"][0] - mt["None"][0]) / (a[1] - a[0])),
                     ("MAE none", mt["None"][1]), ("MAE hierarchical GP", mt["HGP"][1]), ("MAE shrunken offset", mt["EB-offset"][1]), ("MAE offset known", a[3])]:
            out.append({"item": f"k = {k}: {n}", "value": v, "n_sources": len(el)})
    K = ["lignin_pct", "cellulose_pct", "hemicellulose_pct", "protein_pct", "lipid_pct", "c_pct", "n_pct", "vs_ts", "cn_ratio", "bmp_theoretical"]; Z = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df[K])); Z = np.hstack([Z, pd.get_dummies(df.substrate_family).values * 1.0])
    H = pd.read_csv(RESULTS / "23_nested_hyper.csv").median(numeric_only=True); c = []
    for g, i in ix.items():
        if len(i) > 1: u = (H.tau_HGP ** 2 + H.s_HGP ** 2 * np.exp(-.5 * cdist(Z[i], Z[i], "sqeuclidean") / H.ell_HGP ** 2)) / (H.tau_HGP ** 2 + H.s_HGP ** 2); c.append(u[np.triu_indices(len(i), 1)].mean())
    out += [{"item": "GP: correlation of the offset between two samples of a source, median source", "value": np.median(c), "lo": np.percentile(c, 25), "hi": np.percentile(c, 75), "n_sources": len(c)}]
    d = df.assign(ly=np.log(y), t=(df.pretreatment_category != "none").astype(int), lig=df.lignin_pct.fillna(df.lignin_pct.median()), lm=df.lignin_pct.isna().astype(int)); w = d[d.lignin_pct.notna()]
    for n, f, q in [("raw", "ly ~ t", d), ("adjusted for substrate family", "ly ~ t + C(substrate_family)", d), ("adjusted for lignin", "ly ~ t + lig + lm", d), ("adjusted for family and lignin", "ly ~ t + C(substrate_family) + lig + lm", d), ("raw, lignin reported", "ly ~ t", w), ("adjusted for lignin, lignin reported", "ly ~ t + lignin_pct", w)]:
        m = smf.ols(f, q).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(q[GROUP])[0]}); b, se = m.params["t"], m.bse["t"]; out.append({"item": "Pretreated vs untreated, %, " + n, "value": 100 * (np.exp(b) - 1), "lo": 100 * (np.exp(b - 1.96 * se) - 1), "hi": 100 * (np.exp(b + 1.96 * se) - 1), "n_sources": q[GROUP].nunique()})
    for v, g in w.groupby("t"): out.append({"item": "Mean lignin, % of VS, " + ("pretreated" if v else "untreated"), "value": g.lignin_pct.mean(), "n_sources": g[GROUP].nunique()})
    for v, g in d.groupby("t"): out.append({"item": "Share lignocellulosic, %, " + ("pretreated" if v else "untreated"), "value": 100 * (g.substrate_family == "agroindustrial_lignocellulosic").mean(), "n_sources": g[GROUP].nunique()})
    R = pd.DataFrame(out); R.to_csv(RESULTS / "27_recover.csv", index=False); print(R.round(3).to_string())
    b = pd.read_csv(ROOT / "data" / "hafner" / "BMP-data" / "data" / "BMP.csv"); b = b[b.BMP > 0]; q = b.groupby(["lab_id", "substrate", "test_id"], as_index=False).BMP.mean(); q["ly"] = np.log(q.BMP)
    S = pd.read_csv(RESULTS / "26_ext_substrates.csv"); S = S[S.training == S.training.iloc[0]]; f = dict(zip(S.substrate, np.log(S["Average of three"]))); P = q.groupby(["lab_id", "substrate"]).ly.mean().unstack(); P = P[P.notna().sum(1) >= 3]; ts = pd.read_csv(RESULTS / "26_tau.csv").iloc[0]; rw = ts.tau ** 2 / (ts.tau ** 2 + ts.sigma ** 2); res = []
    for ref in P.columns:
        z = {"none": [], "raw": [], "shrunken": []}; labs = P.index[P[ref].notna()]
        for l in labs:
            r = P.loc[l, ref] - f[ref]; T = P.loc[l].drop(ref).dropna(); F = np.array([f[x] for x in T.index])
            for m, a in (("none", 0), ("raw", r), ("shrunken", rw * r)): z[m] += list(np.abs(np.exp(T.values) - np.exp(F + a)))
        res.append({"reference": ref, "n_labs": len(labs), "median_ln_error_of_reference": (P[ref] - f[ref]).median(), **{"MAE_" + m: np.mean(v) for m, v in z.items()}})
    E = pd.DataFrame(res); E.to_csv(RESULTS / "27_recover_single_reference.csv", index=False); print("weight", rw); print(E.round(2).to_string())


if __name__ == "__main__":
    globals()["part_" + sys.argv[1]]()
