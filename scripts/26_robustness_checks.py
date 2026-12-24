"""Step 26: robustness checks used in the manuscript and the Supporting Information.

usage: python 26_robustness_checks.py <part>    part in {dup, family, curve, ext, pret, theory, design, combo, tau, lignin}
  dup     leave-one-source-out (LOSO) accuracy after removing records flagged as possible cross-source duplicates
  family  leave-one-family-out with the sources of the test records also removed from training
  curve   accuracy on unseen sources against the number of training sources
  ext     external data: shared correction from other laboratories against in-house references;
          compilation model refitted without the inter-laboratory records of 2026
  pret    small-sample (t) confidence intervals for the within-source pretreatment effects
  theory  agreement of measured and theoretical BMP by calculation route and composition coverage
  design  cluster bootstrap of deterministic reference designs against random references
  combo   average of three learners against every other triple and the average of all learners
  lignin  lignin alone against models with all variables on the records that report lignin
  tau     size of the source offset after removing extreme or small sources and for each base model
Outputs: results/26_<part>*.csv
"""
import os, sys, itertools, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
from joblib import Parallel, delayed
from sklearn.pipeline import Pipeline
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from lightgbm import LGBMRegressor
sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import *  # noqa

df = load_data(); y = df[TARGET].values; G = df[GROUP].values
num, cat = feature_lists(True); X = df[num + cat]
NJ = 5


def three(tr, te, Xte=None, ntree=200):
    """ElasticNet, ExtraTrees and LightGBM predictions for te (or Xte) after training on tr."""
    ms = [Pipeline([("pre", make_preprocessor(num, cat, True)), ("m", ElasticNet(alpha=0.5, l1_ratio=0.5, max_iter=20000))]),
          Pipeline([("pre", make_preprocessor(num, cat, False)), ("m", ExtraTreesRegressor(ntree, min_samples_leaf=3, max_features=0.5, n_jobs=1, random_state=SEED))]),
          Pipeline([("pre", make_preprocessor(num, cat, False)), ("m", LGBMRegressor(n_estimators=300, learning_rate=0.04, num_leaves=15, min_child_samples=15, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=2.0, verbose=-1, n_jobs=1, random_state=SEED))])]
    Z = X.iloc[te] if Xte is None else Xte
    return np.column_stack([m.fit(X.iloc[tr], y[tr]).predict(Z) for m in ms])


def score(rows, label, idx, P):
    for n, p in zip(["ElasticNet", "ExtraTrees", "LightGBM", "Average of three"], list(P.T) + [P.mean(1)]):
        rows.append({"setting": label, "model": n, "n": len(idx), "n_sources": len(np.unique(G[idx])), **regression_metrics(y[idx], p)})


def part_dup():
    raw = pd.read_csv(DATA, na_values=["NR"])
    ids = {r: i for i, r in enumerate(raw.row_id)}
    linked = {}
    for i, s in enumerate(raw.possible_duplicate_of):
        if isinstance(s, str):
            for r in s.split(","):
                j = ids.get(r.strip())
                if j is not None and G[i] != G[j]:
                    linked.setdefault(i, set()).add(j); linked.setdefault(j, set()).add(i)
    flagged = raw.possible_duplicate_of.notna().values
    print("flagged", flagged.sum(), "with a partner present in another source", len(linked))
    rows = []
    allr = np.arange(len(y))
    def loso(pool, purge):
        jobs = []
        for s in np.unique(G[pool]):
            te = pool[G[pool] == s]; tr = pool[G[pool] != s]
            if purge:
                bad = set().union(*[linked.get(i, set()) for i in te]); tr = np.array([i for i in tr if i not in bad])
            jobs.append((tr, te))
        out = Parallel(NJ)(delayed(three)(tr, te) for tr, te in jobs)
        P = np.full((len(y), 3), np.nan)
        for (tr, te), p in zip(jobs, out): P[te] = p
        return P[pool]
    score(rows, "All records", allr, loso(allr, False))
    score(rows, "Linked records removed from training", allr, loso(allr, True))
    k = allr[~flagged]; score(rows, "Flagged records dropped", k, loso(k, False))
    big = pd.Series(G).value_counts().index[:1]; k = allr[~np.isin(G, big)]
    score(rows, "Largest source dropped", k, loso(k, False))
    sec = df.source_type.values == "primary_article"; k = allr[sec]; score(rows, "Primary articles only", k, loso(k, False))
    R = pd.DataFrame(rows); R.attrs = {}; R.to_csv(RESULTS / "26_dup.csv", index=False); print(R.round(3).to_string())


def part_family():
    fam = df.substrate_family.values; rows = []
    for label, strict in [("Leave one family out", False), ("Leave one family out, sources also removed", True)]:
        jobs = []
        for f in np.unique(fam):
            te_f = np.where(fam == f)[0]
            if not strict:
                jobs.append((np.where(fam != f)[0], te_f))
            else:
                for s in np.unique(G[te_f]):
                    jobs.append((np.where((fam != f) & (G != s))[0], te_f[G[te_f] == s]))
        out = Parallel(NJ)(delayed(three)(tr, te) for tr, te in jobs)
        P = np.full((len(y), 3), np.nan)
        for (tr, te), p in zip(jobs, out): P[te] = p
        score(rows, label, np.arange(len(y)), P)
        shared = np.array([len(np.unique(fam[G == g])) > 1 for g in G])
        print(label, "records whose source also contains other families:", shared.sum(), "of", len(y))
    R = pd.DataFrame(rows); R.to_csv(RESULTS / "26_family.csv", index=False); print(R.round(3).to_string())


def part_curve():
    S = np.unique(G); jobs = []; MS = [5, 10, 20, 30, 40, 53]; REPS = 10
    for rep in range(REPS):
        rg = np.random.default_rng(SEED + rep); order = rg.permutation(S); folds = np.array_split(order, 10)
        for fi, f in enumerate(folds):
            rest = rg.permutation(np.setdiff1d(S, f))
            for m in MS:
                jobs.append((rep, fi, m, np.where(np.isin(G, rest[:m]))[0], np.where(np.isin(G, f))[0]))
    out = Parallel(NJ)(delayed(three)(j[3], j[4], None, 100) for j in jobs)
    rows = []
    for rep in range(REPS):
        for m in MS:
            P = np.full((len(y), 3), np.nan)
            for j, p in zip(jobs, out):
                if j[0] == rep and j[2] == m: P[j[4]] = p
            ntr = np.mean([len(j[3]) for j in jobs if j[0] == rep and j[2] == m])
            for n, p in zip(["ElasticNet", "ExtraTrees", "LightGBM", "Average of three"], list(P.T) + [P.mean(1)]):
                rows.append({"rep": rep, "n_train_sources": m, "n_train_records": ntr, "model": n, **regression_metrics(y, p)})
    R = pd.DataFrame(rows); R.to_csv(RESULTS / "26_curve.csv", index=False)
    print(R.groupby(["model", "n_train_sources"])[["R2", "MAE", "n_train_records"]].agg(["mean", "std"]).round(3).to_string())


def part_ext():
    import importlib.util, re
    src = (Path(__file__).parent / "22_external_pipeline.py").read_text(encoding="utf-8")
    ns = {"__file__": str(Path(__file__).parent / "22_external_pipeline.py")}
    exec(compile(src.split("df = load_data()")[0], "ext_head", "exec"), ns)          # substrate table S, EXT path
    S = ns["S"]; EXT = ns["EXT"]
    b = pd.read_csv(EXT / "BMP.csv"); b = b[b.BMP > 0]
    d = b.groupby(["test_id", "lab_id", "substrate"], as_index=False).BMP.mean(); d["ly"] = np.log(d.BMP)
    cons = d.groupby("substrate").BMP.median()
    allr = np.arange(len(y)); no26 = np.where(G != "EXT_Hafner2026")[0]
    S2 = S.copy(); S2["pretreatment_category"] = "none"
    sub, rows, per = [], [], []
    TAU_C, SIG_C = 0.479, 0.436
    for lab_, tr, Xs in [("All sources, milled coded as mechanical", allr, S), ("Without the 2026 inter-laboratory records", no26, S),
                         ("Without the 2026 records, coded as untreated", no26, S2)]:
        P = three(tr, None, Xs[num + cat], 300); f = P.mean(1)
        for i, k in enumerate(S.substrate):
            sub.append({"training": lab_, "substrate": k, "consensus_BMP": cons[k], "ElasticNet": P[i, 0], "ExtraTrees": P[i, 1], "LightGBM": P[i, 2], "Average of three": f[i]})
        base = dict(zip(S.substrate, np.log(f))); d["f"] = d.substrate.map(base)
        rng = np.random.default_rng(SEED); out = []
        labs_ = [l for l in d.lab_id.unique() if d[d.lab_id == l].substrate.nunique() >= 3]
        for lab in labs_:
            q = d[d.lab_id == lab].groupby("substrate", as_index=False).agg(ly=("ly", "mean"), f=("f", "first"))
            oth = d[d.lab_id != lab]; r_o = oth.ly - oth.f
            shared = r_o.groupby(oth.substrate).mean().mean()                      # mean log offset seen by the other laboratories
            mu_o = oth.groupby("substrate").ly.median()                              # substrate consensus of the other laboratories
            lab_dev = (oth.ly - oth.substrate.map(oth.groupby("substrate").ly.mean()))
            st = pd.DataFrame({"g": oth.lab_id, "r": lab_dev}).groupby("g")["r"].agg(["mean", "var", "size"]); st = st[st["size"] >= 2]
            s2 = np.average(st["var"], weights=st["size"] - 1); t2 = max(np.var(st["mean"], ddof=1) - np.mean(s2 / st["size"]), 1e-8)
            for k, fixed in [(1, ["CEL"]), (1, None), (2, None)]:
                if fixed and "CEL" not in q.substrate.values: continue
                for rep in range(1 if fixed else 30):
                    L_ = fixed or list(rng.choice(q.substrate.values, k, replace=False))
                    L = q[q.substrate.isin(L_)]; T = q[~q.substrate.isin(L_)]; r = (L.ly - L.f).mean()
                    w = k * TAU_C ** 2 / (k * TAU_C ** 2 + SIG_C ** 2); wi = k * t2 / (k * t2 + s2)
                    cand = {"None": T.f, "Naive offset": T.f + r, "EB, compilation priors": T.f + w * r,
                            "Shared correction from other laboratories": T.f + shared,
                            "Shared correction + EB, inter-laboratory priors": T.f + shared + wi * (r - shared),
                            "Substrate consensus of other laboratories": T.substrate.map(mu_o)}
                    for m, p in cand.items():
                        e = np.abs(np.exp(T.ly.values) - np.exp(np.asarray(p, float)))
                        out.append({"lab": lab, "design": "cellulose" if fixed else f"random k={k}", "rep": rep, "method": m, "n": len(T), "sae": e.sum()})
        O = pd.DataFrame(out); A = O.groupby(["design", "method", "lab"])[["sae", "n"]].mean().reset_index(); A["training"] = lab_; per.append(A)
        rg = np.random.default_rng(SEED)
        for des in A.design.unique():
            piv = {m: A[(A.design == des) & (A.method == m)].set_index("lab") for m in A.method.unique()}
            labs = piv["None"].index.values; I = rg.integers(0, len(labs), (5000, len(labs)))
            V = {m: (q.loc[labs].sae.values, q.loc[labs].n.values) for m, q in piv.items()}
            mae = {m: v[0].sum() / v[1].sum() for m, v in V.items()}; bt = {m: v[0][I].sum(1) / v[1][I].sum(1) for m, v in V.items()}
            sh = "Shared correction from other laboratories"
            for m in piv:
                dm = bt[m] - bt["None"]; ds = bt[m] - bt[sh]
                rows.append({"training": lab_, "design": des, "method": m, "n_labs": len(labs), "MAE": mae[m], "dMAE_vs_none": mae[m] - mae["None"],
                             "lo": np.percentile(dm, 2.5), "hi": np.percentile(dm, 97.5),
                             "dMAE_vs_shared": mae[m] - mae[sh], "lo_s": np.percentile(ds, 2.5), "hi_s": np.percentile(ds, 97.5),
                             "share_labs_improved": np.mean(V[m][0] / V[m][1] < V["None"][0] / V["None"][1])})
    pd.DataFrame(sub).to_csv(RESULTS / "26_ext_substrates.csv", index=False); R = pd.DataFrame(rows); R.to_csv(RESULTS / "26_ext_anchoring.csv", index=False)
    pd.concat(per).to_csv(RESULTS / "26_ext_per_lab.csv", index=False)
    pd.set_option("display.width", 250); print(pd.DataFrame(sub).round(0).to_string()); print(R.round(2).to_string())


def part_pret():
    from scipy import stats
    r = pd.read_csv(RESULTS / "18_dml_robustness.csv"); e = pd.read_csv(RESULTS / "04_pretreatment_effects.csv")
    e = e.rename(columns={"estimator": "label"}); e["analysis"] = "script 04"
    a = pd.concat([r, e[e.se.notna()]])[["analysis", "label", "theta", "se", "n_studies"]].copy()
    t = stats.t.ppf(0.975, a.n_studies - 1); a["effect_pct"] = 100 * (np.exp(a.theta) - 1)
    a["lo_t"] = 100 * (np.exp(a.theta - t * a.se) - 1); a["hi_t"] = 100 * (np.exp(a.theta + t * a.se) - 1); a["p_t"] = 2 * stats.t.sf(np.abs(a.theta / a.se), a.n_studies - 1)
    a.to_csv(RESULTS / "26_pretreatment_t_intervals.csv", index=False); print(a.round(3).to_string())
    pl = pd.read_csv(RESULTS / "18_dml_placebo.csv").placebo_theta; obs = a[a.label == "LightGBM"].theta.iat[0]
    print("placebo", len(pl), "p =", (1 + np.sum(np.abs(pl) >= obs)) / (1 + len(pl)))


def part_theory():
    from scipy import stats
    rows = []; d = df[df.bmp_theoretical.notna()]
    comp = d[["cellulose_pct", "hemicellulose_pct", "lignin_pct", "protein_pct", "lipid_pct", "carbohydrate_pct"]].sum(axis=1)
    for lab, m in [("All", np.ones(len(d), bool)), ("Elemental", (d.bmp_theoretical_source == "elemental").values), ("Macromolecular", (d.bmp_theoretical_source == "macromolecule").values),
                   ("Macromolecular, fractions sum to 80-120%", ((d.bmp_theoretical_source == "macromolecule") & comp.between(80, 120)).values),
                   ("Macromolecular, fractions sum to <80%", ((d.bmp_theoretical_source == "macromolecule") & (comp < 80)).values)]:
        q = d[m]; w = q.assign(a=q[TARGET] - q.groupby(GROUP)[TARGET].transform("mean"), b=q.bmp_theoretical - q.groupby(GROUP).bmp_theoretical.transform("mean"))
        rows.append({"set": lab, "n": len(q), "n_sources": q[GROUP].nunique(), "pearson": q[TARGET].corr(q.bmp_theoretical), "spearman": q[TARGET].corr(q.bmp_theoretical, method="spearman"),
                     "within_source_pearson": w.a.corr(w.b), "share_measured_above_theory": np.mean(q[TARGET] > q.bmp_theoretical), "median_ratio": np.median(q[TARGET] / q.bmp_theoretical)})
    R = pd.DataFrame(rows); R.to_csv(RESULTS / "26_theory.csv", index=False); print(R.round(3).to_string())


def part_design():
    a = pd.read_csv(RESULTS / "17_reference_selection_per_study.csv"); b = pd.read_csv(RESULTS / "17b_reference_selection_per_study.csv")
    print(a.head(3).to_string()); print(b.strategy.unique(), a.strategy.unique())
    a = pd.concat([a, b[b.strategy.str.startswith("Rep")]]); rg = np.random.default_rng(SEED); rows = []
    c0 = ["sae0"]
    c1 = "sae"; 
    for k in sorted(a.k.unique()):
        g = a[a.k == k].groupby(["strategy", "source"])[[c1, c0[0], "n"]].mean().reset_index(); piv = {s: q.set_index("source") for s, q in g.groupby("strategy")}
        srcs = piv["Random"].index.values; I = rg.integers(0, len(srcs), (5000, len(srcs)))
        def red(s, ix):
            q = piv[s].loc[srcs]; return 1 - q[c1].values[ix].sum(-1) / q[c0[0]].values[ix].sum(-1)
        al = np.arange(len(srcs))
        for s in piv:
            x = red(s, I) - (0 if s == "Random" else red("Random", I))
            rows.append({"k": k, "strategy": s, "n_sources": len(srcs), "reduction": red(s, al), "minus_random": red(s, al) - red("Random", al), "lo": np.percentile(x, 2.5), "hi": np.percentile(x, 97.5)})
    R = pd.DataFrame(rows); R.to_csv(RESULTS / "26_design_bootstrap.csv", index=False); print(R.round(3).to_string())


def part_combo():
    o = pd.read_csv(RESULTS / "01_oof_predictions.csv"); M = [c.split("|")[1] for c in o.columns if c.startswith("loso|") and not c.endswith("|Mean")]
    P = {m: o["loso|" + m].values for m in M}; sst = ((y - y.mean()) ** 2).sum(); r2 = lambda p: 1 - ((y - p) ** 2).sum() / sst
    rows = [{"triple": "+".join(t), "R2": r2(np.mean([P[m] for m in t], 0))} for t in itertools.combinations(M, 3)]
    R = pd.DataFrame(rows).sort_values("R2", ascending=False).reset_index(drop=True); R.to_csv(RESULTS / "26_combo_triples.csv", index=False)
    ref = R[R.triple == "ElasticNet+ExtraTrees+LightGBM"]; print(len(M), len(R), ref, R.head(5), R.R2.describe())
    S = pd.DataFrame([{"combination": "All learners", "n": len(M), "R2": r2(np.mean(list(P.values()), 0))}, {"combination": "Median of all learners", "n": len(M), "R2": r2(np.median(list(P.values()), 0))},
                      {"combination": "ElasticNet+ExtraTrees+LightGBM", "n": 3, "R2": ref.R2.iat[0]}, {"combination": "Median triple", "n": 3, "R2": R.R2.median()},
                      {"combination": "Best triple", "n": 3, "R2": R.R2.max()}, {"combination": "Share of triples above the best single learner", "n": len(R), "R2": np.mean(R.R2 > max(r2(p) for p in P.values()))},
                      {"combination": "Rank of the three used", "n": len(R), "R2": ref.index[0] + 1}])
    S.to_csv(RESULTS / "26_combo_summary.csv", index=False); print(S.to_string())


def part_lignin():
    from sklearn.linear_model import LinearRegression
    idx = np.where(df.lignin_pct.notna())[0]; g = G[idx]; L = df.lignin_pct.values.reshape(-1, 1)

    def one(s, pool):
        te = idx[g == s]; tr = np.setdiff1d(idx if pool == "subset" else np.arange(len(y)), te); tr = tr[G[tr] != s]
        return te, np.column_stack([LinearRegression().fit(L[idx[g != s]], y[idx[g != s]]).predict(L[te]), three(tr, te, None, 200)])
    rows, P = [], {}
    for pool in ["subset", "all"]:
        p = np.full((len(y), 4), np.nan)
        for te, q in Parallel(NJ)(delayed(one)(s, pool) for s in np.unique(g)):
            p[te] = q
        q = p[idx]; P[pool] = np.column_stack([q, q[:, 1:].mean(1)])
    names = ["Lignin only", "ElasticNet", "ExtraTrees", "LightGBM", "Average of three"]; rg = np.random.default_rng(SEED); S = np.unique(g); yy = y[idx]
    n = np.array([(g == s).sum() for s in S]); sy = np.array([yy[g == s].sum() for s in S]); sy2 = np.array([(yy[g == s] ** 2).sum() for s in S]); I = rg.integers(0, len(S), (5000, len(S)))
    for pool, Q in P.items():
        sse = np.array([[((yy[g == s] - Q[g == s, j]) ** 2).sum() for s in S] for j in range(5)])
        sst = sy2[I].sum(1) - sy[I].sum(1) ** 2 / n[I].sum(1); b = 1 - sse[:, I].sum(2) / sst
        for j, m in enumerate(names):
            d = b[0] - b[j]; rows.append({"training_records": pool, "model": m, "n": len(idx), "n_sources": len(S), **regression_metrics(yy, Q[:, j]), "lignin_minus_model": np.nan if j == 0 else regression_metrics(yy, Q[:, 0])["R2"] - regression_metrics(yy, Q[:, j])["R2"], "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5)})
    R = pd.DataFrame(rows); R.to_csv(RESULTS / "26_lignin.csv", index=False); print(R.round(3).to_string())


def part_tau():
    import statsmodels.formula.api as smf
    o = pd.read_csv(RESULTS / "01_oof_predictions.csv"); a = pd.read_csv(RESULTS / "16_avg3_loso_oof.csv").Avg3.values; s = pd.read_csv(RESULTS / "07_stacking_oof.csv")["Stack-NNLS"].values
    n = df[GROUP].map(df[GROUP].value_counts()).values; ext = df[GROUP].values == "ART_064"; prim = df.source_type.values == "primary_article"; all_ = np.ones(len(df), bool)
    rows = []
    for lab, p, m in [("Stacked model, all sources", s, all_), ("Average of three, all sources", a, all_), ("ElasticNet, all sources", o["loso|ElasticNet"].values, all_),
                      ("LightGBM, all sources", o["loso|LightGBM"].values, all_), ("Global mean, all sources", o["loso|Mean"].values, all_),
                      ("Stacked model, lowest source removed", s, ~ext), ("Stacked model, sources with 5 or more records", s, n >= 5), ("Stacked model, primary articles", s, prim)]:
        d = pd.DataFrame({"g": G, "d": np.log(y) - np.log(np.clip(p, 20, None))})[m]
        f = smf.mixedlm("d ~ 1", d, groups=d["g"]).fit(reml=True); t2, s2 = float(f.cov_re.iloc[0, 0]), float(f.scale)
        rows.append({"setting": lab, "n": len(d), "n_sources": d.g.nunique(), "tau": t2 ** 0.5, "sigma": s2 ** 0.5, "offset_share": t2 / (t2 + s2)})
        g = d.groupby("g").d.agg(["mean", "var", "size"]); v = g["var"].values; ni = g["size"].values; mi = g["mean"].values; rng = np.random.default_rng(SEED); bs = []
        for _ in range(4000):
            i = rng.integers(0, len(g), len(g)); k = ni[i] > 1; q = (v[i][k] * (ni[i][k] - 1)).sum() / (ni[i][k] - 1).sum(); bs.append(max(np.var(mi[i], ddof=1) - np.mean(q / ni[i]), 0) ** 0.5)
        rows[-1].update(lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5))
    R = pd.DataFrame(rows); R.to_csv(RESULTS / "26_tau.csv", index=False); print(R.to_string())


if __name__ == "__main__":
    globals()["part_" + sys.argv[1]]()
