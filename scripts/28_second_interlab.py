"""Step 28: second inter-laboratory study, in which the laboratories used their own procedures.

Data: Hafner et al. (2026), https://github.com/AU-BCE-EE/Hafner-2026-IL-BMP (CC BY 4.0), commit a4e3dc1: reported BMP of
31 laboratories (6 experienced reference laboratories, 25 others) for four substrates in test 1 and three in test 2.
The estimators are those of step 21, so that the values can be compared with those of the study with a common protocol.
Parts
  A  relative standard deviation per substrate; offset shared by a laboratory (tau) and remaining scatter (sigma)
  B  correction of the average of three models with one or two in-house references; the median of the other laboratories as base
  C  persistence of the offset of a laboratory from test 1 to test 2
  D  size of the differences between laboratories relative to the source offset and to the spread for one substrate name
usage: python 28_second_interlab.py [a] [b] [c] [d]
Outputs: results/28_spread.csv, 28_offset.csv, 28_predictions.csv, 28_correction.csv, 28_correction_per_lab.csv, 28_persistence.csv, 28_lab_offsets.csv, 28_share.csv, 28_offset_reml.csv, 28_conditions.csv
"""
import os, sys, warnings
from itertools import combinations
os.environ.setdefault("OMP_NUM_THREADS", "2"); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import pearsonr, spearmanr
from sklearn.pipeline import Pipeline
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import ExtraTreesRegressor
from lightgbm import LGBMRegressor
sys.path.insert(0, str(Path(__file__).parent))
from bmp_common import *  # noqa

D = ROOT / "data" / "hafner2026" / "data"
B = 5000; TAU_C, SIG_C = 0.479, 0.436                       # offset and scatter of the compiled sources (step 15)
rep, calc = pd.read_csv(D / "BMP_rep.csv"), pd.read_csv(D / "BMP_calc.csv")


def matrix(d, col, test):                                    # laboratories x substrates, natural logarithm; two submissions of a laboratory averaged
    q = d[(d.test == test) & (d[col] > 0)]
    return np.log(q.groupby(["lab_id", "file_id", "substrate"])[col].mean().groupby(["lab_id", "substrate"]).mean().unstack())


def tau_sigma(M):                                            # method of moments of step 21 for an array (..., labs, substrates)
    R = M - np.nanmean(M, axis=-2, keepdims=True); n = np.isfinite(R).sum(-1); m = np.nanmean(R, -1); v = np.nanvar(R, -1, ddof=1)
    s2 = (v * (n - 1)).sum(-1) / (n - 1).sum(-1); t2 = np.maximum(m.var(-1, ddof=1) - (s2[..., None] / n).mean(-1), 0)
    return np.sqrt(t2), np.sqrt(s2)


T1, T2, C1, C2 = matrix(rep, "bmp_rep", 1), matrix(rep, "bmp_rep", 2), matrix(calc, "bmp_calc", 1), matrix(calc, "bmp_calc", 2)
is_ref = lambda M: M.index.str.startswith("R"); X = ["E01", "E24"]
SETS = {"Test 1, all laboratories": T1, "Test 1, without the two extreme laboratories": T1.drop(X), "Test 1, reference laboratories": T1[is_ref(T1)],
        "Test 1, other laboratories": T1[~is_ref(T1)], "Test 1, other laboratories without the two extreme ones": T1[~is_ref(T1)].drop(X),
        "Test 1, BMP recalculated from the volumes": C1, "Test 1, recalculated, without the two extreme laboratories": C1.drop(X),
        "Test 1, laboratories that took part in both tests": T1.loc[T1.index.intersection(T2.index)],
        "Test 2, all laboratories": T2, "Test 2, other laboratories": T2[~is_ref(T2)], "Test 2, BMP recalculated from the volumes": C2}


def part_a():
    a, b = [], []
    for name, M in SETS.items():
        V = M.values
        for j, s in enumerate(M.columns):
            z = V[:, j][np.isfinite(V[:, j])]; e = np.exp(z); a.append({"set": name, "substrate": s, "n_labs": len(z), "median_BMP": np.median(e), "RSD_pct": 100 * e.std(ddof=1) / e.mean(), "sd_ln": z.std(ddof=1)})
        t, s = tau_sigma(V); rng = np.random.default_rng(SEED); bt, _ = tau_sigma(V[rng.integers(0, len(V), (B, len(V)))]); one = [tau_sigma(np.delete(V, i, 0))[0] for i in range(len(V))]
        b.append({"set": name, "n_labs": len(V), "n_values": int(np.isfinite(V).sum()), "tau": t, "lo": np.percentile(bt, 2.5), "hi": np.percentile(bt, 97.5), "sigma": s, "offset_share": t * t / (t * t + s * s),
                  "single_substrate_sd_ln": np.sqrt(np.nanmean(np.nanvar(V, 0, ddof=1))), "tau_leave_one_out_min": min(one), "tau_leave_one_out_max": max(one), "removed_for_min": M.index[int(np.argmin(one))]})
    pd.DataFrame(a).to_csv(RESULTS / "28_spread.csv", index=False); O = pd.DataFrame(b); O.to_csv(RESULTS / "28_offset.csv", index=False); print(pd.DataFrame(a).round(3).to_string()); print(O.round(3).to_string())


# theoretical BMP as published with the study; none was available for wheat straw
SUBS = {"Cellulose": ("other", 98.9, 1.0, 414.0), "Rabbit feed": ("other", 90.4, .896, 494.0), "Sunflower seeds": ("agroindustrial_lignocellulosic", 93.8, .973, 692.0),
        "Wheat straw": ("agroindustrial_lignocellulosic", np.nan, np.nan, np.nan), "Bird feed": ("other", 89.0, .98, 437.0), "Whey": ("OFMSW_food", 94.5, .966, 530.0)}


def predictions():
    df = load_data(); tr = df[df[GROUP] != "EXT_Hafner2026"]; num, cat = feature_lists(True); smp = pd.read_csv(D / "SMP.csv"); dur = smp.groupby(["test", "bottle_id"]).time_d.max().groupby(level=0).median(); out = []
    for variant in ["With theoretical BMP", "Without theoretical BMP"]:
        S = pd.DataFrame(index=list(SUBS), columns=num + cat, dtype=object)
        for s, (fam, ts, vs, theo) in SUBS.items():
            z = {"substrate_family": fam, "ts_pct": ts, "vs_ts": vs, "is_mixture": "no", "pretreatment_category": "none", "inoculum_category": "not_stated", "stp_normalized": "yes", "bmp_theoretical_source": "none", "isr_vs": 2.0, "duration_d": dur[2 if s in ("Bird feed", "Whey") else 1]}
            if s == "Cellulose": z.update(c_pct=44.45, h_pct=6.22, o_pct=49.34, hc_atomic=10 / 6, oc_atomic=5 / 6)
            if variant.startswith("With ") and np.isfinite(theo): z.update(bmp_theoretical=theo, bmp_theoretical_elemental=theo, bmp_theoretical_source="elemental", anchor_coverage=1.0)
            for k, v in z.items(): S.loc[s, k] = v
        S[num] = S[num].astype(float); S["n_reported"] = S[NUM_RAW].notna().sum(axis=1).astype(float); P = 0
        for sd in (2026, 2027, 2028):
            ms = [Pipeline([("p", make_preprocessor(num, cat, True)), ("m", ElasticNet(alpha=.5, l1_ratio=.5, max_iter=20000))]),
                  Pipeline([("p", make_preprocessor(num, cat, False)), ("m", ExtraTreesRegressor(300, min_samples_leaf=3, max_features=.5, n_jobs=2, random_state=sd))]),
                  Pipeline([("p", make_preprocessor(num, cat, False)), ("m", LGBMRegressor(n_estimators=300, learning_rate=.04, num_leaves=15, min_child_samples=15, subsample=.8, subsample_freq=1, colsample_bytree=.7, reg_lambda=2., verbose=-1, n_jobs=2, random_state=sd))])]
            P = P + np.column_stack([m.fit(tr[num + cat], tr[TARGET]).predict(S[num + cat]) for m in ms]) / 3
        for i, s in enumerate(SUBS): out.append({"inputs": variant, "substrate": s, "ElasticNet": P[i, 0], "ExtraTrees": P[i, 1], "LightGBM": P[i, 2], "Average of three": P[i].mean(), "median_test1": np.exp(np.nanmedian(T1[s])) if s in T1 else np.nan, "median_test2": np.exp(np.nanmedian(T2[s])) if s in T2 else np.nan})
    R = pd.DataFrame(out); R.to_csv(RESULTS / "28_predictions.csv", index=False); print(R.round(1).to_string()); return R


def part_b():
    P = predictions(); rows, per = [], []
    for variant, g in P.groupby("inputs", sort=False):
        f = np.log(g.set_index("substrate")["Average of three"])
        for test, M in [("Test 1", T1), ("Test 2", T2)]:
            out = []
            for lab in M.index:
                y = M.loc[lab].dropna(); oth = M.drop(lab); ro = (oth - f[M.columns]).mean(); mu = oth.median(); t, s = tau_sigma(oth.values); b = f[y.index]
                for k, des, combos in [(1, "cellulose", [("Cellulose",)] if "Cellulose" in y else []), (1, "any one", list(combinations(y.index, 1))), (2, "any two", list(combinations(y.index, 2)))]:
                    for L in combos:
                        L = list(L); T = y.drop(L); r, rm = (y - b)[L].mean(), (y - mu)[L].mean(); w = lambda a, c: k * a * a / (k * a * a + c * c); fT, mT = b[T.index], mu[T.index]
                        c = {"No correction": fT, "Own references, raw mean": fT + r, "Own references, shrunken": fT + w(TAU_C, SIG_C) * r,
                             "Shared, other substrates": fT + np.array([ro.drop(x).mean() for x in T.index]), "Median of other laboratories": mT,
                             "Median of other laboratories, own references, raw mean": mT + rm, "Median of other laboratories, own references, shrunken": mT + w(t, s) * rm}
                        for m, p in c.items(): out.append((lab, des, m, len(T), np.abs(np.exp(T.values) - np.exp(np.asarray(p, float))).sum()))
            A = pd.DataFrame(out, columns=["lab", "design", "method", "n", "sae"]).groupby(["design", "method", "lab"])[["sae", "n"]].mean().reset_index(); A.insert(0, "inputs", variant); A.insert(1, "test", test); per.append(A)
            for labs, drop in [("all", []), ("without the two extreme ones", X)]:
                for des, a in A[~A.lab.isin(drop)].groupby("design"):
                    Q = a.pivot(index="lab", columns="method", values="sae"); n = a[a.method == "No correction"].set_index("lab").n.loc[Q.index].values; I = np.random.default_rng(SEED).integers(0, len(Q), (B, len(Q))); bt = {m: Q[m].values[I].sum(1) / n[I].sum(1) for m in Q}; mae = Q.sum() / n.sum()
                    for m in Q:
                        z = {"inputs": variant, "test": test, "laboratories": labs, "design": des, "method": m, "n_labs": len(Q), "MAE": mae[m]}
                        for ref, tag in [("No correction", "none"), ("Median of other laboratories", "median")]:
                            e = bt[m] - bt[ref]; z.update({f"d_{tag}": mae[m] - mae[ref], f"lo_{tag}": np.percentile(e, 2.5), f"hi_{tag}": np.percentile(e, 97.5), f"improved_{tag}": int((Q[m] < Q[ref] - 1e-9).sum())})
                        rows.append(z)
    R = pd.DataFrame(rows); R.to_csv(RESULTS / "28_correction.csv", index=False); pd.concat(per).to_csv(RESULTS / "28_correction_per_lab.csv", index=False)
    print(R[R.inputs == "With theoretical BMP"].drop(columns="inputs").round(1).to_string())


def part_c():
    o = lambda M: (M - M.median()).mean(axis=1); a, b = o(T1), o(T2); J = a.index.intersection(b.index); q = pd.DataFrame({"test1": a, "test2": b}); q["reference"] = q.index.str.startswith("R"); q.to_csv(RESULTS / "28_lab_offsets.csv"); rows = []
    nc = lambda M: (M - M.median()).drop(columns="Cellulose").mean(axis=1)
    for lab, u, v, L in [("All laboratories in both tests", a, b, J), ("Without E24", a, b, J.drop("E24")), ("Reference laboratories excluded", a, b, J[~J.str.startswith("R")]), ("Without E24 and reference laboratories", a, b, J[~J.str.startswith("R")].drop("E24")), ("Different substrates only, without E24", nc(T1), nc(T2), J.drop("E24"))]:
        x, y = u[L].values, v[L].values; r, p = pearsonr(x, y); s, ps = spearmanr(x, y); I = np.random.default_rng(SEED).integers(0, len(L), (B, len(L))); bs = [np.corrcoef(x[i], y[i])[0, 1] for i in I]
        rows.append({"laboratories": lab, "n": len(L), "pearson": r, "lo": np.nanpercentile(bs, 2.5), "hi": np.nanpercentile(bs, 97.5), "P": p, "spearman": s, "P_spearman": ps, "slope": np.polyfit(x, y, 1)[0]})
    R = pd.DataFrame(rows); R.to_csv(RESULTS / "28_persistence.csv", index=False); print(R.round(3).to_string())


def part_d():
    """share of the variance of the source offset, and of the spread between sources for one substrate name, that differences between laboratories reach"""
    stk = pd.read_csv(RESULTS / "07_stacking_oof.csv"); df = load_data(); assert (stk.row_id.values == df.row_id.values).all(); q = pd.DataFrame({"g": df[GROUP].values, "d": np.log(df[TARGET].values) - np.log(np.clip(stk["Stack-NNLS"].values, 20, None))}); st = q.groupby("g").d.agg(["mean", "var", "size"]); low = st["mean"].idxmin()
    nm = pd.read_csv(RESULTS / "27_same_name_means.csv"); names = [z.m.values for _, z in nm.groupby("name")]; rng = np.random.default_rng(SEED); rows = []

    def src(s):
        m, v, n = (s[c].values for c in ("mean", "var", "size")); I = rng.integers(0, len(s), (B, len(s))); I = np.vstack([np.arange(len(s)), I]); vv, nn = np.nan_to_num(v)[I], n[I]
        return np.sqrt(np.maximum(m[I].var(1, ddof=1) - ((vv * (nn - 1)).sum(1) / (nn - 1).sum(1))[:, None].__truediv__(nn).mean(1), 0))
    pooled = lambda z: (sum(((a - a.mean()) ** 2).sum() for a in z) / sum(len(a) - 1 for a in z)) ** .5
    name_bs = np.array([pooled(names)] + [pooled([names[i] for i in rng.integers(0, len(names), len(names))]) for _ in range(B)])
    for lab, M, s in [("All sources, all laboratories", T1, st), ("Lowest source and two extreme laboratories removed", T1.drop(X), st.drop(low)), ("Lowest source removed, all laboratories", T1, st.drop(low))]:
        V = M.values; I = np.vstack([np.arange(len(V)), rng.integers(0, len(V), (B, len(V)))]); tl, _ = tau_sigma(V[I]); ts = src(s); one = np.sqrt(np.nanmean(np.nanvar(V[I], 1, ddof=1), 1)); r = (tl / np.maximum(ts, 1e-6)) ** 2; k = (one / name_bs) ** 2; pc = lambda a: (a[0], *np.percentile(a[1:], [2.5, 97.5]))
        for what, a in [("tau of the laboratories", tl), ("tau of the sources, same estimator", ts), ("share of the variance of the source offset", r), ("sd between laboratories, single substrate", one), ("sd between source means of one substrate name", name_bs), ("share of the variance between source means of one name", k)]:
            e, lo, hi = pc(a); rows.append({"comparison": lab, "quantity": what, "estimate": e, "lo": lo, "hi": hi})
    R = pd.DataFrame(rows); R.to_csv(RESULTS / "28_share.csv", index=False); print("lowest source", low); print(R.round(3).to_string())
    import statsmodels.api as sm; z = []
    for lab, M in SETS.items():
        L = (M - M.mean()).stack(); f = sm.MixedLM(L.values, np.ones((len(L), 1)), groups=L.index.get_level_values(0)).fit(reml=True); z.append((lab, float(np.asarray(f.cov_re)[0, 0]) ** .5, float(f.scale) ** .5))
    pd.DataFrame(z, columns=["set", "tau_REML", "sigma_REML"]).to_csv(RESULTS / "28_offset_reml.csv", index=False); print(pd.DataFrame(z).round(3).to_string())
    s = pd.read_csv(D / "setup.csv"); s = s[(s.test == 1) & s.ISR.notna()].groupby("lab_id").ISR.median(); u = pd.read_csv(D / "SMP.csv").groupby(["test", "bottle_id"]).time_d.max().groupby(level=0).median()
    q = load_data().groupby(GROUP).isr_vs.median().dropna(); F = np.exp(T1 - T1.median()).loc[X]
    c = pd.DataFrame([("compiled sources that report the ISR", len(q)), ("compiled sources with a median ISR of 1.5-3", int(((q >= 1.5) & (q <= 3)).sum())), ("two extreme laboratories, lowest ratio to the median", np.nanmin(F.values)), ("two extreme laboratories, highest ratio to the median", np.nanmax(F.values)), ("laboratories, first test", len(s)), ("laboratories with a median ISR of 1.5-3, first test", int(((s >= 1.5) & (s <= 3)).sum())), ("median ISR, first test", s.median()), ("median duration (d), first test", u[1]), ("median duration (d), second test", u[2]),
                      ("cellulose BMP, laboratory E01", np.exp(T1.loc["E01", "Cellulose"])), ("cellulose BMP, laboratory E24", np.exp(T1.loc["E24", "Cellulose"]))], columns=["item", "value"]); c.to_csv(RESULTS / "28_conditions.csv", index=False); print(c.round(2).to_string())


if __name__ == "__main__":
    want = sys.argv[1:] or ["a", "b", "c", "d"]
    for f in (part_a, part_b, part_c, part_d):
        if f.__name__[-1] in want: print("\n==", f.__name__); f()
