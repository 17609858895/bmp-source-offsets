"""Step 25: assemble the Supplementary Tables (one Excel workbook and one CSV per table) from results/*.csv.

Output: tables/Supplementary_Tables.xlsx, tables/Table_S*.csv
"""
import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Border, Font, Side

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from bmp_common import load_data, NUM_RAW, NUM_ENG, THEORY, CAT, LEAKAGE, TARGET, GROUP, RESULTS, ROOT  # noqa

OUT = ROOT / "tables"; OUT.mkdir(exist_ok=True)
df = load_data(); raw = pd.read_csv(ROOT / "data" / "duarte2026" / "dataset_v1_theoretical.csv")
T = {}
rd = lambda f, **k: pd.read_csv(RESULTS / f, **k)
MODEL = {"ElasticNet": "Elastic net", "BayesianRidge": "Bayesian ridge", "PLS": "Partial least squares", "KNN": "k-nearest neighbours", "SVR": "Support vector regression",
         "KernelRidge": "Kernel ridge", "GPR": "Gaussian process", "DecisionTree": "Decision tree", "RandomForest": "Random forest", "ExtraTrees": "Extra trees",
         "GBDT": "Gradient boosting", "HistGB": "Histogram gradient boosting", "MLP": "Neural network", "Mean": "Global mean", "Family mean": "Family mean",
         "Stack-NNLS": "Stack, non-negative weights", "Top5-average": "Mean of five best inner learners", "Best-single(inner)": "Learner picked by inner validation",
         "Avg3": "Average of three", "Average of three": "Average of three", "LassoCV": "Lasso", "None": "No references", "Naive": "Raw mean offset", "EB-offset": "Shrunken offset", "HGP": "Hierarchical GP",
         "EB": "Shrunken offset", "none": "No references"}
nm = lambda s: MODEL.get(str(s), str(s))

GROUPS = {"Solids": ["ts_pct", "vs_ts", "ash_pct"], "Elemental": ["c_pct", "h_pct", "o_pct", "n_pct", "s_pct", "cn_ratio"],
          "Fibre": ["cellulose_pct", "hemicellulose_pct", "lignin_pct", "non_lignocellulosic_pct"], "Proximate": ["protein_pct", "lipid_pct", "carbohydrate_pct", "soluble_saccharide_pct"],
          "Test conditions": ["isr_vs", "temperature_c", "duration_d", "inoculum_category", "stp_normalized"], "Theoretical BMP": THEORY + ["bmp_theoretical_source"],
          "Context": ["substrate_family", "is_mixture", "pretreatment_category"]}
VAR = {"ts_pct": "Total solids (%)", "vs_ts": "VS/TS", "ash_pct": "Ash (%)", "c_pct": "C (%)", "h_pct": "H (%)", "o_pct": "O (%)", "n_pct": "N (%)", "s_pct": "S (%)", "cn_ratio": "C/N", "cellulose_pct": "Cellulose (% VS)",
       "hemicellulose_pct": "Hemicellulose (% VS)", "lignin_pct": "Lignin (% VS)", "non_lignocellulosic_pct": "Non-lignocellulosic fraction (%)", "protein_pct": "Protein (%)", "lipid_pct": "Lipid (%)",
       "carbohydrate_pct": "Carbohydrate (%)", "soluble_saccharide_pct": "Soluble sugar (%)", "isr_vs": "Inoculum-to-substrate ratio (VS basis)", "temperature_c": "Temperature (°C)", "duration_d": "Duration (d)",
       "inoculum_category": "Inoculum category", "stp_normalized": "Gas volume at standard conditions", "bmp_theoretical": "Theoretical BMP", "bmp_theoretical_elemental": "Theoretical BMP, elemental route",
       "bmp_theoretical_macromolecule": "Theoretical BMP, macromolecular route", "bmp_theoretical_source": "Route of theoretical BMP", "substrate_family": "Substrate family", "is_mixture": "Mixture", "pretreatment_category": "Pretreatment category",
       "hc_atomic": "H/C atomic ratio", "oc_atomic": "O/C atomic ratio", "nc_atomic": "N/C atomic ratio", "lignocellulose_sum": "Lignocellulose (sum)", "lignin_frac_lc": "Lignin share of lignocellulose",
       "anchor_coverage": "Share of VS covered by measured fractions", "n_reported": "Number of variables reported"}
vn = lambda s: VAR.get(s, s)
gmap = {c: g for g, cs in GROUPS.items() for c in cs}

rows = [{"Variable": "Measured BMP (mL CH4 g-1 VS)", "Dataset column": TARGET, "Group": "Target", "Role": "Target", "Reported (%)": 100.0}]
rows += [{"Variable": vn(c), "Dataset column": c, "Group": gmap.get(c, ""), "Role": "Input", "Reported (%)": round(100 * (df[c].replace("unknown", np.nan)).notna().mean(), 1)} for c in NUM_RAW + THEORY + CAT]
rows += [{"Variable": vn(c), "Dataset column": "", "Group": "Derived", "Role": "Input, computed from the reported variables", "Reported (%)": round(100 * df[c].notna().mean(), 1)} for c in NUM_ENG]
rows += [{"Variable": "", "Dataset column": c, "Group": "", "Role": "Excluded, derived from the target", "Reported (%)": round(100 * raw[c].notna().mean(), 1)} for c in raw.columns if c in LEAKAGE]
T["S2"] = ("Variables, roles and reporting rates", pd.DataFrame(rows), "")

spec = importlib.util.spec_from_file_location("bench", HERE / "01_benchmark_models.py")
bench = importlib.util.module_from_spec(spec); spec.loader.exec_module(bench)
T["S3"] = ("Settings of the 21 learners", pd.DataFrame([{"Learner": nm(k), "Settings": re.sub(r",? ?\.\.\.", "", re.sub(r", (?=\))", "", re.sub(r"\b(\w+=None|missing=nan|enable_categorical=False|n_jobs=\d+|thread_count=\d+|verbos\w+=-?\w+)(, )?", "", re.sub(r"\s+", " ", m.named_steps["m"].__repr__(N_CHAR_MAX=10000) if "sklearn" in type(m.named_steps["m"]).__module__ or "XGB" in repr(m.named_steps["m"]) else repr(m.named_steps["m"])))))} for k, m in bench.MODELS.items() if k != "Mean"]), "Settings not listed kept their default values. Analyses that fitted the three-model average many times used smaller ensembles, with a learning rate of 0.04 for LightGBM: 200 extra trees and 300 boosting iterations for the transfers between groups of records (Table S5), the removal of variables (Table S6) and the sensitivity tests (Table S8), 300 of each for the inter-laboratory test (Tables S17 and S18), and 150 and 250 for the nested test (Table S14). For all records, R2 on unseen sources was 0.210 with 200 and 300 and 0.214 with the settings listed here.")

b = rd("01_benchmark_metrics.csv"); P = {"random10": "random split", "loso": "unseen source"}
b3 = b.pivot(index="model", columns="protocol", values=["R2", "RMSE", "MAE"]); b3.columns = [f"{m}, {P.get(p, p)}" for m, p in b3.columns]
st = rd("07_stacking_metrics.csv").set_index("model")[["R2", "RMSE", "MAE"]].add_suffix(", ten source groups")
S3 = b3.join(st, how="outer"); S3.index = [nm(i) for i in S3.index]
T["S4"] = ("Accuracy of learners, baselines and combinations", S3.sort_values("R2, unseen source", ascending=False).round(3).rename_axis("Model").reset_index(), "RMSE and MAE in mL CH4 g-1 VS. Unseen source: leave-one-source-out. Ten source groups: outer folds of the nested stack.")

L = rd("13_transfer_ladder.csv"); LV = {"Random rows": "Random split", "Leave one study out": "Unseen source", "Leave one family out": "Unseen substrate family"}
L["level"] = [LV.get(x, x.replace("->", "to").replace("LLM-extracted", "Extracted by language model").replace("studies", "sources")) for x in L.level]
gq = rd("27_accuracy_by_group.csv"); GN = {"agroindustrial_lignocellulosic": "Lignocellulosic", "OFMSW_food": "Food/OFMSW", "56_ML_prediction_methane_lignocellulosic_wastes": "157 samples of Song et al. (2024)", "EXT_Lallement2023": "86 samples of Lallement et al. (2023)", "ART_031": "Largest source"}
gq = gq[gq.model == "Average of three"]; gq = gq[gq.set != "All records"]; gq["Subset"] = [re.sub(r"^Family: |^Source: ", "", x) for x in gq.set]; gq["Subset"] = gq.Subset.map(lambda x: GN.get(x, x[:1].upper() + x[1:])); gl = []
for t_, k_ in [("Random split", "random"), ("Unseen source", "unseen")]:
    gl.append(pd.DataFrame({"level": t_, "Subset": gq.Subset, "model": "Avg3", "n_test": gq.n, "R2": gq[k_ + "_R2"], "MAE": gq[k_ + "_MAE"], "Mean error": gq.unseen_bias if k_ == "unseen" else np.nan}))
L.insert(1, "Subset", "All"); L = pd.concat([L] + gl)
L["level"] = L.level.astype(str).str.replace("Secondary to primary", "Compiled data sets to articles").str.replace("Primary to secondary", "Articles to compiled data sets")
T["S5"] = ("Accuracy across transfer tests and by group of records", L.assign(model=L.model.map(nm)).rename(columns={"level": "Test", "model": "Model", "n_test": "Test records"}).round(3), "RMSE, MAE and mean error (predicted minus measured) in mL CH4 g-1 VS. BMP fifths: records ranked by measured BMP. OFMSW: organic fraction of municipal solid waste.")

W = rd("07_stacking_weights_per_fold.csv", index_col=0).round(3); W.columns = [nm(c) for c in W.columns]
W.insert(0, "Learner picked by inner validation", [nm(x) for x in rd("07_inner_selected_per_fold.csv").inner_best]); W.insert(0, "Held-out group", range(1, len(W) + 1))
T["S19"] = ("Stacking weights in each outer fold", W, "")

c = rd("26_combo_summary.csv").rename(columns={"combination": "Combination", "n": "Learners or combinations", "R2": "R2 or value"}); c["Combination"] = c.Combination.str.replace("ElasticNet+ExtraTrees+LightGBM", "Average of three (elastic net, extra trees, LightGBM)", regex=False)
t = rd("26_combo_triples.csv").head(25); t = pd.DataFrame({"Combination": ["Rank %d: %s" % (i + 1, " + ".join(nm(x) for x in s.split("+"))) for i, s in enumerate(t.triple)], "Learners or combinations": 3, "R2 or value": t.R2})
T["S7"] = ("Averages of learners on unseen sources", pd.concat([c, t]).round(3), "Leave-one-source-out R2 of all 1,330 averages of three learners; the 25 best are listed.")

s = rd("16_bootstrap_significance.csv"); s = s[~s.comparison.str.contains("anchoring|HGP|EB")]; s["comparison"] = s.comparison.str.replace("Avg3", "average of three").str.replace("LOSO R2:", "R2, unseen source:").str.replace("LOSO", "unseen source").str.replace("Stack-NNLS", "stack", regex=False).str.replace("ElasticNet", "elastic net").str.replace("- Mean", "- global mean")
s = s[~s.comparison.str.startswith("unseen source R2")]; s["comparison"] = s.comparison.str.replace("Per-study coverage: StudyCP - RandomCP", "Coverage within a source: sources exchangeable - records exchangeable", regex=False)
T["S20"] = ("Paired bootstrap comparisons between models", s.rename(columns={"comparison": "Comparison", "estimate": "Difference", "lo95": "Lower 95%", "hi95": "Upper 95%", "p_one_sided": "One-sided P", "n_studies": "Sources"}).round(4), "5,000 resamples of sources.")

rec = rd("27_recover.csv").set_index("item"); d1 = rd("26_dup.csv"); d1 = d1[d1.setting != "Linked records removed from training"]; d1["setting"] = d1.setting.replace({"Primary articles only": "Articles only"}); d2 = rd("26_family.csv"); d2["setting"] = d2.setting.replace({"Leave one family out": "Unseen substrate family", "Leave one family out, sources also removed": "Unseen substrate family, sources of the test records also removed"})
cv = rd("26_curve.csv").groupby(["n_train_sources", "model"])[["R2", "RMSE", "MAE"]].median().reset_index(); cv["setting"] = ["Median over random draws of %d training sources" % n for n in cv.n_train_sources]
fl = rd("27_family_label.csv"); fl = pd.DataFrame({"setting": "Largest article predicted from the other sources, " + fl.setting.str[:1].str.lower() + fl.setting.str[1:], "model": "Average of three", "n": fl.n, "n_sources": 1, "R2": fl.R2, "RMSE": fl.RMSE, "MAE": fl.MAE, "Mean bias": fl.bias})
T["S8"] = ("Sensitivity of accuracy to records, families and number of sources", pd.concat([d1, d2, fl, cv[["setting", "model", "R2", "RMSE", "MAE"]]]).assign(model=lambda q: q.model.map(nm)).rename(columns={"setting": "Setting", "model": "Model", "n": "Records", "n_sources": "Sources"}).round(3), "RMSE, MAE and mean bias (predicted minus measured) in mL CH4 g-1 VS. The largest article comprises 157 lignocellulosic wastes, of which the compilers assigned 148 to food waste or other substrates. The predictions of its samples are means of three runs with different random seeds, so that the values for the assigned family differ slightly from the single run in Table S5.")

off = rd("15_study_offsets.csv").set_index("source_id")
FAM = {"agroindustrial_lignocellulosic": "Lignocellulosic", "OFMSW_food": "Food/OFMSW", "manure": "Manure", "sludge": "Sludge", "fish_protein": "Fish", "other": "Other"}
ROUTE = {"gemini_stage4": "Extracted by language model", "mapping": "Mapped from compiled data"}
src = df.groupby(GROUP).agg(Records=(TARGET, "size"), Type=("source_type", "first"), Route=("extraction_method", lambda q: q.fillna("Not stated").mode().iat[0]),
                            Families=("substrate_family", lambda q: "; ".join(f"{FAM.get(k, k.replace('_', ' ').capitalize())} {v}" for k, v in q.value_counts().items())), BMP=(TARGET, "mean"), Var=("n_reported", "mean"))
src["Type"] = src.Type.map({"primary_article": "Article", "secondary_dataset": "Compiled data set"}); src["Route"] = src.Route.map(lambda x: ROUTE.get(x, x))
src["mae"] = pd.Series(np.abs(df[TARGET].values - rd("16_avg3_loso_oof.csv").Avg3.values)).groupby(df[GROUP].values).mean(); src["rho"] = rd("27_within_source_rank.csv").set_index("source").rho_average_of_three.round(2)
src = src.join(off[["offset_pct", "lo_pct", "hi_pct"]]).sort_values("offset_pct").reset_index(); src[["BMP", "Var", "mae", "offset_pct", "lo_pct", "hi_pct"]] = src[["BMP", "Var", "mae", "offset_pct", "lo_pct", "hi_pct"]].round(1)
T["S1"] = ("Sources, records and estimated offsets", src.rename(columns={GROUP: "Source identifier in the dataset", "BMP": "Mean BMP", "Var": "Variables reported per record", "mae": "MAE, unseen source", "rho": "Rank correlation, unseen source", "offset_pct": "Offset (%)", "lo_pct": "Lower 95%", "hi_pct": "Upper 95%"}), "BMP and MAE in mL CH4 g-1 VS. MAE and Spearman rank correlation (sources with five or more records) refer to the average of three. Offsets relative to the stacked model, shrunken estimates. For the records extracted with a large language model, the compilers used a fixed list of 54 variables and checked a random subset by hand. Of the six sources taken from existing data tables, four are compiled data sets. Most of the 157 samples of Song et al. (2024) were assigned by the compilers to food waste and the organic fraction of municipal solid waste or to other substrates.")

ta = rd("26_tau.csv").rename(columns={"setting": "Setting", "n": "Records", "n_sources": "Groups", "tau": "tau (ln units)", "sigma": "sigma (ln units)", "offset_share": "tau2/(tau2+sigma2)", "lo": "Lower 95% of tau", "hi": "Upper 95% of tau"})
ev = rd("21_external_variance.csv"); ta = pd.concat([ta, pd.DataFrame({"Setting": ["Inter-laboratory study, test runs", "Inter-laboratory study, laboratories"], "Groups": ev.n_groups, "tau (ln units)": ev.tau_log, "sigma (ln units)": ev.sigma_log, "tau2/(tau2+sigma2)": ev.offset_share, "Lower 95% of tau": ev.tau_lo95, "Upper 95% of tau": ev.tau_hi95})])
zo = rd("27_offset.csv"); zo = zo[(zo.records != "All records") & (zo.prediction != "Average of three")]; zo = pd.DataFrame({"Setting": zo.prediction + ", " + zo.records.map(lambda s: s.replace("Volume basis: ", "gas volume basis ").replace("not_stated", "not stated").replace("basis yes", "basis standardised") if s.startswith("Volume") else s[:1].lower() + s[1:]), "Records": zo.n, "Groups": zo.n_sources, "tau (ln units)": zo.tau, "sigma (ln units)": zo.sigma, "tau2/(tau2+sigma2)": zo.tau ** 2 / (zo.tau ** 2 + zo.sigma ** 2), "Lower 95% of tau": zo.lo, "Upper 95% of tau": zo.hi})
mo = rd("27_offset_moderators.csv"); mo = pd.DataFrame({"Setting": "Adjusted for " + mo.moderator.str[:1].str.lower() + mo.moderator.str[1:], "Records": len(df) - 2, "Groups": 58, "tau (ln units)": mo.tau, "P of the adjustment": mo.P}); mo["Setting"] = mo.Setting.replace({"Adjusted for none": "No adjustment"})
bu = pd.read_csv(RESULTS / "fig_cache" / "variance_budget_fig3b.csv", index_col=0); sh_ = [("Share of the squared error of BMP due to the offset (average of three)", rec.loc["share of the squared error due to the offset"]), ("Share of the loss in R2 due to the offset (average of three)", rec.loc["share of the loss due to the offset"])]
sh_ = pd.DataFrame([{"Setting": n, "Records": len(df), "Groups": 59, "Share": r.value, "Lower 95% of share": r.lo, "Upper 95% of share": r.hi} for n, r in sh_] + [{"Setting": f"Share of the variance of ln BMP, {lab}: {k}", "Share": bu.loc[row, c_]} for row, lab in [("Compiled sources", "compiled sources"), ("Harmonised laboratories", "common protocol")] for c_, k in [("explained", "explained by the model" if row == "Compiled sources" else "explained by the substrate means"), ("between", "offset"), ("within", "scatter within sources" if row == "Compiled sources" else "scatter within tests")]])
ta["Setting"] = ta.Setting.astype(str).str.replace("Stacked model, primary articles", "Stacked model, articles only")
T["S9"] = ("Size of the source offset", pd.concat([ta, zo, mo, sh_]).round(3), "Tau2/(tau2+sigma2) gives every source the same weight, whereas the shares in the last rows are calculated over records, so that large sources count more. Restricted maximum likelihood; intervals from resampling sources, tests or laboratories. Adjusted rows: stacked model without the lowest source, maximum likelihood, P from likelihood-ratio tests.")

th = rd("26_theory.csv").rename(columns={"set": "Records used", "n": "Records", "n_sources": "Sources", "pearson": "Pearson r", "spearman": "Spearman rho", "within_source_pearson": "Within-source Pearson r", "share_measured_above_theory": "Share measured above theory", "median_ratio": "Median measured/theoretical"})
T["S21"] = ("Measured against theoretical BMP", th.round(3), "Fractions: sum of measured organic fractions, % VS.")

w = rd("12A_within_between.csv"); w.loc[(w.hi_between - w.lo_between > 1e4), ["beta_between", "lo_between", "hi_between", "contextual_diff", "p_diff"]] = np.nan; w.loc[w.lo_between.isna(), ["beta_between", "contextual_diff"]] = np.nan
w["descriptor"] = w.descriptor.map(vn)
T["S12"] = ("Within- and between-source effects of each variable", w.rename(columns={"descriptor": "Variable", "n": "Records", "n_studies": "Sources", "beta_within": "Within effect", "lo_within": "Lower 95% (within)", "hi_within": "Upper 95% (within)", "beta_between": "Between effect",
            "lo_between": "Lower 95% (between)", "hi_between": "Upper 95% (between)", "contextual_diff": "Between minus within", "p_diff": "P (difference)", "sd_within_frac": "Within-source share of variance"}).round(3), "Effects in mL CH4 g-1 VS per standard deviation. Blank: between-source effect not estimable.")

m = rd("08_signal_map.csv"); m = m[["subset", "n", "n_sources"] + [x for x in m.columns if "_R2_" in x]].rename(columns=lambda x: x.replace("LGBM_R2_random10", "LightGBM, random split").replace("LGBM_R2_loso", "LightGBM, unseen source").replace("FamilyMean_R2_random10", "Family mean, random split")
      .replace("FamilyMean_R2_loso", "Family mean, unseen source").replace("LigninLinear_R2_random10", "Lignin only, random split").replace("LigninLinear_R2_loso", "Lignin only, unseen source")).rename(columns={"subset": "Setting", "n": "Records", "n_sources": "Sources"})
a = rd("27_ablation.csv"); a = a[a.model.isin(["Average of three", "LightGBM"])]; a = pd.concat([a[a.model == "Average of three"], rd("27_conditions.csv").query("setting != 'All variables'"), a[a.model == "LightGBM"]]); a = pd.DataFrame({"Setting": a.model + ": " + a.setting.str[:1].str.lower() + a.setting.str[1:].str.replace("Assay protocol", "test conditions").str.replace("Family/context", "family, mixing and pretreatment").str.replace("Proximate", "protein, lipid and carbohydrate").str.replace("Elemental", "elemental composition").str.replace("Solids", "solids").str.replace("Fibre", "fibre").str.replace("Theoretical", "theoretical"), "Records": len(df), "Sources": 59, "Named model, unseen source": a.R2, "Change after removal": a.dR2, "Lower 95%": np.where(a.setting == "All variables", np.nan, a.lo), "Upper 95%": np.where(a.setting == "All variables", np.nan, a.hi)})
g = rd("26_lignin.csv"); g = g[(g.model != "Lignin only") | (g.training_records == "subset")]
g = pd.DataFrame({"Setting": "Records reporting lignin: " + g.model.str.replace("ElasticNet", "elastic net", regex=False).str.replace("ExtraTrees", "extremely randomised trees", regex=False).str.lower().str.replace("lightgbm", "LightGBM", regex=False) + np.where(g.model == "Lignin only", "", np.where(g.training_records == "all", ", trained on all records", ", trained on these records")), "Records": g.n, "Sources": g.n_sources, "Named model, unseen source": g.R2,
                  "Lignin only minus named model": pd.to_numeric(g.lignin_minus_model, errors="coerce"), "Lower 95%": np.where(g.model == "Lignin only", np.nan, g.lo), "Upper 95%": np.where(g.model == "Lignin only", np.nan, g.hi)})
m["Setting"] = m.Setting.astype(str).str.replace("Primary articles only", "Articles only")
T["S6"] = ("Accuracy in subsets and after removing groups of variables", pd.concat([m, a, g]).round(3), "R2 throughout. The models with removed variables are means of three random seeds. Intervals from resampling sources 5,000 times. LightGBM in the upper block used 400 trees and at least 10 records per leaf; the other rows used the smaller ensembles described in the note to Table S3. Protein, lipid and carbohydrate: proximate composition in the figures.")

A = rd("02A_target_parameterisation.csv"); A = pd.DataFrame({"Setting": A.model + ", " + A.variant.map({"direct_raw": "BMP as target", "direct_log": "ln BMP as target", "anchor_BD_log": "ln biodegradability as target", "anchor_BD": "biodegradability as target", "anchor_BD_raw": "biodegradability as target"}).fillna(A.variant) + ", " + A.subset.map({"all": "all records", "with_theory": "records with theoretical BMP"}).fillna(A.subset), "R2": A.R2, "RMSE": A.RMSE, "MAE": A.MAE})
B = rd("06B_invariant_learning.csv"); B = pd.DataFrame({"Setting": B.base.map(nm) + ", " + B.structure.map({"Pooled": "pooled", "Within (FE)": "within-source target", "Mundlak (CRE)": "source means as inputs", "Within+Mundlak": "within-source target and source means", "GPBoost-RE": "boosting with random intercept"}).fillna(B.structure), "R2": B.R2_k0, "RMSE": B.RMSE_k0, "MAE": B.MAE_k0})
Q = rd("09_invariance_learning.csv"); Q = pd.DataFrame({"Setting": Q.model.str.replace("MonotoneAnchorLGBM_g", "LightGBM with monotone constraints and source penalty, gamma = ").str.replace("AnchorLGBM_g", "LightGBM with source penalty, gamma = ").str.replace("AnchorRidge_g", "Ridge with source penalty, gamma = ").str.replace("MonotoneLGBM", "Monotone constraints, LightGBM") + ", " + Q.subset.str.lower().str.replace("rows", "records") + ", " + Q.features.str.replace("mechanistic features", "composition only").str.replace("features", "inputs"), "R2": Q.R2, "RMSE": Q.RMSE, "MAE": Q.MAE})
X = rd("10_substrate_text.csv"); X = pd.DataFrame({"Setting": X.model.map({"Text-Ridge": "Substrate name only, ridge", "Text-kNN": "Substrate name only, nearest neighbours", "Composition-LGBM": "Composition only, LightGBM", "Composition+TextSVD-LGBM": "Composition and substrate name, LightGBM", "Stack(Text+Composition)": "Stack of name and composition models"}).fillna(X.model), "R2": X.R2, "RMSE": X.RMSE, "MAE": X.MAE})
T["S10"] = ("Alternative targets, structures and inputs", pd.concat([A.assign(Analysis="Target"), B.assign(Analysis="Source structure"), Q.assign(Analysis="Invariance penalties and constraints"), X.assign(Analysis="Substrate name")])[["Analysis", "Setting", "R2", "RMSE", "MAE"]].round(3), "Leave-one-source-out; RMSE and MAE in mL CH4 g-1 VS. Composition only: composition, substrate family, mixing and pretreatment as inputs. Gamma: weight of the penalty; the best value shown is not corrected for the choice among six.")

e = rd("04_pretreatment_effects.csv"); sh = rd("12B_pretreatment_shap.csv").implied_effect_pct.iat[0]; q = rd("26_pretreatment_t_intervals.csv")
AN = {"script 04": "Main estimators", "learner": "Nuisance learner", "cross-fit seed": "Random data split", "refutation": "Additional random variable", "pretreatment type": "Type of pretreatment"}
LB = {"seed%d" % i: "Split %d" % (i + 1) for i in range(10)}
q = pd.DataFrame({"Analysis": q.analysis.map(lambda x: AN.get(x, x)), "Estimate": q.label.map(lambda x: LB.get(x, nm(x))).str.replace("random common cause", "LightGBM").replace({"pooled DML (no study adjustment)": "Pooled DML", "within-study DML (study FE)": "DML within sources, cross-fitting by whole sources", "paired within-study (study-averaged)": "Pairs of the same substrate, averaged by source"}).str.replace("study", "source"), "Sources": q.n_studies, "Change in BMP (%)": q.effect_pct, "Lower 95%": q.lo_t, "Upper 95%": q.hi_t, "P": q.p_t})
j = rd("18_dml_jackknife.csv"); j = pd.DataFrame({"Analysis": "One source left out", "Estimate": "Without " + j.left_out, "Sources": 12, "Change in BMP (%)": j.effect_pct})
q = pd.concat([pd.DataFrame([*[{"Analysis": "Main estimators", "Estimate": "Difference between pretreated and untreated records, " + k, "Sources": 59, "Change in BMP (%)": rec.loc["Pretreated vs untreated, %, " + k, "value"], "Lower 95%": rec.loc["Pretreated vs untreated, %, " + k, "lo"], "Upper 95%": rec.loc["Pretreated vs untreated, %, " + k, "hi"]} for k in ("raw", "adjusted for substrate family", "adjusted for lignin", "adjusted for family and lignin")], {"Analysis": "Main estimators", "Estimate": "SHAP contribution, pooled", "Sources": 59, "Change in BMP (%)": sh}]), q, j])
T["S13"] = ("Estimated effect of pretreatment", q.round(3), "DML: double machine learning. Intervals from the t distribution with one degree of freedom fewer than the number of sources; for the first four rows, normal approximation with standard errors clustered by source.")

n1 = rd("23_nested_summary.csv", keep_default_na=False); n1 = pd.DataFrame({"Analysis": "Accuracy, 22 sources", "k": n1.k, "Method": n1.method.map(nm), "Sources": n1.n_sources, "R2": n1.R2.astype(float), "MAE": n1.MAE.astype(float)})
n2 = rd("23b_nested_bootstrap.csv"); n2 = pd.DataFrame({"Analysis": "Paired difference", "k": n2.k, "Method": n2.comparison.map(lambda s: " minus ".join(nm(x).lower() if i else nm(x) for i, x in enumerate(s.split(" - ")))), "Sources": n2.n_sources, "Difference in R2": n2.dR2, "Lower 95% (R2)": n2.dR2_lo, "Upper 95% (R2)": n2.dR2_hi, "Difference in MAE": n2.dMAE, "Lower 95% (MAE)": n2.dMAE_lo, "Upper 95% (MAE)": n2.dMAE_hi})
n3 = rd("27_intervals.csv"); n3 = pd.DataFrame({"Analysis": "90% intervals, " + n3.model.str[:1].str.lower() + n3.model.str[1:], "k": n3.references, "Method": n3.rule, "Sources": n3.n_sources, "Records covered": n3.row_coverage, "Share of sources with coverage of at least 0.8": n3.share_sources_cov80, "Mean width": n3.mean_width})
n4 = rd("03_conformal_summary_CatBoost.csv"); n4 = n4[n4.rule.isin(["RandomCP", "StudyCP", "StudyCP-N"])]; cc = [x for x in n4.columns if x.startswith("frac")][0]
n4 = pd.DataFrame({"Analysis": "90% intervals, CatBoost", "k": 0, "Method": n4.rule.map({"RandomCP": "Records exchangeable", "StudyCP": "Sources exchangeable", "StudyCP-N": "Sources exchangeable, scaled residuals"}), "Records covered": n4.row_coverage, "Share of sources with coverage of at least 0.8": n4[cc], "Mean width": n4.mean_width})
h = rd("23_nested_hyper.csv").drop(columns="source").median(); n5 = pd.DataFrame({"Analysis": "Hyperparameters, median over 59 outer folds", "Method": ["Shrunken offset, tau", "Shrunken offset, sigma", "Hierarchical GP, tau", "Hierarchical GP, s", "Hierarchical GP, length scale", "Hierarchical GP, sigma"], "Value": h.values})
pt = [(k, m, n_) for k, n_ in ((5, 30), (8, 22)) for m in ("none", "hierarchical GP", "shrunken offset", "offset known")]
n0 = pd.DataFrame([{"Analysis": f"Accuracy and upper limit, {n_} sources", "k": k, "Method": {"none": "No references", "hierarchical GP": "Hierarchical GP", "shrunken offset": "Shrunken offset", "offset known": "Mean error of each source known"}[m], "Sources": n_, "R2": rec.loc[f"k = {k}: R2 {m}", "value"], "MAE": rec.loc[f"k = {k}: MAE {m}", "value"]} for k, m, n_ in pt])
zz = rd("23_nested_per_source.csv", keep_default_na=False); zz = zz.groupby(["k", "source", "method"])[["sae"]].mean().reset_index().pivot(index=["k", "source"], columns="method", values="sae"); zz = {(k, m + " - None"): int((v[m] < v["None"]).sum()) for k, v in zz.groupby(level=0) for m in v.columns if m != "None"}
n2["Sources with a lower MAE"] = [zz.get((k, c), np.nan) for k, c in rd("23b_nested_bootstrap.csv")[["k", "comparison"]].values]
T["S14"] = ("Nested test of in-house references", pd.concat([n0, n1, n2]).round(3), "k: in-house references; every source with at least k + 3 records is included in the first rows. MAE in mL CH4 g-1 VS. Intervals from 5,000 resamples of sources.")
T["S16"] = ("Interval coverage and hyperparameters of the nested test", pd.concat([n3, n4, n5]).round(3), "k: in-house references. Widths and hyperparameters in mL CH4 g-1 VS; length scale in standardised units. The length scale of the hierarchical GP is long compared with most distances between samples of the same source, so that s describes mainly an offset shared by these samples (Text S4).")

g = rd("26_design_bootstrap.csv"); g["strategy"] = g.strategy.map({"Random": "Random", "Representative (k-medoids)": "Representative", "HGP-information": "Most informative", "Coverage (k-center)": "Widest coverage"}).fillna(g.strategy)
for col in ["reduction", "minus_random", "lo", "hi"]:
    g[col] *= 100
T["S15"] = ("Designs for choosing in-house references", g.rename(columns={"strategy": "Design", "n_sources": "Sources", "reduction": "Reduction in MAE (%)", "minus_random": "Difference from random (points)", "lo": "Lower 95%", "hi": "Upper 95%"}).round(1), "Intervals refer to the difference from random references, and for random references to the reduction itself.")

SUB = {"CEL": "Cellulose", "SA": "Pig feed", "SB": "Animal feed", "SC": "Lipid-rich feed", "SD": "Wheat straw"}
TRN = {"All sources, milled coded as mechanical": "All sources", "Without the 2026 inter-laboratory records": "Four records of the later study removed", "Without the 2026 records, coded as untreated": "Four records of the later study removed, substrates coded as untreated"}
MTH = {"None": "No references", "Naive offset": "In-house references, raw mean offset", "EB, compilation priors": "In-house references, shrunken offset", "Shared correction from other laboratories": "Correction from other laboratories", "Shared correction + EB, inter-laboratory priors": "Correction from other laboratories and in-house references", "Substrate consensus of other laboratories": "Consensus of other laboratories"}
x1 = rd("26_ext_substrates.csv"); x1 = x1.assign(training=x1.training.map(TRN), substrate=x1.substrate.map(SUB), Analysis="Predicted BMP").rename(columns={"training": "Training records", "substrate": "Substrate", "consensus_BMP": "Laboratory median", "ElasticNet": "Elastic net", "ExtraTrees": "Extra trees"})
x2 = rd("27_shared.csv"); x2["method"] = x2.method.replace({"Own references, raw mean": "In-house references, raw mean offset", "Own references, shrunken": "In-house references, shrunken offset"})
z1 = rd("27_recover_single_reference.csv"); z1 = pd.concat([pd.DataFrame({"Training records": "All sources", "References": z1.reference.map(SUB) + " only", "Method": n_, "Laboratories": z1.n_labs, "MAE": z1["MAE_" + c_], "Analysis": "Each substrate as the only reference"}) for c_, n_ in [("none", "No correction"), ("raw", "In-house references, raw mean offset"), ("shrunken", "In-house references, shrunken offset")]]).sort_values(["References", "Method"])
x2 = x2.assign(training=x2.training.map(TRN), method=x2.method.map({"Shared, other substrates": "Shared correction from the other substrates", "Shared, same reference substrates": "Shared correction from the same references", "Shared, all substrates": "Shared correction including the predicted substrate"}).fillna(x2.method), Analysis="Correction").rename(columns={"training": "Training records", "design": "References", "method": "Method", "n_labs": "Laboratories", "d_none": "Change in MAE", "lo_none": "Lower 95%", "hi_none": "Upper 95%",
     "d_own": "Change against in-house references, shrunken offset", "lo_own": "Lower 95% (in-house)", "hi_own": "Upper 95% (in-house)", "share_labs_improved": "Share of laboratories improved"})
x2["References"] = x2.References.replace({"cellulose": "Cellulose", "random k=1": "One random", "random k=2": "Two random"})
x3 = rd("21_external_anchoring.csv", keep_default_na=False); x3 = x3[x3.grouping == "lab_id"]; x3 = pd.DataFrame({"Analysis": "Starting from the median of other laboratories", "References": x3.design.replace({"cellulose k=1": "Cellulose", "random k=1": "One random", "random k=2": "Two random", "random k=3": "Three random"}), "Method": x3.method.map({"None": "No correction", "Naive offset": "In-house references, raw mean offset", "EB shrinkage": "In-house references, shrunken offset"}), "Laboratories": x3.n_groups, "MAE": x3.MAE.astype(float)})
first = lambda d: d[["Analysis"] + [z for z in d.columns if z != "Analysis"]]
T["S17"] = ("Predicted and measured BMP in the inter-laboratory study", first(x1).drop(columns="Analysis").round(1), "BMP in mL CH4 g-1 VS. Average of three: mean of the three learners.")
T["S18"] = ("Corrections tested in the inter-laboratory study", first(pd.concat([x2, x3, z1])).round(3), "MAE in mL CH4 g-1 VS. Intervals from 5,000 resamples of laboratories.")

v1 = rd("24_vif_imputed.csv"); v1.columns = ["Variable", "VIF", "Reporting rate"]; v2 = rd("24_vif_blocks.csv"); sp = rd("24_spearman_pairs.csv").head(20)
v1["Variable"] = v1.Variable.map(vn)
T["S22"] = ("Collinearity of the reported variables", pd.concat([v1.assign(Analysis="VIF after median imputation"), pd.DataFrame({"Analysis": "VIF, complete records within " + v2.block.str.lower().replace("protocol", "test condition") + " variables", "Variable": v2.descriptor.map(vn), "VIF": v2.VIF, "Records": v2.n_complete, "Sources": v2.n_sources}),
             pd.DataFrame({"Analysis": "Strongest rank correlations", "Variable": sp.var1.map(vn) + " and " + sp.var2.map(vn), "Records": sp.n_pairs, "Spearman rho": sp.spearman})])[["Analysis", "Variable", "Reporting rate", "Records", "Sources", "VIF", "Spearman rho"]].round(3), "VIF: variance inflation factor.")

s1 = rd("27_same_name.csv").iloc[0]; s2 = rd("27_same_name_means.csv"); s2 = s2.sort_values(["name", "g"]); T["S11"] = ("Substrates with the same name in several sources", pd.DataFrame({"Substrate": s2.name.str.capitalize(), "Source identifier in the dataset": s2.g, "Records": s2.n, "Geometric mean BMP": np.exp(s2.m).round(0)}), f"Untreated single substrates, BMP in mL CH4 g-1 VS. Standard deviation of the source means around the mean of each name: {s1.sd_between_source_means_ln:.2f} ln units [{s1.lo:.2f}, {s1.hi:.2f}], a relative standard deviation of {s1.relative_sd_pct:.0f}%. {(s2.n == 1).sum()} of the {len(s2)} means rest on a single record and therefore include the scatter within sources.")

lab_ = lambda z: re.sub(r"(?<!^)Average of three", "three-model average", z).replace("Average of three", "Three-model average").replace("average of three", "three-model average").replace("l2_regularization", "L2 regularisation").replace("l2_leaf_reg", "L2 regularisation of leaves") if isinstance(z, str) else z
T = {k: (a_, b_.apply(lambda c_: c_.map(lab_) if c_.dtype == object else c_).rename(columns=lab_), lab_(n_)) for k, (a_, b_, n_) in T.items()}
T = dict(sorted(T.items(), key=lambda z: int(z[0][1:])))
T = dict(sorted(T.items(), key=lambda z: int(z[0][1:])))
for f in OUT.glob("Table_S*.csv"):
    f.unlink()
F = "Times New Roman"; thick, thin = Side(style="medium"), Side(style="thin")
with pd.ExcelWriter(OUT / "Supplementary_Tables.xlsx", engine="openpyxl") as xw:
    pd.DataFrame([{"Table": f"Table {k}", "Title": t[0]} for k, t in T.items()]).to_excel(xw, sheet_name="Contents", index=False)
    ws = xw.sheets["Contents"]; ws.column_dimensions["A"].width = 14; ws.column_dimensions["B"].width = 72
    for r in ws.iter_rows():
        for cell in r:
            cell.font = Font(name=F, size=11, bold=cell.row == 1)
    for k, (title, d, note) in T.items():
        d = d.reset_index(drop=True); d.to_csv(OUT / f"Table_{k}.csv", index=False, encoding="utf-8-sig")
        d.to_excel(xw, sheet_name=f"Table {k}", index=False, startrow=1); ws = xw.sheets[f"Table {k}"]; ws.cell(1, 1, f"Table {k}. {title}")
        last = ws.max_row; nc = d.shape[1]
        for r in ws.iter_rows():
            for cell in r:
                cell.font = Font(name=F, size=11, bold=cell.row <= 2); cell.border = Border()
                cell.alignment = Alignment(vertical="top", wrap_text=cell.row == 2 or (isinstance(cell.value, str) and len(cell.value) > 60 and cell.row > 2), horizontal="left" if isinstance(cell.value, str) else "right")
        ws.cell(1, 1).alignment = Alignment(wrap_text=False)
        for cx in range(1, nc + 1):
            ws.cell(2, cx).border = Border(top=thick, bottom=thin); ws.cell(last, cx).border = Border(bottom=thick)
            w_ = max([len(str(z)) for z in d.iloc[:, cx - 1].dropna().astype(str)[:80]] + [min(len(str(d.columns[cx - 1])), 16)])
            ws.column_dimensions[ws.cell(2, cx).column_letter].width = min(max(11, w_ + 2), 64)
        if note:
            ws.cell(last + 1, 1, "Note: " + note).font = Font(name=F, size=10)
        ws.freeze_panes = "B3"
print("written", len(T), "tables:", ", ".join(T))
