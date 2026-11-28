# -*- coding: utf-8 -*-
"""Step 15. Predictability budget, performance boundaries, few-shot anchoring and conformal intervals.
All model predictions are out-of-study (step 10, seed-0 study-grouped folds).
  A  nested variance components (study / site within study / within site) of lnRR and of out-of-study residuals
  B  reported sampling variance of lnRR (records with measured SDs)                      -> noise floor
  C  skill by depth class x time class
  D  anchoring with k = 0..3 revealed records on identical targets (time and depth scenarios), grid vs
     variance-component shrinkage, and study-level leave-one-out anchoring over all records
  E  90 % conformal intervals: random-split calibration vs study-grouped vs anchored"""
import numpy as np, pandas as pd, sys, io, warnings, json
warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
from common import load, make_folds
pd.set_option("display.width", 250)
d = load().reset_index(drop=True); o = pd.read_csv("../results/10_oof_ext_group.csv"); assert (o.FID.values == d.FID.values).all()
y = d.lnRR.values; F = make_folds(d, "group"); fold = np.zeros(len(d), int)
for k, (_, te) in enumerate(F): fold[te] = k
M = {"Blend": [c for c in o.columns if c.startswith("Blend")][0], "TM-Net": "TM-Net-ext-SW", "CatBoost": "CatBoost-ext-SW", "LightGBM": "LGBM-ext-SW"}
P = {k: o[v].values for k, v in M.items()}
def r2(a, b): a, b = np.asarray(a, float), np.asarray(b, float); return 1 - np.sum((a - b) ** 2) / np.sum((a - a.mean()) ** 2)
def rmse(a, b): return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
OUT = {}

# ---------------- A. nested variance components (ANOVA estimators, unbalanced two-stage nesting) ----------------
d["site"] = d.ID.astype(str) + "_" + d.Lat.round(3).astype(str) + "_" + d.Lon.round(3).astype(str)
def nested_vc(v, A, B):
    df = pd.DataFrame({"v": v, "A": A, "B": B}); N = len(df); a = df.A.nunique(); b = df.B.nunique(); gm = df.v.mean()
    mA = df.groupby("A").v.transform("mean"); mB = df.groupby("B").v.transform("mean")
    SSA = ((mA - gm) ** 2).sum(); SSB = ((mB - mA) ** 2).sum(); SSE = ((df.v - mB) ** 2).sum()
    MSA, MSB, MSE = SSA / (a - 1), SSB / (b - a), SSE / (N - b)
    ni = df.groupby("A").size(); nij = df.groupby(["A", "B"]).size(); s_i = (nij ** 2).groupby(level=0).sum() / ni
    k1 = (N - s_i.sum()) / (b - a); k2 = (s_i.sum() - (nij ** 2).sum() / N) / (a - 1); k3 = (N - (ni ** 2).sum() / N) / (a - 1)
    sB = max((MSB - MSE) / k1, 0); sA = max((MSA - MSE - k2 * sB) / k3, 0)
    return dict(study=sA, site=sB, within=MSE, total=float(np.var(v, ddof=1)))
vy = nested_vc(y, d.ID.values, d.site.values); vr = nested_vc(y - P["Blend"], d.ID.values, d.site.values)
R2b = r2(y, P["Blend"]); s = vr["study"] + vr["site"] + vr["within"]
budget = dict(transferable=R2b, study=(1 - R2b) * vr["study"] / s, site=(1 - R2b) * vr["site"] / s, within=(1 - R2b) * vr["within"] / s)
print("A. variance components of lnRR:", {k: round(v, 4) for k, v in vy.items()}); print("   of out-of-study residuals:", {k: round(v, 4) for k, v in vr.items()})
print("   predictability budget (shares of total variance):", {k: round(v, 3) for k, v in budget.items()}, "| transferable + study = %.3f" % (budget["transferable"] + budget["study"]))
OUT["vc_lnRR"] = vy; OUT["vc_resid"] = vr; OUT["budget"] = budget

# ---------------- B. noise floor ----------------
m = d[(d.src_SD0 == "Measured") & (d.src_SD1 == "Measured") & (d.nrep >= 2) & (d.SD0 > 0) & (d.SD1 > 0)]
v = ((m.SD1 / m.S1) ** 2 + (m.SD0 / m.S0) ** 2) / m.nrep; vw = np.minimum(v, v.quantile(0.95))
OUT["noise"] = dict(n=int(len(m)), studies=int(m.ID.nunique()), median_v=float(v.median()), winsor95_mean_v=float(vw.mean()), var_lnRR_subset=float(m.lnRR.var()),
                    share_median=float(v.median() / m.lnRR.var()), share_winsor=float(vw.mean() / m.lnRR.var()))
print("B. sampling variance (measured SDs): n=%d, median %.4f, winsorised mean %.4f -> %.1f-%.1f %% of the variance of lnRR" % (len(m), v.median(), vw.mean(), 100 * OUT["noise"]["share_median"], 100 * OUT["noise"]["share_winsor"]))

# ---------------- C. skill by depth x time ----------------
dc = pd.cut(d.MidDepth, [0, 10, 20, 30, 60, 1000], labels=["0-10", "10-20", "20-30", "30-60", ">60"], right=True)
tc = pd.cut(d.Time, [0, 5, 10, 20, 40, 1000], labels=["<=5", "5-10", "10-20", "20-40", ">40"])
rows = []
for a_ in dc.cat.categories:
    for b_ in tc.cat.categories:
        s_ = ((dc == a_) & (tc == b_)).values
        if s_.sum() >= 40: rows.append(dict(depth=a_, time=b_, n=int(s_.sum()), studies=int(d.ID[s_].nunique()), R2=r2(y[s_], P["Blend"][s_]), RMSE=rmse(y[s_], P["Blend"][s_]),
                                            skill_vs_nochange=1 - np.mean((y[s_] - P["Blend"][s_]) ** 2) / np.mean(y[s_] ** 2)))
G = pd.DataFrame(rows); G.to_csv("../results/15_skill_depth_time.csv", index=False); print("C. skill grid\n", G.pivot(index="depth", columns="time", values="R2").round(2).to_string())
for nm, cls in [("depth", dc), ("time", tc)]:
    print("   by %s:" % nm, {str(c): round(r2(y[(cls == c).values], P["Blend"][(cls == c).values]), 3) for c in cls.cat.categories})

# ---------------- D. few-shot anchoring ----------------
def anova_lambda(res, grp, k=1):
    df = pd.DataFrame({"r": res, "g": grp}); n = df.groupby("g").size(); df = df[df.g.map(n) >= 2]; n = df.groupby("g").size()
    if len(n) < 5: return 0.5
    N, a = len(df), len(n); mg = df.groupby("g").r.transform("mean"); MSE = ((df.r - mg) ** 2).sum() / (N - a); MSB = ((mg - df.r.mean()) ** 2).sum() / (a - 1)
    n0 = (N - (n ** 2).sum() / N) / (a - 1); sb = max((MSB - MSE) / n0, 0); return sb / (sb + MSE / k) if sb + MSE > 0 else 0.0
def few_shot(key, sort_col, kmax, min_len, name, extra_ok=None):
    T = d.assign(fold=fold, y=y, **{"p_" + k: v for k, v in P.items()}).sort_values(key + [sort_col])
    T["g"] = T.groupby(key, sort=False).ngroup(); T["pos"] = T.groupby("g").cumcount(); T["len"] = T.groupby("g").pos.transform("size")
    if extra_ok is not None: T = extra_ok(T)
    S = T[T.len >= min_len]; tgt = S[S.pos >= kmax]; res = []
    print("D. %s: %d trajectories with >= %d records, %d common targets, %d studies" % (name, S.g.nunique(), min_len, len(tgt), tgt.ID.nunique()))
    for mname in P:
        for k in range(0, kmax + 1):
            if k == 0:
                res.append(dict(scenario=name, model=mname, k=0, rule="none", R2=r2(tgt.y, tgt["p_" + mname]), RMSE=rmse(tgt.y, tgt["p_" + mname]), lam=0.0)); continue
            anc = S[S.pos < k].assign(r=lambda q: q.y - q["p_" + mname]).groupby("g").agg(off=("r", "mean"), ya=("y", "mean")); tt = tgt.join(anc, on="g")
            for rule in ["grid", "variance components"]:
                pa = np.zeros(len(tt)); lams = []
                for f in range(5):
                    tr, te = (tt.fold != f).values, (tt.fold == f).values
                    if rule == "grid":
                        grid = np.linspace(0, 1, 41); lam = grid[int(np.argmin([np.mean((tt.y[tr] - tt["p_" + mname][tr] - l * tt.off[tr]) ** 2) for l in grid]))]
                    else:
                        tro = T[T.fold != f]; lam = anova_lambda((tro.y - tro["p_" + mname]).values, tro.g.values, k)
                    lams.append(lam); pa[te] = tt["p_" + mname][te] + lam * tt.off[te]
                res.append(dict(scenario=name, model=mname, k=k, rule=rule, R2=r2(tt.y, pa), RMSE=rmse(tt.y, pa), lam=float(np.mean(lams)), lam_sd=float(np.std(lams))))
                if mname == "Blend" and rule == "grid": tgt = tgt.assign(**{"anch%d" % k: pa, "off%d" % k: tt.off.values, "lam%d" % k: np.array(lams)[tt.fold.values]})
            if mname == "Blend": res.append(dict(scenario=name, model="Carry the measured value", k=k, rule="persistence", R2=r2(tt.y, tt.ya), RMSE=rmse(tt.y, tt.ya), lam=np.nan))
    return pd.DataFrame(res), tgt
KT = ["ID", "Lat", "Lon", "Upper", "Lower", "LUC"]; KD = ["ID", "Lat", "Lon", "LUC", "Time"]
RT, TT = few_shot(KT, "Time", 3, 4, "time")
def distinct_time(T): return T
RD, TD = few_shot(KD, "Upper", 2, 3, "depth")
RA = pd.concat([RT, RD]); RA.to_csv("../results/15_fewshot_metrics.csv", index=False)
print(RA[RA.model.isin(["Blend", "Carry the measured value"])].round(3).to_string(index=False))
TT.to_csv("../results/15_fewshot_targets_time.csv", index=False); TD.to_csv("../results/15_fewshot_targets_depth.csv", index=False)
# study-level leave-one-out anchoring over all records: what knowing the rest of the study is worth
res = y - P["Blend"]; df = pd.DataFrame({"r": res, "g": d.ID.values, "fold": fold}); n = df.groupby("g").r.transform("size"); ssum = df.groupby("g").r.transform("sum")
loo = np.where(n > 1, (ssum - df.r) / np.maximum(n - 1, 1), 0.0); pa = np.zeros(len(y)); rng = np.random.RandomState(0)
one = np.zeros(len(y))
for g_, ii in df.groupby("g").indices.items():
    if len(ii) > 1:
        for i in ii: one[i] = res[rng.choice(ii[ii != i])]
pa1 = np.zeros(len(y))
for f in range(5):
    tr, te = fold != f, fold == f; grid = np.linspace(0, 1, 41)
    l_all = grid[int(np.argmin([np.mean((res[tr] - l * loo[tr]) ** 2) for l in grid]))]; l_one = grid[int(np.argmin([np.mean((res[tr] - l * one[tr]) ** 2) for l in grid]))]
    pa[te] = P["Blend"][te] + l_all * loo[te]; pa1[te] = P["Blend"][te] + l_one * one[te]
OUT["study_anchor"] = dict(R2_unanchored=r2(y, P["Blend"]), R2_rest_of_study=r2(y, pa), R2_one_random_record=r2(y, pa1), share_multi=float(np.mean(n > 1)))
print("   study-level anchoring over all records: un-anchored %.3f | one random record of the study %.3f | all other records of the study %.3f" % (r2(y, P["Blend"]), r2(y, pa1), r2(y, pa)))

# ---------------- E. conformal intervals (90 %) ----------------
rows = []
def cc(resid, f, name, n_targets=None):
    cov, wid = [], []
    for k in range(5):
        q = np.quantile(np.abs(resid[f != k]), 0.9); cov.append(np.mean(np.abs(resid[f == k]) <= q)); wid.append(2 * q)
    rows.append(dict(method=name, coverage=float(np.mean(cov)), cov_min=float(np.min(cov)), cov_max=float(np.max(cov)), width=float(np.mean(wid)), n=len(resid)))
og, orr = pd.read_csv("../results/02_oof_group.csv"), pd.read_csv("../results/02_oof_random.csv")
for mdl in ["LightGBM", "CatBoost", "RandomForest"]:
    if mdl in orr.columns and mdl in og.columns:
        q = np.quantile(np.abs(orr.y - orr[mdl]), 0.9); e = np.abs(og.y - og[mdl]).values
        rows.append(dict(method="Random-split calibration (%s)" % mdl, coverage=float(np.mean(e <= q)), cov_min=float(min(np.mean(e[fold == k] <= q) for k in range(5))),
                         cov_max=float(max(np.mean(e[fold == k] <= q) for k in range(5))), width=float(2 * q), n=len(e)))
cc(y - P["Blend"], fold, "Study-grouped (all records)")
cc((TT.y - TT.p_Blend).values, TT.fold.values, "Study-grouped (time targets)"); cc((TT.y - TT.anch1).values, TT.fold.values, "Anchored, 1 record (time targets)"); cc((TT.y - TT.anch3).values, TT.fold.values, "Anchored, 3 records (time targets)")
cc((TD.y - TD.p_Blend).values, TD.fold.values, "Study-grouped (depth targets)"); cc((TD.y - TD.anch1).values, TD.fold.values, "Anchored, 1 layer (depth targets)"); cc((TD.y - TD.anch2).values, TD.fold.values, "Anchored, 2 layers (depth targets)")
C = pd.DataFrame(rows); C.to_csv("../results/15_conformal.csv", index=False); print("E. conformal\n", C.round(3).to_string(index=False))
json.dump(OUT, open("../results/15_budget.json", "w"), indent=1)
