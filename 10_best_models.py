# -*- coding: utf-8 -*-
"""Step 10. Best-effort models under study-grouped CV with the extended pre-conversion feature set:
study-balanced weighting (1/sqrt(n_study)), structured tempo-magnitude learner, and their blend.
Also the classical baseline: per-transition first-order carbon response function fitted by least squares
(no covariates), i.e. the Poeplau-type CRF."""
import numpy as np, pandas as pd, sys, io, warnings, time
warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
import lightgbm as lgb, catboost as cb
from scipy.optimize import least_squares, nnls
from common import load, design_matrix_ext, metrics, make_folds
from kin import KinNet

d = load(); y = d.lnRR.values; t = d.Time.values; gid = d.ID.values
X = design_matrix_ext(d); Xs = X.drop(columns=["Time"]); luc = d.LUC.astype("category").cat.codes.values
F = make_folds(d, "group")
LG = dict(n_estimators=600, num_leaves=24, learning_rate=0.03, subsample=0.7, subsample_freq=1, colsample_bytree=0.6, min_child_samples=20, reg_lambda=2.0, n_jobs=2, random_state=0, verbose=-1)
names = ["CRF-NLS (per transition)", "LGBM-ext", "LGBM-ext-SW", "CatBoost-ext-SW", "TM-Net-ext", "TM-Net-ext-SW"]
P = {k: np.zeros(len(y)) for k in names}; PAR = {k: np.full(len(y), np.nan) for k in ["A", "k", "beta"]}

def crf_fit(tt, yy):
    f = lambda p: p[0] * (1 - np.exp(-np.exp(p[1]) * tt)) - yy
    best = None
    for k0 in [np.log(0.02), np.log(0.1)]:
        r = least_squares(f, [np.sign(np.mean(yy)) * 0.5, k0], loss="soft_l1", f_scale=0.5, bounds=([-3, np.log(1 / 400)], [3, 0.0]))
        if best is None or r.cost < best.cost: best = r
    return best.x

for fi, (tr, te) in enumerate(F):
    t0 = time.time()
    gm = y[tr].mean()
    for l in np.unique(luc[te]):
        a, b = tr[luc[tr] == l], te[luc[te] == l]
        if len(a) >= 30:
            p = crf_fit(t[a], y[a]); P[names[0]][b] = p[0] * (1 - np.exp(-np.exp(p[1]) * t[b]))
        else: P[names[0]][b] = y[a].mean() if len(a) else gm
    w = 1 / np.sqrt(pd.Series(gid[tr]).map(pd.Series(gid[tr]).value_counts()).values); w = w / w.mean()
    P["LGBM-ext"][te] = lgb.LGBMRegressor(**LG).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    P["LGBM-ext-SW"][te] = lgb.LGBMRegressor(**LG).fit(X.iloc[tr], y[tr], sample_weight=w).predict(X.iloc[te])
    P["CatBoost-ext-SW"][te] = cb.CatBoostRegressor(iterations=800, depth=6, learning_rate=0.04, l2_leaf_reg=5, thread_count=2, random_seed=0, verbose=0).fit(X.iloc[tr], y[tr], sample_weight=w).predict(X.iloc[te])
    P["TM-Net-ext"][te] = KinNet(mode="weib", n_ens=3).fit(Xs.iloc[tr], t[tr], y[tr], gid[tr], luc[tr]).predict(Xs.iloc[te], t[te], luc[te])
    m = KinNet(mode="weib", n_ens=3).fit(Xs.iloc[tr], t[tr], y[tr], gid[tr], luc[tr], sample_weight=w)
    P["TM-Net-ext-SW"][te], PAR["A"][te], PAR["k"][te], PAR["beta"][te], _ = m.predict(Xs.iloc[te], t[te], luc[te], parts=True)
    print("fold %d (%.0fs): " % (fi, time.time() - t0) + "  ".join("%s=%.3f" % (k.split(" ")[0], metrics(y[te], v[te])["R2"]) for k, v in P.items()))
P["Blend(TM-Net-SW + CatBoost-SW)"] = 0.5 * (P["TM-Net-ext-SW"] + P["CatBoost-ext-SW"])
Z = np.column_stack([P[k] for k in names[1:]]); ps = np.zeros(len(y))
for tr, te in F:
    wn, _ = nnls(Z[tr], y[tr]); ps[te] = Z[te] @ wn
P["Stack-NNLS(ext)"] = ps
lnS0, lnS1 = np.log(d.S0.values), np.log(d.S1.values); rows = []
from sklearn.metrics import roc_auc_score
for k, p in P.items():
    mt = metrics(y, p); ds = metrics(d.dS.values, d.S0.values * (np.exp(p) - 1)); f = [metrics(y[te], p[te])["R2"] for _, te in F]
    rows.append(dict(model=k, R2_lnRR=mt["R2"], RMSE=mt["RMSE"], CCC=mt["CCC"], fold_min=min(f), fold_sd=np.std(f), R2_dS=ds["R2"], RMSE_dS=ds["RMSE"],
                     R2_lnS1=metrics(lnS1, lnS0 + p)["R2"], R2_S1=metrics(d.S1.values, d.S0.values * np.exp(p))["R2"], AUC_dir=roc_auc_score(y > 0, p)))
r = pd.DataFrame(rows); print(r.round(3).to_string(index=False)); r.to_csv("../results/10_best_models_group.csv", index=False)
o = pd.DataFrame({"FID": d.FID, "y": y, **P, **{"TM_" + k: v for k, v in PAR.items()}}); o.to_csv("../results/10_oof_ext_group.csv", index=False)
