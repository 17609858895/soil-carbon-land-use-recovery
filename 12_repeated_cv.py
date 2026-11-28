# -*- coding: utf-8 -*-
"""Step 12. Repeated study-grouped 5-fold CV (one repeat per --seed) with the extended pre-conversion features
and study-balanced weights for every learner. Stores out-of-fold predictions, structured parameters and the
prediction each learner makes at t -> 0 (origin consistency). Aggregation is done by 14_aggregate.py."""
import numpy as np, pandas as pd, sys, io, warnings, time, argparse, os
warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
import lightgbm as lgb, catboost as cb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import PowerTransformer
from scipy.optimize import least_squares
from common import load, design_matrix_ext, metrics, make_folds
from kin import KinNet
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
os.makedirs("../results/12_rep", exist_ok=True)

d = load(); y = d.lnRR.values; t = d.Time.values; gid = d.ID.values
X = design_matrix_ext(d); Xs = X.drop(columns=["Time"]); luc = d.LUC.astype("category").cat.codes.values
F = make_folds(d, "group", seed=a.seed); n = len(y)
LG = dict(n_estimators=600, num_leaves=24, learning_rate=0.03, subsample=0.7, subsample_freq=1, colsample_bytree=0.6,
          min_child_samples=20, reg_lambda=2.0, n_jobs=2, random_state=a.seed, verbose=-1)
PRED = ["TransMean", "CRF", "Ridge", "RF", "LGBM", "CatBoost", "TM_free", "TM_kluc", "TM_exp", "TM_weib"]
ORIG = ["Ridge", "RF", "LGBM", "CatBoost", "TM_free"]
P = {k: np.zeros(n) for k in PRED}; O = {k: np.zeros(n) for k in ORIG}
PAR = {k: np.full(n, np.nan) for k in ["A_exp", "k_exp", "A_weib", "k_weib", "b_weib", "sd_exp", "sd_weib"]}
fold = np.zeros(n, int)

def crf_fit(tt, yy):
    f = lambda p: p[0] * (1 - np.exp(-np.exp(p[1]) * tt)) - yy
    best = None
    for k0 in [np.log(0.02), np.log(0.1)]:
        r = least_squares(f, [np.sign(np.mean(yy)) * 0.5, k0], loss="soft_l1", f_scale=0.5, bounds=([-3, np.log(1 / 400)], [3, 0.0]))
        if best is None or r.cost < best.cost: best = r
    return best.x

for fi, (tr, te) in enumerate(F):
    t0 = time.time(); fold[te] = fi; gm = y[tr].mean()
    w = 1 / np.sqrt(pd.Series(gid[tr]).map(pd.Series(gid[tr]).value_counts()).values); w = w / w.mean()
    X0 = X.iloc[te].copy(); X0["Time"] = 0.01; t0v = np.full(len(te), 0.01)
    for l in np.unique(luc[te]):
        a_, b_ = tr[luc[tr] == l], te[luc[te] == l]
        P["TransMean"][b_] = y[a_].mean() if len(a_) else gm
        if len(a_) >= 30:
            p = crf_fit(t[a_], y[a_]); P["CRF"][b_] = p[0] * (1 - np.exp(-np.exp(p[1]) * t[b_]))
        else: P["CRF"][b_] = y[a_].mean() if len(a_) else gm
    imp = SimpleImputer(strategy="median").fit(X.iloc[tr]); pt = PowerTransformer().fit(imp.transform(X.iloc[tr]))
    Z = lambda q: pt.transform(imp.transform(q))
    m = Ridge(10.0).fit(Z(X.iloc[tr]), y[tr], sample_weight=w); P["Ridge"][te] = m.predict(Z(X.iloc[te])); O["Ridge"][te] = m.predict(Z(X0))
    m = RandomForestRegressor(400, min_samples_leaf=3, max_features=0.4, n_jobs=2, random_state=a.seed).fit(imp.transform(X.iloc[tr]), y[tr], sample_weight=w)
    P["RF"][te] = m.predict(imp.transform(X.iloc[te])); O["RF"][te] = m.predict(imp.transform(X0))
    m = lgb.LGBMRegressor(**LG).fit(X.iloc[tr], y[tr], sample_weight=w); P["LGBM"][te] = m.predict(X.iloc[te]); O["LGBM"][te] = m.predict(X0)
    m = cb.CatBoostRegressor(iterations=800, depth=6, learning_rate=0.04, l2_leaf_reg=5, thread_count=2, random_seed=a.seed, verbose=0).fit(X.iloc[tr], y[tr], sample_weight=w)
    P["CatBoost"][te] = m.predict(X.iloc[te]); O["CatBoost"][te] = m.predict(X0)
    for mode in ["free", "kluc", "exp", "weib"]:
        m = KinNet(mode=mode, n_ens=3, seed=a.seed * 10 + fi).fit(Xs.iloc[tr], t[tr], y[tr], gid[tr], luc[tr], sample_weight=w)
        if mode == "free":
            P["TM_free"][te] = m.predict(Xs.iloc[te], t[te], luc[te]); O["TM_free"][te] = m.predict(Xs.iloc[te], t0v, luc[te])
        else:
            mu, A, k, b, sd = m.predict(Xs.iloc[te], t[te], luc[te], parts=True); P["TM_" + mode][te] = mu
            if mode in ("exp", "weib"):
                PAR["A_" + mode][te] = A; PAR["k_" + mode][te] = k; PAR["sd_" + mode][te] = sd
                if mode == "weib": PAR["b_weib"][te] = b
    print("seed %d fold %d (%.0fs): " % (a.seed, fi, time.time() - t0) + "  ".join("%s=%.3f" % (k, metrics(y[te], v[te])["R2"]) for k, v in P.items()))
o = pd.DataFrame({"FID": d.FID, "fold": fold, "y": y, **P, **{"o_" + k: v for k, v in O.items()}, **PAR})
o.to_csv("../results/12_rep/oof_seed%d.csv" % a.seed, index=False)
print("seed %d pooled: " % a.seed + "  ".join("%s=%.3f" % (k, metrics(y, v)["R2"]) for k, v in P.items()))
