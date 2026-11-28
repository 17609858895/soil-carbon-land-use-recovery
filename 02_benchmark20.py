# -*- coding: utf-8 -*-
"""Step 2. 22-learner benchmark on lnRR under random / study-grouped / spatial-block 5-fold CV.
Out-of-fold predictions are stored so that stacking and later comparisons reuse identical folds.
dS (t/ha) is evaluated by back-transforming: dS_hat = S0 * (exp(lnRR_hat) - 1)."""
import numpy as np, pandas as pd, sys, io, time, warnings, argparse, os
warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
from sklearn.model_selection import KFold, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PowerTransformer, SplineTransformer
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, BayesianRidge, HuberRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor, BaggingRegressor, AdaBoostRegressor,
                              GradientBoostingRegressor, HistGradientBoostingRegressor)
from sklearn.neural_network import MLPRegressor
import xgboost as xgb, lightgbm as lgb, catboost as cb
from common import load, design_matrix, metrics
ap = argparse.ArgumentParser(); ap.add_argument("--scheme", default="group"); ap.add_argument("--jobs", type=int, default=8)
ap.add_argument("--only", default=""); a = ap.parse_args(); NJ = a.jobs

d = load(); X = design_matrix(d); y = d["lnRR"].values
def folds(scheme, seed=0):
    if scheme == "random": return list(KFold(5, shuffle=True, random_state=seed).split(X))
    g = d["ID"].values if scheme == "group" else d["block"].values
    rng = np.random.RandomState(seed); u = np.unique(g); perm = dict(zip(u, rng.permutation(len(u))))
    return list(GroupKFold(5).split(X, y, groups=np.array([perm[v] for v in g])))
def lin(est, pt=True):  # preprocessing for non-tree learners (fitted inside each training fold)
    steps = [SimpleImputer(strategy="median")] + ([PowerTransformer()] if pt else [StandardScaler()]) + [est]
    return make_pipeline(*steps)
def tree(est): return make_pipeline(SimpleImputer(strategy="median"), est)
M = {
 "OLS": lambda: lin(Ridge(1e-6)),   # numerically stabilised OLS (one-hot blocks are collinear)
 "Ridge": lambda: lin(Ridge(10.0)),
 "Lasso": lambda: lin(Lasso(0.005)),
 "ElasticNet": lambda: lin(ElasticNet(0.01, l1_ratio=0.5)),
 "BayesRidge": lambda: lin(BayesianRidge()),
 "Huber": lambda: lin(HuberRegressor(alpha=1.0, max_iter=500)),
 "PLS": lambda: lin(PLSRegression(8)),
 "GAM-spline": lambda: make_pipeline(SimpleImputer(strategy="median"), PowerTransformer(), SplineTransformer(n_knots=6, degree=3), Ridge(5.0)),
 "kNN": lambda: lin(KNeighborsRegressor(15, weights="distance", n_jobs=NJ)),
 "SVR": lambda: lin(SVR(C=1.0, epsilon=0.05, gamma="scale")),
 "KernelRidge": lambda: make_pipeline(SimpleImputer(strategy="median"), PowerTransformer(), Nystroem(gamma=0.02, n_components=400, random_state=0), Ridge(1.0)),
 "MLP": lambda: lin(MLPRegressor((128, 64), alpha=1e-2, learning_rate_init=2e-3, early_stopping=True, max_iter=400, random_state=0)),
 "DecisionTree": lambda: tree(DecisionTreeRegressor(max_depth=8, min_samples_leaf=20, random_state=0)),
 "Bagging": lambda: tree(BaggingRegressor(DecisionTreeRegressor(min_samples_leaf=5), n_estimators=200, max_samples=0.7, n_jobs=NJ, random_state=0)),
 "RandomForest": lambda: tree(RandomForestRegressor(400, min_samples_leaf=3, max_features=0.4, n_jobs=NJ, random_state=0)),
 "ExtraTrees": lambda: tree(ExtraTreesRegressor(400, min_samples_leaf=3, max_features=0.5, n_jobs=NJ, random_state=0)),
 "AdaBoost": lambda: tree(AdaBoostRegressor(DecisionTreeRegressor(max_depth=6), n_estimators=150, learning_rate=0.3, random_state=0)),
 "GBR": lambda: tree(GradientBoostingRegressor(n_estimators=400, max_depth=4, learning_rate=0.04, subsample=0.7, min_samples_leaf=10, loss="huber", random_state=0)),
 "HistGB": lambda: HistGradientBoostingRegressor(max_iter=500, learning_rate=0.04, max_leaf_nodes=24, min_samples_leaf=20, l2_regularization=1.0, random_state=0),
 "XGBoost": lambda: xgb.XGBRegressor(n_estimators=600, max_depth=5, learning_rate=0.03, subsample=0.7, colsample_bytree=0.6, min_child_weight=5, reg_lambda=2.0, n_jobs=NJ, random_state=0),
 "LightGBM": lambda: lgb.LGBMRegressor(n_estimators=600, num_leaves=24, learning_rate=0.03, subsample=0.7, subsample_freq=1, colsample_bytree=0.6, min_child_samples=20, reg_lambda=2.0, n_jobs=NJ, random_state=0, verbose=-1),
 "CatBoost": lambda: cb.CatBoostRegressor(iterations=800, depth=6, learning_rate=0.04, l2_leaf_reg=5, thread_count=NJ, random_seed=0, verbose=0),
}
if a.only: M = {k: v for k, v in M.items() if k in a.only.split(",")}
F = folds(a.scheme); out = f"../results/02_oof_{a.scheme}.csv"
oof = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame({"FID": d.FID, "ID": d.ID, "fold": -1, "y": y})
for k, (tr, te) in enumerate(F): oof.loc[te, "fold"] = k
rows = []
for name, mk in M.items():
    t0 = time.time(); p = np.zeros(len(y)); ptr = []
    for tr, te in F:
        m = mk().fit(X.iloc[tr], y[tr]); p[te] = np.ravel(m.predict(X.iloc[te])); ptr.append(metrics(y[tr], np.ravel(m.predict(X.iloc[tr])))["R2"])
    oof[name] = p; mt = metrics(y, p); f = [metrics(y[te], p[te])["R2"] for _, te in F]
    ds = metrics(d.dS.values, d.S0.values * (np.exp(p) - 1))
    rows.append(dict(model=name, scheme=a.scheme, R2=mt["R2"], RMSE=mt["RMSE"], MAE=mt["MAE"], CCC=mt["CCC"], R2_fold_min=min(f), R2_fold_sd=np.std(f),
                     R2_train=np.mean(ptr), gap=np.mean(ptr) - mt["R2"], R2_dS=ds["R2"], RMSE_dS=ds["RMSE"], sec=time.time() - t0))
    print("%-13s %s  R2=%.3f RMSE=%.3f CCC=%.3f  foldmin=%.3f train=%.3f | dS R2=%.3f RMSE=%.2f  (%.0fs)" % (name, a.scheme, mt["R2"], mt["RMSE"], mt["CCC"], min(f), np.mean(ptr), ds["R2"], ds["RMSE"], time.time() - t0))
    oof.to_csv(out, index=False)
res = pd.DataFrame(rows); mf = f"../results/02_metrics_{a.scheme}.csv"
if os.path.exists(mf) and a.only: res = pd.concat([pd.read_csv(mf).query("model not in @res.model"), res])
res.to_csv(mf, index=False)
