# -*- coding: utf-8 -*-
"""Step 6. Survival-ML test: time for SOC stock to cross a +/-20 % milestone, as INTERVAL-CENSORED data.
Unit = trajectory (study x coordinates x depth layer x transition). A single-age record gives current-status
information: milestone reached -> T in (0, t]; not reached -> T in (t, inf). A chronosequence with several ages
gives (last age without, first age with] or right-censoring at its last age.
Learners, study-grouped 5-fold CV:
  KM-type   : Turnbull-free baseline = pooled Weibull without covariates (per transition)
  WeibullAFT: linear interval-censored Weibull AFT (maximum likelihood, torch LBFGS)
  XGB-AFT   : gradient-boosted AFT with interval-censored labels (xgboost survival:aft)
  LGBM-CS   : black-box current-status classifier with age as a feature (no survival structure)
Scores on held-out trajectories at their own inspection ages: AUC, Brier, calibration slope, IC log-likelihood."""
import numpy as np, pandas as pd, sys, io, warnings
warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
import torch, xgboost as xgb, lightgbm as lgb
from scipy.stats import norm, logistic
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import PowerTransformer
from sklearn.linear_model import LogisticRegression
from common import load

d = load()
W = ["MAT", "MAP", "PET", "ELE", "GPP", "Clay", "Silt", "Sand", "pH", "Upper", "Lower", "Thick", "S0dens", "AI", "absLat"]
KEY = ["ID", "Lat", "Lon", "Upper", "Lower", "LUC"]
SETS = {
    "gain20 (from cropland)": (d.From == "Cropland", lambda r: r >= np.log(1.2)),
    "loss20 (forest/grassland to cropland)": ((d.To == "Cropland") & d.From.isin(["Forest", "Grassland"]), lambda r: r <= np.log(0.8)),
    "loss20 (forest to any)": (d.From == "Forest", lambda r: r <= np.log(0.8)),
}

def build(s, ev):
    s = s.sort_values(KEY + ["Time"]).copy(); s["ev"] = ev(s.lnRR.values).astype(int)
    recs, rows = [], []
    for _, g in s.groupby(KEY, sort=False):
        ages = g.Time.values; e = g.ev.values; first = g.iloc[0]
        if e.any():
            j = int(np.argmax(e)); lo = ages[j - 1] if j > 0 else 0.0; hi = ages[j]
        else:
            lo, hi = ages[-1], np.inf
        rec = {c: first[c] for c in W + ["ID", "LUC", "Design", "ESM", "To", "From"]}; rec.update(lo=lo, hi=hi, n_ages=len(ages)); recs.append(rec)
        cum = np.maximum.accumulate(e)                         # first-passage status at each inspection age
        for a, c in zip(ages, cum):
            r = {c_: first[c_] for c_ in W + ["ID", "LUC", "Design", "ESM", "To", "From"]}; r.update(age=a, status=int(c), traj=len(recs) - 1); rows.append(r)
    return pd.DataFrame(recs), pd.DataFrame(rows)

def Xmat(df, cols=None):
    X = pd.concat([df[W].fillna(df[W].median()), pd.get_dummies(df[["From", "To", "Design", "ESM"]], dtype=float)], axis=1)
    return X if cols is None else X.reindex(columns=cols, fill_value=0.0)

def weibull_fit(X, lo, hi, l2=1e-2):
    Xt = torch.tensor(X, dtype=torch.float64); b = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b0 = torch.tensor(3.0, dtype=torch.float64, requires_grad=True); lr_ = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    lo_t = torch.tensor(lo, dtype=torch.float64); hi_t = torch.tensor(np.where(np.isinf(hi), 1e9, hi), dtype=torch.float64); rc = torch.tensor(np.isinf(hi))
    opt = torch.optim.LBFGS([b, b0, lr_], lr=0.5, max_iter=300, line_search_fn="strong_wolfe")
    def S(t, lam, rho): return torch.exp(-torch.pow(t.clamp_min(1e-6) / lam, rho))
    def closure():
        opt.zero_grad(); lam = torch.exp(b0 + Xt @ b); rho = torch.exp(lr_)
        p = S(lo_t, lam, rho) - torch.where(rc, torch.zeros_like(lam), S(hi_t, lam, rho))
        loss = -torch.log(p.clamp_min(1e-9)).mean() + l2 * (b ** 2).sum(); loss.backward(); return loss
    opt.step(closure)
    return b.detach().numpy(), float(b0), float(np.exp(lr_.detach()))

def ic_loglik(Flo, Fhi): return float(np.mean(np.log(np.clip(Fhi - Flo, 1e-9, None))))

out = []
for name, (sel, ev) in SETS.items():
    T, R = build(d[sel], ev)
    print("\n== %s: trajectories=%d (interval %d, left %d, right %d), inspection rows=%d, studies=%d, event prevalence=%.2f" % (
        name, len(T), ((T.lo > 0) & np.isfinite(T.hi)).sum(), ((T.lo == 0) & np.isfinite(T.hi)).sum(), np.isinf(T.hi).sum(), len(R), T.ID.nunique(), R.status.mean()))
    g = T.ID.values; rng = np.random.RandomState(0); u = np.unique(g); perm = dict(zip(u, rng.permutation(len(u))))
    P = {m: np.full(len(R), np.nan) for m in ["Weibull-null", "WeibullAFT", "XGB-AFT", "LGBM-CS", "Logit-CS"]}
    LL = {m: [] for m in ["Weibull-null", "WeibullAFT", "XGB-AFT"]}; med = np.full(len(T), np.nan)
    for tr, te in GroupKFold(5).split(T, groups=np.array([perm[v] for v in g])):
        Xtr = Xmat(T.iloc[tr]); cols = Xtr.columns; Xte = Xmat(T.iloc[te], cols); rte = R[R.traj.isin(te)]; Xr = Xmat(rte, cols); a = rte.age.values
        rtr = R[R.traj.isin(tr)]; Xrt = Xmat(rtr, cols)
        lo, hi = T.lo.values[tr], T.hi.values[tr]; lo_e, hi_e = T.lo.values[te], T.hi.values[te]
        # null Weibull per target land use
        pt = PowerTransformer().fit(Xtr[W]); Z = lambda X_: np.hstack([pt.transform(X_[W]), X_.drop(columns=W).values])
        D0 = Xtr.drop(columns=W).values; b, b0, rho = weibull_fit(D0, lo, hi)
        Fn = lambda X_, t_: 1 - np.exp(-np.power(t_ / np.exp(b0 + X_.drop(columns=W).values @ b), rho))
        P["Weibull-null"][rte.index] = Fn(Xr, a); LL["Weibull-null"].append(ic_loglik(Fn(Xte, np.maximum(lo_e, 1e-9)) * (lo_e > 0), np.where(np.isinf(hi_e), 1.0, Fn(Xte, np.where(np.isinf(hi_e), 1.0, hi_e)))))
        b, b0, rho = weibull_fit(Z(Xtr), lo, hi)
        Fw = lambda X_, t_: 1 - np.exp(-np.power(t_ / np.exp(b0 + Z(X_) @ b), rho))
        P["WeibullAFT"][rte.index] = Fw(Xr, a); LL["WeibullAFT"].append(ic_loglik(Fw(Xte, np.maximum(lo_e, 1e-9)) * (lo_e > 0), np.where(np.isinf(hi_e), 1.0, Fw(Xte, np.where(np.isinf(hi_e), 1.0, hi_e)))))
        # XGBoost AFT (interval-censored), scale chosen on an inner study-grouped split
        dtr = xgb.DMatrix(Xtr); dtr.set_float_info("label_lower_bound", np.maximum(lo, 0.0)); dtr.set_float_info("label_upper_bound", hi)
        gi = np.array([perm[v] for v in g[tr]]); inner = gi % 4 == 0
        best = (1e9, None)
        for sc in [1.0, 1.75, 2.5]:
            prm = dict(objective="survival:aft", eval_metric="aft-nloglik", aft_loss_distribution="logistic", aft_loss_distribution_scale=sc,
                       tree_method="hist", learning_rate=0.03, max_depth=4, subsample=0.7, colsample_bytree=0.7, min_child_weight=5, reg_lambda=2.0, nthread=2, verbosity=0)
            da = xgb.DMatrix(Xtr[~inner]); da.set_float_info("label_lower_bound", np.maximum(lo[~inner], 0.0)); da.set_float_info("label_upper_bound", hi[~inner])
            dv = xgb.DMatrix(Xtr[inner]); dv.set_float_info("label_lower_bound", np.maximum(lo[inner], 0.0)); dv.set_float_info("label_upper_bound", hi[inner])
            bst = xgb.train(prm, da, 500, evals=[(dv, "v")], early_stopping_rounds=50, verbose_eval=False)
            if bst.best_score < best[0]: best = (bst.best_score, (prm, bst.best_iteration + 1, sc))
        prm, nr, sc = best[1]; bst = xgb.train(prm, dtr, nr)
        Fx = lambda X_, t_: logistic.cdf((np.log(np.maximum(t_, 1e-9)) - np.log(bst.predict(xgb.DMatrix(X_)))) / sc)
        P["XGB-AFT"][rte.index] = Fx(Xr, a); med[te] = bst.predict(xgb.DMatrix(Xte))
        LL["XGB-AFT"].append(ic_loglik(Fx(Xte, np.maximum(lo_e, 1e-9)) * (lo_e > 0), np.where(np.isinf(hi_e), 1.0, Fx(Xte, np.where(np.isinf(hi_e), 1.0, hi_e)))))
        # black-box current-status classifiers on inspection rows (age as a feature)
        A = lambda X_, a_: X_.assign(age=a_)
        m = lgb.LGBMClassifier(n_estimators=300, num_leaves=12, learning_rate=0.03, subsample=0.7, subsample_freq=1, colsample_bytree=0.7, min_child_samples=25, reg_lambda=3.0, n_jobs=2, verbose=-1, random_state=0)
        P["LGBM-CS"][rte.index] = m.fit(A(Xrt, rtr.age.values), rtr.status.values).predict_proba(A(Xr, a))[:, 1]
        ptl = PowerTransformer().fit(A(Xrt, rtr.age.values))
        P["Logit-CS"][rte.index] = LogisticRegression(C=0.5, max_iter=2000).fit(ptl.transform(A(Xrt, rtr.age.values)), rtr.status.values).predict_proba(ptl.transform(A(Xr, a)))[:, 1]
    yb = R.status.values
    for m, p in P.items():
        lg = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4))); slope = LogisticRegression(C=1e6, max_iter=1000).fit(lg[:, None], yb).coef_[0, 0]
        ll = np.mean(LL[m]) if m in LL else np.nan
        out.append(dict(task=name, model=m, AUC=roc_auc_score(yb, p), Brier=np.mean((p - yb) ** 2), cal_slope=slope, IC_loglik=ll))
        print("%-13s AUC=%.3f Brier=%.3f cal.slope=%.2f IC-loglik=%s" % (m, roc_auc_score(yb, p), np.mean((p - yb) ** 2), slope, "%.3f" % ll if m in LL else "-"))
    T["median_time_xgb"] = med
    print("out-of-fold predicted median time-to-milestone (yr) by transition:\n", T.groupby("LUC").median_time_xgb.describe(percentiles=[.25, .5, .75]).round(1)[["count", "25%", "50%", "75%"]].to_string())
    T.to_csv("../results/06_survival_traj_%s.csv" % name.split(" ")[0], index=False)
pd.DataFrame(out).to_csv("../results/06_survival_metrics.csv", index=False)
