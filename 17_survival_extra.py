# -*- coding: utf-8 -*-
"""Step 17. Milestone analysis for the figures: time until the stock has changed by 20 %.
  - Turnbull non-parametric estimate of the cumulative probability of having reached the milestone
    (interval-censored trajectories, self-consistency EM), per transition
  - out-of-study Weibull AFT probability curves on a common time grid (study-grouped 5-fold)
  - milestone probabilities derived from the tempo-magnitude learner: predicted lnRR at the inspection age plus the
    out-of-study residual distribution of the other folds
Scores at the inspection ages of held-out trajectories: AUC and Brier score."""
import numpy as np, pandas as pd, sys, io, warnings, torch
warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import PowerTransformer
from common import load, make_folds
d = load().reset_index(drop=True); o = pd.read_csv("../results/10_oof_ext_group.csv"); assert (o.FID.values == d.FID.values).all()
d["p_tm"] = o["TM-Net-ext-SW"].values; d["p_blend"] = o[[c for c in o.columns if c.startswith("Blend")][0]].values
F = make_folds(d, "group"); fold = np.zeros(len(d), int)
for k, (_, te) in enumerate(F): fold[te] = k
d["fold"] = fold
W = ["MAT", "MAP", "PET", "ELE", "GPP", "Clay", "Silt", "Sand", "pH", "Upper", "Lower", "Thick", "S0dens", "AI", "absLat"]
KEY = ["ID", "Lat", "Lon", "Upper", "Lower", "LUC"]; THR = np.log(1.2); GRID = np.array([1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 75, 100, 150], float)
SETS = {"gain": (d.From == "Cropland", 1.0), "loss": ((d.To == "Cropland") & d.From.isin(["Forest", "Grassland"]), -1.0)}

def build(s, sign):
    s = s.sort_values(KEY + ["Time"]).copy(); s["ev"] = (sign * s.lnRR.values >= THR).astype(int); recs, rows = [], []
    for _, g in s.groupby(KEY, sort=False):
        ages, e, first = g.Time.values, g.ev.values, g.iloc[0]
        if e.any(): j = int(np.argmax(e)); lo = ages[j - 1] if j > 0 else 0.0; hi = ages[j]
        else: lo, hi = ages[-1], np.inf
        rec = {c: first[c] for c in W + ["ID", "LUC", "Design", "ESM", "To", "From", "fold"]}; rec.update(lo=lo, hi=hi); recs.append(rec)
        cum = np.maximum.accumulate(e); pm = np.maximum.accumulate(sign * g.p_tm.values); pb = np.maximum.accumulate(sign * g.p_blend.values)
        for a, c, m1, m2 in zip(ages, cum, pm, pb): rows.append(dict(traj=len(recs) - 1, age=a, status=int(c), s_tm=m1, s_blend=m2, fold=first.fold, LUC=first.LUC))
    return pd.DataFrame(recs), pd.DataFrame(rows)

def turnbull(lo, hi, grid):
    """NPMLE of F(t) for interval-censored data (lo, hi]; mass on the unique finite endpoints plus a tail atom."""
    lo = np.where(lo >= hi, 0.0, lo)                          # duplicated ages inside a trajectory
    pts = np.unique(np.concatenate([lo[lo > 0], hi[np.isfinite(hi)]])); pts = np.concatenate([pts, [np.inf]])
    A = (pts[None, :] > lo[:, None]) & (pts[None, :] <= np.where(np.isinf(hi), np.inf, hi)[:, None]); A[np.isinf(hi), -1] = True
    p = np.full(len(pts), 1.0 / len(pts))
    for _ in range(3000):
        w = A * p; w = w / np.maximum(w.sum(1, keepdims=True), 1e-300); pn = w.mean(0); pn = pn / pn.sum()
        if np.max(np.abs(pn - p)) < 1e-7: p = pn; break
        p = pn
    cdf = np.cumsum(p)[:-1]; return np.array([cdf[pts[:-1] <= g].max() if (pts[:-1] <= g).any() else 0.0 for g in grid])

def weibull_fit(X, lo, hi, l2=1e-2):
    Xt = torch.tensor(X, dtype=torch.float64); b = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b0 = torch.tensor(3.0, dtype=torch.float64, requires_grad=True); lr_ = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    lo_t = torch.tensor(lo, dtype=torch.float64); hi_t = torch.tensor(np.where(np.isinf(hi), 1e9, hi), dtype=torch.float64); rc = torch.tensor(np.isinf(hi))
    opt = torch.optim.LBFGS([b, b0, lr_], lr=0.5, max_iter=300, line_search_fn="strong_wolfe")
    S = lambda t_, lam, rho: torch.exp(-torch.pow(t_.clamp_min(1e-6) / lam, rho))
    def closure():
        opt.zero_grad(); lam = torch.exp(b0 + Xt @ b); rho = torch.exp(lr_)
        p = S(lo_t, lam, rho) - torch.where(rc, torch.zeros_like(lam), S(hi_t, lam, rho)); loss = -torch.log(p.clamp_min(1e-9)).mean() + l2 * (b ** 2).sum(); loss.backward(); return loss
    opt.step(closure); return b.detach().numpy(), float(b0), float(np.exp(lr_.detach()))

def Xmat(df, cols=None):
    X = pd.concat([df[W].fillna(df[W].median()), pd.get_dummies(df[["From", "To", "Design", "ESM"]], dtype=float)], axis=1)
    return X if cols is None else X.reindex(columns=cols, fill_value=0.0)

curves, mets = [], []
res_all = (d.lnRR - d.p_tm).values
for name, (sel, sign) in SETS.items():
    T, R = build(d[sel], sign); Fw = np.zeros((len(T), len(GRID))); R["p_aft"] = np.nan; R["p_tm"] = np.nan; R["p_blend"] = np.nan
    for f in range(5):
        tr, te = np.where(T.fold.values != f)[0], np.where(T.fold.values == f)[0]
        Xtr = Xmat(T.iloc[tr]); cols = Xtr.columns; pt = PowerTransformer().fit(Xtr[W]); Z = lambda Q: np.hstack([pt.transform(Q[W]), Q.drop(columns=W).values])
        b, b0, rho = weibull_fit(Z(Xtr), T.lo.values[tr], T.hi.values[tr]); lam = np.exp(b0 + Z(Xmat(T.iloc[te], cols)) @ b)
        Fw[te] = 1 - np.exp(-np.power(GRID[None, :] / lam[:, None], rho))
        rr = R.traj.isin(te).values; lam_r = pd.Series(lam, index=te).reindex(R.traj[rr]).values; R.loc[rr, "p_aft"] = 1 - np.exp(-np.power(R.age[rr].values / lam_r, rho))
        # milestone probability from the regression learners: P(sign * lnRR >= ln 1.2) with the residual distribution of the other folds
        for col, src in [("p_tm", "s_tm"), ("p_blend", "s_blend")]:
            e = np.sort(sign * res_all[(d.fold.values != f)]) if col == "p_tm" else np.sort(sign * (d.lnRR - d.p_blend).values[(d.fold.values != f)])
            R.loc[rr, col] = 1 - np.searchsorted(e, THR - R.loc[rr, src].values) / len(e)
    for l, g in T.groupby("LUC"):
        if len(g) < 100: continue
        ii = g.index.values; tb = turnbull(g.lo.values, g.hi.values, GRID)
        for gi, tt in enumerate(GRID): curves.append(dict(task=name, LUC=l, t=tt, turnbull=tb[gi], aft=Fw[ii, gi].mean(), aft_q25=np.quantile(Fw[ii, gi], .25), aft_q75=np.quantile(Fw[ii, gi], .75), n=len(g)))
        print("%s | %-24s n=%4d  median time to milestone (Turnbull) = %s yr; Weibull AFT (mean curve) = %s yr" % (
            name, l, len(g), GRID[np.argmax(tb >= .5)] if (tb >= .5).any() else ">150", GRID[np.argmax(Fw[ii].mean(0) >= .5)] if (Fw[ii].mean(0) >= .5).any() else ">150"))
    yb = R.status.values
    for m in ["p_aft", "p_tm", "p_blend"]:
        mets.append(dict(task=name, model={"p_aft": "Weibull AFT", "p_tm": "TM-Net", "p_blend": "TM-Net + CatBoost"}[m], AUC=roc_auc_score(yb, R[m]), Brier=float(np.mean((R[m] - yb) ** 2)), n=len(R), prevalence=float(yb.mean())))
    R.to_csv("../results/17_inspection_%s.csv" % name, index=False)
C = pd.DataFrame(curves); C.to_csv("../results/17_milestone_curves.csv", index=False); Mx = pd.DataFrame(mets); Mx.to_csv("../results/17_milestone_metrics.csv", index=False)
print(Mx.round(3).to_string(index=False))
