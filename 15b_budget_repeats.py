# -*- coding: utf-8 -*-
"""Step 15b. Predictability budget averaged over the repeats of step 12 (TM-Net exp + CatBoost blend).
For every repeat: out-of-study R2, nested variance components of the residuals, and the R2 reached when one
random record / all other records of the same study are known (shrunken residual offset, shrinkage from other folds)."""
import numpy as np, pandas as pd, sys, io, warnings, json, glob
warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
from common import load
d = load().reset_index(drop=True); y = d.lnRR.values; d["site"] = d.ID.astype(str) + "_" + d.Lat.round(3).astype(str) + "_" + d.Lon.round(3).astype(str)
def r2(a, b): return 1 - np.sum((a - b) ** 2) / np.sum((a - a.mean()) ** 2)
def nested_vc(v, A, B):
    df = pd.DataFrame({"v": v, "A": A, "B": B}); N = len(df); a = df.A.nunique(); b = df.B.nunique(); gm = df.v.mean()
    mA = df.groupby("A").v.transform("mean"); mB = df.groupby("B").v.transform("mean")
    MSA, MSB, MSE = ((mA - gm) ** 2).sum() / (a - 1), ((mB - mA) ** 2).sum() / (b - a), ((df.v - mB) ** 2).sum() / (N - b)
    ni = df.groupby("A").size(); nij = df.groupby(["A", "B"]).size(); s_i = (nij ** 2).groupby(level=0).sum() / ni
    k1 = (N - s_i.sum()) / (b - a); k2 = (s_i.sum() - (nij ** 2).sum() / N) / (a - 1); k3 = (N - (ni ** 2).sum() / N) / (a - 1)
    sB = max((MSB - MSE) / k1, 0); sA = max((MSA - MSE - k2 * sB) / k3, 0); return sA, sB, MSE
rows = []
for f in sorted(glob.glob("../results/12_rep/oof_seed*.csv")):
    o = pd.read_csv(f); seed = int(f.split("seed")[-1].split(".")[0]); p = 0.5 * (o.TM_exp.values + o.CatBoost.values); res = y - p; fold = o.fold.values
    sA, sB, sE = nested_vc(res, d.ID.values, d.site.values); R = r2(y, p); tot = sA + sB + sE
    df = pd.DataFrame({"r": res, "g": d.ID.values}); n = df.groupby("g").r.transform("size").values; ssum = df.groupby("g").r.transform("sum").values
    loo = np.where(n > 1, (ssum - res) / np.maximum(n - 1, 1), 0.0); rng = np.random.RandomState(seed); one = np.zeros(len(y))
    for g_, ii in df.groupby("g").indices.items():
        if len(ii) > 1:
            for i in ii: one[i] = res[rng.choice(ii[ii != i])]
    pa = np.zeros(len(y)); p1 = np.zeros(len(y)); grid = np.linspace(0, 1, 41)
    for k in range(5):
        tr, te = fold != k, fold == k
        la = grid[int(np.argmin([np.mean((res[tr] - l * loo[tr]) ** 2) for l in grid]))]; l1 = grid[int(np.argmin([np.mean((res[tr] - l * one[tr]) ** 2) for l in grid]))]
        pa[te] = p[te] + la * loo[te]; p1[te] = p[te] + l1 * one[te]
    rows.append(dict(seed=seed, transferable=R, study=(1 - R) * sA / tot, site=(1 - R) * sB / tot, within=(1 - R) * sE / tot, R2_one_random_record=r2(y, p1), R2_rest_of_study=r2(y, pa)))
T = pd.DataFrame(rows); print(T.round(3).to_string(index=False)); m = T.drop(columns="seed").mean(); s = T.drop(columns="seed").std()
print("mean:", m.round(3).to_dict()); print("sd:  ", s.round(3).to_dict())
json.dump(dict(n_repeats=len(T), mean=m.to_dict(), sd=s.to_dict(), per_repeat=rows), open("../results/15_budget_repeats.json", "w"), indent=1)
