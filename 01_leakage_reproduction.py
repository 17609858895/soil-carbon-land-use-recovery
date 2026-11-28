# -*- coding: utf-8 -*-
"""Step 1. Reproduce the data-paper protocol (per-transition model, random 70/30 on rows, target = dS)
and contrast it with study-grouped evaluation. Uses the authors' 12 predictors."""
import numpy as np, pandas as pd, sys, io, warnings
warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from common import load, metrics
d = load().dropna(subset=["GPP"]).reset_index(drop=True)
P12 = ["MAT","MAP","PET","ELE","MidDepth","Time","S0","Clay","Silt","Sand","pH","GPP"]
rows = []
for luc, g in d.groupby("LUC"):
    if len(g) < 50 or g.ID.nunique() < 8: continue
    for seed in range(10):
        tr, te = train_test_split(np.arange(len(g)), test_size=0.3, random_state=seed)
        m = RandomForestRegressor(500, max_features=3, n_jobs=-1, random_state=seed).fit(g.iloc[tr][P12], g.iloc[tr]["dS"])
        r_rand = metrics(g.iloc[te]["dS"], m.predict(g.iloc[te][P12]))["R2"]
        gss = GroupShuffleSplit(1, test_size=0.3, random_state=seed)
        tr, te = next(gss.split(g, groups=g.ID))
        m = RandomForestRegressor(500, max_features=3, n_jobs=-1, random_state=seed).fit(g.iloc[tr][P12], g.iloc[tr]["dS"])
        r_grp = metrics(g.iloc[te]["dS"], m.predict(g.iloc[te][P12]))["R2"]
        rows.append(dict(LUC=luc, n=len(g), studies=g.ID.nunique(), seed=seed, R2_random=r_rand, R2_grouped=r_grp))
r = pd.DataFrame(rows)
s = r.groupby("LUC").agg(n=("n","first"), studies=("studies","first"), R2_random=("R2_random","mean"), R2_random_sd=("R2_random","std"),
                         R2_grouped=("R2_grouped","mean"), R2_grouped_sd=("R2_grouped","std")).round(3)
s["drop"] = (s.R2_random - s.R2_grouped).round(3)
print(s.sort_values("n", ascending=False).to_string())
print("mean random %.3f  mean grouped %.3f" % (s.R2_random.mean(), s.R2_grouped.mean()))
r.to_csv("../results/01_leakage_per_transition_runs.csv", index=False); s.to_csv("../results/01_leakage_per_transition_summary.csv")
