# -*- coding: utf-8 -*-
"""Step 14. Aggregate the repeated study-grouped CV (step 12) and the study-level bootstrap (step 13) into the
tables that the figures and the text read. Works on whatever repeats / chunks are present."""
import numpy as np, pandas as pd, sys, io, warnings, glob, json, os
warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
from scipy import stats
from sklearn.metrics import roc_auc_score
from common import load
pd.set_option("display.width", 250)
d = load().reset_index(drop=True); y = d.lnRR.values; t = d.Time.values; n = len(d); OUT = {}
def r2(a, b): a, b = np.asarray(a, float), np.asarray(b, float); return 1 - np.sum((a - b) ** 2) / np.sum((a - a.mean()) ** 2)
MAIN = ["Forest to Cropland", "Grassland to Cropland", "Forest to Plantation", "Forest to Grassland", "Grassland to Plantation", "Grassland to Forest", "Cropland to Plantation", "Cropland to Grassland", "Cropland to Forest"]

# ================= repeated CV =================
files = sorted(glob.glob("../results/12_rep/oof_seed*.csv")); print("repeats found:", len(files))
if files:
    KEY = ["ID", "Lat", "Lon", "Upper", "Lower", "LUC"]; g = d.groupby(KEY, sort=False).ngroup().values
    nu = pd.Series(t).groupby(g).transform("nunique").values; tr3 = nu >= 3
    def within(p):
        yd = y[tr3] - pd.Series(y[tr3]).groupby(g[tr3]).transform("mean").values; pdm = p[tr3] - pd.Series(p[tr3]).groupby(g[tr3]).transform("mean").values
        return 1 - np.sum((yd - pdm) ** 2) / np.sum(yd ** 2), float(np.sum(pdm * yd) / np.sum(yd ** 2))
    rows, frows, orig = [], [], []; first = min(int(f.split('seed')[-1].split('.')[0]) for f in files)
    for f in files:
        o = pd.read_csv(f); seed = int(f.split("seed")[-1].split(".")[0]); assert (o.FID.values == d.FID.values).all()
        P = {c: o[c].values for c in ["TransMean", "CRF", "Ridge", "RF", "LGBM", "CatBoost", "TM_free", "TM_kluc", "TM_exp", "TM_weib"]}
        P["Blend_exp"] = 0.5 * (P["TM_exp"] + P["CatBoost"]); P["Blend_weib"] = 0.5 * (P["TM_weib"] + P["CatBoost"]); P["Blend_trees"] = 0.5 * (P["LGBM"] + P["CatBoost"])
        for m, p in P.items():
            fr = [r2(y[o.fold == k], p[o.fold == k]) for k in range(5)]; w = within(p)
            rows.append(dict(seed=seed, model=m, R2=r2(y, p), RMSE=float(np.sqrt(np.mean((y - p) ** 2))), fold_min=min(fr), fold_sd=float(np.std(fr)), R2_dS=r2(d.dS.values, d.S0.values * (np.exp(p) - 1)),
                             R2_S1=r2(d.S1.values, d.S0.values * np.exp(p)), AUC_dir=roc_auc_score(y > 0, p), within_R2=w[0], within_slope=w[1],
                             origin_abs=float(np.mean(np.abs(o["o_" + m]))) if "o_" + m in o else (0.0 if m in ("TM_kluc", "TM_exp", "TM_weib", "CRF") else np.nan)))
            for k in range(5): frows.append(dict(seed=seed, fold=k, model=m, R2=fr[k]))
        if seed == first: o[["FID"] + [c for c in o.columns if c.startswith("o_")]].to_csv("../results/14_rep_origin_seed0.csv", index=False)
        if seed == first: o.assign(Blend_exp=P["Blend_exp"])[["FID", "fold", "y", "CatBoost", "TM_exp", "TM_weib", "Blend_exp", "A_exp", "k_exp"]].to_csv("../results/14_rep_oof_seed0.csv", index=False)
    Rm = pd.DataFrame(rows); Rm.to_csv("../results/14_rep_metrics.csv", index=False); Fm = pd.DataFrame(frows); Fm.to_csv("../results/14_rep_fold_r2.csv", index=False)
    S = Rm.groupby("model").agg(R2=("R2", "mean"), R2_sd=("R2", "std"), fold_min=("fold_min", "mean"), R2_dS=("R2_dS", "mean"), R2_S1=("R2_S1", "mean"), AUC=("AUC_dir", "mean"),
                                within_R2=("within_R2", "mean"), within_slope=("within_slope", "mean"), origin_abs=("origin_abs", "mean")).sort_values("R2", ascending=False)
    print(S.round(3).to_string()); S.to_csv("../results/14_rep_summary.csv")
    W = Fm.pivot_table(index=["seed", "fold"], columns="model", values="R2"); r, k = Fm.seed.nunique(), 5; tests = []
    for a_, b_ in [("TM_exp", "CatBoost"), ("TM_weib", "CatBoost"), ("TM_exp", "LGBM"), ("TM_exp", "TM_free"), ("TM_exp", "TM_kluc"), ("TM_weib", "TM_exp"), ("TM_exp", "CRF"), ("Blend_exp", "CatBoost"), ("Blend_exp", "TM_exp"), ("Blend_exp", "Blend_trees")]:
        df_ = (W[a_] - W[b_]).values; m_, s_ = df_.mean(), df_.std(ddof=1); tt = m_ / np.sqrt((1 / (r * k) + 1 / (k - 1)) * s_ ** 2); p_ = 2 * stats.t.sf(abs(tt), r * k - 1)
        tests.append(dict(a=a_, b=b_, mean_diff=m_, sd=s_, t_corrected=tt, p=p_, wins=int((df_ > 0).sum()), n=len(df_)))
    Tt = pd.DataFrame(tests); Tt.to_csv("../results/14_rep_paired_tests.csv", index=False); print("\ncorrected resampled t-tests on fold-wise R2 (Nadeau-Bengio):\n", Tt.round(4).to_string(index=False))

# ================= bootstrap =================
def lt50(k, b): return np.log(np.log(2)) / b - np.log(k)
for mode in ["exp", "weib"]:
    ch = sorted(glob.glob("../results/13_boot/%s_*.npz" % mode))
    if not ch: continue
    Z = [np.load(c, allow_pickle=True) for c in ch]; A = np.concatenate([z["A"] for z in Z]); K = np.concatenate([z["K"] for z in Z]); Bt = np.concatenate([z["B"] for z in Z]); B = len(A)
    inbag = np.concatenate([z["inbag"] for z in Z]); ug = Z[0]["ug"]; LT = lt50(K.astype(float), Bt.astype(float)); print("\n== bootstrap %s: %d replicates" % (mode, B))
    # out-of-bag skill of the bootstrap ensemble
    sidx = np.searchsorted(ug, d.ID.values); oob = inbag[:, sidx] == 0; MU = A * (1 - np.exp(-np.power(K * t[None, :], Bt)))
    mu_oob = np.where(oob.sum(0) > 0, (MU * oob).sum(0) / np.maximum(oob.sum(0), 1), np.nan); ok = np.isfinite(mu_oob)
    OUT["oob_" + mode] = dict(B=int(B), R2_oob_ensemble=r2(y[ok], mu_oob[ok]), mean_oob_members=float(oob.sum(0).mean()),
                              median_sd_A=float(np.median(A.std(0))), median_sd_lnT=float(np.median(LT.std(0))), share_sd_lnT_gt1=float(np.mean(LT.std(0) > 1)))
    print("   OOB-ensemble R2 = %.3f (%.0f members per record); record-level sd: A %.3f, ln half-time %.3f" % (OUT["oob_" + mode]["R2_oob_ensemble"], oob.sum(0).mean(), np.median(A.std(0)), np.median(LT.std(0))))
    # per-transition summaries
    strata = {"all": np.ones(n, bool), "top": (d.Lower.values <= 30), "sub": (d.Upper.values >= 30)}; rows = []
    for l in MAIN:
        for sn, sm in strata.items():
            s_ = (d.LUC.values == l) & sm
            if s_.sum() < 40: continue
            Am = np.median(A[:, s_], 1); Tm = np.exp(np.median(LT[:, s_], 1)); T90 = np.median(np.power(np.log(10), 1 / Bt[:, s_]) / K[:, s_], 1)
            for b in range(B): rows.append(dict(rep=b, LUC=l, stratum=sn, A=Am[b], pct=100 * (np.exp(Am[b]) - 1), t50=Tm[b], t90=T90[b], n=int(s_.sum())))
    TS = pd.DataFrame(rows); TS.to_csv("../results/14_boot_transition_%s.csv" % mode, index=False)
    q = TS[TS.stratum == "all"].groupby("LUC").agg(A=("A", "mean"), A_lo=("A", lambda v: v.quantile(.05)), A_hi=("A", lambda v: v.quantile(.95)), pct=("pct", "mean"),
                                                 t50=("t50", "median"), t50_lo=("t50", lambda v: v.quantile(.05)), t50_hi=("t50", lambda v: v.quantile(.95)), t90=("t90", "median")).reindex(MAIN)
    print(q.round(2).to_string()); q.to_csv("../results/14_boot_transition_summary_%s.csv" % mode)
    Pv = TS[TS.stratum == "all"].pivot(index="rep", columns="LUC"); ra = []
    for gain, loss in [("Cropland to Forest", "Forest to Cropland"), ("Cropland to Grassland", "Grassland to Cropland"), ("Cropland to Plantation", "Forest to Cropland")]:
        rt = Pv["t50"][gain] / Pv["t50"][loss]; rm = Pv["A"][gain].abs() / Pv["A"][loss].abs(); net = Pv["A"][gain] + Pv["A"][loss]
        ra.append(dict(gain=gain, loss=loss, tempo_ratio=rt.median(), tempo_lo=rt.quantile(.05), tempo_hi=rt.quantile(.95), P_gt1=float((rt > 1).mean()), mag_ratio=rm.median(), mag_lo=rm.quantile(.05), mag_hi=rm.quantile(.95),
                       net_lnRR=net.mean(), net_lo=net.quantile(.05), net_hi=net.quantile(.95)))
        pd.DataFrame({"rep": rt.index, "tempo_ratio": rt.values, "mag_ratio": rm.values, "pair": gain + " / " + loss}).to_csv("../results/14_boot_ratio_%s_%s.csv" % (mode, gain.replace(" ", "")), index=False)
    RA = pd.DataFrame(ra); RA.to_csv("../results/14_boot_asymmetry_%s.csv" % mode, index=False); print(RA.round(2).to_string(index=False))
    # population response curves (0-30 cm layers), plus binned study-averaged observations
    tg = np.concatenate([[0], np.geomspace(0.5, 150, 60)]); top = (d.Upper.values == 0) & (d.Lower.values <= 30); cr = []
    for l in MAIN:
        s_ = (d.LUC.values == l) & top
        if s_.sum() < 30: continue
        Cm = np.stack([(A[:, s_] * (1 - np.exp(-np.power(K[:, s_] * tt, Bt[:, s_])))).mean(1) for tt in tg], 1)
        for j, tt in enumerate(tg): cr.append(dict(LUC=l, t=tt, mean=Cm[:, j].mean(), lo=np.quantile(Cm[:, j], .05), hi=np.quantile(Cm[:, j], .95)))
    pd.DataFrame(cr).to_csv("../results/14_boot_curves_%s.csv" % mode, index=False)
    # per-record means for maps and climate space
    pd.DataFrame({"FID": d.FID, "ID": d.ID, "LUC": d.LUC, "Lat": d.Lat, "Lon": d.Lon, "MAT": d.MAT, "MAP": d.MAP, "Upper": d.Upper, "Lower": d.Lower, "A": A.mean(0), "A_sd": A.std(0),
                  "lt50": LT.mean(0), "lt50_sd": LT.std(0)}).to_csv("../results/14_boot_records_%s.csv" % mode, index=False)
    # accumulated local effects
    aA = np.concatenate([z["aleA"] for z in Z]); aT = np.concatenate([z["aleT"] for z in Z]); E = Z[0]["edges"]; feats = list(Z[0]["feats"]); ar = []
    for ty, tn in enumerate(["gain", "loss"]):
        for fj, fn in enumerate(feats):
            for b_ in range(aA.shape[-1]):
                ar.append(dict(type=tn, feat=fn, x=E[ty, fj, b_ + 1], A=aA[:, ty, fj, b_].mean(), A_lo=np.quantile(aA[:, ty, fj, b_], .05), A_hi=np.quantile(aA[:, ty, fj, b_], .95),
                               T=aT[:, ty, fj, b_].mean(), T_lo=np.quantile(aT[:, ty, fj, b_], .05), T_hi=np.quantile(aT[:, ty, fj, b_], .95)))
    pd.DataFrame(ar).to_csv("../results/14_boot_ale_%s.csv" % mode, index=False)
    at = np.concatenate([z["attr"] for z in Z]); groups = list(Z[0]["groups"]); rr = []
    for ty, tn in enumerate(["gain", "loss", "all"]):
        for h, hn in enumerate(["A", "T"]):
            sh = at[:, :, ty, h] / at[:, :, ty, h].sum(1, keepdims=True)
            for gi, gn in enumerate(groups): rr.append(dict(type=tn, head=hn, group=gn, share=sh[:, gi].mean(), lo=np.quantile(sh[:, gi], .05), hi=np.quantile(sh[:, gi], .95), raw=at[:, gi, ty, h].mean()))
    AT = pd.DataFrame(rr); AT.to_csv("../results/14_boot_attr_%s.csv" % mode, index=False); print(AT[AT.type == "all"].pivot(index="group", columns="head", values="share").round(3).to_string())
    # repayment scenario
    tau = np.concatenate([z["tau"] for z in Z]); pay = Z[0]["pay"]; TLs = list(Z[0]["TL"]); frm = d.From.values[pay]; zone = np.where(d.MAT.values[pay] >= 18, "Warm (MAT ≥ 18 °C)", "Cool (MAT < 18 °C)"); pr = []
    for ti, T in enumerate(TLs):
        for nm, s_ in [("All", np.ones(len(pay), bool)), ("Forest", frm == "Forest"), ("Grassland", frm == "Grassland"), ("Warm (MAT ≥ 18 °C)", zone == "Warm (MAT ≥ 18 °C)"), ("Cool (MAT < 18 °C)", zone == "Cool (MAT < 18 °C)")]:
            x = tau[:, ti][:, s_]; med = np.median(x, 1); never = np.mean(np.isinf(x) | (x > 200), 1); w100 = np.mean(x <= 100, 1); fin = np.where(np.isfinite(med), med, np.nan)
            rec_med = np.median(x, 0); never_bag = float(np.mean(~np.isfinite(rec_med) | (rec_med > 200))); tau_bag = float(np.median(np.where(np.isfinite(rec_med), rec_med, 1e9)))
            pr.append(dict(T=T, group=nm, n=int(s_.sum()), tau_med=float(np.nanmedian(fin)), tau_lo=float(np.nanquantile(fin, .05)), tau_hi=float(np.nanquantile(fin, .95)), share_med_inf=float(np.mean(~np.isfinite(med))),
                           never=float(never.mean()), never_lo=float(np.quantile(never, .05)), never_hi=float(np.quantile(never, .95)), within100=float(w100.mean()), ratio=float(np.nanmedian(fin) / T), never_bag=never_bag, tau_bag=tau_bag))
    PB = pd.DataFrame(pr); PB.to_csv("../results/14_boot_payback_%s.csv" % mode, index=False); print(PB[PB.group.isin(["All", "Forest", "Grassland"])].round(2).to_string(index=False))
    AGm = np.concatenate([z["AG"] for z in Z]); TGm = np.concatenate([z["TG"] for z in Z]); sc = {}
    for nm in ["Forest", "Grassland"]:
        s_ = frm == nm; ii = pay[s_]
        sc[nm] = dict(A_loss=float(np.median(A[:, ii])), t50_loss=float(np.exp(np.median(LT[:, ii]))), A_gain=float(np.median(AGm[:, s_])), t50_gain=float(np.median(TGm[:, s_])),
                      net_closure=float(np.median(A[:, ii] + AGm[:, s_])))
    OUT["scenario_" + mode] = sc
    t30 = tau[:, TLs.index(30)]; med30 = np.median(t30, 0)
    pd.DataFrame({"FID": d.FID.values[pay], "Lat": d.Lat.values[pay], "Lon": d.Lon.values[pay], "From": frm, "MAT": d.MAT.values[pay], "Upper": d.Upper.values[pay], "Lower": d.Lower.values[pay],
                  "tau30": med30, "never": np.mean(np.isinf(t30) | (t30 > 200), 0)}).to_csv("../results/14_boot_payback_records_%s.csv" % mode, index=False)
# binned study-averaged observations for the curve panels (0-30 cm layers)
tb = [0, 3, 6, 10, 15, 20, 30, 45, 70, 110, 400]; topd = d[(d.Upper == 0) & (d.Lower <= 30)].copy(); topd["tb"] = pd.cut(topd.Time, tb, labels=False)
ob = topd.groupby(["LUC", "tb", "ID"]).agg(y=("lnRR", "mean"), t=("Time", "mean")).reset_index().groupby(["LUC", "tb"]).agg(mean=("y", "mean"), se=("y", "sem"), t=("t", "mean"), n=("y", "size")).reset_index()
ob[ob.LUC.isin(MAIN) & (ob.n >= 4)].to_csv("../results/14_obs_bins.csv", index=False)
json.dump(OUT, open("../results/14_summary.json", "w"), indent=1); print("\n", json.dumps(OUT, indent=1))
