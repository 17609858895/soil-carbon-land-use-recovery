# -*- coding: utf-8 -*-
"""Step 13. Study-level bootstrap of the tempo-magnitude learner fitted to all data (extended features,
study-balanced weights). Each replicate resamples whole studies and fits one network. Stored per replicate:
  A, k, beta for every record (magnitude, rate, shape)          -> transition summaries, curves, maps, OOB skill
  in-bag counts per study                                       -> out-of-bag evaluation
  head-wise accumulated local effects (A and ln half-time)      -> controls of magnitude vs tempo
  head-wise grouped permutation sensitivity                     -> attribution by covariate block
  repayment scenario: T years of cropping, then restoration     -> time needed to regain the lost stock
Chunks are merged by 14_aggregate.py."""
import numpy as np, pandas as pd, sys, io, warnings, argparse, os, time
warnings.filterwarnings("ignore")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
from common import load, design_matrix_ext
from kin import KinNet
ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="exp"); ap.add_argument("--start", type=int, default=0)
ap.add_argument("--n", type=int, default=50); a = ap.parse_args()
os.makedirs("../results/13_boot", exist_ok=True)

d = load().reset_index(drop=True); y = d.lnRR.values; t = d.Time.values; gid = d.ID.values; n = len(y)
Xs = design_matrix_ext(d).drop(columns=["Time"]).reset_index(drop=True); luc = d.LUC.astype("category").cat.codes.values
ug = np.unique(gid); idx_by = {g: np.where(gid == g)[0] for g in ug}; one = np.ones(n)
TYPE = np.where(d.From.values == "Cropland", 0, np.where(d.To.values == "Cropland", 1, 2))     # 0 gain-type, 1 loss-type, 2 other
C = list(Xs.columns)
GROUPS = {"Climate": ["MAT", "MAP", "PET", "AI", "GPP", "absLat", "ELE"],
          "Soil": ["Clay", "Silt", "Sand", "pH"] + [c for c in C if c.startswith("WRB_")],
          "Depth": ["Upper", "Lower", "Thick", "MidDepth", "prof_maxdepth", "prof_nlayers", "rel_dens"],
          "Initial C": ["S0", "S0dens", "SOC0", "BD0", "has_SOC0", "has_BD0", "prof_S0", "prof_top_dens"],
          "Transition": [c for c in C if c.startswith(("From_", "To_"))],
          "Design": [c for c in C if c.startswith(("Design_", "ESM_"))]}
CSCALE = ["S0", "S0dens", "SOC0", "prof_S0", "prof_top_dens"]

# ---- linked "set feature" operators: deterministic companions move together ----
def set_MAT(Q, v): Q = Q.copy(); Q["MAT"] = v; return Q
def set_AI(Q, v): Q = Q.copy(); Q["AI"] = v; Q["MAP"] = v * Q["PET"].values; return Q
def set_Clay(Q, v): Q = Q.copy(); dl = v - Q["Clay"].values; Q["Clay"] = v; Q["Sand"] = np.clip(Q["Sand"].values - dl, 0, 100); return Q
def set_pH(Q, v): Q = Q.copy(); Q["pH"] = v; return Q
def set_C0(Q, v):
    Q = Q.copy(); r = v / Q["S0dens"].values
    for c in CSCALE: Q[c] = Q[c].values * r
    return Q
def set_Depth(Q, v):
    Q = Q.copy(); dl = v - Q["MidDepth"].values
    Q["Upper"] = Q["Upper"].values + dl; Q["Lower"] = Q["Lower"].values + dl; Q["MidDepth"] = v; return Q
FEATS = [("MAT", "MAT", set_MAT), ("AI", "AI", set_AI), ("Clay", "Clay", set_Clay), ("pH", "pH", set_pH), ("C0", "S0dens", set_C0), ("Depth", "MidDepth", set_Depth)]
K = 14
EDGES = np.zeros((2, len(FEATS), K + 1)); BIN = {}
for ty in (0, 1):
    for fj, (_, col, _) in enumerate(FEATS):
        v = Xs[col].values[TYPE == ty]; lo, hi = np.nanpercentile(v, [3, 97])
        e = np.unique(np.nanquantile(v[(v >= lo) & (v <= hi)], np.linspace(0, 1, K + 1)))
        if len(e) < K + 1: e = np.linspace(lo, hi, K + 1)
        EDGES[ty, fj] = e
        ii = np.where((TYPE == ty) & (Xs[col].values >= e[0]) & (Xs[col].values <= e[-1]))[0]
        BIN[ty, fj] = (ii, np.clip(np.searchsorted(e, Xs[col].values[ii], side="right") - 1, 0, K - 1))

def parts(m, Q, idx=None):
    q = len(Q); _, A, k, b, _ = m.predict(Q, np.ones(q), np.zeros(q, int) if idx is None else luc[idx], parts=True)
    return A, k, b
def lt50(k, b): return np.log(np.log(2)) / b - np.log(k)          # ln half-time (years)

# ---- repayment scenario rows ----
pay = np.where((d.To.values == "Cropland") & np.isin(d.From.values, ["Forest", "Grassland"]))[0]
TL = [10, 20, 30, 50]; FT = [c for c in C if c.startswith(("From_", "To_"))]

rng = np.random.RandomState(1000 + a.start + (0 if a.mode == "exp" else 500000))
R = {k_: [] for k_ in ["A", "K", "B", "inbag", "aleA", "aleT", "attr", "tau", "AG", "TG"]}
for b in range(a.start, a.start + a.n):
    t0 = time.time()
    samp = rng.choice(ug, len(ug), replace=True); idx = np.concatenate([idx_by[g] for g in samp])
    gb = np.concatenate([np.full(len(idx_by[g]), i) for i, g in enumerate(samp)])
    w = 1 / np.sqrt(pd.Series(gb).map(pd.Series(gb).value_counts()).values); w = w / w.mean()
    m = KinNet(mode=a.mode, n_ens=1, seed=b).fit(Xs.iloc[idx], t[idx], y[idx], gb, luc[idx], sample_weight=w)
    A, k, be = parts(m, Xs, np.arange(n)); R["A"].append(A.astype(np.float32)); R["K"].append(k.astype(np.float32)); R["B"].append(be.astype(np.float32))
    R["inbag"].append(np.bincount(np.searchsorted(ug, samp), minlength=len(ug)).astype(np.uint8))
    # accumulated local effects, separately for gain-type and loss-type transitions
    aA = np.zeros((2, len(FEATS), K)); aT = np.zeros((2, len(FEATS), K))
    for ty in (0, 1):
        for fj, (_, col, fn) in enumerate(FEATS):
            ii, bb = BIN[ty, fj]; e = EDGES[ty, fj]; Q = Xs.iloc[ii]
            A0, k0, b0 = parts(m, fn(Q, e[bb])); A1, k1, b1 = parts(m, fn(Q, e[bb + 1]))
            dA = pd.Series(A1 - A0).groupby(bb).mean().reindex(range(K)).fillna(0).values
            dT = pd.Series(lt50(k1, b1) - lt50(k0, b0)).groupby(bb).mean().reindex(range(K)).fillna(0).values
            cnt = np.bincount(bb, minlength=K); cA, cT = np.cumsum(dA), np.cumsum(dT)
            aA[ty, fj] = cA - np.average(cA, weights=cnt); aT[ty, fj] = cT - np.average(cT, weights=cnt)
    R["aleA"].append(aA); R["aleT"].append(aT)
    # grouped permutation sensitivity of each head
    at = np.zeros((len(GROUPS), 3, 2)); base_lt = lt50(k, be)
    for gi, (gname, cols) in enumerate(GROUPS.items()):
        Xp = Xs.copy(); perm = rng.permutation(n); Xp[cols] = Xs[cols].values[perm]
        Ap, kp, bp = parts(m, Xp, np.arange(n))
        for ty in range(3):
            s = TYPE == ty if ty < 2 else np.ones(n, bool)
            at[gi, ty] = [np.mean(np.abs(Ap[s] - A[s])), np.mean(np.abs(lt50(kp[s], bp[s]) - base_lt[s]))]
    R["attr"].append(at)
    # repayment: T years under cropland, then return to the original cover with the depleted stock as the new start
    tau = np.zeros((len(TL), len(pay)), np.float32)
    for ti, T in enumerate(TL):
        L = A[pay] * (1 - np.exp(-np.power(k[pay] * T, be[pay])))
        Q = Xs.iloc[pay].copy(); r = np.exp(L)
        for c in CSCALE: Q[c] = Q[c].values * r
        Q[FT] = 0.0; Q["From_Cropland"] = 1.0
        for f in ("Forest", "Grassland"): Q.loc[(d.From.values[pay] == f), "To_" + f] = 1.0
        AG, kG, bG = parts(m, Q); need = -L
        with np.errstate(divide="ignore", invalid="ignore"):
            fr = need / AG; ok = (need > 0) & (AG > 0) & (fr < 0.999)
            tv = np.power(-np.log1p(-np.where(ok, fr, 0.5)), 1 / bG) / kG
        tau[ti] = np.where(need <= 0, 0.0, np.where(ok, tv, np.inf))
        if T == 30: R["AG"].append(AG.astype(np.float32)); R["TG"].append(np.exp(lt50(kG, bG)).astype(np.float32))
    R["tau"].append(tau)
    print("%s replicate %d done (%.0fs)" % (a.mode, b, time.time() - t0))
np.savez_compressed("../results/13_boot/%s_%04d.npz" % (a.mode, a.start), **{k_: np.array(v) for k_, v in R.items()},
                    edges=EDGES, feats=np.array([f[0] for f in FEATS]), groups=np.array(list(GROUPS)), pay=pay, TL=np.array(TL), ug=ug)
print("chunk saved")
