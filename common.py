# -*- coding: utf-8 -*-
"""Shared data preparation for the GSOCS-LULCC study. Raw CSV is never modified."""
import numpy as np, pandas as pd, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "GSOCS-LULCC-V2.2.csv")
DESIGN = "Study design (Paired-site/Repeated-sampling/Chronosequence)"

NUM = ["MAT", "MAP", "PET", "ELE", "GPP", "Clay", "Silt", "Sand", "pH",
       "Upper", "Lower", "Thick", "MidDepth", "Time", "S0", "S0dens", "AI", "absLat"]
CAT = ["From", "To", "Design", "ESM"]

def load():
    df = pd.read_csv(RAW, encoding="cp1252")
    df.columns = [" ".join(c.split()) for c in df.columns]
    d = pd.DataFrame({
        "FID": df["FID"], "ID": df["ID"], "Country": df["Location"],
        "Lat": df["Latitude"], "Lon": df["Longitude"],
        "MAT": df["MAT (degree)"], "MAP": df["MAP (mm)"], "PET": df["PET (mm)"],
        "ELE": df["Elevation (m)"], "GPP": df["GPP (g C m-2 y-1)"],
        "Clay": df["Clay (%)"], "Silt": df["Silt (%)"], "Sand": df["Sand (%)"], "pH": df["pH"],
        "Upper": df["Upper depth (cm)"], "Lower": df["Lower depth (cm)"],
        "Time": df["No. of year after land use change"],
        "S0": df["SOCS start (t/ha)"], "S1": df["SOCS end (t/ha)"],
        "SD0": df["SOCS start Standard Deviation (t/ha)"], "SD1": df["SOCS end Standard Deviation (t/ha)"],
        "nrep": df["Replicates/Plots/Transects"],
        "LUC": df["Land use change"].str.strip(),
        "Design": df[DESIGN].str.strip(),
        "ESM": df["Mass correction"].str.upper().str.strip(),
        "SoilType": df["Soil type"],
        "src_S0": df["Source of SOCS start"], "src_S1": df["Source of SOCS end"],
        "src_SD0": df["Source of SOCS start Standard Deviation"], "src_SD1": df["Source of SOCS end Standard Deviation"],
        "src_clay": df["Source of Clay"], "src_pH": df["Source of pH"],
    })
    d["From"] = d["LUC"].str.split(" to ").str[0]
    d["To"] = d["LUC"].str.split(" to ").str[1]
    d["Thick"] = d["Lower"] - d["Upper"]
    d["MidDepth"] = 0.5 * (d["Lower"] + d["Upper"])
    d["S0dens"] = d["S0"] / d["Thick"]            # t ha-1 cm-1, thickness-free initial C density
    d["AI"] = d["MAP"] / d["PET"]
    d["absLat"] = d["Lat"].abs()
    d["dS"] = d["S1"] - d["S0"]
    d["lnRR"] = np.log(d["S1"] / d["S0"])
    d["measured"] = (d["src_S0"] == "Measured") & (d["src_S1"] == "Measured")
    # spatial blocks (5 degree cells) for block CV
    d["block"] = (np.floor(d["Lat"] / 5).astype(int).astype(str) + "_" + np.floor(d["Lon"] / 5).astype(int).astype(str))
    return d

def design_matrix(d, num=NUM, cat=CAT, onehot=True):
    X = d[num].copy()
    if onehot:
        X = pd.concat([X, pd.get_dummies(d[cat], dtype=float)], axis=1)
    else:
        for c in cat:
            X[c] = d[c].astype("category")
    return X

def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    r2 = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
    rmse = np.sqrt(np.mean((y - p) ** 2)); mae = np.mean(np.abs(y - p))
    sxy = np.mean((y - y.mean()) * (p - p.mean()))
    ccc = 2 * sxy / (y.var() + p.var() + (y.mean() - p.mean()) ** 2)
    return dict(R2=r2, RMSE=rmse, MAE=mae, CCC=ccc, bias=p.mean() - y.mean())

def make_folds(d, scheme="group", seed=0, k=5):
    """Identical fold definition for every script. scheme: random | group (study ID) | block (5-degree cell)."""
    from sklearn.model_selection import KFold, GroupKFold
    n = len(d)
    if scheme == "random":
        return list(KFold(k, shuffle=True, random_state=seed).split(np.arange(n)))
    g = d["ID"].values if scheme == "group" else d["block"].values
    rng = np.random.RandomState(seed); u = np.unique(g); perm = dict(zip(u, rng.permutation(len(u))))
    return list(GroupKFold(k).split(np.arange(n), groups=np.array([perm[v] for v in g])))

def design_matrix_ext(d):
    """Base predictors plus pre-conversion state that is known before any outcome is observed:
    initial SOC concentration and bulk density (with missingness flags), profile context built only from
    initial stocks of the same profile, and WRB reference soil group. No post-conversion quantity is used."""
    raw = pd.read_csv(RAW, encoding="cp1252"); raw.columns = [" ".join(c.split()) for c in raw.columns]
    X = design_matrix(d)
    X["SOC0"] = raw["SOC start (g/kg)"].values; X["BD0"] = raw["Bulk density start (g/cm3)"].values
    X["has_SOC0"] = X["SOC0"].notna().astype(float); X["has_BD0"] = X["BD0"].notna().astype(float)
    pk = d.groupby(["ID", "Lat", "Lon", "LUC", "Time"])
    X["prof_maxdepth"] = pk.Lower.transform("max").values; X["prof_nlayers"] = pk.Lower.transform("size").values
    X["prof_S0"] = pk.S0.transform("sum").values
    top = d.sort_values("Upper").groupby(["ID", "Lat", "Lon", "LUC", "Time"]).S0dens.transform("first").reindex(d.index)
    X["prof_top_dens"] = top.values; X["rel_dens"] = d.S0dens.values / top.values
    w = d.SoilType.where(d.SoilType.map(d.SoilType.value_counts()) >= 100, "Other")
    return pd.concat([X, pd.get_dummies(w, prefix="WRB", dtype=float)], axis=1)
