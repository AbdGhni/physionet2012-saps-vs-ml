"""Nettoyage et caractéristiques. Ce script n'ouvre aucun fichier d'issues."""
import argparse, glob, json, os
import numpy as np, pandas as pd

BORNES = {"pH": (6.5, 8), "Temp": (24, 43), "Height": (120, 220), "Weight": (20, 300),
 "HR": (10, 300), "RespRate": (1, 80), "SysABP": (20, 300), "NISysABP": (20, 300),
 "DiasABP": (10, 200), "NIDiasABP": (10, 200), "MAP": (20, 250), "NIMAP": (20, 250),
 "GCS": (3, 15), "FiO2": (.21, 1), "PaO2": (15, 700), "PaCO2": (8, 200), "SaO2": (20, 100),
 "Urine": (0, 5000), "Na": (90, 190), "K": (1.5, 12), "HCO3": (2, 60), "Mg": (.3, 12),
 "BUN": (1, 250), "Creatinine": (.1, 30), "Glucose": (10, 2000), "Lactate": (.2, 35),
 "HCT": (5, 70), "WBC": (0, 500), "Platelets": (1, 2000), "Albumin": (.5, 7),
 "Bilirubin": (0, 80), "ALT": (1, 30000), "AST": (1, 30000), "ALP": (5, 5000),
 "Cholesterol": (10, 1000), "TroponinI": (0, 500), "TroponinT": (0, 100),
 "Age": (15, 90), "Gender": (0, 1), "ICUType": (1, 4), "MechVent": (0, 1)}
STATIQUES = ["Age", "Gender", "Height", "ICUType"]
SERIES = [v for v in BORNES if v not in STATIQUES + ["Urine", "MechVent"]] + ["SBP"]
VAR_SAPS = ["HR", "SBP", "Temp", "RespRate", "BUN", "HCT", "WBC", "Glucose", "K", "Na", "HCO3", "GCS"]
SIGNES_VITAUX = ["HR", "SBP", "Temp", "RespRate", "GCS"]

# Table du code officiel saps_score.m (I. Silva, 2012). Bornes inférieures des classes,
# rendues contiguës : la table d'origine laisse des trous entre entiers (ex. 38,45 °C).
# BUN et Glucose : le code officiel les rend déjà contiguës par la borne HAUTE de la
# classe précédente ; on fait de même.
_s = lambda v: float(np.nextafter(v, np.inf))
TABLE = {"Age": ([-np.inf, 46, 56, 66, 76], [0, 1, 2, 3, 4]),
 "HR": ([-np.inf, 40, 55, 70, 110, 140, 180], [4, 3, 2, 0, 2, 3, 4]),
 "SBP": ([-np.inf, 55, 80, 150, 190], [4, 2, 0, 2, 4]),
 "Temp": ([-np.inf, 30, 32, 34, 36, 38.5, 39, 41], [4, 3, 2, 1, 0, 1, 3, 4]),
 "RespRate": ([-np.inf, 6, 10, 12, 25, 35, 50], [4, 2, 1, 0, 1, 3, 4]),
 "Urine": ([-np.inf, 200, 500, 700, 3500, 5000], [4, 3, 2, 0, 1, 2]),
 "BUN": ([-np.inf] + [_s(k * 2.8) for k in (3.4, 7.4, 28.9, 35.9, 54.9)], [1, 0, 1, 2, 3, 4]),
 "HCT": ([-np.inf, 20, 30, 46, 50, 60], [4, 2, 0, 1, 2, 4]),
 "WBC": ([-np.inf, 1, 3, 15, 20, 40], [4, 2, 0, 1, 2, 4]),
 "Glucose": ([-np.inf] + [_s(k * 18) for k in (1.5, 2.7, 3.8, 13.9, 27.7, 44.4)], [4, 3, 2, 0, 1, 3, 4]),
 "K": ([-np.inf, 2.5, 3, 3.5, 5.5, 6, 7], [4, 2, 1, 0, 2, 3, 4]),
 "Na": ([-np.inf, 110, 120, 130, 151, 156, 161, 180], [4, 3, 2, 0, 1, 2, 3, 4]),
 "HCO3": ([-np.inf, 5, 10, 20, 30, 40], [4, 3, 1, 0, 1, 4]),
 "GCS": ([-np.inf, 4, 7, 10, 13], [4, 3, 2, 1, 0])}


def points(var, x):
    b, p = TABLE[var]
    x = np.asarray(x, float)
    r = np.array(p, float)[np.clip(np.searchsorted(b, x, side="right") - 1, 0, len(p) - 1)]
    return np.where(np.isnan(x), np.nan, r)


def lire(dossier):
    lots = []
    for f in sorted(glob.glob(os.path.join(dossier, "*.txt"))):
        d = pd.read_csv(f)
        d["id"] = int(os.path.basename(f)[:-4])
        lots.append(d)
    ids = [int(l.id.iloc[0]) for l in lots]
    d = pd.concat(lots, ignore_index=True)
    d = d[d.Parameter.notna() & (d.Parameter != "RecordID")]
    h = d.Time.str.split(":", expand=True).astype(int)
    d["min"] = h[0] * 60 + h[1]
    return d[["id", "min", "Parameter", "Value"]].rename(columns={"Parameter": "v", "Value": "x"}), ids


def nettoyer(d, j):
    d = d.copy()
    inconnus = sorted(set(d.v) - set(BORNES))
    assert not inconnus, inconnus
    m = d.x == -1; j["moins_un"] = int(m.sum()); d.loc[m, "x"] = np.nan
    def corr(var, bas, haut, f):
        m = (d.v == var) & (d.x >= bas) & (d.x <= haut)
        j[f"corrige_{var}_{bas}"] = int(m.sum()); d.loc[m, "x"] = f(d.loc[m, "x"])
    corr("pH", 650, 800, lambda x: x / 100)
    corr("Temp", .5, 5, lambda x: x * 1.8 + 32)
    corr("Height", 300, 450, lambda x: x / 2.54)
    corr("Height", 1.2, 2.2, lambda x: x * 100)
    corr("FiO2", 21.001, 100, lambda x: x / 100)
    bas = d.v.map({k: b[0] for k, b in BORNES.items()}); haut = d.v.map({k: b[1] for k, b in BORNES.items()})
    hors = d.x.notna() & ((d.x < bas) | (d.x > haut))
    j["hors_bornes"] = {k: int(n) for k, n in d[hors].v.value_counts().items()}
    d.loc[hors, "x"] = np.nan
    d = d[d.x.notna()]
    u = d[d.v == "Urine"].groupby(["id", "min", "v"], as_index=False).x.sum()
    r = d[d.v != "Urine"].groupby(["id", "min", "v"], as_index=False).x.mean()
    d = pd.concat([r, u], ignore_index=True)
    n = 0
    for s, t in (("SysABP", "DiasABP"), ("NISysABP", "NIDiasABP")):
        p = d[d.v.isin([s, t])].pivot(index=["id", "min"], columns="v", values="x")
        if s in p and t in p:
            mauvais = p.index[p[s] <= p[t]]; n += len(mauvais)
            cle = pd.MultiIndex.from_frame(d[["id", "min"]])
            d = d[~(d.v.isin([s, t]) & cle.isin(mauvais))]
    j["systolique_sous_diastolique"] = n
    sbp = d[d.v.isin(["SysABP", "NISysABP"])].assign(v="SBP")
    return pd.concat([d, sbp], ignore_index=True)


def caracteristiques(d, ids, fin, inclus):
    w = d[(d["min"] <= fin) if inclus else (d["min"] < fin)].sort_values(["id", "v", "min"], kind="stable")
    col = {}
    s = w[w.v.isin(SERIES)]
    a = s.groupby(["id", "v"]).x.agg(["first", "last", "min", "max", "mean", "size"]).unstack("v")
    for v in SERIES:
        for st in ("first", "last", "min", "max", "mean"):
            col[f"{v}__{st}"] = a[(st, v)].reindex(ids) if (st, v) in a else pd.Series(np.nan, ids)
        col[f"n__{v}"] = (a[("size", v)].reindex(ids).fillna(0) if ("size", v) in a else pd.Series(0., ids))
    u = w[w.v == "Urine"].groupby("id").x.agg(["sum", "size"])
    col["Urine__total"] = u["sum"].reindex(ids); col["n__Urine"] = u["size"].reindex(ids).fillna(0)
    col["MechVent"] = (w[w.v == "MechVent"].groupby("id").x.max().reindex(ids).fillna(0) > 0).astype(float)
    for v in STATIQUES:
        col[v] = d[d.v == v].sort_values("min", kind="stable").groupby("id").x.first().reindex(ids)
    F = pd.DataFrame(col, index=ids)
    pts = {"Age": points("Age", F.Age), "Urine": points("Urine", F.Urine__total)}
    for v in VAR_SAPS:
        pts[v] = np.fmax(points(v, F[f"{v}__min"]), points(v, F[f"{v}__max"]))
    pts["RespRate"] = np.where(F.MechVent > 0, 3., pts["RespRate"])     # ventilé : 3 points
    P = pd.DataFrame(pts, index=ids)
    F["SAPS_recalcule"] = P.fillna(0).sum(axis=1); F["SAPS_manquants"] = P.isna().sum(axis=1)
    F["sans_signes_vitaux"] = (F[[f"n__{v}" for v in SIGNES_VITAUX]].sum(axis=1) == 0).astype(int)
    F.index.name = "id"
    return F


def main(a):
    os.makedirs(a.out, exist_ok=True); J = {}
    for lot in "abc":
        j = {}; d, ids = lire(os.path.join(a.data, f"set-{lot}"))
        assert len(ids) == len(set(ids)); j["sejours"] = len(ids); j["lignes"] = len(d)
        j["sans_aucune_mesure"] = len(set(ids) - set(d[~d.v.isin(STATIQUES + ["Weight"])].id))
        d = nettoyer(d, j)
        for nom, fin, inc in (("24", 1440, False), ("48", 2880, True)):
            F = caracteristiques(d, ids, fin, inc)
            F.to_csv(os.path.join(a.out, f"{lot}_{nom}.csv.gz"), compression={"method": "gzip", "mtime": 0})
            j[f"sans_signes_vitaux_{nom}h"] = int(F.sans_signes_vitaux.sum())
            j[f"saps_complet_{nom}h"] = int((F.SAPS_manquants == 0).sum())
        J[lot] = j; print(lot, json.dumps(j, ensure_ascii=False), flush=True)
    json.dump(J, open(os.path.join(a.out, "journal_nettoyage.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--data", default="brut"); p.add_argument("--out", default="data")
    main(p.parse_args())
