"""Réglage et entraînement sur set-a seul. Écrit les prédictions de set-b et set-c
et leurs empreintes. N'ouvre JAMAIS Outcomes-b.txt ni Outcomes-c.txt."""
import argparse, hashlib, json, os, time, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import SplineTransformer, StandardScaler
from preparer import SERIES, VAR_SAPS

BIN = ["Gender", "MechVent"]
ATTENDUS_DATA = [f"{l}_{h}.csv.gz" for l in "abc" for h in ("24", "48")] + ["journal_nettoyage.json"]
META = ["SAPS_recalcule", "SAPS_manquants", "sans_signes_vitaux"]
GR_ARBRES = [dict(learning_rate=.03, max_iter=it, max_leaf_nodes=f) for it in (150, 300, 600) for f in (3, 5, 8, 15)]
GR_LOGIT = [dict(C=float(c)) for c in np.logspace(-4, 1, 12)]


def colonnes(F, jeu):
    if jeu == "saps":
        return ["Age", "MechVent", "Urine__total"] + [c for c in F if c.split("__")[0] in VAR_SAPS]
    valeurs = [c for c in F if c not in META and not c.startswith("n__")]
    return {"tout": valeurs, "comptes": [c for c in F if c.startswith("n__")],
            "tout_comptes": valeurs + [c for c in F if c.startswith("n__")],
            "derniere": [c for c in valeurs if "__" not in c or c.endswith(("__last", "__total"))]}[jeu]


def faire(famille, p, X):
    if famille == "arbres":
        return HGB(random_state=0, early_stopping=False, min_samples_leaf=20, l2_regularization=1., **p)
    unite = [c for c in X if c == "ICUType"]; binaires = [c for c in X if c in BIN]
    cont = [c for c in X if c not in unite + binaires]
    from sklearn.preprocessing import OneHotEncoder
    ct = ColumnTransformer([
        ("sp", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                             SplineTransformer(n_knots=5, degree=3, knots="quantile", extrapolation="constant", include_bias=False),
                             StandardScaler()), cont),
        ("bi", make_pipeline(SimpleImputer(strategy="most_frequent"), StandardScaler()), binaires),
        ("un", OneHotEncoder(handle_unknown="ignore"), unite),
        ("na", make_pipeline(Manque(), StandardScaler()), list(X.columns))])
    return make_pipeline(ct, LogisticRegression(max_iter=3000, **p))


from sklearn.base import BaseEstimator, TransformerMixin
class Manque(BaseEstimator, TransformerMixin):
    """Indicateurs de manque : les arbres voient les NaN, la logistique doit aussi les voir."""
    def fit(self, X, y=None): self.n_ = X.shape[1]; return self
    def transform(self, X): return np.asarray(X.isna(), float)


def regler(famille, X, y):
    plis = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)); L = []
    for p in (GR_ARBRES if famille == "arbres" else GR_LOGIT):
        o = np.zeros(len(y))
        for tr, va in plis:
            o[va] = faire(famille, p, X).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
        L.append((log_loss(y, o), p))
    b = min(L, key=lambda t: t[0])
    return b[1], [dict(perte=round(l, 5), **p) for l, p in L]


def tirer(X, ref, rng):
    """Remplace chaque manque par une valeur observée tirée au hasard dans l'entraînement."""
    X = X.copy()
    for c in X:
        m = X[c].isna().values
        if m.any(): X.loc[m, c] = rng.choice(ref[c].dropna().values, m.sum())
    return X


def main(a):
    warnings.filterwarnings("ignore", category=UserWarning); t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    F = {(l, h): pd.read_csv(f"{a.data}/{l}_{h}.csv.gz", index_col=0) for l in "abc" for h in ("24", "48")}
    y = pd.read_csv(a.issues_a, index_col=0)["In-hospital_death"].reindex(F["a", "24"].index).values.astype(int)
    T = {h: pd.concat([F["b", h], F["c", h]]) for h in ("24", "48")}; A = {h: F["a", h] for h in ("24", "48")}
    P = pd.DataFrame(index=T["24"].index); P["lot"] = ["b"] * len(F["b", "24"]) + ["c"] * len(F["c", "24"])
    reg = {}
    m0 = LogisticRegression(C=1e6).fit(A["24"][["SAPS_recalcule"]].values, y)
    P["saps_score"] = T["24"].SAPS_recalcule; P["M0"] = m0.predict_proba(T["24"][["SAPS_recalcule"]].values)[:, 1]
    EXP = {"M2_saps24": ("arbres", "saps", "24"), "M1_saps24": ("logit", "saps", "24"), "M2_tout24": ("arbres", "tout", "24"),
           "M1_tout24": ("logit", "tout", "24"), "M2_tout48": ("arbres", "tout", "48"), "M1_tout48": ("logit", "tout", "48"),
           "abl_tout_comptes24": ("arbres", "tout_comptes", "24"), "abl_comptes24": ("arbres", "comptes", "24"),
           "abl_derniere24": ("arbres", "derniere", "24")}
    for n, (fam, jeu, h) in EXP.items():
        c = colonnes(A[h], jeu); p, tab = regler(fam, A[h][c], y); reg[n] = dict(choisi=p, essais=tab, n_variables=len(c))
        P[n] = faire(fam, p, A[h][c]).fit(A[h][c], y).predict_proba(T[h][c])[:, 1]
        print(f"{n:20s} {len(c):4d} var  perte CV {min(t['perte'] for t in tab):.4f}  {p}  {time.time()-t0:.0f}s", flush=True)
    c = colonnes(A["24"], "derniere"); rng = np.random.default_rng(0)
    for k in range(10):
        Xa, Xt = tirer(A["24"][c], A["24"][c], rng), tirer(T["24"][c], A["24"][c], rng)
        if k == 0: p, tab = regler("arbres", Xa, y); reg["abl_derniere_tirage24"] = dict(choisi=p, essais=tab, n_variables=len(c))
        P[f"abl_derniere_tirage24_{k}"] = faire("arbres", p, Xa).fit(Xa, y).predict_proba(Xt)[:, 1]
    P.to_csv(f"{a.out}/predictions.csv.gz", compression={"method": "gzip", "mtime": 0})
    noms = ["M2_saps24", "M1_saps24", "M2_tout24", "M2_tout48"]; R = np.zeros((a.reentrainements, len(noms), len(P)), np.float32)
    rng = np.random.default_rng(1)
    for b in range(a.reentrainements):
        i = np.concatenate([rng.choice(np.where(y == k)[0], (y == k).sum()) for k in (0, 1)])
        for m, n in enumerate(noms):
            fam, jeu, h = EXP[n]; c = colonnes(A[h], jeu)
            R[b, m] = faire(fam, reg[n]["choisi"], A[h][c]).fit(A[h][c].iloc[i], y[i]).predict_proba(T[h][c])[:, 1]
        if b % 25 == 0: print("réentraînement", b, f"{time.time()-t0:.0f}s", flush=True)
    np.savez_compressed(f"{a.out}/reentrainements.npz", noms=noms, p=R)
    json.dump(reg, open(f"{a.out}/reglages.json", "w"), indent=1, ensure_ascii=False)
    with open(f"{a.out}/EMPREINTES.txt", "w") as f:
        ici = os.path.dirname(os.path.abspath(__file__))
        for q in [f"{a.out}/{x}" for x in ("predictions.csv.gz", "reentrainements.npz", "reglages.json")] + [f"{ici}/{x}" for x in sorted(os.listdir(ici)) if x.endswith(".py")] + [f"{ici}/../protocole.md", a.issues_a] + [f"{a.data}/{x}" for x in ATTENDUS_DATA]:
            f.write(hashlib.sha256(open(q, "rb").read()).hexdigest() + "  " + os.path.basename(q) + "\n")
    print(f"fini {time.time()-t0:.0f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--data", default="data"); p.add_argument("--issues_a", default="brut/Outcomes-a.txt")
    p.add_argument("--out", default="results"); p.add_argument("--reentrainements", type=int, default=200); main(p.parse_args())
