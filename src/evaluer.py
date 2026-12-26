"""Ouvre les issues de test, une fois les prédictions figées et leurs empreintes vérifiées."""
import argparse, hashlib, json, os
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2, rankdata

SEUIL = .02


def auroc(y, s):
    n1 = y.sum(); n0 = len(y) - n1
    return (rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def tirages(y, n, graine=0):
    r = np.random.default_rng(graine); g = [np.where(y == k)[0] for k in (0, 1)]
    for _ in range(n): yield np.concatenate([r.choice(k, len(k)) for k in g])


ic = lambda v: [round(float(q), 4) for q in np.percentile(v, [2.5, 97.5])]
def lecture(i): return "utile" if i[0] > SEUIL else "défavorable" if i[1] < -SEUIL else "équivalent" if i[0] > -SEUIL and i[1] < SEUIL else "non conclu"


def ajuste(X, y, off=0.):
    f = lambda b: np.logaddexp(0, X @ b + off).sum() - y @ (X @ b + off)
    g = lambda b: X.T @ (1 / (1 + np.exp(-(X @ b + off))) - y)
    r = minimize(f, np.zeros(X.shape[1]), jac=g, method="BFGS"); return r.x, -r.fun


def calibration(y, p):
    l = np.log(np.clip(p, 1e-6, 1 - 1e-6)); l -= np.log1p(-np.clip(p, 1e-6, 1 - 1e-6)); u = np.ones((len(y), 1))
    return dict(OE=y.sum() / p.sum(), ordonnee=ajuste(u, y, l)[0][0], pente=ajuste(np.c_[u, l], y)[0][1])


def bloc_calibration(y, p, n=500):
    c = calibration(y, p); r = np.random.default_rng(0); B = []
    for _ in range(n):
        i = r.integers(0, len(y), len(y)); B.append(calibration(y[i], p[i]))
    return {k: dict(valeur=round(float(v), 3), ic95=ic([b[k] for b in B])) for k, v in c.items()}


def main(a):
    ici = os.path.dirname(os.path.abspath(__file__)); sha = lambda q: hashlib.sha256(open(q, "rb").read()).hexdigest()
    if os.path.exists(f"{a.res}/resultats.json"): raise SystemExit("le test a déjà été ouvert : resultats.json existe")
    G = dict(l.split()[::-1] for l in open(f"{a.res}/EMPREINTES.txt") if l.strip())
    requis = {f"{l}_{h}.csv.gz" for l in "abc" for h in ("24", "48")} | {"journal_nettoyage.json", "Outcomes-a.txt", "protocole.md", "predictions.csv.gz",
              "reentrainements.npz", "reglages.json", "preparer.py", "entrainer.py", "evaluer.py"}
    if set(G) != requis: raise SystemExit(f"liste d'empreintes incomplète ou inattendue : {set(G) ^ requis}")
    for n, h in G.items():
        q = next((c for c in (f"{a.res}/{n}", f"{ici}/{n}", f"{ici}/../{n}", f"{a.data}/{n}", f"{a.issues_a}/{n}") if os.path.exists(c)), None)
        if q is None or sha(q) != h: raise SystemExit(f"absent ou modifié depuis le gel : {n}")
    P = pd.read_csv(f"{a.res}/predictions.csv.gz", index_col=0)
    O = pd.concat([pd.read_csv(f"{a.issues}/Outcomes-{l}.txt", index_col=0) for l in "bc"]).reindex(P.index)
    F = pd.concat([pd.read_csv(f"{a.data}/{l}_24.csv.gz", index_col=0) for l in "bc"]).reindex(P.index)
    assert O["In-hospital_death"].notna().all(); y = O["In-hospital_death"].values.astype(int)
    from sklearn.metrics import average_precision_score, brier_score_loss
    M = [c for c in P if c not in ("lot", "saps_score")]; R = dict(n=len(y), deces=int(y.sum()), prevalence=round(y.mean(), 4), seuil_utilite=SEUIL, empreintes_issues={f"Outcomes-{l}.txt": sha(f"{a.issues}/Outcomes-{l}.txt") for l in "bc"})
    I = list(tirages(y, a.tirages)); B = {m: np.array([auroc(y[i], P[m].values[i]) for i in I]) for m in M}
    R["modeles"] = {m: dict(auroc=round(auroc(y, P[m].values), 4), ic95=ic(B[m]), auprc=round(average_precision_score(y, P[m]), 4), brier=round(brier_score_loss(y, P[m]), 4)) for m in M}
    C = {"C1_principal": ("M2_saps24", "M0"), "C2": ("M2_saps24", "M1_saps24"), "C3": ("M2_tout24", "M2_saps24"), "C4": ("M2_tout48", "M2_tout24"),
         "explo_logit_contre_saps": ("M1_saps24", "M0"), "explo_C2_tout24": ("M2_tout24", "M1_tout24"), "explo_C2_tout48": ("M2_tout48", "M1_tout48")}
    Z = np.load(f"{a.res}/reentrainements.npz"); nz = list(Z["noms"]); J = list(tirages(y, len(Z["p"]), 7)); R["contrastes"] = {}
    for k, (u, v) in C.items():
        i = ic(B[u] - B[v]); d = dict(modeles=[u, v], delta=round(auroc(y, P[u].values) - auroc(y, P[v].values), 4), ic95=i, lecture=lecture(i))
        if u in nz and (v in nz or v == "M0"):
            w = [auroc(y[j], Z["p"][b, nz.index(u)][j]) - auroc(y[j], P["M0"].values[j] if v == "M0" else Z["p"][b, nz.index(v)][j]) for b, j in enumerate(J)]
            d["ic95_avec_reentrainement"] = ic(w); d["note"] = "lecture officielle : modèle figé ; l'intervalle avec réentraînement est une sensibilité"
        for l in "bc":
            m = (P.lot == l).values; d[f"delta_{l}"] = round(auroc(y[m], P[u].values[m]) - auroc(y[m], P[v].values[m]), 4)
        R["contrastes"][k] = d
    ab = [f"abl_derniere_tirage24_{k}" for k in range(10)]
    R["ablation"] = {**{n: R["modeles"][n]["auroc"] for n in ("M2_tout24", "abl_tout_comptes24", "abl_comptes24", "abl_derniere24")},
                     "derniere_tirage_moyenne_10": round(float(np.mean([R["modeles"][n]["auroc"] for n in ab])), 4), "derniere_tirage_etendue": [min(R["modeles"][n]["auroc"] for n in ab), max(R["modeles"][n]["auroc"] for n in ab)]}
    prin = ["M0", "M1_saps24", "M2_saps24", "M2_tout24", "M2_tout48"]
    R["calibration"] = {m: bloc_calibration(y, P[m].values) for m in prin}
    unite = F.ICUType.astype(int).values; R["par_unite"] = {}
    for t, nom in {1: "coronarienne", 2: "chirurgie cardiaque", 3: "médicale", 4: "chirurgicale"}.items():
        m = unite == t; R["par_unite"][nom] = dict(n=int(m.sum()), deces=int(y[m].sum()), **{q: dict(auroc=round(auroc(y[m], P[q].values[m]), 4), **bloc_calibration(y[m], P[q].values[m])) for q in ("M0", "M2_saps24")})
    R["interaction_unite"] = {}
    for q in ("M0", "M2_saps24"):
        p = np.clip(P[q].values, 1e-6, 1 - 1e-6); l = np.log(p / (1 - p)); D = np.eye(4)[unite - 1]
        s = ajuste(np.c_[np.ones(len(y)), l], y)[1]; g = ajuste(np.c_[D, D * l[:, None]], y)[1]; R["interaction_unite"][q] = dict(rapport_vraisemblance=round(2 * (g - s), 2), ddl=6, p=float(chi2.sf(2 * (g - s), 6)))
    R["sensibilites"] = {}; S = {"saps_fourni_cas_complets": (O["SAPS-I"] >= 0).values, "sans_duree_moins_un": (O.Length_of_stay >= 0).values,
         "sans_sejours_sans_signes_vitaux": (F.sans_signes_vitaux == 0).values, "sans_deces_a_2_jours": ~((y == 1) & O.Survival.between(0, 2).values)}
    for k, m in S.items():
        ref = O["SAPS-I"].values if k == "saps_fourni_cas_complets" else P["M0"].values; yy = y[m]
        w = [auroc(yy[i], P["M2_saps24"].values[m][i]) - auroc(yy[i], ref[m][i]) for i in tirages(yy, 500)]
        R["sensibilites"][k] = dict(n=int(m.sum()), deces=int(yy.sum()), C1_contre_reference=round(auroc(yy, P["M2_saps24"].values[m]) - auroc(yy, ref[m]), 4), ic95=ic(w), reference="SAPS-I fourni" if k == "saps_fourni_cas_complets" else "M0")
        K = list(tirages(yy, 500)); R["sensibilites"][k]["contrastes"] = {}
        for c in ("C1_principal", "C2", "C3", "C4"):
            u, v = (P[z].values[m] for z in C[c]); e = [auroc(yy[i], u[i]) - auroc(yy[i], v[i]) for i in K]
            R["sensibilites"][k]["contrastes"][c] = dict(delta=round(auroc(yy, u) - auroc(yy, v), 4), ic95=ic(e))
    json.dump(R, open(f"{a.res}/resultats.json", "w"), indent=1, ensure_ascii=False); print(json.dumps({k: R[k] for k in ("n", "deces", "contrastes", "ablation")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--data", default="data"); p.add_argument("--issues", default="brut"); p.add_argument("--issues_a", default="brut"); p.add_argument("--res", default="results"); p.add_argument("--tirages", type=int, default=2000); main(p.parse_args())
