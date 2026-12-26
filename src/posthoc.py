"""Analyses ajoutées APRÈS l'ouverture du test, à la demande de la relecture.
Aucun modèle n'est ajusté ; seules les prédictions figées sont relues."""
import argparse, json
import numpy as np, pandas as pd
from evaluer import auroc, ic, tirages
p = argparse.ArgumentParser(); p.add_argument("--issues", default="brut"); a = p.parse_args()
P = pd.read_csv("results/predictions.csv.gz", index_col=0)
O = pd.concat([pd.read_csv(f"{a.issues}/Outcomes-{l}.txt", index_col=0) for l in "bc"]).reindex(P.index)
y = O["In-hospital_death"].values.astype(int); R = {"avertissement": "post hoc, exploratoire", "C4_moins_C3": {}}
def ecart(yy, *poids_modeles, n=2000):
    f = lambda i: sum(w * auroc(yy[i], q[i]) for w, q in poids_modeles)
    return dict(delta=round(float(f(np.arange(len(yy)))), 4), ic95=ic([f(i) for i in tirages(yy, n)]))
for j in (None, 2, 5):
    m = np.ones(len(y), bool) if j is None else ~((y == 1) & O.Survival.between(0, j).values)
    s, t, h = (P[c].values[m] for c in ("M2_saps24", "M2_tout24", "M2_tout48"))
    R["C4_moins_C3"]["tous" if j is None else f"sans_deces_a_{j}_jours"] = dict(deces=int(y[m].sum()), C3=ecart(y[m], (1, t), (-1, s))["delta"], C4=ecart(y[m], (1, h), (-1, t))["delta"], **ecart(y[m], (1, h), (-2, t), (1, s)))
R["comptes_ajoutes_aux_valeurs"] = ecart(y, (1, P.abl_tout_comptes24.values), (-1, P.M2_tout24.values))
R["comptes_seuls_moins_SAPS"] = ecart(y, (1, P.abl_comptes24.values), (-1, P.M0.values))
R["deces_avec_survie_d_un_jour"] = int(((y == 1) & (O.Survival == 1)).sum())
json.dump(R, open("results/posthoc.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(R, indent=1, ensure_ascii=False))
