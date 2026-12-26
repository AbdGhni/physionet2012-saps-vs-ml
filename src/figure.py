"""Figure du README, à partir de results/resultats.json."""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
r = json.load(open("results/resultats.json", encoding="utf-8"))
v = lambda x: f"{x:.3f}".replace(".", ",")
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
L = [("M0", "SAPS-I (1984)\n24 h", "#5b6670"), ("M1_saps24", "logistique\nmêmes variables, 24 h", "#2f6fa8"), ("M2_saps24", "arbres\nmêmes variables, 24 h", "#c4452f"),
     ("M2_tout24", "arbres\ntoutes variables, 24 h", "#c4452f"), ("M2_tout48", "arbres\ntoutes variables, 48 h", "#c4452f")]
for i, (m, n, c) in enumerate(L[::-1]):
    a, (b, h) = r["modeles"][m]["auroc"], r["modeles"][m]["ic95"]
    ax[0].plot([b, h], [i, i], color=c, lw=2); ax[0].plot(a, i, "o", color=c, ms=8); ax[0].text(a, i + .2, v(a), ha="center", fontsize=9)
ax[0].set_yticks(range(5), [n for _, n, _ in L[::-1]], fontsize=8); ax[0].set_ylim(-.5, 4.6); ax[0].set_xlim(.62, .9)
ax[0].set_xlabel("AUROC, 8 000 séjours de test (IC 95 %)"); ax[0].set_title("Variables du SAPS-I : arbres et logistique\néquivalents en AUROC (marge ±0,02)", fontsize=10)
U = list(r["par_unite"])
for d, m, c, n in ((-.13, "M0", "#5b6670", "SAPS-I recalibré"), (.13, "M2_saps24", "#c4452f", "arbres, mêmes variables")):
    for i, u in enumerate(U):
        o = r["par_unite"][u][m]["OE"]; ax[1].plot([i + d] * 2, o["ic95"], color=c, lw=2); ax[1].plot(i + d, o["valeur"], "o", color=c, ms=7, label=n if i == 0 else None)
ax[1].axhline(1, color="#777", lw=1, ls=":"); ax[1].set_ylim(0, 1.75)
ax[1].set_xticks(range(4), [f"{u}\n({r['par_unite'][u]['deces']} décès)" for u in U], fontsize=8)
ax[1].set_ylabel("décès observés / décès prédits"); ax[1].set_title("Bien calibré en moyenne\nne veut pas dire bien calibré partout", fontsize=10); ax[1].legend(fontsize=8, loc="lower right")
for a in ax: a.grid(alpha=.3); a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("results/figure.png", dpi=140)
