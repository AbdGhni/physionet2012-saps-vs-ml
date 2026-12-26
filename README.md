# Mortalité en réanimation : battre un score de 1984 est facile, battre une régression logistique l'est moins

À partir des mêmes variables et des mêmes 24 premières heures, mais résumées plus finement,
des arbres de gradient font beaucoup mieux que le score SAPS-I pour prédire la mortalité
hospitalière : AUROC 0,814 contre 0,669. Mais une régression logistique avec splines fait 0,809 :
l'écart, +0,004 [−0,002 ; 0,011], tient dans la marge de ±0,02 fixée avant le test. Cette marge
est un jugement, pas un seuil clinique. L'équivalence vaut pour l'AUROC, avec ces variables et
4 000 séjours d'entraînement.

![résultats](results/figure.png)

## Résultats

Test : 8 000 séjours, 1 153 décès (14,4 %). Entraînement et réglage : 4 000 autres.

| Contraste d'AUROC | Écart | IC 95 % | Avec réentraînement | Lecture (seuil 0,02) |
|---|---|---|---|---|
| **C1, principal** : arbres − SAPS-I, mêmes variables, 24 h | **+0,144** | [0,128 ; 0,161] | [0,119 ; 0,154] | utile |
| C2 : arbres − logistique, mêmes variables, 24 h | +0,004 | [−0,002 ; 0,011] | [−0,005 ; 0,017] | équivalent |
| C3 : toutes les variables − celles du SAPS-I, 24 h | +0,018 | [0,012 ; 0,024] | [0,003 ; 0,024] | non conclu |
| C4 : 48 h − 24 h, toutes les variables | +0,034 | [0,027 ; 0,042] | [0,025 ; 0,047] | utile |

Lecture officielle : IC 95 %, modèle figé. L'intervalle avec réentraînement est une analyse de
sensibilité, non centrée sur l'estimation.

| Modèle | AUROC | AUPRC | Brier |
|---|---|---|---|
| SAPS-I recalculé puis recalibré | 0,669 | 0,277 | 0,116 |
| Logistique, variables du SAPS-I, 24 h | 0,809 | 0,409 | 0,103 |
| Arbres, variables du SAPS-I, 24 h | 0,814 | 0,408 | 0,103 |
| Arbres, toutes les variables, 24 h | 0,832 | 0,452 | 0,099 |
| Arbres, toutes les variables, 48 h | 0,866 | 0,555 | 0,089 |

**C1 était attendu.** Le lot d'entraînement, exploré avant d'écrire le protocole, le montrait déjà. Le score additionne
des points entiers fixés en 1984 ; presque tout modèle ajusté ici le dépasse, y compris la
logistique (+0,140). Les modèles reçoivent aussi la première, la dernière et la moyenne de
chaque variable, là où le score n'utilise que les extrêmes.

**C2 est le résultat utile.** Une fois les variables et la fenêtre fixées, passer d'une
logistique avec splines à des arbres n'apporte pas de gain utile au sens du seuil choisi. Avec
toutes les variables, l'écart exclut zéro mais reste sous ce seuil (exploratoire : +0,011
à 24 h, +0,013 à 48 h).

**Plus de variables, puis plus de temps.** Ajouter plus de vingt variables à 24 h apporte +0,018 :
le gain est positif, mais on ne peut ni affirmer ni exclure qu'il dépasse 0,02. Prolonger ensuite
la fenêtre à 48 h apporte +0,034. Ces deux gains ne se comparent pas directement : ils sont mesurés
dans un ordre fixé, et à 48 h on est plus près de l'issue. L'écart entre eux s'efface d'ailleurs
quand on retire les décès à cinq jours ou moins (analyse ajoutée après coup, `src/posthoc.py`).

## La calibration moyenne cache les unités

| Unité | Décès / séjours | Observés/prédits, SAPS-I | Observés/prédits, arbres |
|---|---|---|---|
| Coronarienne | 143 / 1 192 | 0,98 [0,85 ; 1,12] | 0,90 [0,79 ; 1,03] |
| Chirurgie cardiaque | 80 / 1 656 | **0,31** [0,24 ; 0,38] | **0,71** [0,56 ; 0,86] |
| Médicale | 577 / 2 812 | **1,48** [1,38 ; 1,58] | **1,15** [1,08 ; 1,23] |
| Chirurgicale | 353 / 2 340 | 1,11 [1,01 ; 1,21] | **1,27** [1,16 ; 1,38] |

En moyenne, le SAPS-I recalibré prédit le bon nombre de décès. Par unité, il en prédit 260 en
chirurgie cardiaque pour 80 observés, et trop peu en médecine. Les arbres réduisent l'écart dans ces
deux unités, sans le supprimer, et font moins bien en chirurgie. La calibration diffère selon l'unité
pour les deux modèles (interaction globale, p < 0,001). Les intervalles par unité ne sont pas corrigés
pour la multiplicité, et celui de la chirurgie cardiaque repose sur 80 décès. Aucun des deux modèles ne
reçoit le type d'unité ; rien ici ne montre que l'ajouter suffirait.

| Modèle | Observés/prédits | Ordonnée | Pente |
|---|---|---|---|
| SAPS-I recalibré | 1,04 [0,98 ; 1,09] | 0,04 [−0,02 ; 0,10] | 1,02 [0,91 ; 1,12] |
| Logistique, variables du SAPS-I, 24 h | 1,04 [0,99 ; 1,09] | 0,06 [−0,01 ; 0,12] | 1,02 [0,96 ; 1,08] |
| Arbres, variables du SAPS-I, 24 h | 1,10 [1,05 ; 1,15] | 0,13 [0,07 ; 0,20] | 1,01 [0,96 ; 1,07] |
| Arbres, toutes les variables, 24 h | 1,04 [0,99 ; 1,09] | 0,06 [−0,01 ; 0,13] | 1,11 [1,05 ; 1,18] |
| Arbres, toutes les variables, 48 h | 1,06 [1,02 ; 1,12] | 0,10 [0,03 ; 0,18] | 1,06 [1,01 ; 1,12] |

En médecine, la pente des arbres est de 0,83 [0,75 ; 0,93] : leurs prédictions y sont trop
contrastées. Un intervalle contenant 1 ne prouve pas la calibration.

## Ce que disent les mesures absentes

Le nombre de mesures par variable, sans aucune valeur, donne déjà 0,719 : mieux que le SAPS-I. La
façon dont un patient est mesuré porte donc un signal, qui peut refléter sa gravité, son unité ou les
pratiques du service ; ces données ne permettent pas de trancher. Ajouté aux valeurs, ce signal
n'apporte que +0,008.

| Arbres, 24 h | AUROC |
|---|---|
| Toutes les variables + nombres de mesures | 0,840 |
| Toutes les variables | 0,832 |
| Dernière valeur seule | 0,830 |
| Dernière valeur seule, manques remplacés par tirage au hasard (10 fois) | 0,815 [étendue 0,811 à 0,818] |
| Nombres de mesures seuls | 0,719 |

« Toutes les variables » et « dernière valeur seule » laissent les cases vides visibles, et les arbres
s'en servent. Le tirage au hasard efface cette information mais ajoute du bruit : la baisse de 0,830 à
0,815 mélange les deux effets.

## Limites

- **Population choisie sur le futur.** Tous les patients sont restés au moins 48 h. Un modèle
  « à 24 h » est donc évalué sur des patients dont on sait qu'ils seront encore là le lendemain.
- **Test interne.** Les trois lots viennent de la même source, répartis au hasard. Rien ici ne
  dit ce que vaudraient ces modèles dans un autre hôpital ou à une autre époque.
- **Un seul hôpital, données anciennes.**
- **Entraînement sur 4 000 séjours.** Avec davantage de données, l'écart entre arbres et logistique
  pourrait changer.
- **Aucune mesure d'utilité clinique** : ni seuil, ni courbe de décision. Une AUROC plus haute ne dit
  pas qu'un modèle aiderait à décider.
- **Équité non évaluée** : aucune analyse par sexe ou par âge.
- **Dates de décès incohérentes** : 59 décès du test ont une survie d'un jour, malgré 48 h de présence.
- **Un adversaire faible.** SAPS II, SAPS 3 et APACHE IV sont les comparateurs actuels ; il
  manque les antécédents et le type d'admission pour les calculer.
- **Les limitations de soins sont invisibles** : le modèle prédit en partie des décisions.
- **État mesuré sous traitement** : sédation, vasopresseurs et ventilation modifient les valeurs.
- **SAPS-I recalculé**, corrélé à 0,97 avec celui fourni sur les cas complets de l'entraînement.
  Urine absente = 0 point, là où le code officiel en donnerait 4. Contre le score fourni, sur
  les 7 672 séjours où il existe, l'écart est de +0,151 [0,136 ; 0,166].
- **Le seuil de 0,02 est un jugement**, pas un seuil clinique. C2 à C4 sont secondaires, sans
  correction de multiplicité. Avec réentraînement, l'intervalle de C2 reste sous ce seuil.
- **Bornes de nettoyage** choisies par expertise ; aucun balayage de sensibilité.

Les lectures ne changent pas sans les séjours à durée inconnue, sans ceux dépourvus de signes vitaux,
ni sans les décès à deux jours ou moins : C1 entre +0,140 et +0,148 ; C2 au plus +0,004 ; C3 entre
+0,018 et +0,021, toujours non conclu ; C4 entre +0,030 et +0,034. Sans les décès à deux jours ou
moins, C4 ne passe le seuil que de justesse (borne basse 0,021).

Travail de méthodologie, sans usage clinique.

## Les prédictions ont été figées avant l'évaluation

Le commit [`a81bcd9`](https://github.com/AbdGhni/physionet2012-saps-vs-ml/commit/a81bcd9d7113e590204f8ea4e1e022c7fdff02ed) contient le
protocole, le code, les prédictions des 8 000 séjours et leurs empreintes SHA-256. Il a été poussé
avant le calcul des résultats, et le script d'entraînement ne lit jamais les issues de test.
`evaluer.py` refuse de tourner si un des fichiers listés a changé.

Ce que chacun peut vérifier : les prédictions évaluées sont celles du commit, et aucun résultat n'y
figure. Ce qui repose sur ma parole : ne pas avoir consulté avant les issues, qui sont publiques. Elles
ont été relues ensuite, pour contrôler les calculs, sans modifier aucun modèle.

## Reproduire

```bash
pip install -r requirements.txt matplotlib
# télécharger set-a, set-b, set-c et les trois fichiers Outcomes dans brut/
python src/preparer.py  --data brut --out data
python src/entrainer.py --data data --issues_a brut/Outcomes-a.txt --out nouveau   # ~15 min, 2 cœurs
python src/evaluer.py   --data data --issues brut --issues_a brut --res nouveau
python src/figure.py    # redessine la figure depuis results/, pas depuis nouveau/
python src/posthoc.py --issues brut
```

## Données

PhysioNet/Computing in Cardiology Challenge 2012, v1.0.0
(https://physionet.org/content/challenge-2012/1.0.0/). Silva I. *et al.*, « Predicting In-Hospital
Mortality of ICU Patients », *Computing in Cardiology* 2012. Table du SAPS-I : `saps_score.m`,
publié avec le challenge, d'après Le Gall *et al.*, *Critical Care Medicine* 1984.
Code sous licence MIT. Données sous Open Data Commons Attribution License v1.0, non redistribuées ici.
