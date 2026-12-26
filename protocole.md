# Protocole : à données égales, que gagne l'apprentissage sur un score de 1984 ?

Version corrigée après relecture, figée avant toute ouverture des issues de test.
**Set-a a déjà été exploré** (AUROC en validation croisée) : le critère C1 y est
largement positif, et ce protocole est écrit en le sachant.

## Données
PhysioNet/CinC Challenge 2012 : 12 000 patients de 15 ans et plus, premier séjour,
au moins 48 h en réanimation. Set-a (4 000) pour l'entraînement et le réglage ;
set-b et set-c (8 000) pour le test. Même source, répartition aléatoire : c'est un
test interne, ni temporel ni externe. Aucun séjour n'est exclu.

## Nettoyage, figé (`src/preparer.py`)
-1 = manquant ; corrections d'unité listées ; bornes de plausibilité ; hors bornes =
manquant, jamais écrêté. Mesures simultanées : moyenne ; urine : somme.
Fenêtre principale [0 h, 24 h[, secondaire [0 h, 48 h].
Interdits en entrée : RecordID, Survival, Length_of_stay, SAPS-I et SOFA fournis.

## Modèles
- **M0** : SAPS-I recalculé sur 24 h avec la table du code officiel du challenge,
  sous-score manquant = 0 point (y compris l'urine absente, à laquelle le code officiel
  donnerait 4 points), recalibré par régression logistique.
- **M1** : régression logistique pénalisée avec splines et indicateurs de manque.
- **M2** : arbres de gradient (HistGradientBoosting).
M1 et M2 : 12 réglages essayés chacun, 5 plis, perte logarithmique, set-a seul.
Ni pondération ni rééquilibrage des classes.

## Contrastes, tous publiés
| | Contraste d'AUROC | Question |
|---|---|---|
| **C1, principal** | M2 − M0, variables du SAPS-I, 24 h | apprendre contre additionner des points |
| C2 | M2 − M1, mêmes variables, 24 h | interactions et flexibilité des arbres, au-delà d'effets additifs non linéaires |
| C3 | M2 toutes variables − M2 variables du SAPS-I, 24 h | plus de variables |
| C4 | M2 48 h − M2 24 h, toutes variables | plus de temps |

Intervalle : 2 000 bootstraps appariés, stratifiés sur l'issue, modèle figé.
**Lecture officielle : cet intervalle.** Un second, avec 200 réentraînements sur set-a
rééchantillonné, est une sensibilité, non centrée sur l'estimation (un rééchantillon
contient environ 63 % de séjours distincts).
Lecture, avec un seuil de 0,02 qui est un jugement : utile si la borne basse dépasse
0,02 ; défavorable si la borne haute est sous -0,02 ; équivalent si l'intervalle tient dans ±0,02 ; non conclu sinon.

## Secondaire
Calibration (O/E, ordonnée, pente, Brier), AUPRC avec prévalence ; calibration par
type d'unité, une seule interaction globale. Ablation de l'information de manque :
avec comptes ; sans comptes ; dernière valeur seule ; dernière valeur seule, manques remplacés par tirage
aléatoire (10 fois) ; comptes seuls. Sensibilités : SAPS-I fourni en cas complets ;
sans durée de séjour à -1 ; sans séjours dépourvus de signes vitaux ; sans décès
à 2 jours ou moins.

Exploratoires : M1 contre M0, et C2 refait avec toutes les variables à 24 h et 48 h.
Calibration et sensibilités : 500 tirages. Les sensibilités portent sur C1 à C4 ; la
dernière menace surtout C4, car la fenêtre de 48 h touche ces décès.

## Précisions
M2 et M1 reçoivent première, dernière, min, max et moyenne des variables du SAPS-I ; le
score n'en utilise que le min et le max. Pressions invasive et non invasive : deux mesures
distinctes, même à la même minute. Grille des arbres élargie avant le gel, car le premier
optimum était au bord.

## Verrou
`entrainer.py` écrit les prédictions b et c et leurs empreintes SHA-256 sans ouvrir
les issues. L'ensemble est commité avant `evaluer.py`.

## Limites connues d'avance
Population choisie sur le futur : on évalue un modèle « à 24 h » sur des patients dont
on sait qu'ils resteront 48 h. Un seul hôpital, données anciennes. Limitations de soins
invisibles. État mesuré sous traitement. SAPS II, SAPS 3 et APACHE IV non calculables
faute de variables. Aucune revendication clinique.
