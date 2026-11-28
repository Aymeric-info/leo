# Politique B v1 — plusieurs traits courbes

Ce document garde les chiffres et les raisons de la v1 de `Leo-Paint-SO101` (contrat : `CONTRACTS.md`, section
*Politique B — v1*). Ceux de la v0 restent dans `docs/paint_v0.md`. Runs, dans `outputs/politic_b/exp/` :

| Run | Contenu |
|---|---|
| `11-15-2026-16-32-straight` | `Leo-Paint-Straight-SO101`, 5 000 itérations (v0, épisodes de 16 s) |
| `11-15-2026-19-43-zero-shot-default` | ce modèle évalué sans réentraînement sur la bibliothèque `default` v0 |
| `11-16-2026-19-28-library-v1` | enregistrement de la bibliothèque `default` v1 |
| `11-16-2026-19-32-curves` | `Leo-Paint-SO101` v1 entraîné de zéro, arrêté à 8 000 itérations ; évaluations `eval_<tag>` |

## Point de départ : le zéro-shot du trait droit

Le modèle entraîné sur un seul trait droit, évalué sur la bibliothèque `default` v0 (2 048 épisodes par départ) :

| Départ `begin` | Fidélité | Manque | Excès | Succès |
|---|---|---|---|---|
| 1 trait | 0,79 | 0,16 | 0,08 | 0,79 |
| 2 traits | 0,64 | 0,30 | 0,07 | 0,49 |
| 3 traits | 0,54 | 0,41 | 0,07 | 0,39 |

La forme compte peu (fidélité de 0,64 à 0,67 d'une forme à l'autre, au départ `begin`) ; le nombre de traits compte :
le manque croît avec lui, l'excès non. Le bras ne commet pas d'erreur de trait : il ne va pas chercher les traits
suivants. Partir d'un instant quelconque (`anywhere`, souvent entre deux traits) réduit l'écart (3 traits : 0,78).

## Ce qui change en v1

**Une tâche, pas une sœur.** `Leo-Paint-SO101` lisait déjà 1 à 3 traits de quatre formes ; elle n'avait jamais été
entraînée. La v1 enrichit son tirage plutôt que d'ajouter une tâche (une bibliothèque, des familles et un contrat de
plus).

**Le cercle.** L'arc s'arrête à trois quarts de tour ; le cercle est un tour complet qui se referme, de rayon 1 à
2 cm. Sa longueur vient de son rayon : la borne de 1,5 à 7 cm des autres formes en ferait des cercles de 1 à 1,1 cm
au plus (rayon de courbure ≥ 1 cm). Une peinture garde une seule forme pour tous ses traits : les familles
`<traits>_<forme>` restent le grain du tirage, et la forme ne change presque pas la fidélité.

**Les parts du nombre de traits** passent de 50, 30, 20 % à 20, 40, 40 %. Le tirage des familles se fait à parts
égales entre familles présentes : ces parts ne changent pas la fréquence d'entraînement de chaque famille, seulement
le nombre de peintures distinctes dans chacune. Elles vont là où les combinaisons sont les plus nombreuses.

**Épisode de 20 s au lieu de 16.** Le chemin du peintre doit tenir dans l'épisode moins 1 s ; ses vitesses sont
relevées, jusqu'à 4 cm/s, quand il ne tient pas. Durée du chemin, 20 000 peintures tirées (sans simulateur) :

| Réglage | 3 traits, hors cercle (moyenne, max) | 3 cercles (moyenne, max) | 3 cercles plus longs que l'épisode |
|---|---|---|---|
| 16 s, cercles de 1 à 1,6 cm | 10,1 à 11,0 s ; 15,3 s | 14,4 s ; 16,0 s | une partie, écartée à l'enregistrement |
| 16 s, cercles de 1 à 1,4 cm, relèvement répété | 10,1 à 11,0 s ; 15,1 s | 14,1 s ; 15,1 s | aucun |
| 20 s, cercles de 1 à 2 cm, relèvement répété | 10,1 à 11,1 s ; 19,0 s | 16,7 s ; 19,1 s | aucun |

À 16 s, trois cercles occupaient tout l'épisode, sans marge pour la politique, et les plus grands étaient perdus. Les
20 s rendent cette marge et autorisent des cercles de 2 cm.

**Le relèvement des vitesses** appliquait un seul facteur à tous les traits puis plafonnait à 4 cm/s : un trait déjà
rapide plafonnait, et le chemin ne tenait toujours pas. Il est maintenant répété sur les traits restés sous le plafond.

**Bibliothèque** : 6 000 peintures au lieu de 4 000, pour 15 genres (3 nombres de traits × 5 formes) au lieu de 12.
L'ancienne est gardée sous `paint_library/default_v0.pt`.

## Bibliothèque `default` v1

| Bibliothèque | Exécutions gardées | Pinceau perdu | Hors fenêtre | Pixels peints (moyenne) |
|---|---|---|---|---|
| `default` v0 | 94,7 % de 4 352 | 82 (1,9 %) | 146 (3,4 %) | 285 à 322 selon la forme |
| `default` v1 | 91,4 % de 6 656 | 321 (4,8 %) | 247 (3,7 %) | 359 à 408 hors cercle, 711 pour le cercle |

Peintures par genre (1, 2, 3 traits) :

| Forme | segment | arc | quadratic | cubic | circle |
|---|---|---|---|---|---|
| 1 trait | 240 | 273 | 219 | 274 | 246 |
| 2 traits | 489 | 517 | 494 | 514 | 411 |
| 3 traits | 477 | 471 | 501 | 442 | 432 |

Les formes autres que le cercle sont à leur part attendue (environ 240 et 480). Les cercles à 2 et 3 traits en
perdent environ 13 % : les pertes de pinceau en plus de la v0 viennent surtout d'eux, un long contact continu où la
touffe colle (`docs/paint_v0.md`, *Peintre scripté*). Le contrôle écarte donc de préférence les cercles les plus
difficiles pour le peintre. Les autres formes peignent plus qu'en v0 surtout parce que les peintures à 2 et
3 traits y sont plus nombreuses.

## Entraînement de zéro (`11-16-2026-19-32-curves`)

1 024 environnements, graine 0, arrêté à l'itération 8 000 sur les 20 000 de la configuration (86 min, 0,59 s par
itération ; mémoire du GPU 9,1 Go, affichage compris). Pendant l'entraînement (bruit d'action compris), fidélité
moyenne par tranche de 500 itérations : 0,32 (1–500), 0,59 (1 501–2 000), 0,66 (3 501–4 000), puis 0,68 à 0,70 de
5 000 à 8 000.

**Évaluation** (`evaluate.py` de la run, le protocole du zéro-shot) : politique déterministe, peintures mises de
côté de `default` v1, familles tirées à parts égales, 2 048 épisodes par départ, même graine, donc les mêmes
peintures pour chaque checkpoint ; terminaisons coupées, épisode complet de 20 s.

| Checkpoint | Fidélité `begin` | Succès `begin` | Excès `begin` | Fidélité `anywhere` | Succès `anywhere` | Pinceaux perdus |
|---|---|---|---|---|---|---|
| trait droit (5 000, v0) | 0,63 | 0,49 | 0,07 | 0,80 | 0,71 | — |
| 6 000 | 0,68 | 0,31 | 0,11 | 0,83 | 0,47 | 0,7 % |
| **7 000** | **0,73** | **0,65** | **0,06** | 0,84 | **0,85** | **0,0 %** |
| 8 000 | 0,72 | 0,59 | 0,09 | **0,86** | 0,70 | 0,2 % |

Les échecs de succès sont presque tous dus à la hauteur finale (pointe à moins de 2 cm de la feuille) : fidélité,
excès et prise passent dans 94 à 99 % des épisodes. Le succès varie beaucoup d'un checkpoint à l'autre (0,31 ; 0,65 ;
0,59) pour une fidélité presque égale : le relèvement final de la politique déterministe est instable. **Le
checkpoint 7 000 est retenu** : `outputs/politic_b/solo/paint/model_best.pt`, avec son évaluation et sa source.

**Contre le trait droit**, départ `begin`, mêmes peintures :

| | Trait droit : fidélité, manque, succès | 7 000 : fidélité, manque, succès |
|---|---|---|
| 1 trait | 0,76 ; 0,18 ; 0,73 | 0,76 ; 0,22 ; 0,77 |
| 2 traits | 0,62 ; 0,33 ; 0,48 | 0,73 ; 0,24 ; 0,70 |
| 3 traits | 0,53 ; 0,42 ; 0,28 | 0,71 ; 0,26 ; 0,49 |
| cercle | 0,49 ; 0,46 ; 0,35 | 0,70 ; 0,26 ; 0,45 |

Le nombre de traits ne coûte presque plus : de 1 à 3 traits, la fidélité passe de 0,76 à 0,71, contre 0,76 à 0,53
pour le trait droit. Le bras lève le pinceau et va chercher les traits suivants : le manque à 3 traits passe de 0,42
à 0,26, sans excès en plus (0,07). Les traits seuls ne gagnent rien : la fidélité à 1 trait est la même. Le cercle,
la forme que le trait droit transférait le moins bien (0,49), rejoint les autres (0,70).

**Ce qui reste.** Le cercle à 3 traits est la famille la plus faible (checkpoint 7 000, départ `begin` : fidélité 0,66,
succès 0,15 ; au checkpoint 8 000 : 0,62 et 0,07) :
le chemin du peintre y dure 16,7 s en moyenne, et la politique finit souvent encore pointe basse. Le manque reste de
0,22 à 0,26 à tous les nombres de traits, au-dessus de l'excès : la politique peint des traits plus étroits ou plus
courts que la cible.
