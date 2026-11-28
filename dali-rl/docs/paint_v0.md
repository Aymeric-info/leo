# Politique B v0 — mesures et choix

Ce document garde les chiffres mesurés de `Leo-Paint-SO101` v0 et les raisons des réglages qui ne sont pas dans
`docs/objectives/politique_b.md`. Contrat : `CONTRACTS.md`, section *Politique B — v0*. Présentation illustrée :
`notebooks/politique_b.ipynb`. Runs d'essai, dans `outputs/politic_b/exp/` :

| Run | Contenu |
|---|---|
| `2026-11-14_exp_paint-probe` | test de fumée de l'environnement, premier peintre, perte du pinceau |
| `2026-11-15_exp_painter-v2` | variantes du peintre et frottement de la touffe |
| `2026-11-15_exp_libraries` | bibliothèques `default` et `straight` |
| `2026-11-15_exp_paint-references` | références et sonde 120 Hz / 10 Hz |
| `2026-11-15_exp_world-model` | modèle du monde seul (étape 4) |
| `2026-11-15_exp_paint-smoke`, `_paint-budget`, `_straight-smoke` | boucle complète : fumée, mémoire et temps |
| `2026-11-15_exp_notebook-renders` | images Isaac du notebook |

## État des étapes du plan

| Étape | État |
|---|---|
| 0 — contrat | écrit (`CONTRACTS.md`), à relire |
| 1 — toile | faite : `leo.brush.canvas`, 11 tests dont les gradients par différences finies (position, enfoncement, charge) |
| 2 — tâche minimale | faite : test de fumée sans valeur non finie ; points de prise par cinématique directe à 0,1 mm du simulateur ; **sonde tenue** (écart à la corde sous 0,1 pixel en moyenne) : 10 Hz confirmé |
| 3 — peintre et bibliothèque | faite : traits de 3,5 à 6,5 mm ; rejeu aveugle et peintre mesurés ; seuils du succès réglés |
| 4 — modèle du monde seul | mesuré : critère d'enfoncement tenu, plan au contact et recouvrement non |
| 5 — boucle complète | prête : `Leo-Paint-Straight-SO101`, modèle amorcé sur la bibliothèque, mémoire et temps mesurés |

## Toile

- Un trait repeint coûte 0,17 de la première couche, pas 0 : le bord doux (τ = 0,5 pixel) s'épaissit à chaque
  passage. C'est la seule non-idempotence du dépôt.
- Largeur d'un trait rendu à enfoncement constant : 7 mm à 6 mm d'enfoncement, 3,5 mm à 3 mm, 7/6 mm à 1 mm
  (tests de `canvas.py`).

## Erreur de toile

Un trait de 4 mm d'enfoncement décalé latéralement de sa cible coûte (E, 0 = parfait, 1 = rien peint) :

| Décalage | 0 | 1 mm | 2 mm | 3 mm | 8 mm | 30 mm |
|---|---|---|---|---|---|---|
| E | 0 | 0,60 | 1,15 | 1,52 | 2,48 | 3,0 |

La pyramide (1, 4, 16) ne rend un trait décalé préférable à rien que sous environ 1,8 mm de décalage, à β = 2. Au-delà,
l'excès (β = 2 à chaque échelle) l'emporte sur le manque que l'échelle grossière annule. C'est plus étroit que ce que
la § 7.6 de `politique_b.md` annonce (« à l'échelle de 16 mm, ce même trait annule sa cible ») : l'échelle grossière
annule bien le manque, mais l'excès reste compté aux échelles fines. Si la politique ne pose jamais la pointe, c'est
le premier réglage à revoir (β aux échelles grossières, ou poids des échelles).

## Peintre scripté

**Perte du pinceau.** Le premier peintre perdait le pinceau dans 50 % des exécutions. Toutes les pertes ont lieu
pointe enfoncée de 3 à 5 mm : la touffe colle à la feuille, la main continue, et le pinceau pivote dans la prise (le
haut reste à sa place, la pointe s'en écarte de 5 à 7 mm par pas) jusqu'à 4 cm d'écart moyen. Un pincement à deux
mâchoires résiste mal à ce pivotement. Première réponse : relever la hauteur visée de 1,5 × l'écart pris par la pointe
d'un pas à l'autre (au plus 8 mm, décroissance de 20 % par pas) ; pertes de 50 % à 5 %.

**Retard.** Le bras atteint sa cible articulaire avec environ un pas (100 ms) de retard, et le coude s'affaisse de
0,04 rad sous la gravité. L'écart plan au chemin croît avec la vitesse (1,4 mm à l'arrêt, 5,4 mm entre 2 et 5 cm/s) et
c'est surtout un retard le long du chemin (−4,5 mm en mouvement). Le peintre mesure donc l'écart de la pointe au chemin
un pas plus loin (`lead` = 1).

Variantes essayées (128 environnements, 384 exécutions chacune) :

| Peintre | Plan, contact | Plan, en l'air | Retard en mouvement | Pertes |
|---|---|---|---|---|
| premier (correction proportionnelle sur le chemin au même pas) | 4,9 mm | 2,2 mm | −4,5 mm | 5 % |
| cible articulaire placée par cinématique, intégrale, glissement compensé | 4,4 mm | 5,1 mm | −3,1 mm | 15 % |
| idem, glissement figé, intégrale gelée pendant le relèvement | 8,7 mm | 3,8 mm | −5,8 mm | 1 % |
| premier, écart mesuré un pas plus loin | 4,5 mm | 2,5 mm | −2,6 mm | 5 % |
| idem, touffe à frottement 0,2 à 0,4 | **3,2 mm** | 2,5 mm | **−1,4 mm** | **1,8 %** |

Compenser le glissement de la pointe dans la main boucle positivement (la pointe colle, la main pousse plus loin, le
pinceau pivote davantage) ; le figer supprime la boucle mais aussi la correction. Toutes les variantes butent sur la
même cause : la touffe adhère.

**Frottement de la touffe.** La politique A tire le frottement de chaque partie du pinceau dans [0,5 ; 1]. Pour la
peinture, la touffe est chargée de peinture humide, qui glisse sur le papier : la tâche retire le frottement de la
touffe dans [0,2 ; 0,4] (`TUFT_FRICTION`). C'est une hypothèse, à étalonner sur le vrai pinceau à l'étape 8 ; elle
change tout : écart plan au contact 3,2 mm au lieu de 4,9, pertes 1,8 % au lieu de 5 %, enfoncement atteint 3,5 mm
pour 4 à 7 mm visés au lieu de 2,7, et des traits de 3,5 à 6,5 mm au lieu de 2,6 à 3,8.

**Deux défauts trouvés en chemin**, corrigés : la touffe est la forme de collision 0 du pinceau (capsule de 3,5 mm),
pas la 2 (le manche) ; et quand un visualiseur tourne, Isaac Lab charge aussi les formes visuelles dans le modèle
Newton, ce qui décalait la lecture des frottements (contexte de 9 nombres au lieu de 8). La lecture et le tirage ne
retiennent plus que les formes qui collisionnent.

## Bibliothèques

| Bibliothèque | Peintures | Exécutions gardées | Pertes | Hors fenêtre | Plan, contact | Largeurs (0–2, 2–4, 4–7 mm visés) |
|---|---|---|---|---|---|---|
| `default` | 4 000 | 94,7 % de 4 352 | 82 | 146 | 3,3 mm | 3,6 · 5,6 · 6,6 mm |
| `straight` | 2 000 | 96,0 % de 2 304 | 30 | 58 | 3,4 mm | 3,3 · 5,4 · 6,4 mm |

Enfoncement atteint pour 0–2, 2–4 et 4–7 mm visés : 1,5 · 2,6 · 3,5 mm. Les traits les plus fins restent à 3,5 mm et
non 1 mm : l'écart transversal du peintre (1,9 mm) les élargit.

## Références (bibliothèque `default`, 256 peintures mises de côté, départ `begin`, randomisation tirée à nouveau)

| Référence | Fidélité moyenne | 1er décile | Médiane | Excès moyen | 9e décile de l'excès | Recouvrement | Pinceaux perdus |
|---|---|---|---|---|---|---|---|
| Ne rien faire | 0,00 | 0,00 | 0,00 | 0,00 | 0,00 | 0,00 | 0 % |
| Rejeu aveugle | 0,06 | −0,66 | 0,17 | 0,41 | 0,76 | 0,51 | 3,5 % |
| Peintre scripté | 0,50 | 0,07 | 0,57 | 0,22 | 0,44 | 0,68 | 0 % |

(Avec le premier peintre et la touffe à 0,5–1 : rejeu aveugle −0,21, peintre 0,42.) Le critère de passage de la phase 1
demande une fidélité moyenne au-dessus du rejeu aveugle, soit 0,06 sur ces peintures.

**Seuils du succès.** La règle de `politique_b.md` donne un excès ≤ 0,44 (9e décile), arrondi à 0,45, retenu ; et une
fidélité ≥ 0,07 (1er décile), qui ne distinguerait pas un succès de l'inaction : le peintre, rejoué sous une autre
randomisation, est trop dispersé pour cela. Le seuil de fidélité retenu est sa moyenne, 0,5.

## Sonde 120 Hz / 10 Hz

Pendant que le peintre peint, la pointe lue à chaque pas physique (120 Hz) est comparée à la corde entre deux pas de
contrôle (10 Hz), celle que la toile peint ; pas au contact seulement.

| Vitesse | 0,5–1 cm/s | 1–2 cm/s | 2–3 cm/s | 3–4,5 cm/s | > 4,5 cm/s |
|---|---|---|---|---|---|
| Écart moyen [pixel] | 0,035 | 0,048 | 0,068 | 0,093 | 0,128 |
| 9e décile [pixel] | 0,08 | 0,10 | 0,15 | 0,20 | 0,27 |
| Maximum [pixel] | 0,41 | 0,56 | 0,50 | 0,73 | 0,76 |

Sous le demi-pixel du critère entre 1 et 4 cm/s : la toile peut lire la pointe aux seuls pas de contrôle, et 10 Hz
reste le pas de B (décision de la § 14 confirmée).

## Modèle du monde (étape 4)

Ajusté hors ligne sur les transitions d'une bibliothèque (fenêtres de 8 pas, lots de 1 024, Adam 1e-3 en cosinus),
mesuré sur ses peintures mises de côté, 4 096 fenêtres de 16 pas. Seules les données du peintre servent.

| Mesure (moyenne) | Critère | 3 × 512, 20 000 pas, 1re bibl. | 3 × 1 024, 60 000 pas, 1re bibl. | 3 × 512, 60 000 pas, `default` actuelle |
|---|---|---|---|---|
| pointe, plan, 8 pas, contact | < 1 mm | 1,73 mm | 1,47 mm | 1,38 mm |
| pointe, enfoncement, 8 pas, contact | < 0,3 mm | 0,33 mm | **0,22 mm** | **0,19 mm** |
| pointe, plan, 8 pas, en l'air | — | 0,73 mm | 0,57 mm | 0,48 mm |
| pointe, plan, 16 pas, contact | — | 2,40 mm | 2,04 mm | 1,95 mm |
| pointe, 1 pas | — | 0,37 mm | 0,25 mm | 0,22 mm |
| recouvrement des toiles, 16 pas | > 0,9 | 0,55 | 0,62 | 0,70 |

L'enfoncement passe son critère ; le plan au contact et le recouvrement non. La durée d'ajustement compte plus que la
taille (à 20 000 pas, le grand modèle n'est pas meilleur que le petit). Sur la première bibliothèque, la courbe
descend encore à 60 000 pas ; sur la bibliothèque actuelle (touffe glissante), le petit modèle fait mieux que le grand
sur la première, mais plafonne entre 50 000 et 60 000 pas (plan au contact 1,32 puis 1,38 mm, recouvrement 0,70).
L'erreur plane au contact reste le double de celle en l'air : le contact collant-glissant de la touffe est ce que le
modèle prédit le plus mal. Le critère de recouvrement (0,9) est sévère pour des traits de 3 à 6 mm : à 1,5 mm
d'écart plan, un trait de 3 mm ne peut guère recouvrir sa copie à plus de 0,6 ; il mériterait d'être rapporté à la
largeur des traits.

**Ce que fait le runner.** Plutôt qu'un modèle pré-ajusté chargé d'un fichier, le runner reçoit les exécutions de la
bibliothèque par l'environnement (`model.recorded()`, peintures d'entraînement seulement), en tire 25 % de chaque lot
du modèle, et s'ajuste 20 000 lots avant la première mise à jour de la politique (environ 5 min). Suites si la boucle
souffre du modèle, dans l'ordre de la § 11 : ajuster plus longtemps, réduire le pas du modèle, repli n° 1.

## Boucle complète

**Fumée** (`2026-11-15_exp_paint-smoke`) : 64 environnements, 256 déroulés de 16 pas par mise à jour, 40 itérations :
aucune erreur, 0,9 s par itération. Les journaux attendus sont tous écrits.

**Budget à la taille prévue** (`2026-11-15_exp_paint-budget`) : 1 024 environnements, 1 024 déroulés de 16 pas, 30
itérations. 1,1 s par itération ; mémoire du GPU au plus 9,7 Go, dont environ 2,1 Go pris avant le lancement par un
autre calcul et l'affichage : l'entraînement seul prend de l'ordre de 7,5 Go, dans la fourchette de 7 à 9 Go estimée
par la § 8.6. Les 5 000 itérations de `Leo-Paint-Straight-SO101` feraient environ 1 h 30, préchauffage compris.

**Trait droit** (`2026-11-15_exp_straight-smoke`) : `Leo-Paint-Straight-SO101`, 128 environnements, 256 déroulés,
préchauffage réduit à 300 lots, 30 itérations : aucune erreur, 0,65 s par itération ; le modèle s'amorce sur les
1 805 exécutions d'entraînement de `straight`. Trop court pour dire quoi que ce soit de l'apprentissage.
