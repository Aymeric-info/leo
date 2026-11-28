# Politique A unifiée : entraînement par DRATS

Codé le 14/11/2026 (contrat v2, `CONTRACTS.md`). Une seule politique joue les trois manœuvres de la politique A :
*saisir*, *porter* (qui couvre aussi la main vide et *tremper*) et *ranger*. C'est l'étape 4 de
`bilan_politique_a.md`, entraînée par DRATS au lieu du tirage à parts égales prévu.

## La méthode

**DRATS** (*Distributionally Robust Adaptive Task Sampling*, Corrado, Huang et Hanna, 2026,
<https://arxiv.org/abs/2605.14350>) : en apprentissage multi-tâche, ne pas donner à chaque tâche la même part des
épisodes, mais plus à celles qui sont le plus loin d'être résolues. Le papier traite le problème comme un mauvais
partage des données, pas comme un conflit de gradients.

- Chaque tâche a un **écart de retour** normalisé : g_i = (J_ref_i − J_i) / (J_ref_i − J_rand_i), où J_i est le
  retour courant, J_ref_i le retour de référence (le meilleur atteignable, estimé en ligne) et J_rand_i celui d'une
  politique initiale.
- Le tirage q des tâches maximise E_q[g] − KL(q ‖ uniforme) / η : la meilleure réponse est softmax(η · g).
- q avance vers elle par **montée miroir** : q_i ← q_i · exp(α · (g_i − log(k · q_i) / η)) / Z, puis projection sur
  q_i ≥ ε (au sens de KL). Avec α = η/2, c'est q ← √(q · softmax(η g)), normalisé.
- Le tirage ne change **que la collecte** : la perte de PPO est la même. Le papier compare avec une pondération de la
  perte par q à tirage uniforme : moins bon que DRATS, et même que le tirage uniforme.
- Les avantages sont normalisés **par tâche** pour toutes les méthodes comparées ; c'est plus efficace qu'une
  normalisation globale (figure 13 du papier, MT10).

Résultats du papier (MuJoCo à 6 tâches, MetaWorld MT10 et MT50) : meilleur retour moyen et surtout meilleur retour de la
tâche la plus faible ; c'est la seule méthode qui résout *Ant* dans MuJoCo6. Les chiffres sont dans des figures, pas
dans le texte.

## Ce que le code en fait

| Papier | Leo |
|---|---|
| tâche = indice du one-hot, distribution de départ propre | manœuvre (`grasp`, `carry`, `stow`) ; ses départs sont ses banques, tirées par son curriculum |
| tâche tirée par trajectoire | manœuvre tirée à chaque reset d'un environnement, avec sa banque (`MultiResetManager`) |
| q mis à jour une fois par itération, après quelques centaines de trajectoires | q mis à jour toutes les 1 024 fins d'épisode (`window`), environ une itération à 4 096 environnements |
| J_i : retour Monte-Carlo de la tâche | retour moyen des épisodes de la manœuvre finis dans la fenêtre : somme non actualisée des récompenses du pas, chacune × 0,1 s (les sommes du gestionnaire de récompenses d'Isaac Lab) |
| J_ref : r_max · H_max, puis le meilleur retour observé dès que le succès dépasse 0,5 | le meilleur retour moyen de l'expert de la manœuvre (`EXPERT_RETURNS`), relevé par le meilleur retour moyen d'une fenêtre s'il le dépasse ; ne redescend pas |
| J_rand : utilisé, jamais défini | retour moyen de la première fenêtre de la manœuvre (la politique initiale) |
| tâche absente du lot : estimée à 0, donc écart maximal (biais signalé par le papier) | la manœuvre garde son estimation précédente |
| normalisation des avantages par tâche | `TaskBalancedPPO` d'Isaac Lab (`isaaclab_tasks.contrib.multitask_manipulation`), par groupe d'avantages lu dans le groupe d'observations `balance` : les trois manœuvres, *porter* coupé en trempage et reste (v2.2) |

Le code : `isaacbrush/mdp/drats.py` (`DratsSampler`, sans simulateur, testé par `tests/test_drats.py`),
`isaacbrush/mdp/reset_banks.py` (tirage manœuvre puis banque, crédit des retours), `dali/rsl_rl_ppo_cfg.py`
(`BrushPPORunnerCfg`).

**Deux niveaux de tirage, deux mécanismes.** DRATS choisit la manœuvre, le curriculum de la manœuvre choisit la
banque (`curriculum.md`). Le curriculum va du facile au difficile *à l'intérieur* d'une manœuvre ; DRATS donne plus
d'épisodes à la manœuvre en retard. Une montée de niveau fait baisser le retour de la manœuvre (banques plus dures),
donc monter son écart : DRATS lui donne alors plus d'épisodes, ce qui est voulu.

**η règle l'écart à l'uniforme.** q tend vers la meilleure réponse softmax(η · g) ; η → 0 donne le tirage uniforme.
Les écarts sont dans [0 ; 1]. À η = 8 (MT10), un écart de 0,5 entre deux manœuvres donne un rapport e⁴ ≈ 55 : la plus
en retard prend presque tout, les autres tombent au plancher (83 % · 8 % · 8 % au plancher de 1/12). C'est ce qu'a fait
la première run unifiée (`2026-11-14_unified-v2d`, arrêtée à l'itération 124) : 76 % *saisir*, 11 % *porter*, 13 %
*ranger*, pour des écarts de 0,34 · 0,09 · 0,12.

**η = 0,2** : q reste à 1/3 ± 5 points quels que soient les écarts. Le pire cas est une manœuvre à g = 1 contre deux à
g = 0 : e^η / (e^η + 2) ≤ 38,3 % impose e^η ≤ 1,24, soit η ≤ 0,217 ; une manœuvre à 0 contre deux à 1 donne la même
borne à 28,3 % (η ≤ 0,236). DRATS ne fait alors qu'incliner le tirage uniforme vers la manœuvre en retard.

**L'écart de retour mesure mal le succès.** À l'itération 124, *ranger* avait un retour de 16,3 pour une référence de
19,1 (écart 0,12) avec 0 % de succès : s'approcher de la cible paie l'essentiel de `target_dist`. Une manœuvre qui
plafonne près du but sans réussir paraît presque résolue.

## Réglages

`DRATS` de `maneuver_env_cfg.py` :

| Réglage | Valeur | D'où |
|---|---|---|
| `temperature` (η) | 0,2 | tirage à 1/3 ± 5 points (ci-dessus) ; le papier prend 8 (MT10), courbes « presque identiques » de 2 à 16 |
| `step` (α) | 0,1 = η/2 | rapport des expériences principales du papier ; avec α = η/2, q ← √(q · softmax(η g)) |
| `floor` (ε) | 1/12 = 1/(4k) | valeur du papier hors Gridworld |
| `window` | 1 024 épisodes | « plusieurs centaines » par mise à jour dans le papier ; deux fenêtres de curriculum |
| `references` | *saisir* 20,12 · *porter* 26,61 · *ranger* 20,07 | *saisir* : `best_return` de son expert v2d ; *porter* et *ranger* (v2.1, 17/11/2026) : retour moyen des épisodes réussis de la politique unifiée v2.1 (`model_600`), banques à parts égales (`11-17-2026-20-34-unified-references`) |

Le reste est inchangé : PPO et réseau des experts (32 pas, 5 époques, 4 mini-lots, lr 1e-4 adaptatif), curriculum
(`CURRICULUM`), arrêt anticipé à 0,95 sur **toutes** les banques de toutes les manœuvres. 4 096 environnements : la
mémoire mesurée sur la version Franka (5,2 Go à 4 096) laisse la place sur 12 Go.

## Observations v2

Les deux ajouts du bilan (étape 4) qui changent la dimension d'entrée, faits en même temps que la fusion puisque tous
les checkpoints sont à refaire de toute façon :

- `target_gap` (5) : cible articulaire cumulée de l'action moins position. La politique voit l'effort qu'elle applique
  quand le bras appuie (paroi du bocal, palette pendant *tremper*). Sur le vrai bras, c'est la consigne envoyée moins
  la position lue.
- `last_action` (6) : l'action précédente, brute.

Restent, pour l'étape 5 (durcissement) : l'historique court à la place de `arm_vel`, et le remplacement de
`brush_hold` par une grandeur que la vision ou les servos fournissent.

## Avant la première vraie run

1. Fait le 14/11 : banques de *saisir* et *ranger* ré-enregistrées pour le pinceau v1.5
   (`record_reset_banks.py --task Leo-Brush-SO101 --banks grasp/jar_hand_near_grasp grasp/jar_hand_anywhere stow/held_partly_in_jar stow/held_above_jar`),
   anciennes gardées dans `outputs/2026-11-14_record-grasp-stow/old_banks/`.
2. Lancer `Leo-Brush-SO101` à 4 096 environnements ; suivre `DRATS/<manœuvre>/prob` et `Curriculum/<manœuvre>/level`.
3. Évaluer avec `evaluate_policy.py --task Leo-Brush-SO101` : critère de passage de l'étape 4, chaque banque de chaque
   manœuvre au-dessus de 90 %.

## Smoke (14/11/2026)

`outputs/2026-11-14_exp_unified-smoke` : `Leo-Brush-SO101`, 1 024 environnements, 40 itérations, banques de *saisir* et
*ranger* encore celles du 03/11. Rien n'est appris en 40 itérations (succès nul partout) : la run vérifie la mécanique.

- Observations de 39 (acteur) et 49 (critique), aucun NaN, 11 700 pas par seconde, 1,2 Go de mémoire GPU occupée en fin
  de run.
- Les neuf banques sont tirées et loguées sous `Metrics/bank/<manœuvre>/<banque>/success_rate` ; un niveau de curriculum
  par manœuvre.
- `TaskBalancedPPO` trouve les trois manœuvres dans chaque lot et logue leurs écarts-types d'avantage (0,12 · 0,36 ·
  0,23 à l'itération 39 pour *saisir*, *porter*, *ranger*) : sans la normalisation par manœuvre, *porter* pèserait trois
  fois plus que *saisir* dans le gradient.
- DRATS met q à jour environ toutes les trois itérations. Tant qu'aucune manœuvre n'atteint 50 % de succès, la
  référence est 15 pour toutes et l'écart suit le retour : *saisir*, dont le retour monte le plus vite (de 0,05 à 5,7),
  descend à 8 % des épisodes, *porter* monte à 53 %, puis le tirage se resserre (28 · 38 · 34 % à la fin) quand les
  écarts se rejoignent (0,62 · 0,62 · 0,59).
- `evaluate_policy.py --task Leo-Brush-SO101` sur `model_39`, 128 épisodes par banque : les neuf banques sont jouées
  une à une et écrites dans `eval_model_39.json` sous `<manœuvre>/<banque>` ; aucun épisode de *saisir* ne finit par
  `brush_dropped`, terminaison réservée à *porter* et *ranger*.

## Experts v2 et retrait de `joint_overspeed` (14/11/2026)

Avant la run unifiée, les trois experts ont été relancés dans l'environnement v2 (1 024 environnements chacun, en
parallèle, 4,8 Go de mémoire GPU à trois).

- *Ranger* passe : arrêt anticipé à l'itération 116, évaluation de `model_best.pt` à 99,4 % et 96,9 % (banques du
  03/11) ; puis, banques ré-enregistrées, arrêt à l'itération 95 et **99,9 % · 100 %**
  (`outputs/2026-11-14_stow-banks`).
- *Saisir* plafonne à 50 % (`2026-11-14_grasp-v2`), puis à 0 % une fois ses banques ré-enregistrées
  (`2026-11-14_grasp-banks`), contre 96 % à l'itération 150 pour `2026-11-13_grasp-switch` (v1.4). La main arrive à
  1–3 mm de la prise ; la politique ne ferme pas la pince. Écartés par mesure : la physique (main posée par IK à la
  prise : 100 % tenus, 22 N par mâchoire, `measure_clamp.py`), l'inertie ajoutée (même résultat à 3e-4 et 0,01,
  `probe_close.py`), la masse du pinceau (fermeture de 50 à 58 % dans chaque classe de masse), `last_action`
  (`2026-11-14_exp_grasp-no-last-action`, même plafond).
- Bisection sur les changements de la v1.6 et de la v2, 150 itérations, nouvelles banques :

| Variante | Tenu, itération 120 | Succès, itération 149 |
|---|---|---|
| v2 telle quelle | 0 % | 0 % · 0 % |
| épisodes de 16 s | 0 % | 0 % · 0 % |
| sans `target_gap` | 4 % | 1 % · 2 % |
| **sans `joint_overspeed`** | **50 %** | **44 % · 49 %** |

**La bisection ne conclut pas.** Relancée avec la même configuration et la même graine (42), la variante sans
`joint_overspeed` reste à 0 % (`2026-11-14_grasp-v2b`) : les deux courbes se séparent dès l'itération 40, pendant que
l'écart-type d'action tombe de 0,84 à 0,2. *Saisir* est **bimodal** : la politique découvre la fermeture avant que son
exploration s'éteigne, ou jamais. Une run par variante ne départage rien.

**Retour à la v1.5, pour toutes les manœuvres** : `joint_overspeed` retiré, épisode de 16 s, observations de 28
(acteur) et 38 (critique), sans `target_gap` ni `last_action`. Restent de la v2 : la commande par environnement,
DRATS, la normalisation par manœuvre, `model_best.pt`. Le bras lent voulu par la v1.6 est reporté à l'étape 5, par une
borne dure sur l'action (`clip_actions`) plutôt qu'une pénalité.

**Résultat : *saisir* échoue encore**, sur deux graines (`2026-11-14_grasp-v2c-s42` : 1,4 % tenus à l'itération 147 ;
`-s7` : 0 % dès le départ), arrêtées. Ce qui distingue encore cette configuration de `grasp-switch` (v1.4, 99 % à
l'itération 200) : le pinceau v1.5 (touffe à contact souple, 32 g au lieu de 40, inertie ajoutée de 3e-4 après la
masse au lieu de 0,01 avant), les banques ré-enregistrées pour ce pinceau (la moitié des départs de
`jar_hand_anywhere` pince fermée), la condition `grasp_tolerance` du succès, et le code v2 de la commande. La physique
de la prise est hors de cause (`measure_clamp.py` : 100 % tenus et levés, main posée par IK). *Ranger* (99,9 % · 99,8 %,
`2026-11-14_stow-v2b`) et *porter* apprennent dans le même environnement.

**Cause : fermer ne payait pas.** `2026-11-14_grasp-v2c-s42/probe_reward.py` force la fermeture sur la moitié des
environnements dès que la main est à moins de 1 cm de la prise, et compte la récompense par pas après l'arrivée :

| Groupe | Tenu en fin | Écart à la prise (médiane) | `target_dist` | `reach` | Total par pas |
|---|---|---|---|---|---|
| fermée de force | 63 % | 17,7 mm | +0,770 | +0,039 | **+0,801** |
| politique (ouverte) | 0 % | 7,8 mm | +0,918 | 0 | **+0,918** |

En se fermant sur le pinceau debout dans le bocal, la pince le pousse à 1–2 cm de la prise standard : `target_dist`
baisse, et `reach`, à l'échelle de 1 cm, ne paie presque rien à cet écart. Rester ouvert à 8 mm rapporte plus. Le
pinceau v1.5, plus léger et à touffe souple, se laisse davantage pousser que celui de `grasp-switch`.

**Correction** : échelle de `reach` à 4 cm, la tolérance du succès. Avec les mêmes écarts, fermer rapporte environ
+1,06 par pas contre +0,92. Dans le même lot, deux corrections de *porter* : le haut de la cible à 3 cm au plus de la
verticale de la pointe (`max_lean`), et un rayon de succès de 3 cm pour la pointe virtuelle de la main vide
(`free_hand_tip_radius`), qui ne demandait jusque-là un axe juste à 4,5° près.

**Résultat** (`2026-11-14_grasp-v2d-s42`, `-s7`), les deux graines apprennent à fermer :

| Graine | Tenu, itération 150 | Arrêt anticipé | `model_best.pt` évalué, 512 épisodes par banque |
|---|---|---|---|
| 42 | 80 % | non (run coupée à l'itération 373, 99,7 %) | itération 372 : **98,8 % · 98,0 %** |
| 7 | 92 % | itération 332 | itération 326 : **98,0 % · 97,7 %** |

*Ranger* dans la même configuration (`2026-11-14_stow-v2d`) : arrêt à l'itération 136, `model_best.pt` (itération
131) à **100 % · 99,4 %**. La meilleure moyenne de retour est bien celle sauvegardée : `best_iteration` du checkpoint
précède l'arrêt de quelques itérations à chaque fois.

## Experts retenus (14/11/2026)

Les trois experts de la configuration v2d sont gardés dans `outputs/2026-11-14_experts/` (copie de leur
`model_best.pt`, `experts.json` : itération, meilleur retour moyen, évaluation). Leur meilleur retour moyen (moyenne des
100 derniers épisodes, au moment de la sauvegarde) sert de J_ref à DRATS : le papier prend r_max · H_max faute de mieux,
or ce maximum (24) n'est atteignable par aucune manœuvre (la main met plusieurs secondes à rejoindre la cible), et
l'écart d'une manœuvre résolue ne tombait donc jamais à 0. Avec le retour d'un expert, g_i = 0 veut dire « aussi bien
que l'expert ». Pour *saisir*, le plus grand des deux graines.

| Manœuvre | Run | `model_best.pt` | Meilleur retour | Évaluation (512 épisodes par banque) |
|---|---|---|---|---|
| *saisir* | `2026-11-14_grasp-v2d-s7` | itération 326 | 20,12 | 98,0 % · 97,7 % |
| *saisir* | `2026-11-14_grasp-v2d-s42` | itération 372 | 19,80 | 98,8 % · 98,0 % |
| *porter* | `2026-11-14_carry-v2d` (reprise) | itération 502 | 20,61 | 96,5 % · 20,7 % (main vide) · 91,8 % · 85,5 % · 52,5 % (au-dessus de la peinture) |
| *ranger* | `2026-11-14_stow-v2d` | itération 131 | 19,08 | 100 % · 99,4 % |

*Porter* (banques `held_near_target`, `jar_hand_anywhere`, `held_anywhere`, `held_in_jar`, `held_above_paint`) a été
arrêté à l'itération 673, avant l'arrêt anticipé, et ne passe pas : la main vide rate de peu le rayon du haut virtuel
(16–17 mm pour 15 mm, pointe à 5 mm, `2026-11-14_exp_videos/carry_free_hand/`), jugé acceptable ; `held_in_jar` (5,9 %
lâchés) et `held_above_paint` (*tremper*) montaient encore, curriculum au niveau 0,45.
La run a été reprise de `model_200` après un plantage du GPU (cinq simulations à la fois) : son curriculum est reparti
de 0. Les experts utilisés par l'évaluation en mode solo sont ceux de `outputs/politic_a/solo/` (*saisir* : graine 7).

## Run unifiée (14/11/2026)

`outputs/2026-11-14_unified-eta02` : `Leo-Brush-SO101`, 4 096 environnements, η = 0,2 (tirage 33 · 33 · 33 % tout du
long), arrêtée à l'itération 500 (5 s par itération, 42 min). Une première run à η = 8 (`2026-11-14_unified-v2d`)
a été arrêtée à l'itération 124 pour son tirage déséquilibré (76 · 11 · 13 %).

**Les métriques d'entraînement sous-estiment la politique unifiée.** Comparées aux experts au même nombre de pas donnés
à chaque manœuvre (`compare_frames.py`, pas × probabilité de tirage), elles la mettaient loin derrière (5 M de pas :
*saisir* 8 % contre 60–80 %, *porter* 25–35 % contre 81–90 %). L'évaluation déterministe de `model_300` dit l'inverse :

| Banque | Unifiée, `model_300` (256 épisodes) | Expert (512 épisodes) |
|---|---|---|
| *saisir* `jar_hand_near_grasp` · `jar_hand_anywhere` | 98,4 % · 94,9 % | 98,0 % · 97,7 % |
| *porter* `held_near_target` · `held_anywhere` | 93,8 % · 96,5 % | 96,5 % · 91,8 % |
| *porter* `held_in_jar` · `held_above_paint` | 87,1 % · 67,2 % | 85,5 % · 52,5 % |
| *porter* `jar_hand_anywhere` (main vide) | 34,4 % | 20,7 % |
| *ranger* | 0 % · 0 % | 100 % · 99,4 % |

Les métriques d'entraînement portent le bruit d'exploration, qui coûte plus à la politique unifiée qu'aux experts.

***Ranger* à 0 %, accepté.** La politique descend le pinceau au fond du bocal (pointe à 1–4 mm de la hauteur visée)
mais incliné, la pointe contre la paroi à 23–27 mm du centre (`2026-11-14_exp_videos/unified_stow_200/`) ; la
relâche n'est demandée qu'à 2 cm (`release_radius`), elle ne vient donc jamais et le pinceau reste tenu. Son retour
dépasse pourtant celui de l'expert (20,06 contre 19,08 à l'itération 499) : l'écart de DRATS ne voit pas l'échec.

Retours à l'itération 499 : *saisir* 20,52, *porter* 20,60, *ranger* 20,06. `model_best.pt` (itération 495, retour
moyen 20,59) est copié dans `outputs/politic_a/multi/`, que `evaluate_policy.py` lit par défaut.

## Limites connues

- J_ref ne redescend pas : une manœuvre dont la meilleure fenêtre a été chanceuse garde un petit écart positif, donc
  un peu plus d'épisodes que le plancher. Le papier a la même règle.
- Le retour d'un expert dépend du mélange de banques que son curriculum jouait au moment de la sauvegarde ; la
  politique unifiée, au même niveau de curriculum, peut le dépasser ou rester un peu en dessous.
- La fenêtre compte toutes les fins d'épisode, pas les itérations : la mise à jour n'est pas calée sur la mise à jour
  de PPO. À 4 096 environnements, l'écart est d'une fraction d'itération.
- J_rand est la première fenêtre de la manœuvre : si la politique initiale réussit déjà mieux que le hasard sur une
  manœuvre (reprise d'une run), l'écart est normalisé sur une plage plus étroite.
- Le niveau de curriculum et l'état de DRATS ne sont pas dans le checkpoint : une run reprise repart à parts égales.
