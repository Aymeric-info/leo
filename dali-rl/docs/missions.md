# Missions : la politique A en continu

Codé le 14/11/2026 (contrat : *Mission de test — v0* de `CONTRACTS.md`). C'est l'étape 6.1 de `bilan_politique_a.md`,
l'évaluation en chaîne.

## Pourquoi

La politique unifiée (`Leo-Brush-SO101`) apprend ses manœuvres en même temps mais séparément : chaque épisode joue une
seule manœuvre, part d'une banque construite analytiquement, et le one-hot ne change jamais en cours d'épisode. Sur le
vrai bras, l'orchestrateur enchaînera les manœuvres sans reset : *porter* partira de l'état où *saisir* s'est arrêté,
pas d'un état de `held_in_jar`. Rien ne garantit que ces états se ressemblent. Une mission joue l'enchaînement dans un
seul épisode et dit où il casse.

## La mission de test

Demande : prendre le pinceau, le porter et le tremper dans la palette, le porter jusqu'à un point un peu au-dessus de
la feuille, puis le ranger. Elle devient six étapes (`MISSION` de `maneuver_env_cfg.py`) :

| Étape | Manœuvre | Cibles | Départ équivalent à l'entraînement |
|---|---|---|---|
| `grasp` | saisir | prise standard de la main | banques de *saisir* (le départ de l'épisode) |
| `to_paint` | porter | au-dessus de la touche (3 à 6 cm au-dessus de la palette) | `carry/held_in_jar` |
| `dip` | porter | dans la peinture, puis au-dessus | `carry/held_above_paint` |
| `to_sheet` | porter | au-dessus de la feuille, pointe 3 à 6 cm au-dessus de la table | `carry/held_anywhere` |
| `to_jar` | porter | au-dessus du bocal | `carry/held_anywhere` |
| `stow` | ranger | fond du bocal, puis lâcher doux | `stow/held_above_jar` |

**Deux étapes intermédiaires.** `to_paint` et `to_jar` ne sont pas dans la demande ; elles viennent du contrat
d'entraînement. *Tremper* n'a été appris qu'à partir d'un pinceau déjà au-dessus de la touche (`held_above_paint`), et
*ranger* qu'à partir d'un pinceau dans le bocal ou au-dessus (v1.3 : « amener le pinceau au-dessus du bocal revient à
*porter* »). Demander directement « tremper » depuis le bocal ou « ranger » depuis la feuille, ce serait évaluer une
transition que la politique n'a jamais vue ; c'est aussi ce que fera l'orchestrateur. Les retirer de `MISSION` est
possible, c'est une ligne chacune.

**Chiffres.**
- Point au-dessus de la feuille : pointe 3 à 6 cm au-dessus de la table (`SHEET_POINT_HEIGHT`), le bas de la plage de
  *porter* à l'entraînement (3 à 15 cm). Position sur la feuille et inclinaison (moins de 30°) : le tirage de *porter*
  sur cette région, cibles atteignables seulement.
- Au-dessus de la touche et du bocal : les tirages de l'entraînement (seconde cible de *tremper* ; *porter* au-dessus
  du bocal, pointe 3 cm au moins au-dessus du bord).
- 10 s par étape, 60 s par épisode : la durée d'un épisode d'entraînement par manœuvre. Pas de limite par étape : une
  étape bloquée consomme le temps des suivantes, et l'épisode finit en échec à l'étape où il s'est arrêté.
- Passage : plus de 80 % de missions complètes par banque de départ (critère de la phase dans `bilan_politique_a.md`).

## Le mécanisme

Une extension des cibles enchaînées de *porter* (v1.4), pas un second mécanisme. Une étape est une manœuvre et, pour
*porter*, la liste de ses cibles. La commande `maneuver` garde, par environnement, l'étape en cours
(`mission_step`) et les cibles restantes de l'étape (`targets_left`). Quand la condition de succès de la cible
courante est tenue 10 pas :
- s'il reste une cible dans l'étape, la suivante est tirée (comme avant) ;
- sinon, s'il reste une étape, elle démarre : one-hot, cible, consigne h et lâcher demandé changent au même pas de
  contrôle, les compteurs de succès repartent de zéro ; le bras, le pinceau, la cible articulaire de l'action et la
  dernière action ne sont pas touchés ;
- sinon la mission est réussie (succès collant, comme celui d'une manœuvre seule).

Les cibles de *porter* d'une étape sont tirées par le même `sample_carry_targets` qu'à l'entraînement, restreint à une
région et à une plage de hauteur, ou par `sample_paint_targets` pour la peinture. Les tâches sans mission tirent leurs
cibles exactement comme avant.

## Évaluation

```powershell
& $py ..\..\scripts\evaluate_policy.py --task Leo-Brush-Mission-SO101 --checkpoint <run>\model_<n>.pt
& $il play --rl_library rsl_rl --task Leo-Brush-Mission-SO101 --num_envs 16 --checkpoint <run>\model_<n>.pt --viz kit
```

Le checkpoint est celui de `Leo-Brush-SO101` (même agent, mêmes observations). Chaque banque de *saisir* est jouée
seule ; `eval_mission_model_<n>.json` donne, par banque, le succès de la mission et, par étape, la part des épisodes
qui l'ont terminée et sa durée moyenne. L'étape de rupture est celle où cette part chute.

Mode solo, sans politique unifiée : chaque manœuvre jouée par son expert, le réseau changé à chaque passage d'étape.

```powershell
cd dali-rl\outputs\politic_a\solo
& $py ..\..\..\scripts\evaluate_policy.py --task Leo-Brush-Mission-SO101 --solo .
```

`outputs/politic_a/solo/<manœuvre>/` contient un seul `model_<n>.pt` (avec `source.txt`, la run d'origine) ; le résultat est
`outputs/politic_a/solo/eval_mission_solo.json`.

## À surveiller

Ce que la mission montre à la politique et que l'entraînement ne lui a jamais montré :
- un one-hot qui change en cours d'épisode, avec une `target_gap` et une `last_action` non nulles au premier pas de la
  manœuvre (elles valent 0 au premier pas d'un épisode d'entraînement) ;
- la fin réelle de *saisir* comme départ de *porter* (au lieu de `held_in_jar`), la fin réelle de *porter* comme départ
  de *tremper* et de *ranger* ;
- `to_jar` vise une inclinaison jusqu'à 30°, quand `held_above_jar` part à moins de 15° de la verticale.

Si une transition casse : enregistrer une banque à partir des états finaux réels de l'étape précédente (étape 6.2 du
bilan) plutôt que de toucher à la mission.

## Vers l'orchestrateur

Aujourd'hui le passage d'une étape à la suivante se fait sur le critère de succès, dans la commande. Plus tard, un LLM
qui regarde la scène commandera les missions : la liste des étapes deviendra son plan, et le passage sera son appel
(démarrer telle étape, avec telle cible) au lieu du critère de succès. Le point d'entrée est `_start_step` de
`ManeuverCommand`, à rendre public le jour où l'orchestrateur l'appelle.

## Smoke (14/11/2026)

`outputs/2026-11-14_exp_mission-smoke/check_mission.py` : 16 environnements, bras immobile, toute cible comptée comme
atteinte, pour parcourir les six étapes sans politique entraînée. Tout passe (`check.log`) :

- à chaque pas de contrôle, l'étape avance d'une cible : `grasp` → `to_paint` → `dip` (dans la peinture, puis
  au-dessus) → `to_sheet` → `to_jar` → `stow`, puis la mission est réussie ; le one-hot de la commande et celui de
  l'observation (colonnes 22 à 24) suivent la manœuvre de l'étape, h vaut 1 dans les étapes de *porter* ;
- cibles : au-dessus de la touche, pointe 3,1 à 5,7 cm au-dessus de la palette ; dans la peinture pour la première
  cible de `dip` (`in_paint` levé) ; au-dessus de la feuille, pointe 3,2 à 6,0 cm au-dessus de la table ; au-dessus du
  bocal, pointe 3,3 cm au moins au-dessus du bord ; 3 mm au-dessus du fond pour `stow` ; axe à 29° de la verticale au
  plus ;
- l'évaluation (`evaluate`, banque `grasp/jar_hand_near_grasp`) rapporte 100 % de missions et chaque étape terminée en
  un pas de contrôle par cible (0,1 s, 0,2 s pour `dip`).
