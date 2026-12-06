# Sim2real : randomisation de domaine et RMA

Ce document décrit ce qui porte une politique de la simulation au vrai SO-101 : la randomisation de domaine (DR)
commune aux politiques A et B, le vecteur privilégié qu'elle expose, l'adaptation RMA (Kumar et al., RSS 2021) qui le
remplace sur le vrai bras par une estimation tirée de l'historique proprioceptif, et l'export de l'acteur. Le monde est
dans [`WORLD.md`](WORLD.md), les politiques dans [`POLICY_A.md`](POLICY_A.md) et [`POLICY_B.md`](POLICY_B.md), les
interfaces figées dans [`CONTRACTS.md`](../CONTRACTS.md) (contrat *Sim2real*). Le code fait foi ; chaque module porte
ses équations dans sa docstring. Code : `dali-rl/packages/isaacbrush/src/isaacbrush/dr/` (DR, côté tâche),
`dali-rl/packages/dali/src/dali/rma.py` et `rma_cfg.py` (RMA, côté apprentissage), profil
`dali-rl/packages/isaacbrush/cfg/dr/reference.yaml`. Même principe et même découpage que `swarmforce-next`
(`isaacswarm/dr`, `swarmcore/rl/extrinsics.py`, `scripts/train/adapt.py`).

## 1. Vue d'ensemble

```
 profil reference.yaml (+ surcharges du champ `dr` de la tâche)
   └─► DomainRandomizer (terme d'événement `domain_randomization`)            isaacbrush/dr/randomizer.py
         plant      au démarrage : frottements, masse du pinceau, servos (termes d'Isaac Lab, puis relus)
         servo      par épisode  : retard de la consigne, décalage du zéro des codeurs
         capteurs   par pas      : bruit sur positions et vitesses articulaires
         caméra     par épisode et par pas : biais, bruit, latence des points vus
         params()   vecteur privilégié p (N, P) ; critiques et modèle du monde   isaacbrush/dr/layout.py
                      │ colonnes que l'historique révèle      historique proprioceptif (N, 30 × 23)
                      ▼                                                │
              μ(p') ─► z ◄─ φ(historique)                               ◄┘   dali/rma.py
                      │   phase 1 : z = μ(p') ; phase 2 : φ régressé sur μ ; vrai bras : z = φ
                      ▼
   acteur de A (RmaMLPModel) · acteur de B (ObservationNet) ─► action (6), inchangée
```

Chaque tâche a une variante `-RMA` : `Leo-Brush[-Grasp|-Carry|-Stow|-Mission]-RMA-SO101`,
`Leo-Paint[-Straight]-RMA-SO101`. Les tâches sans suffixe passent par le même randomiseur, réduit aux tirages qu'elles
avaient déjà (frottements et masse du pinceau, frottements du robot ; touffe chargée pour B) : leurs observations et
leurs réseaux sont inchangés, le modèle gardé de A se recharge.

## 2. Randomisation de domaine (`isaacbrush/dr/`)

**Profil.** Tous les nombres vivent dans `cfg/dr/reference.yaml`, commentés (unité, ce que le nombre tire, « (est.) »
tant qu'il n'est pas mesuré sur le vrai bras). Le champ `dr` de la config d'environnement nomme le profil
(`profile`, défaut `reference`) et le surcharge clé par clé ; une surcharge qui nomme une clé absente du profil est une
erreur, et chaque clé du profil a un seul lecteur (`Section.done()` lève sur une clé non lue). Chaque groupe a son
`enabled` ; un groupe éteint laisse le monde nominal et n'a pas de colonne dans p.

| Config | Profil | Tâches |
|---|---|---|
| `PLANT_DR` | `reference`, sans caméra, touffe, servos, interface servo ni capteurs | A sans suffixe, mission de peinture |
| `PAINT_DR` | `PLANT_DR`, touffe allumée, masse du pinceau × U[0,5 ; 1,5] (`BRUSH_MASS_SCALE`) | B sans suffixe |
| `RMA_DR` | `reference` entier | A `-RMA` |
| `PAINT_RMA_DR` | `reference` sans caméra (les observations de B n'y passent pas), masse du pinceau × U[0,5 ; 1,5] | B `-RMA` |

**Groupes du profil de référence.**

| Moitié | Groupe | Quand | Ce qui est tiré |
|---|---|---|---|
| ENV | `env.camera` | épisode ; bruit par pas | biais ± 5 mm par axe commun à tous les points vus, bruit blanc 2 mm, latence U[30 ; 120] ms |
| STATE | `state.brush` | démarrage | masse × U[0,2 ; 2,5] (inertie mise à l'échelle), frottement de chaque forme U[0,5 ; 1] |
| STATE | `state.tuft` | démarrage, après `brush` | frottement de la touffe chargée U[0,2 ; 0,4] |
| STATE | `state.contact` | démarrage | frottement de chaque forme du robot U[0,5 ; 1] |
| STATE | `state.actuators` | démarrage | raideur et amortissement PD, frottement statique, frottement visqueux (tiré à part) et armature de chaque articulation, × U[0,8 ; 1,2] |
| STATE | `state.servo` | épisode | retard d'une nouvelle consigne U[0 ; 25] ms arrondi au pas physique (0 à 3 pas de 1/120 s) ; zéro des codeurs ± 0,02 rad par articulation du bras |
| STATE | `state.joints` | pas de contrôle | bruit blanc 0,0015 rad (un pas de codeur sur 4 096) et 0,02 rad/s |

Le backend ne prend masses, frottements et gains qu'au démarrage : ces groupes sont tirés une fois par environnement
(4 096 ou 1 024 tirages), les autres à chaque épisode.

**Crochets.** Le randomiseur est le terme d'événement `domain_randomization` (mode `startup`) ; le terme de reset
`domain_randomization_episode`, premier des resets, tire l'épisode avant que le départ soit restauré (une banque, une
peinture de la bibliothèque), pour qu'un départ lise l'épisode qu'il commence.

- *Démarrage* : les termes de randomisation d'Isaac Lab (`randomize_rigid_body_material`, `randomize_rigid_body_mass`,
  `randomize_actuator_gains`, `randomize_joint_parameters`) et `randomize_shape_friction` pour la touffe ; puis les
  valeurs que tient la simulation sont relues (rapport au nominal, lu à la construction du randomiseur, pour les
  grandeurs mises à l'échelle ; avant le tirage, les colonnes relisent le plant nominal, ce que lit le gestionnaire
  d'observations pour dimensionner ses groupes). L'inertie ajoutée du pinceau (`object_physics_inertia`) vient après.
- *Action* : `IncrementalJointPositionAction` cumule sa cible dans le repère que lisent les capteurs et repart de la
  position lue ; à chaque pas physique, le servo reçoit la cible précédente pendant les `lag` premiers pas du pas de
  contrôle, puis la nouvelle, moins le décalage du zéro (lu = vrai + décalage, donc atteint = cible − décalage). Le
  retard suppose une application de l'action par pas physique : le randomiseur refuse un backend qui prend la
  décimation en charge.
- *Capteurs* : `joint_pos` et `joint_vel` du randomiseur rendent vrai + décalage + bruit du pas de contrôle (tiré une
  fois par pas, le même pour tous les lecteurs du pas). Un départ de B restauré depuis la bibliothèque prend ses
  articulations telles que les lisent les capteurs du nouvel épisode, et sa cible du bras à l'écart enregistré entre
  cible et articulations : le servo reprend la même erreur de suivi quel que soit le décalage tiré.
- *Caméra* : `perceive(flux, points)` ajoute biais et bruit puis sert la mesure de `latence` plus tôt, interpolée
  entre les deux pas voisins d'un anneau, jamais avant la première mesure de l'épisode ; un flux avance une fois par
  pas de contrôle.

**Ce que lit l'acteur** (`mdp/observations.py`, paramètre `sensed`) :

| Grandeur | A | B |
|---|---|---|
| articulations (`joint_pos`, `joint_vel`) | capteurs | capteurs (colonnes articulaires de `rigid`, donc de x et du vecteur de 27) |
| centre des pads, axe de prise | cinématique directe des articulations lues (`arm_pos`, points de prise de `target_offset`) | cinématique directe dans le modèle de mission (déjà) |
| vitesse des pads (`arm_vel`) | vraie + jacobien × bruit des vitesses articulaires | — |
| pinceau (haut, pointe) | caméra (`target_offset`) | exact (non reproduit) |
| bocal (`jar_pos`) | caméra | — |
| `brush_hold` | capteurs de contact (exact, non reproduit) | — |

Le critique de A lit les valeurs simulées (`sensed=False`) puis, dans les tâches `-RMA`, p entier (groupe
`dr_params`). Le critique et le modèle du monde de B lisent `context` = ξ (8) ‖ p dans les tâches `-RMA`.

**Vecteur privilégié** (`layout.py`, `DomainRandomizer.params()`, (N, P), P = 46 avec tous les groupes, 42 pour B
sans caméra) : colonnes ENV
puis STATE des groupes allumés, chacune `(valeur − centre) / échelle`, les tirages du profil de référence tombant dans
[−1 ; 1] environ.

| Colonne | Dim | Valeur | Groupes | Centre / échelle |
|---|---|---|---|---|
| `camera_bias` | 3 | biais de la caméra, repère base [m] | `env.camera` | 0 / 0,005 |
| `camera_latency` | 1 | latence [s] | `env.camera` | 0,075 / 0,045 |
| `brush_mass` | 1 | masse / nominale | `state.brush` | 1 / 0,5 |
| `brush_friction` | 3 | frottement de la touffe, de la virole, du manche | `state.brush`, `state.tuft` | 0,6 / 0,3 |
| `jaw_friction` | 2 | frottement moyen des formes de la mâchoire fixe, puis mobile | `state.contact` | 0,75 / 0,25 |
| `stiffness`, `damping` | 6 + 6 | gain PD / nominal, 5 articulations du bras puis pince | `state.actuators` | 1 / 0,2 |
| `joint_friction`, `viscous_friction`, `armature` | 6 × 3 | frottement statique, visqueux, armature / nominal (1 où le nominal est nul) | `state.actuators` | 1 / 0,2 |
| `servo_latency` | 1 | retard de la consigne [s] | `state.servo` | 0,0125 / 0,0125 |
| `calibration` | 5 | décalage du zéro de chaque articulation du bras [rad] | `state.servo` | 0 / 0,02 |

Une politique est liée aux groupes avec lesquels elle a été entraînée : en allumer un autre change P et demande de
réentraîner.

**Non reproduit.** Bruit, biais et latence de la perception de B (pointe, axe, images de toile ; d'où la caméra éteinte
dans `PAINT_RMA_DR`) ; `brush_hold` lu des
contacts ; retard et décalage de la pince (la consigne binaire passe directement) ; bande morte et résolution de
consigne des servos ; masses des segments du bras ; jitter de la boucle de contrôle ; erreur de la cinématique elle-même
(longueurs des segments).

**Étalonner sur le vrai SO-101.** Copier `reference.yaml`, éditer les plages, pointer `profile` sur la copie. Par ordre
d'effet attendu : décalage du zéro après calibration LeRobot, gains et frottements des servos (identification sur le
STS3215 monté), latence bus + servo, biais et latence des caméras (`rembrandt-vision`), masse et frottement du vrai
pinceau chargé.

## 3. RMA (`dali/rma.py`)

**Phase 1** (tâche `-RMA`, `rsl_rl_cfg_entry_point`) : la politique s'entraîne sous la DR entière avec z = μ(p').
- p' (groupe `rma_params`, 37 colonnes) : les colonnes de p que l'historique proprioceptif peut révéler (`RMA_COLUMNS` :
  plant du pinceau, contacts, servos, retard de la consigne), sans le biais et la latence de la caméra ni le décalage
  du zéro des codeurs, que les articulations seules ne montrent pas (à l'équilibre, lu = cible quel que soit le
  décalage). Donnés à μ, ils feraient gagner en phase 1 une précision que φ ne pourrait pas rendre ; l'acteur y
  reste robuste par la seule DR, et les critiques les lisent.
- μ : p' → MLP 256-128 ELU → `z_dim` 8, tanh.
- A : `RmaMLPModel` (modèle RSL-RL, `RmaMLPModelCfg`) ; son MLP lit les groupes de l'acteur normalisés puis z, les
  poids de z dans la première couche partent de zéro (l'acteur commence comme sans z). Critique : `critic` + `dr_params`.
- B : `ObservationNet` avec `rma` (`RmaNetworkCfg`), même règle. En imagination, l'état de tâche n'a pas d'historique :
  l'acteur de phase 1 lit p', pris dans le `context` des états du tampon de départs (`PaintModelCfg.rma_params`), et
  le modèle du monde dépend de p,
  ce qui donne à z son effet dans les déroulés imaginés. Le modèle du monde s'amorce sur des exécutions enregistrées
  sous la même tâche (contexte de largeur 8 + 42) : bibliothèques `default_rma`, `straight_rma`
  (`record_paint_library.py --task Leo-Paint-RMA-SO101 --name default_rma`) ; une bibliothèque d'une autre largeur
  est refusée.

**Historique proprioceptif** (groupe `rma_history`, `RMA_HISTORY` = 30 pas de contrôle, soit 3 s, le plus ancien
d'abord, aplati par pas) : trame de 23 = position lue (6) et vitesse lue (6) des 5 articulations du bras et de la pince,
cible − position lue des 5 articulations du bras, dernière action (6). Mêmes trames pour A et B ; un épisode neuf
remplit l'historique de sa première trame (action nulle).

**Phase 2** (`AdaptationRunner`, entrée `rsl_rl_adapt_cfg_entry_point`) : construit le runner de la phase 1
(`policy_class_name`), y charge le checkpoint `--checkpoint`, gèle tout sauf φ ; l'acteur déterministe agit sur φ,
et chaque itération régresse φ(historique) sur μ(p') (erreur quadratique) sur `train_every` 32 pas de tous les
environnements, 1 passe en 4 mini-lots, Adam 5e-3 × 0,1 toutes les 200 itérations, 600 itérations.
- φ : chaque trame → Linear 32 canaux, LeakyReLU, puis convolutions 1D sur le temps (noyau / pas 6/2, 4/1, 4/1,
  LeakyReLU), aplati, Linear → 8, tanh.
- `source` (`params` ou `history`) est un tampon du module : un checkpoint de phase 2 agit sur φ dès qu'il est chargé
  (lecture, évaluation, mission), un checkpoint de phase 1 sur μ.
- Scalaires : `Adapt/mse`, `Adapt/mse_z<d>`, `Adapt/learning_rate`, `Train/{mean_reward, mean_episode_length}`, les
  métriques de l'environnement (`Metrics/...`) sous φ, `Perf/iteration_time` ; ligne `[adapt] iteration` dans
  `train.log`. Checkpoints au format du runner de la phase 1, `infos` = `{"adapt_mse"}`, tous les 100 et à la fin.
  Le choix du checkpoint passe par l'évaluation (`evaluate_policy.py`), pas par la courbe.

**Export.** A : `play.py` exporte `policy.pt` (TorchScript) et `policy.onnx` sur la source du checkpoint : entrées
`obs` (groupes de l'acteur concaténés) et `history` (N, 30 × 23) pour un checkpoint de phase 2 (φ, ce qui se déploie),
`obs` et `params` (N, 37) pour un checkpoint de phase 1 (μ) ; sortie `actions`. B : TorchScript seul, sur les groupes
de l'acteur.

## 4. Commandes

```powershell
$py = "C:\il_test\env_isaaclab\Scripts\python.exe"; $dali = "<checkout>\dali-rl"
# bibliothèque de B sous DR (une fois)
& $py "$dali\scripts\record_paint_library.py" --task Leo-Paint-RMA-SO101 --name default_rma
# phase 1, depuis le dossier de run
& $py "$dali\scripts\train.py" --task Leo-Brush-Carry-RMA-SO101 --num_envs 1024 --run_name <nom>
# phase 2, depuis un checkpoint de phase 1
& $py "$dali\scripts\train.py" --task Leo-Brush-Carry-RMA-SO101 --agent rsl_rl_adapt_cfg_entry_point --checkpoint <phase 1>\model_<n>.pt --run_name <nom>
# évaluation d'un checkpoint de phase 2 (agit sur φ)
& $py "$dali\scripts\evaluate_policy.py" --task Leo-Brush-Carry-RMA-SO101 --checkpoint <phase 2>\model_<n>.pt
```

## 5. Limites ouvertes

| Sujet | État |
|---|---|
| plages marquées (est.) dans le profil | à mesurer sur le vrai bras |
| perception de B (pointe, axe, toile) sans bruit ni retard | ouvert |
| `brush_hold` de A lu des contacts | ouvert (vision à venir, `rembrandt-vision`) |
| pince sans retard ni décalage | ouvert |
| B `-RMA` : g (écart à la prise standard, `brush_lost`) compare la cinématique des articulations lues aux vrais points du pinceau ; décalage du zéro et bruit le biaisent de 5 mm en moyenne (16 mm au plus) pour un seuil de 4 cm | ouvert : sans effet hors des cas proches du seuil |
| bibliothèques `default_rma`, `straight_rma` | à enregistrer avant toute run de B `-RMA` |
| export : pas de manifeste (disposition des observations, golden, calibration) | ouvert |
| aucune run `-RMA` au-delà d'un smoke | ouvert |
