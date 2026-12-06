# CONTRACTS — interfaces figées

Une ligne par interface échangée entre tâches, agents, orchestrateur et outils ; le code fait foi.
Pourquoi, mécanismes, valeurs de réglage et mesures : [RL/WORLD.md](RL/WORLD.md),
[RL/POLICY_A.md](RL/POLICY_A.md), [RL/POLICY_B.md](RL/POLICY_B.md),
[RL/ORCHESTRATOR.md](RL/ORCHESTRATOR.md), [RL/SIM2REAL.md](RL/SIM2REAL.md).
Ajouter, retirer ou changer une ligne est un changement majeur : la version du contrat concerné est
incrémentée. Rien n'existe dans le code (observation, action, récompense, terminaison, clé de
config, champ de checkpoint ou de log) sans sa ligne ici.

| Contrat | Version | Périmètre | Conception |
|---|---|---|---|
| Politique A | v4 | `Leo-Brush-SO101`, `Leo-Brush-{Grasp,Carry,Stow}-SO101` | `RL/POLICY_A.md` |
| Mission de test | v0 | `Leo-Brush-Mission-SO101` | `RL/POLICY_A.md` |
| Politique B | v2 | `Leo-Paint-SO101`, `Leo-Paint-Straight-SO101` | `RL/POLICY_B.md` |
| Orchestrateur | v1 | `packages/orchestrator` | `RL/ORCHESTRATOR.md` |
| Paint-Mission | v0 | `Leo-Paint-Mission-SO101` | `RL/ORCHESTRATOR.md` |
| Sim2real | v0 | `isaacbrush.dr`, `dali.rma`, variantes `Leo-*-RMA-SO101` | `RL/SIM2REAL.md` |

## Hiérarchie de contrôle

| Niveau | Appris | Entrée | Sortie |
|---|---|---|---|
| `rembrandt-vision` | oui, hors Isaac | photo | image visée I* ; à terme, lecture visuelle de toile et pinceau |
| Planificateur | à définir | I*, toile courante | toiles C_1 … C_N (une couleur, zone locale, 1 à 3 coups) |
| Orchestrateur | non (machine à états) | toiles, état observé | appel de A (manœuvre, cibles) ou de B (toile visée) |
| Politique A | RL (PPO) | manœuvre, cibles du haut et de la pointe | pinceau dans l'état demandé |
| Politique B | RL (imagination) | toile courante, toile visée | toile amenée à la toile visée |

A et B ne se connaissent pas : seule la prise standard les relie (A la produit, B la suppose).
L'acteur ne lit que ce que la vision ou les servos fournissent ; contacts, forces, masses,
frottements et vitesses du pinceau ne vont qu'au critique. Écart connu : `brush_hold` (acteur, A)
vient des capteurs de contact. Dans les tâches `-RMA`, l'acteur lit articulations et points vus tels
que capteurs et caméra les rendent, et le vecteur privilégié ne lui parvient que par z (Sim2real).

## Monde commun

Scène, dimensions, masses et contacts : [RL/WORLD.md](RL/WORLD.md). Randomisation : le randomiseur
de domaine commun, [RL/SIM2REAL.md](RL/SIM2REAL.md), contrat Sim2real.

| Interface | Valeur | Code |
|---|---|---|
| Pas physique | 1/120 s, Newton / MuJoCo-Warp, cône `elliptic`, `impratio` 10 | `FRICTION_CONE`, `FRICTION_IMPRATIO` |
| Pas de contrôle | 1/10 s (décimation 12) ; les récompenses sont multipliées par 0,1 s | `CONTROL_DECIMATION` |
| Repère env | origine au sol sous la base du bras, x vers l'avant, z vers le haut | `leo.brush.scene` |
| Repère base | axes du repère env, origine à la racine du bras ; cibles et observations de A, état rigide de B | `to_base` |
| Repère fenêtre | origine au centre de la fenêtre sur la surface de la feuille, axes du repère base ; lignes de toile le long de x, colonnes le long de y | `leo.brush.canvas` |
| Articulations | `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, puis `gripper` | `ARM_JOINTS`, `GRIPPER_JOINT` |
| Points du pinceau | haut (+z du pinceau) et pointe (−z), à 22 cm l'un de l'autre | `BRUSH_HALF_LENGTH` |
| Prise standard | axe du pinceau = y du corps `gripper`, haut côté +y, par (0 ; 0 ; −0,0915) m du corps `gripper` (centre des pads), haut à 3 cm du centre des pads | `GEOMETRY` |
| Pinceau tenu | force normale pinceau/mâchoire > 0,1 N sur `gripper` et sur `moving_jaw_so101_v1` | `hold_force` |
| g | écart moyen du haut et de la pointe à leur position en prise standard [m] | `grasp_gap` |

## Politique A — v4

| Tâche | Env (`maneuver_env_cfg`) | Agent (`dali.rsl_rl_ppo_cfg`) | Expérience | Manœuvres ; envs |
|---|---|---|---|---|
| `Leo-Brush-SO101` | `BrushEnvCfg` | `BrushPPORunnerCfg` (`TaskBalancedPPO`) | `brush_so101` | les trois, tirées par DRATS ; 4 096 |
| `Leo-Brush-Grasp-SO101` | `BrushGraspEnvCfg` | `GraspPPORunnerCfg` (PPO) | `brush_grasp_so101` | `grasp` ; 1 024 |
| `Leo-Brush-Carry-SO101` | `BrushCarryEnvCfg` | `CarryPPORunnerCfg` (PPO) | `brush_carry_so101` | `carry` ; 1 024 |
| `Leo-Brush-Stow-SO101` | `BrushStowEnvCfg` | `StowPPORunnerCfg` (PPO) | `brush_stow_so101` | `stow` ; 1 024 |

Épisode de 16 s (160 pas), troncature non terminale. Observations sans bruit ni historique, repère
base. Tirage des cibles, banques, curriculum, DRATS, réseau : `RL/POLICY_A.md`.

v4 : la randomisation passe par le randomiseur de domaine commun (`dr` = `PLANT_DR`, mêmes tirages
qu'en v3) ; les termes de l'acteur lisent articulations et points vus par lui (identiques sans ses
groupes de capteurs et de caméra), ceux du critique les valeurs simulées (`sensed=False`) ; acteur,
critique et action inchangés, les checkpoints v3 se chargent.

v3 : la récompense paie la condition de succès (`target_precision` et `progress` remplacent
`paint_precision`) ; acteur, critique et action inchangés, les checkpoints v2.2 se chargent.
`EXPERT_RETURNS` reste mesuré sous les récompenses v2.2 : sous la v3 il est dépassé dès la première
fenêtre et J_ref de DRATS suit le meilleur retour atteint.

| Interface | Nom | Dim · poids | Définition |
|---|---|---|---|
| Action (6) | `arm` | 5 | incrément de la cible de position des 5 articulations du bras, ×0,05 rad, cumulé, borné aux butées douces ; action nulle = cible gardée |
| | `gripper` | 1 | binaire : < 0 ferme (cible −0,10 rad), ≥ 0 ouvre (cible 1,0 rad) |
| `policy` (28) | `target_offset` | 6 | cible − points suivis, haut puis pointe [m] |
| | `brush_hold` | 1 | pinceau tenu, ou 1 pour la main vide portée ; état du départ pendant les 2 premiers pas |
| | `arm_pos` | 3 | centre des pads [m] |
| | `jar_pos` | 6 | centre de l'ouverture puis du fond intérieur du bocal [m] |
| | `joint_pos` | 6 | 5 articulations du bras puis `gripper` [rad] |
| | `maneuver` | 3 | one-hot `grasp` · `carry` · `stow` (`MANEUVERS`) |
| | `arm_vel` | 3 | vitesse linéaire du centre des pads [m/s] |
| `critic` (38) | `policy` puis `brush_vel` | 28 + 6 | vitesse linéaire [m/s] puis angulaire [rad/s] du pinceau |
| | `finger_forces`, `brush_mass`, `brush_friction` | 2 + 1 + 1 | force normale pinceau/mâchoire fixe puis mobile [N] ; masse [kg] ; frottement de la 1re forme de collision |
| `balance` (4) | `advantage_group` | 4 | one-hot `grasp` · `carry` · `dip` · `stow` (`ADVANTAGE_GROUPS`, accord `isaacbrush`/`dali` vérifié par `tests/test_registration.py`), lu par l'algorithme seul ; `dip` = `carry` dont la cible courante est ou a été dans la peinture |
| Récompense | `target_dist` | 1,0 | 1 − tanh(d / 0,1 m), d moyenne des normes des deux écarts de `target_offset` |
| | `reach` | 0,5 | h · tenu · (1 − tanh(g / 0,04 m)) + (1 − h) · (1 − tenu) |
| | `target_precision` | 1,0 | 1 − tanh(e / 1), e = max sur le haut et la pointe de leur écart à la région de succès, en unités de sa taille (e < 1 : point à la cible) : distance à la cible / rayon de succès ; pour une pointe visant la peinture, max(distance horizontale à sa cible / rayon de la touche, distance verticale à sa cible / 2,5 mm), la cible étant au milieu de la bande de 1 à 6 mm ; 0 en `stow` |
| | `progress` | 2,0 | (k + s) / n : n cibles de la manœuvre, k déjà atteintes, s = 1 si la condition de succès tient sur la cible courante |
| | `action_rate` | −0,01 | ‖aₜ − aₜ₋₁‖² |
| | `joint_vel` | −0,1 | Σ q̇² des 5 articulations du bras |
| | `gripper_switch` | −0,2 | 1 à chaque bascule de la commande de pince, premier pas exclu |
| | `release` | 10 | 1 − tanh(v / 0,4 m/s) à la première ouverture alors que le lâcher est demandé, une fois par épisode ; v vitesse d'arrivée au fond |
| | `dropped` | −50 | 1 au pas où l'épisode finit par `brush_dropped` |
| Terminaison | `time_out` | troncature | 16 s |
| | `abnormal_robot` | échec | vitesse d'une articulation du bras > 2 × sa limite (`abnormal_robot_state` de Lift) |
| | `brush_dropped` | échec | `carry` ou `stow`, h = 1 au choix de l'action : `gripper` ≥ 0, ou pinceau non tenu |
| Succès | condition | — | `grasp`, `carry` : haut et pointe à moins de 1,5 cm (`SUCCESS_RADIUS` ; pointe 3 cm main vide, « dans la peinture » pour une cible de trempage), tenu = h, g ≤ 4 cm si h = 1 ; `stow` : pointe dans le bocal à 1 cm au plus du fond, tenu ou lâché |
| | `success`, `final_success` | — | condition tenue 10 pas sur la dernière cible de l'épisode, collant ; encore tenue au dernier pas |
| | `hold`, `distance`, `soft_release` | — | en fin d'épisode : tenu ; distance moyenne des deux points à leur cible [m] ; tâche avec `stow` : lâché à v ≤ 0,4 m/s (1 hors `stow`) |

| Interface | Définition |
|---|---|
| Commande `maneuver` | cibles du haut puis de la pointe : `grasp` prise standard de la main courante ; `carry` deux cibles successives au-dessus de la feuille, de la palette ou du bocal, haut à 3 cm au plus de la verticale de la pointe (main vide, `free_hand_banks` : pinceau virtuel en prise standard ; trempage, `paint_banks` : 1re cible dans la peinture, 2e au-dessus) ; `stow` pointe 3 mm au-dessus du fond du bocal, haut à la verticale |
| h, lâcher demandé | h = 1 en `grasp`, en `carry` pinceau en main (0 main vide), en `stow` jusqu'au lâcher demandé (pointe à 2 cm au plus de sa cible) ; calculés après la physique, lus au pas suivant |
| Pointe dans la peinture | à moins du rayon de la touche de son centre, enfoncée de 1 à 6 mm sous le dessus de la palette |
| Clés de config | `MANEUVER_BANKS`, `SUCCESS_RADIUS`, `GEOMETRY`, `CURRICULUM` (`threshold`, `step`, `window`, `initial_level`, `initial_share`), `DRATS` (`temperature`, `step`, `floor`, `window`, `references` = `EXPERT_RETURNS`), `EARLY_STOP` (`prefix`, `threshold`, `patience`), `MANEUVER_HIDDEN_DIMS`, `PPO`, champs de `ManeuverCommandCfg` et `MissionStepCfg`, `dr` (`PLANT_DR`), `TUFT_SHAPE`, `PROPRIO_JOINTS` |
| Banques | `outputs/politic_a/reset_banks/<manœuvre>/<banque>.pt` = `{"assets", "state": (n, d), "bank", "candidates", "failures"}`, état `get_reset_state` de Lift (relatif à l'origine env) ; `grasp` : `jar_hand_near_grasp`, `jar_hand_anywhere` · `carry` : `held_near_target`, `jar_hand_anywhere`, `held_anywhere`, `held_in_jar`, `held_above_paint` · `stow` : `held_partly_in_jar`, `held_above_jar` |
| Checkpoints | `./logs/rsl_rl/<expérience>/<horodatage>_<run_name>/model_<n>.pt` = `{"actor_state_dict", "critic_state_dict", "optimizer_state_dict", "iter", "infos"}` ; `model_best.pt`, même format, `infos` = `{"best_return", "best_iteration"}` (record de `Train/mean_reward`) |
| `eval_model_<n>.json` | `{"task", "checkpoint", "seed", "pass_rate", "success_scale", "passed", "banks": {<manœuvre>/<banque>: {"bank", "episodes", "success_rate", "success_low", "success_high", "final_success_rate", "hold_rate", "distance", "abnormal_rate", "dropped_rate", "passed", "episode_return", "max_return", "return_terms"}}}` ; banque passée si `success_rate` > 0,9 (`PASS_RATE`), Wilson 95 % ; `--success_scale` multiplie les bornes du succès (aperçu) |
| Scalaires | `Metrics/maneuver/{distance, success, final_success, hold, soft_release}`, `Metrics/bank/<manœuvre>/<banque>/success_rate` (100 derniers épisodes, lu par l'arrêt anticipé), `Curriculum/<manœuvre>/{level, success}`, `DRATS/<manœuvre>/{prob, gap, return}`, `Loss/<groupe>_{advantage_std, return_std}` ; outils : `Train/mean_reward`, `Train/mean_episode_length`, `Loss/value`, `Loss/entropy`, `Policy/mean_std`, `Perf/total_fps` ; log `Early stop at iteration <n>` |

## Mission de test — v0 : `Leo-Brush-Mission-SO101`

Tâche d'évaluation (`BrushMissionEnvCfg`, agent `BrushPPORunnerCfg`) : scène, action,
observations, récompenses, terminaisons et succès de la politique A ; les checkpoints de
`Leo-Brush-SO101` s'y chargent.

| Interface | Définition |
|---|---|
| Étapes (`MISSION`) | `grasp` (`grasp`) → `to_paint` (`carry`, `above_paint`) → `dip` (`carry`, `paint` puis `above_paint`) → `to_sheet` (`carry`, `sheet`, pointe 3 à 6 cm au-dessus de la table) → `to_jar` (`carry`, `jar`) → `stow` (`stow`) |
| Départ, épisode | banques `grasp/jar_hand_near_grasp`, `grasp/jar_hand_anywhere`, sans curriculum ni DRATS ; 6 × 16 s = 96 s sans reset, troncature non terminale |
| Passage d'étape | condition de succès de la dernière cible de l'étape tenue 10 pas ; one-hot, cible, h et lâcher changent au même pas, état physique intact |
| Succès | succès collant de la dernière étape (`Metrics/maneuver/success`, `final_success`) |
| `eval_mission_model_<n>.json` | format de `eval_model_<n>.json` plus, par banque, `"steps": [{"step", "maneuver", "completed_rate", "time"}]` ; banque passée si > 0,8 (`MISSION_PASS_RATE`) |
| `--solo <dossier>` | un expert par manœuvre, `<dossier>/<manœuvre>/model_<n>.pt` ; `<dossier>/eval_mission_solo.json` (`eval_solo.json` hors mission), `"checkpoint"` = `{<manœuvre>: <chemin>}` |
| Sans `--checkpoint` ni `--solo` | l'unique `model_*.pt` de `outputs/politic_a/multi/` |

## Politique B — v2 : `Leo-Paint-SO101`, `Leo-Paint-Straight-SO101`

v2 : la randomisation passe par le randomiseur de domaine commun (`dr` = `PAINT_DR`, mêmes tirages
qu'en v1, `TUFT_FRICTION` passe au profil) ; les colonnes articulaires de `rigid` sont celles que
lisent les capteurs (identiques sans leurs groupes) ; un départ de la bibliothèque garde l'écart
enregistré entre cible du bras et articulations lues. Réseaux et action inchangés.

| Tâche | Env (`paint_env_cfg`) | Agent (`dali.paint_cfg`) | Expérience | Départs |
|---|---|---|---|---|
| `Leo-Paint-SO101` | `PaintEnvCfg` | `PaintRunnerCfg` | `paint_so101` | bibliothèque `default` (`LIBRARY`) |
| `Leo-Paint-Straight-SO101` | `PaintStraightEnvCfg` | `PaintStraightRunnerCfg` | `paint_straight_so101` | bibliothèque `straight` (`STRAIGHT_LIBRARY`) |

Épisode de 20 s (200 pas), 1 024 envs, troncature non terminale ; scène de A plus la toile simulée.
Action de A, `gripper` ≥ 0 met fin à l'épisode. Erreur de toile
E = [(e_1 + e_4 + e_16) / 3 + β · `outside`] / ΣT, e_s erreur des blocs de s pixels
(manque + β · excès, β = 2) : 1 sur toile vierge, 0 sur copie parfaite.
Dépôt, familles, peintre scripté, agent : `RL/POLICY_B.md`.

| Interface | Nom | Dim · poids | Définition |
|---|---|---|---|
| Commande `paint` | — | 3 | centre de la fenêtre sur la surface de la feuille (base) et cible T, fixes ; état de peinture avancé une fois par pas, après la physique |
| Toile | D, T, `outside` | 96 × 96 | pixels de 1 mm ; couverture déposée et visée dans [0 ; 1] ; dépôt hors fenêtre [pixel] |
| Acteur | `fovea` | 2 × 32 × 32 | T puis D recadrés autour de la pointe, 1 pixel par pixel, 0 hors fenêtre |
| | `periphery` | 2 × 16 × 16 | T puis D de la fenêtre moyennés par blocs de 6 pixels |
| | `policy` | 81 | 3 derniers vecteurs de 27, le plus ancien d'abord : pointe − fenêtre (3), direction pointe → haut (3), centre des pads − fenêtre (3), `joint_pos` (6), cible − position du bras (5), action précédente (6), charge (1) |
| Critique, modèle | `state` (x) | 29 | `joint_pos` (6), `joint_vel` (6), cible articulaire du bras (5), haut (3), pointe (3), vitesse du haut puis de la pointe (6), base |
| | `context` (ξ) | 8 | masse du pinceau, frottement moyen des mâchoires, frottement touffe · virole · manche (3), centre de la feuille (2, base), hauteur de la surface de la fenêtre |
| Récompense | `canvas` | 10 | E_t − E_{t+1} |
| | `reach` | 3 | A_{t+1} − A_t, A travail restant (blocs de 3 pixels) pondéré par 1 / (1 + distance à la pointe / 1 cm) |
| | `rest` | 0,02 | (1 − w) · min(max(z, 0) / 3 cm, 1), z hauteur de pointe, w part du travail restant × opacité de la charge |
| | `over_press` | −0,1 | max(δ − δ_sat, 0) / δ_sat, δ enfoncement de la pointe, δ_sat = 6 mm |
| | `action_rate` | −0,01 | ‖aₜ − aₜ₋₁‖² |
| | `brush_lost` | −10 | 1 au pas de fin par `brush_lost` (modèle : sa probabilité lisse) |
| Terminaison | `time_out` | troncature | 20 s ; sans objet dans le modèle |
| | `brush_lost` | échec | `gripper` ≥ 0, ou g > 4 cm (cinématique directe) ; modèle : 1 − (1 − σ(a_5 / 0,1)) · (1 − σ((g − 4 cm) / 2 mm)) |
| | `abnormal_robot` | échec | comme A ; non modélisé |
| Succès | `success` | — | au dernier pas : `fidelity` ≥ 0,5 (`SUCCESS_FIDELITY`), `excess` ≤ 0,45 (`SUCCESS_EXCESS`), pointe à plus de 2 cm au-dessus de la feuille, g ≤ 4 cm |
| | mesures | — | `fidelity` = 1 − E ; `lack` ; `excess` = (excès par pixel + `outside`) / ΣT ; `overlap` = IoU de T et D seuillés à 0,5 ; `height` |

**Objet remis à l'agent** : attribut `model` du terme de commande `paint` (`PaintModel`), seul lien
entre `dali` et `isaacbrush`. État = `TensorDict` de clés `rigid`, `context`, `window`, `target`,
`canvas`, `load`, `outside`, `brush`, `history`, `action`, `error`, `potential`, `target_sum`.

| Interface | Définition |
|---|---|
| `read()` | état de tous les environnements simulés, au dernier pas de contrôle |
| `observe(state)` | les 5 groupes d'observation, sans bruit |
| `project(rigid, action, rigid_next)` | état rigide prédit, cible articulaire cumulée exacte, haut ramené à 22 cm de la pointe |
| `advance(state, action, rigid_next)` | état suivant, récompense du pas, probabilité de fin, termes avant poids (+ `lost`) |
| `begin(rigid, context, window, target, canvas, load, outside, brush)` | état de début d'épisode |
| `metrics(state)` | `fidelity`, `lack`, `excess`, `overlap`, `height`, `success` |
| `recorded()` | exécutions de la bibliothèque, ou `None` : `rigid` (N, S+1, 29), `action` (N, S, 6), `context` (N, 8), `window` (N, 3), `brush` (N, 2), `load` (N, S+1) |
| `cfg` | `PaintModelCfg` (dont `canvas.size`) |
| Départs | `reset_from_library` : instant enregistré `begin` ou `anywhere` ; familles `<traits>_<forme>/<départ>` ; peintures `holdout` jamais tirées à l'entraînement |
| Clés de config | `LIBRARY`, `STRAIGHT_LIBRARY`, `STROKE_PRESETS` (`StrokeCfg`), `START_SHARES`, `FAMILY_SAMPLING`, `REWARD_WEIGHTS`, `SUCCESS_FIDELITY`, `SUCCESS_EXCESS`, `BRUSH_MASS_SCALE`, `SHEET_SHIFT`, `dr` (`PAINT_DR`), champs de `PaintModelCfg`, `PaintCommandCfg`, `CanvasCfg` ; agent `PaintRunnerCfg` (`NetworkCfg`, `WorldModelCfg`, `ImaginationAlgorithmCfg`) |
| Bibliothèque | `outputs/politic_b/paint_library/<tirage>.pt` (`scripts/record_paint_library.py`), N peintures, S pas : `target`, `stamp` (N, 96, 96) uint8 ; `rigid` (N, S+1, 29) ; `action` (N, S, 6) ; `plan` (N, S+1, 3, repère fenêtre) ; `length`, `strokes`, `shape`, `holdout` (N,) ; `load`, `outside` (N, S+1) ; `context` (N, 8) ; `window` (N, 3) ; `brush` (N, 2) ; `start_step` (N, 8) ; `start_state` (N, 8, d) ; `assets`, `executions`, `failures` |
| Checkpoints | `./logs/rsl_rl/<expérience>/<horodatage>_<run_name>/model_<n>.pt` = `{"actor_state_dict", "critic_state_dict", "world_model_state_dict", "actor_optimizer_state_dict", "critic_optimizer_state_dict", "world_model_optimizer_state_dict", "iter", "infos"}` |
| Scalaires | `Metrics/paint/{fidelity, lack, excess, overlap, success, load, duration}`, `Metrics/family/<famille>/fidelity`, `Library/<famille>/prob`, `Train/{mean_reward, mean_episode_length}`, `Loss/{world_model, critic, actor_learning_rate}`, `Imagination/{objective, reward, survival, actor_grad_norm}`, `WorldModel/tip_error_{8,16}_{contact,air}_mm`, `WorldModel/canvas_overlap_16`, `Perf/iteration_time`, `Episode_Termination/<terme>` |

## Orchestrateur — v1 (`packages/orchestrator`)

Machine à états non apprise, sans import d'un autre package du dépôt. Critères de bascule, reprises,
valeurs de `GUARDS` et `OrchestratorCfg` : `RL/ORCHESTRATOR.md`.

| Interface | Définition |
|---|---|
| Plans | `plan(N)` : `grasp → [to_paint → dip → lift → to_sheet → paint(k)] × N → to_jar → stow → release` ; `demo_plan()` : `grasp → to_paint → dip → lift → to_point → to_jar → stow → release → home` |
| États | A : `grasp` (`grasp`) ; `to_paint`, `dip`, `lift`, `to_sheet`, `to_point`, `raise`, `to_jar` (`carry`) ; `stow` (`stow`) · B : `paint(k)`, vers C_k (k à partir de 0) · scripté : `release` (bras immobile, pince ouverte, jusqu'au pinceau lâché), `home` (cibles articulaires en ligne droite vers la pose de repos) ; `stow` finit pointe au fond du bocal, tenu ou non |
| Construction | `Orchestrator(states, cfg, seed)`, `step(observed) → Command \| None` |
| Entrée `Observed` (repère base) | `tip`, `top`, `held`, `grasp_gap`, `paint` (centre sur son dessus), `sheet` (centre sur sa surface), `jar_opening`, `jar_bottom`, `canvas_error`, `work` (par toile, point de la feuille où manque le plus de peinture), `joints`, `ready` [rad] |
| Sortie `Command` | `state`, `policy` (`a`, `b`, `script`), `maneuver`, `tip`, `top` (à 22 cm à la verticale de `tip`), `canvas` (k), `entered` (premier pas de l'état) ; `None` une fois finie |
| Journal | `Transition` : `state`, `canvas`, `outcome` (`strict`, `stalled`, `budget`, `failed`, `lost`), `steps`, `error` ; `status` : `running`, `done`, `aborted` |
| Toiles (`canvases`) | image sombre là où la peinture est voulue, couverture = 1 − niveau de gris ; cadre de la dernière toile mis à `drawing_width`, centré, haut de l'image vers +x, gauche vers +y |
| Clés de config | `GUARDS` (`GuardCfg` : `strict`, `soft`, `hold`, `stall`, `progress`, `budget`), champs de `OrchestratorCfg` |

## Paint-Mission — v0 : `Leo-Paint-Mission-SO101`

A et B dans un même environnement (`PaintMissionEnvCfg`, aucun agent enregistré), sans reset, pilotés
par `orchestrator.sim.SimMission` ; lancement `scripts/paint_mission.py`.

| Interface | Définition |
|---|---|
| Scène, action, physique | celles de la politique A, randomisation au démarrage comprise ; 4 environnements |
| Départ | banques `grasp/jar_hand_near_grasp`, `grasp/jar_hand_anywhere` (démo : `grasp/jar_hand_anywhere`) |
| `ManeuverCommand.set_maneuver(env_ids, maneuver, targets_b)` | lance une manœuvre ; `targets_b` (M, 2, 3) haut puis pointe, base ; `None` : tirées ; aucune pour `grasp` |
| `PaintCommand.set_episode(env_ids, window, target, canvas, load, outside, rigid=None)` | à l'entrée de `paint(k)` : fenêtre = la feuille, cible C_k, toile posée depuis le début de l'épisode, charge 1 |
| Toile de la feuille | 288 × 288 pixels de 1 mm centrés sur la feuille ; `periphery` par blocs de 18 pixels (16 × 16) |
| Observations | A : `policy` (28), `critic` (38), `balance` (4) ; B : groupes de `PaintModel.observe` |
| Récompenses, terminaisons | aucune ; `time_out` seul (3 600 s) |
| Politiques | `--grasp`, `--carry`, `--stow` (par défaut le modèle de `outputs/politic_a/multi/`), `--paint` (B), déterministes ; toiles `--canvases` (`step<k>.png`) |
| Sorties | `mission.json` = `{"task", "checkpoints", "envs": [{"status", "steps", "transitions", "paintings": [{"canvas", "fidelity", "lack", "excess", "load"}]}]}` ; `env<i>_canvas<k>.png` ; `--video` : `mission.mp4` |

## Sim2real — v0 : `isaacbrush.dr`, `dali.rma`, variantes `-RMA`

Randomisation de domaine commune aux deux politiques et adaptation RMA. Profil, groupes, colonnes,
réglages et mesures : [RL/SIM2REAL.md](RL/SIM2REAL.md).

| Tâche | Env | Agent, phase 1 (`rsl_rl_cfg_entry_point`) | Agent, phase 2 (`rsl_rl_adapt_cfg_entry_point`) | Expériences |
|---|---|---|---|---|
| `Leo-Brush[-Grasp\|-Carry\|-Stow]-RMA-SO101` | `Brush[Grasp\|Carry\|Stow]RmaEnvCfg` | `[Brush\|Grasp\|Carry\|Stow]RmaPPORunnerCfg` | `[Brush\|Grasp\|Carry\|Stow]RmaAdaptRunnerCfg` | `brush[_<m>]_rma_so101`, `brush[_<m>]_rma_adapt_so101` |
| `Leo-Brush-Mission-RMA-SO101` | `BrushMissionRmaEnvCfg` | `BrushRmaPPORunnerCfg` | `BrushRmaAdaptRunnerCfg` | évaluation seule |
| `Leo-Paint[-Straight]-RMA-SO101` | `Paint[Straight]RmaEnvCfg` | `Paint[Straight]RmaRunnerCfg` | `Paint[Straight]RmaAdaptRunnerCfg` | `paint[_straight]_rma_so101`, `paint[_straight]_rma_adapt_so101` |

Une tâche `-RMA` a l'action, les récompenses, terminaisons et succès de sa tâche sans suffixe.

| Interface | Définition |
|---|---|
| Profil | `packages/isaacbrush/cfg/dr/reference.yaml` ; champ `dr` de la config d'env = `{"profile", surcharges}`, chaque clé surchargée doit exister, chaque clé du profil a un lecteur ; groupes `env.camera`, `state.{brush, tuft, contact, actuators, servo, joints}`, chacun `enabled` |
| Randomiseur | terme `domain_randomization` (`startup`, `DomainRandomizer` : plant tiré par les termes d'Isaac Lab puis relu) ; terme `domain_randomization_episode` (`reset`, premier des resets) ; `joint_pos(ids)`, `joint_vel(ids)`, `target(ids, cible, précédente, sous-pas)`, `perceive(flux, points)`, `params(colonnes)` ; `randomizer(env)` |
| Vecteur privilégié p | colonnes de `layout.py`, ENV puis STATE, groupes allumés seulement, `(valeur − centre) / échelle` : `camera_bias` (3), `camera_latency` (1), `brush_mass` (1), `brush_friction` (3), `jaw_friction` (2), `stiffness`, `damping`, `joint_friction`, `viscous_friction`, `armature` (6 chacune), `servo_latency` (1), `calibration` (5) |
| Groupes (A) | `dr_params` : p (46), critique ; `rma_params` : les colonnes `RMA_COLUMNS` de p (37), μ ; `rma_history` (30 × 23) ; acteur `policy` (28) lu par capteurs et caméra, critique `critic` (38) simulé |
| Groupes (B) | `context` = ξ (8) ‖ p (42, sans caméra) ; `rma_params` (37) pris dans `context` (`PaintModelCfg.rma_params`) ; `rma_history` (30 × 23) |
| Trame de `rma_history` | position lue (6) et vitesse lue (6) de `PROPRIO_JOINTS`, cible − position lue des 5 articulations du bras, dernière action (6) ; `RMA_HISTORY` pas, le plus ancien d'abord, aplati par pas (`history_order` `time`) ; épisode neuf : première trame partout |
| Bibliothèques de B | `outputs/politic_b/paint_library/default_rma.pt`, `straight_rma.pt`, enregistrées sous la tâche `-RMA` (`context` de largeur 50) ; une autre largeur est refusée |
| Acteurs | A : `dali.rma:RmaMLPModel` (`RmaMLPModelCfg`, `rma` = `RMA`) ; B : `ObservationNet(rma=RMA)` (`RmaNetworkCfg`) ; z (8) après les groupes normalisés, poids de z nuls au départ |
| `source` | `params` (μ sur `rma_params`) ou `history` (φ sur `rma_history`) ; tampon `extrinsics.source_index` (0, 1) de `actor_state_dict` |
| Checkpoints | format du runner de la phase 1 ; `actor_state_dict` contient `extrinsics.mu.*`, `extrinsics.phi.*`, `extrinsics.source_index` ; phase 2 : `source_index` = 1, `infos` = `{"adapt_mse"}`, tous les `save_interval` et à la fin |
| Export (A) | `policy.pt`, `policy.onnx` : entrées `obs` (28) et `history` (690) en phase 2, `obs` et `params` (37) en phase 1 ; sortie `actions` (6) |
| Clés de config | isaacbrush : `PLANT_DR`, `RMA_DR`, `PAINT_DR`, `PAINT_RMA_DR`, `RMA_HISTORY`, `RMA_COLUMNS`, `PROPRIO_JOINTS`, `RMA_LIBRARY`, `STRAIGHT_RMA_LIBRARY`, `RMA_GROUPS`, `PaintModelCfg.domain_params`, `PaintModelCfg.rma_params` ; dali : `RMA` (`z_dim`, `hidden`, `steps`, `channels`, `convs`, `params_group`, `history_group`, `source`), `RMA_HISTORY` (égal à celui d'isaacbrush, vérifié par `tests/test_registration.py`), `PARAMS_GROUP`, `HISTORY_GROUP`, `DR_GROUP`, `ADAPT` (`train_every`, `epochs`, `mini_batches`, `learning_rate`, `lr_step`, `lr_gamma`), `ADAPT_ITERATIONS`, `ADAPT_SAVE_INTERVAL`, `policy_class_name`, `adapt` |
| Scalaires (phase 2) | `Adapt/mse`, `Adapt/mse_z<d>`, `Adapt/learning_rate`, `Train/{mean_reward, mean_episode_length}`, `Perf/iteration_time`, métriques `extras["log"]` de l'environnement ; log `[adapt] iteration <n>: mse …` |

## Interfaces externes

| Avec | Interface |
|---|---|
| `leo.brush.scene` | `BrushSceneCfg` : `robot`, `object` (pinceau), `table`, `sheet`, `palette`, `jar`, capteurs `fixed_jaw_object_s`, `moving_jaw_object_s` ; `ARM_JOINTS`, `GRIPPER_JOINT`, `FIXED_JAW`, `MOVING_JAW`, `READY_JOINT_POS`, `BRUSH_HALF_LENGTH`, `BRUSH_RADIUS`, `TUFT_SIZE`, `TABLE_TOP_Z`, `SHEET_SIZE`, `PALETTE_SIZE`, `PAINT_POS`, `PAINT_SIZE`, `JAR_WALL`, `JAR_INNER_RADIUS`, `JAR_RADIUS`, `FRICTION_CONE`, `FRICTION_IMPRATIO` |
| `leo.brush.canvas` | `CanvasCfg`, `deposit`, `paint_opacity`, `pixel_centers`, `RADIUS_MAX`, `LOAD_AREA` ; PyTorch pur |
| `rembrandt-vision` | toiles du planificateur : `step<k>.png` d'un dossier (`data/visage_steps`), lues par `orchestrator.canvases.load_canvases` |
| Modèles gardés | `docs/runs/politic_<a\|b>/<dossier>/` : `model_<n>.pt`, `run.json` (clé `task`), `params/`, `NOTE.md` ; rechargement strict par `tests/test_kept_models.py` |
