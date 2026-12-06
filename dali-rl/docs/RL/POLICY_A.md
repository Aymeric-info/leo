# Politique A : manipuler le pinceau

La politique A amène le pinceau (ou la main vide) dans l'état demandé : le saisir dans son bocal,
le porter, le tremper, le ranger. Une politique unifiée (`Leo-Brush-SO101`) joue toutes les
manœuvres ; une tâche réduite à une manœuvre entraîne un expert par le même code ; une mission de
test (`Leo-Brush-Mission-SO101`) les enchaîne sans reset. Le monde (robot, repères, fréquences,
pinceau, prise standard, scène, physique, cinématique) est dans `WORLD.md`, l'enchaînement A/B
dans `ORCHESTRATOR.md`, les interfaces figées dans `CONTRACTS.md`. Code, sous
`dali-rl/packages/isaacbrush/src/isaacbrush/` : `tasks/so101/maneuver_env_cfg.py` (réglages),
`mdp/maneuver{,_cfg}.py` (commande), `mdp/{observations,rewards,terminations,actions}.py`,
`mdp/{reset_banks,curriculum,drats}.py`, `banks/{samplers,recorder}.py`, `evaluation.py` ; agent
dans `dali-rl/packages/dali/src/dali/{rsl_rl_ppo_cfg,early_stop}.py`. Les échecs déjà vus sont
dans `.claude/skills/run-diagnosis/references/failure-modes.md`, cités par identifiant.

## 1. Tâches

| tâche | config env | runner (`dali.rsl_rl_ppo_cfg`) | manœuvres | envs | expérience |
|---|---|---|---|---|---|
| `Leo-Brush-SO101` | `BrushEnvCfg` | `BrushPPORunnerCfg` (`TaskBalancedPPO`) | les 3, tirées par DRATS | 4 096 | `brush_so101` |
| `Leo-Brush-Grasp-SO101` | `BrushGraspEnvCfg` | `GraspPPORunnerCfg` (PPO) | `grasp` | 1 024 | `brush_grasp_so101` |
| `Leo-Brush-Carry-SO101` | `BrushCarryEnvCfg` | `CarryPPORunnerCfg` (PPO) | `carry` | 1 024 | `brush_carry_so101` |
| `Leo-Brush-Stow-SO101` | `BrushStowEnvCfg` | `StowPPORunnerCfg` (PPO) | `stow` | 1 024 | `brush_stow_so101` |
| `Leo-Brush-Mission-SO101` | `BrushMissionEnvCfg` | `BrushPPORunnerCfg` | les 3, en chaîne | 1 024 | évaluation seule |

Enregistrement : `tasks/so101/__init__.py` (`TASKS`, `AGENT_CFGS`). Toutes héritent de
`BrushManeuverEnvCfg` (scène, action, observations, récompenses, terminaisons) et ne diffèrent
que par `maneuvers` (manœuvres et banques, `MANEUVER_BANKS`) et `drats`. Contrôle à 1/10 s
(`CONTROL_DECIMATION` 12 à 1/120 s) ; épisode de `EPISODE_LENGTH` 16 s (160 pas), tronqué sans
terminaison. En lecture (`play_mode`) : 16 environnements, marqueurs, curriculum et DRATS coupés.
Randomisation au démarrage (frottements, masse et inertie ajoutée du pinceau) : randomiseur de
domaine commun, profil `PLANT_DR`, décrite dans `WORLD.md`. Chaque tâche a une variante `-RMA`
(randomisation entière, acteur qui lit z, phase d'adaptation) : `SIM2REAL.md`.

## 2. Manœuvres et commande `maneuver`

Le pinceau est décrit par deux points de son axe, le **haut** et la **pointe**, à 22 cm l'un de
l'autre. La commande `ManeuverCommand` tient, par environnement, la manœuvre jouée (`maneuver_ids`,
dans l'ordre de `MANEUVERS` : `grasp` · `carry` · `stow`), la cible des deux points dans le repère
base, la consigne de tenue h, la demande de lâcher et le succès. La manœuvre d'un épisode est celle
de la banque d'où il part (§7).

### 2.1 Cibles

| manœuvre | haut et pointe visés | cibles par épisode |
|---|---|---|
| `grasp` (saisir) | leur position en prise standard dans la main courante (la cible suit la main) | 1 |
| `carry` (porter) | pointe en B, haut à 22 cm, axe à `max_lean` 3 cm au plus de la verticale (≤ 7,8°) | `carry_targets` 2 |
| `carry`, trempage | 1re : pointe dans la touche ; 2e : pointe au-dessus | 2 |
| `stow` (ranger) | pointe `stow_tip_height` 3 mm au-dessus du centre du fond du bocal, haut à la verticale | 1 |

**Tirage de B** (`sample_carry_targets`). Chaque environnement tire `carry_candidates` 16
candidats. Chacun choisit sa région (feuille, palette ou bocal, à parts égales), un point de son
emprise rentrée de `carry_margin` 2 cm et une hauteur de pointe dans `carry_tip_height`
(0,03 ; 0,15) m au-dessus de la table (réglée dans `ManeuverCommandsCfg`), au moins
`carry_jar_clearance` 3 cm au-dessus du bord au-dessus du bocal. L'axe est uniforme sur la calotte
`max_tilt`. On garde un candidat que le bras peut tenir en prise standard à `carry_limit_margin`
0,05 rad de ses butées douces (`grasp_reachable`, IK analytique de `kinematics.reachable`, voir
`WORLD.md`), de préférence dans la région du premier tirage. Si aucun candidat n'est atteignable,
le premier est gardé (failure-modes C8, C9). La seconde cible est tirée quand la première est
atteinte (§2.3) ; elle part donc de l'état où la politique s'est arrêtée.

**Variantes de *porter*, selon la banque de départ** (listes de `ManeuverCommandsCfg`) :

| liste | banque | effet sur la commande |
|---|---|---|
| `near_start_banks` | `carry/held_near_target` | chaque cible tirée à ±3 cm de la pointe et ±0,1 de l'axe courants (`near_start_noise`), redressée à `max_lean` ; la pose courante si rien n'est atteignable |
| `free_hand_banks` | `carry/jar_hand_anywhere` | main vide (`free_hand`) : les points suivis sont ceux d'un pinceau que la main tiendrait en prise standard ; le vrai reste dans son bocal ; h = 0 |
| `paint_banks` | `carry/held_above_paint` | trempage : 1re cible dans la peinture, 2e au-dessus |

**Trempage** (`sample_paint_targets`). La pointe vise un point uniforme de la touche, à
`dip_margin` 4 mm au moins de son bord. Pour la cible dans la peinture, elle est à
−(`dip_depth` moyen) = 3,5 mm sous le dessus de la palette ; pour la cible au-dessus, à `dip_lift`
3 à 6 cm au-dessus. *Pointe dans la peinture* (`tip_in_paint`) : à moins du rayon de la touche
(1,2 cm) de son centre à l'horizontale, enfoncée de 1 à 6 mm (`dip_depth`) sous le dessus de la
palette. `in_paint` signale une cible courante dans la peinture ; `dipped` passe à 1 quand elle est
atteinte et le reste jusqu'à la fin de la manœuvre (ou de l'étape de mission).

### 2.2 Tenue, lâcher, points suivis

| grandeur | valeur |
|---|---|
| points suivis | ceux du pinceau ; ceux de la prise standard de la main si `free_hand` |
| `target_offset` | cible − points suivis, haut puis pointe, repère base |
| pinceau tenu (`brush_held`) | force normale > `hold_force` 0,1 N sur les deux mâchoires ; pendant `hold_grace_steps` 2 pas, l'état du départ (`held_start`) (A9) |
| h (`hold_command`) | `grasp` 1 ; `carry` 1, ou 0 main vide ; `stow` 1 puis 0 dès que le lâcher est demandé |
| lâcher demandé | `stow` seulement, pointe à `release_radius` 2 cm au plus de sa cible (B7) |
| vitesse d'arrivée v (`drop_speed`) | √(‖v_pointe‖² + 2 g · hauteur de la pointe au-dessus du fond), `stow` seulement |

h, le lâcher demandé et v sont calculés une fois par pas de contrôle, après la physique
(`_update_state`), et lus par les récompenses et terminaisons du pas suivant : une action est
jugée sur l'état d'où elle a été choisie (B3).

### 2.3 Succès

Le succès est une métrique qui ne termine pas l'épisode ; les récompenses `target_precision` et
`progress` la paient (§5). Condition du pas (`success_now`, lue par `_update_metrics` et par
`progress`) :
les deux points suivis à moins de leur rayon de la cible, pinceau tenu égal à h et, si h = 1, un
écart moyen à la prise standard (`grasp_gap`) d'au plus `grasp_tolerance` 4 cm. Pour une cible
dans la peinture, la pointe doit être *dans la peinture* au lieu du rayon. *Ranger* a sa propre
condition, seule : `tip_at_jar_bottom` (pointe dans le bocal, au plus `stow_floor_height` 1 cm
au-dessus du fond), pinceau tenu ou lâché (E6). Une cible est **atteinte** quand la condition
tient `success_steps` 10 pas de suite.

| manœuvre | rayon haut | rayon pointe | tenu exigé |
|---|---|---|---|
| `grasp` | 1,5 cm | 1,5 cm | 1 |
| `carry` | 1,5 cm | 1,5 cm ; 3 cm main vide (`free_hand_tip_radius`, E7) ; *dans la peinture* | 1 ; 0 main vide |
| `stow` | — | pointe au fond du bocal | indifférent |

Rayons : `SUCCESS_RADIUS` de `maneuver_env_cfg.py`. **Succès collant** (`success`) : la dernière
cible de l'épisode a été atteinte une fois. **Succès final** (`final_success`) : elle l'est encore
à la fin (E3). **Lâcher doux** (`soft_release`, tâches avec `stow`) : v au premier lâcher ≤
`landing_speed` 0,4 m/s, métrique seule. L'orchestrateur démarre une manœuvre sans reset par
`ManeuverCommand.set_maneuver(env_ids, maneuver, targets_b)` (`ORCHESTRATOR.md`).

## 3. Action (dim 6)

| terme | dim | contenu |
|---|---|---|
| `arm` | 5 | `IncrementalJointPositionAction` (`mdp/actions.py`) : incrément de la cible de position de `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, × `ARM_ACTION_SCALE` 0,05 rad, cumulé et borné aux butées douces ; une action nulle garde la cible ; après un reset la cible repart des positions mesurées |
| `gripper` | 1 | `BinaryJointPositionAction` : action < 0 ferme (`GRIPPER_CLOSED` −0,10 rad, au-delà du pinceau, A3), ≥ 0 ouvre (`GRIPPER_OPEN` 1,0 rad) ; l'action brute n'est pas bornée (`clip_actions` non réglé) |

## 4. Observations

Groupe `policy` (acteur, 28), sans bruit ni historique, repère base (`ManeuverObservationsCfg`) :

| terme | dim | contenu |
|---|---|---|
| `target_offset` | 6 | cible − points suivis, haut puis pointe [m] |
| `brush_hold` | 1 | pinceau tenu, ou 1 pour la main vide portée (D4) |
| `arm_pos` | 3 | centre des pads [m] |
| `jar_pos` | 6 | centre de l'ouverture puis du fond intérieur du bocal [m] |
| `joint_pos` | 6 | 5 articulations du bras puis `gripper` [rad] |
| `maneuver` | 3 | one-hot `grasp` · `carry` · `stow` |
| `arm_vel` | 3 | vitesse linéaire du centre des pads [m/s] |

`brush_hold` vient des capteurs de contact ; sur le vrai bras, ce sera une grandeur fournie par
la vision. Groupe `critic` (38) : ceux de l'acteur, puis `brush_vel` (6, linéaire puis
angulaire), `finger_forces` (2, mâchoire fixe puis mobile [N]), `brush_mass` (1 [kg]),
`brush_friction` (1). Groupe `balance` (4), lu par l'algorithme seul, d'aucun réseau :
`advantage_group`, one-hot `grasp` · `carry` · `dip` · `stow` (`ADVANTAGE_GROUPS` de
`mdp/maneuver_cfg.py`) ; un environnement qui joue `carry` est dans `dip` si `in_paint` ou
`dipped` (tout l'épisode d'une banque `held_above_paint`, l'étape `dip` d'une mission). L'accord
avec l'agent est vérifié par `dali-rl/tests/test_registration.py`.

## 5. Récompenses

Mêmes termes et poids pour toutes les manœuvres (`ManeuverRewardsCfg`, poids et échelles en tête
de `maneuver_env_cfg.py`). Chaque terme est multiplié par le pas de 0,1 s.

| terme | poids | formule |
|---|---|---|
| `target_dist` | `TARGET_WEIGHT` 1,0 | 1 − tanh(d / `TARGET_STD` 0,1 m), d = moyenne des normes des deux écarts de `target_offset` |
| `reach` | `REACH_WEIGHT` 0,5 | h · tenu · (1 − tanh(`grasp_gap` / `REACH_STD` 0,04 m)) + (1 − h)(1 − tenu) (B1) |
| `target_precision` | `PRECISION_WEIGHT` 1,0 | 1 − tanh(e / `PRECISION_SCALE` 1), e = max de `target_errors` : écart de chaque point à sa région de succès en unités de sa taille, < 1 : point à la cible ; distance à la cible / rayon de succès, ou pour une pointe visant la peinture `paint_error` = max(distance horizontale à sa cible / `paint_radius`, distance verticale à sa cible / demi-bande de `dip_depth`), la cible étant au milieu de la bande ; lu sur `target_offset`, que la politique observe (la touche, non observée, ne sert qu'au succès) ; 0 en `stow` (B5) |
| `progress` | `PROGRESS_WEIGHT` 2,0 | (k + s) / n : n cibles de la manœuvre (`targets_total`), k déjà atteintes (`targets_done`), s = condition de succès sur la cible courante (`success_now`) (B6) |
| `action_rate` | −1e-2 | ‖aₜ − aₜ₋₁‖² |
| `joint_vel` | −1e-1 | Σ q̇² des 5 articulations du bras |
| `gripper_switch` | −0,2 | 1 quand la commande de pince bascule ; jamais au premier pas |
| `release` | 10 | 1 − tanh(v / 0,4 m/s) au premier passage fermé → ouvert alors que le lâcher est demandé, une fois par épisode (B2) |
| `dropped` | −50 | 1 au pas où l'épisode finit par `brush_dropped` |

**Retour maximal** (`evaluation.max_return`) : chaque terme positif à 1 sur tout l'épisode,
`target_precision` seulement pour `grasp` et `carry` (`RADIUS_TERMS`), `release` une fois en
`stow`. Soit 72 pour `grasp` et `carry`, trempage compris, 57 pour `stow`, 433 pour la mission
(96 s).

`target_precision` et `progress` lisent la condition de succès elle-même : le retour d'un
épisode raté près du but (pointe dans son rayon, haut juste dehors) n'est plus celui d'un épisode
réussi. `progress` ne paie une cible qu'atteinte, et la suivante qu'une fois tenue : rester sur
une cible intermédiaire ne rapporte jamais plus que passer à la suivante. Dans une mission,
`progress` repart de 0 à chaque étape ; la mission ne sert qu'à l'évaluation.

## 6. Terminaisons

| terme | type | condition |
|---|---|---|
| `time_out` | troncature | 16 s |
| `abnormal_robot` | échec | `lift_mdp.abnormal_robot_state` : vitesse d'une articulation du bras au-delà de la limite du solveur |
| `brush_dropped` | échec | `carry` ou `stow`, h = 1 au choix de l'action, et pince commandée ouverte (dès le premier pas) ou pinceau plus tenu ; la main vide et le lâcher demandé y échappent |

## 7. Banques de départ

Chaque épisode part d'un état enregistré : robot, pinceau et accessoires (feuille, palette, bocal),
donc avec la disposition de la table tirée à l'enregistrement. Fichiers
`dali-rl/outputs/politic_a/reset_banks/<manœuvre>/<banque>.pt` (`RESET_BANK_DIR`, non versionnés),
contenant `{"assets", "state": Tensor[n, d], "bank", "candidates", "failures"}`. Les états suivent
le format de `get_reset_state` de Lift, relatifs à l'origine de l'environnement. Une banque est
nommée `<manœuvre>/<banque>` dans les logs, l'évaluation et les scripts. L'ordre de
`MANEUVER_BANKS` va de la plus proche à la plus lointaine du but ; c'est l'ordre du curriculum.

| banque | départ (`BankSettings` de `banks/samplers.py`) |
|---|---|
| `grasp/jar_hand_near_grasp` | pinceau dans le bocal ; main à la prise, axe ±15° ; ouverte : ±2 cm latéral, −1 à +4 cm vers la base ; fermée : 5 à 9 cm au-dessus du haut, le long de l'axe |
| `grasp/jar_hand_anywhere` | pinceau dans le bocal ; pads dans x 0,08–0,40 m, y ±0,30 m (base), 5 à 30 cm au-dessus de la table, axe ≤ 60° |
| `carry/held_near_target` | pinceau tenu à la pose d'une cible de *porter* tirée par `sample_carry_targets` |
| `carry/jar_hand_anywhere` | comme `grasp/jar_hand_anywhere` (main vide) |
| `carry/held_anywhere` | pinceau tenu, pads dans la même boîte, 17 à 36 cm au-dessus de la table, axe ≤ 45° |
| `carry/held_in_jar` | pinceau tenu, encore debout dans le bocal ; main à ±3 mm et ±3° de la prise |
| `carry/held_above_paint` | pointe à ±1 cm du centre de la touche, 1 à 6 cm au-dessus de la palette (couvre `dip_lift`, H7), axe ≤ 15° |
| `stow/held_partly_in_jar` | pointe à ±5 mm de l'axe du bocal, 2 à 9 cm au-dessus du fond, axe ≤ 4° |
| `stow/held_above_jar` | pointe à ±1 cm de l'axe, 1 à 8 cm au-dessus du bord, axe ≤ 15° |

Les mains vides partent pince fermée une fois sur deux (`closed_share` 0,5, C10). Un pinceau
tenu est posé dans une prise standard bruitée : glissement ±1 cm le long de l'axe et bascule ≤ 10°
autour des pads, mâchoire au contact (`GRIP_HOLD_ANGLE` 0,002 rad), puis serré par les pas de
validation.

**Enregistrement** (`scripts/record_reset_banks.py`, `BankRecorder` de `banks/recorder.py`). Un
tour place un candidat par environnement : disposition de la table et chute du pinceau dans le
bocal (`reset_table_layout`, `BANK_LAYOUT`, voir `WORLD.md`), bras parqué `settle_steps` 10 pas,
main posée par IK à 3 mm et 0,03 rad près (`ik_tolerance`, marge `ik_margin` 0,05 rad). Suivent
les contrôles géométriques : robot à 5 mm de la table, du bocal et de la palette, à 2 mm du
pinceau (pinceau tenu : maillons du bras hors mâchoires seulement). Puis `validate_steps` 10 pas
main immobile : on garde les états sans terminaison, main restée à moins de 2 cm, pinceau resté à
moins de 1 cm (dans la main, et encore tenu, s'il est tenu). L'état gardé est celui d'après
validation. Par défaut : 4 000 états par banque, 512 candidats par tour, erreur si rien n'est
gardé après 10 tours. `brush_dropped`, `dropped` et `reset_from_banks` sont coupés ; `failures`
compte le premier contrôle raté de chaque rejet ; `--show` rejoue les banques à l'écran.

**Tirage** (`MultiResetManager` de `mdp/reset_banks.py`, événement `reset_from_banks`). À chaque
reset, l'épisode qui finit est crédité : son succès collant à sa banque (anneau des `history` 100
derniers épisodes) et au curriculum de sa manœuvre, son retour à DRATS. Puis P(banque) =
q(manœuvre) × p_curriculum(banque | manœuvre), et un état uniforme de la banque. `force_bank`
impose une banque (évaluation) et suspend ces mises à jour.

## 8. Curriculum des banques

Une `BankCurriculum` par manœuvre (`mdp/curriculum.py`), réglée par `CURRICULUM` de
`maneuver_env_cfg.py` :

| réglage | valeur | rôle |
|---|---|---|
| `threshold` | `grasp` 0,7 · `carry` 0,5 · `stow` 0,7 | succès collant d'une fenêtre qui fait monter le niveau (C2, C3) |
| `step` | 0,05 banque | montée par fenêtre réussie |
| `window` | 512 épisodes finis de la manœuvre | la fenêtre est vidée après chaque décision |
| `initial_level` | 0 | niveau de départ |
| `initial_share` | 0,8 | part de la première banque au niveau 0 (C1) |

Niveau L ∈ [0 ; K − 1] pour K banques. La banque i a le poids clip(L − i + 1, 0, 1) : elle entre
quand L va de i − 1 à i, puis garde son poids. Les poids normalisés sont mélangés au tirage à parts
égales, avec la part u = (1 − `initial_share`) · K / (K − 1). Au niveau 0, la première banque a donc
80 % des épisodes, les autres 5 % chacune pour `carry` (K = 5) et 20 % pour la seconde en `grasp`
et `stow` (K = 2). Toutes les banques sont jouées et mesurées dès la première itération. À L = K − 1
le tirage est à parts égales. Le niveau ne baisse jamais. Il faut au moins 80 fenêtres pour que
`carry` aille au bout, 20 pour `grasp` et `stow`. À 4 096 environnements (environ 820 fins
d'épisode par itération), une fenêtre d'une manœuvre se remplit en deux itérations environ.
Le niveau n'est pas dans le checkpoint : un `--resume` repart de `initial_level` (C4). Mettre
`curriculum` à `None` sur `reset_from_banks` donne des parts égales.

## 9. DRATS : tirage des manœuvres

`Leo-Brush-SO101` tire la manœuvre de chaque épisode avec les probabilités q de DRATS (Corrado,
Huang et Hanna, 2026, arXiv 2605.14350 ; `DratsSampler` de `mdp/drats.py`). Les experts ont
`drats = None` et jouent toujours leur manœuvre. q démarre à 1/3 chacun et se met à jour quand
`window` épisodes, toutes manœuvres confondues, ont fini depuis la dernière mise à jour :

- J_i : retour moyen des épisodes de la manœuvre i dans la fenêtre (sommes du gestionnaire de
  récompenses, déjà × 0,1 s) ; une manœuvre sans épisode garde ses valeurs ;
- J_rand_i : celui de sa première fenêtre ; J_ref_i : le plus grand de `references` et du meilleur
  J_i atteint (il ne baisse jamais) ;
- g_i = (J_ref_i − J_i) / (J_ref_i − J_rand_i), borné à [0 ; 1] ;
- q_i ← q_i · exp(`step` · (g_i − log(k q_i) / `temperature`)), normalisé, puis projection KL sur
  q_i ≥ `floor`.

| réglage (`DRATS`) | valeur | effet |
|---|---|---|
| `temperature` | 0,2 | point fixe q ∝ exp(0,2 g) : q reste dans [0,31 ; 0,38] quels que soient les écarts (C5) |
| `step` | 0,1 | = `temperature`/2 : q ← √(q · softmax(0,2 g)) |
| `floor` | 1/12 | jamais atteint à cette température |
| `window` | 1 024 épisodes | environ 1,25 itération à 4 096 environnements |
| `references` | `EXPERT_RETURNS` : `grasp` 20,12 · `carry` 26,61 · `stow` 20,07 | retour moyen des épisodes réussis, banques à parts égales, sous les récompenses v2.2 ; sous la v3, dépassé dès la première fenêtre : J_ref suit le meilleur J_i atteint et une manœuvre au plateau a un écart nul (C6) |

DRATS ne fait qu'incliner le tirage uniforme vers la manœuvre en retard, sans toucher la perte.
L'écart de retour voit mal un échec proche du but (E1) ; l'état n'est pas sauvé (C4, C7).

## 10. PPO

RSL-RL `OnPolicyRunner` remplacé par `dali.early_stop.EarlyStopRunner` (§11) ; réglages dans
`ManeuverPPORunnerCfg` et `PPO` de `rsl_rl_ppo_cfg.py`.

| élément | valeur |
|---|---|
| acteur | MLP `MANEUVER_HIDDEN_DIMS` 512-256-128-64 ELU, normalisation des observations, écart-type prédit (`HeteroscedasticGaussianDistribution`, `std_type` log, initial 1, borné à [0,001 ; 2]) |
| critique | même MLP, normalisation des observations, groupe `critic` |
| rollout et retours | `num_steps_per_env` 32, γ 0,99, λ 0,95 |
| optimisation | 5 époques, 4 mini-lots, lr 1e-4 `adaptive` (`desired_kl` 0,01), `max_grad_norm` 1,0 |
| perte | `clip_param` 0,2, `entropy_coef` 0,006, `value_loss_coef` 1,0, perte de valeur clippée |
| durée | `max_iterations` 1 000, `save_interval` 100, graine 42 (défaut d'Isaac Lab) |

**`TaskBalancedPPO`** (`isaaclab_tasks.contrib.multitask_manipulation.agents.ppo`, nommé par
chaîne dans `ManeuverBalancedPpoCfg`) : seulement pour `Leo-Brush-SO101`. Après le GAE, les
avantages sont normalisés (moyenne, écart-type) séparément pour chaque groupe lu dans `balance`
(`task_names` = `ADVANTAGE_GROUPS`, `task_encoding_slice` (0, 4)). Il logue
`Loss/<groupe>_{advantage_std, return_std}` (D3). Il lève une erreur si un rollout ne contient
aucun échantillon d'un groupe : retirer `held_above_paint` des banques de `carry` casserait donc
l'entraînement unifié. Les experts gardent PPO, avantages normalisés sur tout le lot.

## 11. Meilleur modèle et arrêt anticipé

`scripts/train.py` lance l'entrée RSL-RL d'Isaac Lab avec `dali.early_stop.create_runner`, qui
construit `EarlyStopRunner`. `isaaclab train` ne connaît ni l'arrêt anticipé ni `model_best.pt`.

- **`model_best.pt`** (`BestReturn`) : réécrit à chaque record du retour moyen des 100 derniers
  épisodes (`Train/mean_reward`), lu une fois les 100 épisodes atteints. Même format que
  `model_<n>.pt`, avec `infos` = `{"best_return", "best_iteration"}`. Pour `Leo-Brush-SO101` ce
  retour mêle les manœuvres et ne suit pas le succès (E1) : le choix d'un checkpoint passe par
  l'évaluation par banque.
- **Arrêt anticipé** (`EarlyStop`, réglé par `EARLY_STOP` de `rsl_rl_ppo_cfg.py`) : chaque clé
  sous `prefix` `Metrics/bank/` est moyennée sur l'itération. L'entraînement s'arrête quand toutes
  sont ≥ `threshold` 0,95 pendant `patience` 50 itérations consécutives, au-dessus du critère de
  passage de 0,9 (E4). Il sauve alors `model_<n>.pt` et affiche `Early stop at iteration <n>`.
  `early_stop = None` sur le runner : pas d'arrêt.

## 12. Évaluation déterministe

`scripts/evaluate_policy.py` → `isaacbrush.evaluation.evaluate`. Chaque banque de chaque manœuvre
est jouée seule (`force_bank`), politique déterministe (`get_inference_policy`), épisodes complets.
Le script écrit `eval_<checkpoint>.json` à côté du checkpoint.

| option | défaut | rôle |
|---|---|---|
| `--checkpoint` | l'unique `model_*.pt` de `outputs/politic_a/multi/` | checkpoint évalué |
| `--solo <dossier>` | — | un expert par manœuvre, `<dossier>/<manœuvre>/model_<n>.pt`, réseau changé à chaque changement de manœuvre (`switch_policies`) ; écrit `<dossier>/eval_solo.json` |
| `--num_envs` · `--episodes` | 512 · 1 024 | épisodes par banque, arrondis à des tours entiers |
| `--banks` | toutes | sous-ensemble `<manœuvre>/<banque>` |
| `--pass_rate` | `PASS_RATE` 0,9 (`MISSION_PASS_RATE` 0,8 en mission) | seuil de passage d'une banque |
| `--success_scale k` | 1 | multiplie `success_radius`, `grasp_tolerance`, `free_hand_tip_radius`, `stow_floor_height` ; un aperçu, jamais un critère |
| `--seed` | graine de l'agent | graine de l'environnement |

Une banque est **passée** quand `success_rate` > 0,9, la politique quand toutes ses banques le
sont. Par banque, le JSON donne `success_rate` (succès collant) et son intervalle de Wilson à 95 %
(`success_low`, `success_high`), `final_success_rate`, `hold_rate` (tenu au dernier pas),
`distance` (finale, [m]), `abnormal_rate` et `dropped_rate` (E5), `episode_return` (× 0,1 s), sa
part par terme `return_terms` et `max_return` (§5). Les métriques d'entraînement portent le bruit
d'exploration et sous-estiment la politique, l'unifiée surtout (E2) : le verdict sur un
checkpoint vient de cette évaluation.

## 13. Mission de test : `Leo-Brush-Mission-SO101`

Un épisode joue les étapes de `MISSION` (`maneuver_env_cfg.py`) l'une après l'autre, sans reset,
chacune partant de l'état laissé par la précédente. Tâche d'évaluation et de lecture ; l'agent est
celui de `Leo-Brush-SO101`, dont les checkpoints se chargent tels quels.

| étape | manœuvre | cibles (`MissionStepCfg.targets`, parmi `CARRY_TARGETS`) |
|---|---|---|
| `grasp` | `grasp` | prise standard de la main courante |
| `to_paint` | `carry` | `above_paint` : pointe 3 à 6 cm au-dessus de la touche |
| `dip` | `carry` | `paint` puis `above_paint` (le trempage de `held_above_paint`) |
| `to_sheet` | `carry` | `sheet` : tirage de *porter* sur la feuille, pointe 3 à 6 cm au-dessus de la table (`SHEET_POINT_HEIGHT`) |
| `to_jar` | `carry` | `jar` : tirage de *porter* sur le bocal |
| `stow` | `stow` | fond du bocal |

**Enchaînement** (champ `mission` de la commande `maneuver`). Départ : banques de *saisir*
(`grasp/jar_hand_near_grasp`, `grasp/jar_hand_anywhere`), sans curriculum ni DRATS. Passage :
quand la dernière cible de l'étape est atteinte (10 pas, sans le caractère collant),
`_start_step` démarre l'étape suivante au même pas de contrôle ; one-hot, cibles, h, lâcher
demandé, compteur de succès, `in_paint` et `dipped` repartent, alors que bras, pinceau, cible
articulaire de l'action et dernière commande de pince restent tels quels. Durée : 16 s par étape,
96 s (960 pas) par épisode, tronqué, sans limite par étape (une étape bloquée consomme le temps
des suivantes). Succès : celui de la dernière étape, collant ; c'est lui que portent
`Metrics/maneuver/{success, final_success}` et que reçoit la banque de départ. `check_mission`
refuse une manœuvre absente de la tâche, une étape `carry` sans cible valide, des cibles hors
`carry`.

**Évaluation.** `evaluate_policy.py --task Leo-Brush-Mission-SO101` joue chaque banque de départ
et écrit `eval_mission_<checkpoint>.json` (ou `eval_mission_solo.json`). Le format est celui du
§12, où `success_rate` est la part de missions complètes, plus `"steps": [{"step", "maneuver",
"completed_rate", "time"}]` : part des épisodes ayant terminé l'étape, durée moyenne sur
ceux-là [s] (`null` si aucun). L'étape de rupture est celle où `completed_rate` chute. Une banque
passe au-delà de 80 % de missions complètes (`MISSION_PASS_RATE`). `max_return` vaut 433.

La mission montre à la politique ce que l'entraînement ne lui montre pas : un one-hot qui change
en cours d'épisode, et la fin réelle d'une étape comme départ de la suivante, au lieu d'une
banque (H7). Si une transition casse, la règle est d'enregistrer une banque à partir des états
finaux réels de l'étape précédente, pas de toucher à la mission. Vérification mécanique sans
politique : failure-modes G10.

## 14. Commandes

```powershell
$py = "C:\il_test\env_isaaclab\Scripts\python.exe"; $s = "<dépôt>\dali-rl\scripts"
$env:OMNI_KIT_ACCEPT_EULA = "yes"; $ckpt = "<log>\model_<n>.pt"
# entraînement, depuis dali-rl\outputs\politic_a\exp\<MM-DD-YYYY-hh-mm>-<nom>
& $py $s\train.py --task Leo-Brush-SO101 --num_envs 4096 --max_iterations <n> --run_name <nom>
& $py $s\train.py --task Leo-Brush-Carry-SO101 --num_envs 1024 --run_name <nom>
# évaluation par banque, en mission, en mission avec les experts (dali-rl\outputs\politic_a\solo)
& $py $s\evaluate_policy.py --task Leo-Brush-SO101 --checkpoint $ckpt
& $py $s\evaluate_policy.py --task Leo-Brush-Mission-SO101 --checkpoint $ckpt
& $py $s\evaluate_policy.py --task Leo-Brush-Mission-SO101 --solo <solo>
# lecture ; banques : enregistrer (toutes, ou une liste), rejouer
& $py $s\play.py --task Leo-Brush-Mission-SO101 --num_envs 16 --checkpoint $ckpt --viz kit
& $py $s\record_reset_banks.py --task Leo-Brush-SO101 --banks carry/held_above_paint
& $py $s\record_reset_banks.py --task Leo-Brush-Carry-SO101 --num_envs 16 --show --viz kit
```

`train.py` prend les arguments d'`isaaclab train --rl_library rsl_rl` ; logs dans
`./logs/rsl_rl/<expérience>/<horodatage>_<run_name>/`. Le checkpoint retenu de la politique
unifiée est copié dans `outputs/politic_a/multi/` (run d'origine dans `source.txt`), un expert par
manœuvre dans `outputs/politic_a/solo/<manœuvre>/` ; un modèle gardé et ses chiffres vont dans
`docs/runs/politic_a/<modèle>/NOTE.md`.

## 15. Métriques TensorBoard

| clé | contenu | à lire |
|---|---|---|
| `Metrics/bank/<m>/<b>/success_rate` | succès collant des 100 derniers épisodes de la banque, politique stochastique | le critère de l'arrêt anticipé ; une banque absente signale C1 ; sous l'évaluation déterministe (E2) |
| `Metrics/maneuver/{success, final_success}` | succès collant et final à la fin de l'épisode, toutes manœuvres confondues | un écart entre les deux signale un succès perdu ensuite (E3) |
| `Metrics/maneuver/{distance, hold}` | distance moyenne finale [m], pinceau tenu en fin d'épisode | `hold` mêle les manœuvres et la main vide (0 attendu) |
| `Metrics/maneuver/soft_release` | part des épisodes au lâcher doux (1 hors `stow`) | lâcher brutal en `stow` (E10) |
| `Curriculum/<m>/level` | niveau en banques, 0 à K − 1 | plat alors que `success` oscille sous le seuil : C2 ; au maximum avec des banques faibles en évaluation : C3 |
| `Curriculum/<m>/success` | succès de la dernière fenêtre pleine | comparé à `threshold` |
| `DRATS/<m>/{prob, gap, return}` | q, g, J (dernière fenêtre) | `prob` hors [0,31 ; 0,38] : réglage changé (C5) ; `gap` petit sans succès : E1 |
| `Episode_Reward/<terme>` | somme moyenne d'un terme par épisode ÷ 16 s | `target_dist` vaut 1 au plus, `reach` 0,5 ; `dropped` et `gripper_switch` disent le prix des lâchers et des bascules |
| `Episode_Termination/<terme>` | part des environnements dont le dernier épisode a fini par `time_out`, `abnormal_robot`, `brush_dropped` | `brush_dropped` en hausse : lâchers en *porter* ou *ranger* (B3) |
| `Loss/<groupe>_{advantage_std, return_std}` | dispersion brute par groupe, avant normalisation (`Leo-Brush-SO101`) | échelles très différentes entre groupes : D3 |
| `Train/mean_reward` | retour moyen des 100 derniers épisodes | critère de `model_best.pt`, mêle les manœuvres |

## 16. Limites ouvertes

| sujet | état | failure-modes |
|---|---|---|
| saisir s'apprend ou ne s'apprend pas selon la graine | ouvert : une run par variante ne départage rien | D1, G7 |
| reprendre une politique multi-tâche convergée la dégrade | ouvert | D2 |
| niveau du curriculum et état de DRATS hors du checkpoint | ouvert | C4, C7 |
| précision finale de *porter* (échelle de 10 cm, moyenne des deux points) | `target_precision` et `progress`, non encore entraînés | B5 |
| `model_best.pt` choisi sur le retour, pas sur le succès | ouvert | E1 |
| pinceau lâché hors du bocal : saisir n'est appris que depuis le bocal | ouvert | H6 |
| observations exactes, sans bruit ni retard | tâches `-RMA` (capteurs, caméra, servos randomisés ; `SIM2REAL.md`), sans run au-delà d'un smoke | — |
| `brush_hold` lu des contacts | ouvert, même en `-RMA` | — |
| le bras traîne derrière sa cible et s'affaisse sous la gravité | ouvert | A8 |
