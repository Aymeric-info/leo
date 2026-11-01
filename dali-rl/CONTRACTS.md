# CONTRACTS — interfaces figées

Toute modification d'une ligne ci-dessous est un changement majeur : on incrémente la version de la
tâche concernée et on note le changement ici. Une section marquée **brouillon** n'est pas encore
implémentée : elle fixe l'intention et se fige (chiffres compris) au moment de l'implémentation.

## Hiérarchie de contrôle

| Composant | Appris ? | Entrée | Sortie |
|---|---|---|---|
| `rembrandt-vision` | oui (hors Isaac) | photo | image finale visée I* ; à l'exécution, lecture visuelle de la toile et du pinceau |
| Planificateur haut niveau | à définir | I*, toile courante C_t | prochaine étape C_{t+1} et sa couleur |
| Orchestrateur | non (machine à états) | C_{t+1}, couleur, état observé du pinceau et de la toile | appel de A ou de B avec sa commande |
| Politique A — manipulation (`Leo-Brush-SO101`, d'abord trois tâches `Leo-Brush-{Grasp,Carry,Stow}-SO101`) | RL | manœuvre + cible du haut et de la pointe du pinceau | pinceau dans l'état demandé |
| Politique B — dessin (`Leo-Paint-SO101`) | RL | (C_t, C_{t+1}) | toile amenée de C_t à C_{t+1} |

- **Haut niveau.** Découpe I* en une suite de toiles C_1 … C_T. Chaque étape C_t → C_{t+1} est une
  *projection* sur ce que B sait faire : une seule couleur, une zone locale, quelques coups de
  pinceau (typiquement 1 à 3, pas forcément rectilignes). Il ne commande jamais le robot.
- **Orchestrateur.** Seul à décider de l'enchaînement : saisir le pinceau, changer de couleur
  (essuyer puis tremper), retremper quand la charge est jugée insuffisante, rendre la main à B.
  Ses décisions s'appuient sur un contrôle visuel (`rembrandt-vision`), pas sur les politiques RL.
- **A et B ne se connaissent pas.** Leur seul point commun est la *prise standard* : A la produit
  (mission `saisir`), B la suppose (à une tolérance près, randomisée à l'entraînement).

## Répartition du code

| Où | Contenu | Interface |
|---|---|---|
| `isaaclab/` (package `leo`) | Monde simulé seulement : scène `leo.brush.scene.BrushSceneCfg` (SO-101 sur une table, pinceau, feuille, palette, bocal, capteurs de contact des mâchoires), dimensions et masses des objets, modèle de contact du solveur (`FRICTION_CONE`, `FRICTION_IMPRATIO`). Aucune tâche, aucun terme MDP. | constantes et `BrushSceneCfg` de `leo.brush.scene` |
| `dali-rl/packages/isaacbrush` | Tâches : enregistrement gym (point d'entrée `isaaclab.tasks`), commandes, observations, actions, récompenses, terminaisons, événements, banques de départ. Importe `leo`, jamais l'inverse. | identifiants `Leo-Brush-*` |
| `dali-rl/packages/dali` | Configurations de l'agent (runner RSL-RL : réseau, PPO). | nommées par chaîne (`dali.rsl_rl_ppo_cfg:<Classe>`) dans l'enregistrement des tâches, chargées par Isaac Lab ; aucun import entre `dali` et `isaacbrush` |

## Politique A — v1 : `Leo-Brush-Grasp-SO101`, `Leo-Brush-Carry-SO101`, `Leo-Brush-Stow-SO101`

Trois tâches entraînées séparément (saisir, porter, ranger), qui partagent scène, action, observations et
récompenses et ne diffèrent que par la cible et les banques de départ. Elles seront fusionnées en
`Leo-Brush-SO101` v2. Code (dans `dali-rl/packages/isaacbrush/src/isaacbrush/`) :
`tasks/so101/maneuver_env_cfg.py`, termes dans `mdp/`, banques dans `banks/` ; agent dans
`dali-rl/packages/dali/src/dali/rsl_rl_ppo_cfg.py`. Choix et chiffres : `docs/so101.md` (le Franka et ses
chiffres : `docs/policy_a_v0.md`). Part de `ManagerBasedRLEnvCfg` : rien n'est hérité de Lift hormis la
configuration de physique (`lift.PhysicsCfg`) et la terminaison `abnormal_robot_state`.

**v1 (SO-101)** remplace la v0 (Franka). Changent : le bras, l'action (7 → 6), les observations (30 → 28 pour
l'acteur, 40 → 38 pour le critique), les repères, les dimensions du monde, la prise standard, la portée des
cibles *porter*, les noms des tâches et des expériences. La tâche `Leo-Brush-Franka` v0 est supprimée.

### Fréquences
| Grandeur | Valeur |
|---|---|
| Pas physique | 1/120 s (Newton / MuJoCo-Warp, cône elliptique, `impratio` 10) |
| Pas de contrôle | 1/10 s (décimation 12) |
| Durée d'épisode | 16 s (160 pas), troncature non terminale |

### Repères
- Environnement : origine au sol sous la base du bras, x vers l'avant, z vers le haut. Table de 0,8 × 1,5 m,
  centrée en x = 0,3 m, dessus à z = 0,255 m. Le bras est sur la table, racine à z = 0,22492 m, tourné de 90°
  autour de z (il fait face à +x).
- **Repère base** : axes du monde, origine à la racine de l'articulation du bras. Observations et cibles y
  sont exprimées.

### Scène
Objets statiques posés sur la table. Leur disposition est tirée avec l'état de départ de la banque.

| Objet | Dimensions | Placement (repère env) |
|---|---|---|
| Feuille blanche (A4) | 0,21 × 0,297 m, 2 mm d'épaisseur | centre x ∈ [0,26 ; 0,30] m, décalée de 0 à 3 cm en y à l'opposé de la palette |
| Palette en bois | 12 × 9 cm, 8 mm, trois touches de peinture (rouge, jaune, bleu) de 2,4 cm de diamètre | à gauche ou à droite de la feuille (tirage 50/50), 3 à 5 cm après son bord |
| Bocal | 8 pans, 7,6 cm de diamètre, 10 cm de haut | du même côté que la palette, devant ou derrière elle en x |

Palette et bocal partagent la bande x ∈ [0,08 ; 0,34] m, dans un ordre tiré au hasard, à au moins 3 cm l'un
de l'autre. Le pinceau est une capsule de 1 cm de rayon et 22 cm de long, axe = z de son repère.

### Physique
| Grandeur | Valeur |
|---|---|
| Masse du pinceau | densité du bois 600 kg/m³ × volume de la capsule, soit 40 g ; randomisée ×0,2 à ×2,5 (8 à 100 g) |
| Contacts du pinceau | frottement tangentiel et de torsion (MuJoCo `condim` 4, coefficient de torsion par défaut de Newton, 0,005 m) |
| Frottement du solveur MuJoCo-Warp | cône elliptique, `impratio` 10, pour tous les contacts |
| Articulations | gains, frottements, armatures et couples maximaux de l'USD `so101_new_calib_SysID` (variante `physics`) |

### Pinceau, prise standard
- Deux points sur l'axe du pinceau, à 22 cm l'un de l'autre : le **haut** (+z du repère du pinceau) et la
  **pointe** (−z).
- **Prise standard** : le pinceau est tenu en travers des mâchoires, dans la poche qu'elles forment fermées. Son
  axe est celui de pivot de la mâchoire (y du repère du corps `gripper`, le haut du côté +y), il passe par le
  point (0 ; 0 ; −0,0915) m du repère du corps `gripper` (centre des pads), le haut à 3 cm du centre des pads,
  la pointe de l'autre côté.
- **Pinceau tenu** (`brush_hold`) : force normale de contact pinceau/mâchoire > 0,1 N sur la mâchoire fixe
  (`gripper`) et sur la mâchoire mobile (`moving_jaw_so101_v1`).

### Cibles (commande `maneuver`, repère base)
| Manœuvre | `maneuver` | Haut et pointe visés |
|---|---|---|
| Saisir | `grasp` | leur position en prise standard dans la main courante (la cible suit la main) |
| Porter | `carry` | pointe en B, haut à 22 cm de B dans une direction à moins de 30° de la verticale ; B au-dessus de la feuille, de la palette ou du bocal (au hasard), pointe 3 à 15 cm au-dessus de la table, à 3 cm au moins au-dessus du bord du bocal, centre des pads de la prise standard à 0,4 m au plus de l'épaule (0,04 ; 0,01 ; 0,149 m dans le repère base). Tirée au reset ; pour la banque `held_near_target`, B est tiré à ±3 cm de la pointe de départ |
| Ranger | `stow` | pointe 1 cm au-dessus du centre du fond du bocal, haut à la verticale |

### Action (dim 6)
| Terme | Dim | Contenu |
|---|---|---|
| `arm` | 5 | incrément de la cible de position de `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll` : ×0,05 rad ; la cible est cumulée et bornée aux butées douces, une action nulle la garde |
| `gripper` | 1 | binaire : < 0 ferme la mâchoire mobile (cible 0 rad), ≥ 0 l'ouvre (cible 1,0 rad) |

### Observations
Groupe `policy` (acteur, dim 28), sans bruit ni historique, repère base :
| Terme | Dim | Contenu |
|---|---|---|
| `target_offset` | 6 | cible − position, haut (3) puis pointe (3) [m] |
| `brush_hold` | 1 | pinceau tenu (0/1) |
| `arm_pos` | 3 | centre des pads [m] |
| `jar_pos` | 6 | centre de l'ouverture (3) puis du fond intérieur (3) du bocal [m] |
| `joint_pos` | 6 | `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper` [rad] |
| `maneuver` | 3 | one-hot `grasp` · `carry` · `stow` |
| `arm_vel` | 3 | vitesse linéaire du centre des pads [m/s] |

Groupe `critic` (dim 38) : ceux de l'acteur, puis `brush_vel` (6 : vitesse linéaire puis angulaire du
pinceau), `finger_forces` (2 : force normale pinceau/mâchoire fixe puis mobile [N]), `brush_mass` (1 [kg]),
`brush_friction` (1).

### Récompenses
| Terme | Poids | Formule |
|---|---|---|
| `target_dist` | 1,0 | 1 − tanh(d / 0,1 m), d = moyenne des normes des deux écarts de `target_offset` |
| `reach` | 0,5 | h · tenu · (1 − tanh(g / 0,01 m)) + (1 − h) · (1 − tenu), g = écart moyen des deux points à leur position en prise standard |
| `action_rate` | −1e-2 | ‖aₜ − aₜ₋₁‖² |
| `joint_vel` | −1e-1 | Σ q̇² sur les 5 articulations du bras |

h = 1, sauf dans *ranger* où h = 0 dès que la pointe est à moins de 2 cm de sa cible.

### Succès (métrique, sans effet sur l'épisode)
Haut et pointe à moins de leur rayon de la cible et `brush_hold` à sa valeur finale pendant 10 pas
consécutifs ; collant sur l'épisode.
| Manœuvre | Rayon haut | Rayon pointe | `brush_hold` final |
|---|---|---|---|
| Saisir | 1,5 cm | 1,5 cm | 1 |
| Porter | 1,5 cm | 1,5 cm | 1 |
| Ranger | 6 cm | 2 cm | 0 |

### Terminaisons
| Terme | Type |
|---|---|
| `time_out` | troncature (16 s) |
| `abnormal_robot` | échec : vitesse d'une articulation du bras au-delà de la limite du solveur |

### Événements
- Au démarrage : frottement du robot et du pinceau tiré dans [0,5 ; 1], masse du pinceau ×0,2 à ×2,5,
  0,01 kg·m² ajouté à chaque terme diagonal de son inertie.
- Au reset : `reset_from_banks`, une banque tirée à parts égales, puis un état de cette banque.

### Banques de départ
Fichiers `dali-rl/outputs/reset_banks/<maneuver>/<banque>.pt` (non versionnés) :
`{"assets": [noms des assets], "state": Tensor[n, d], "bank", "candidates", "failures"}`, états au format de
`get_reset_state` de Lift (robot puis objets rigides, positions relatives à l'origine de l'environnement).
| Manœuvre | Banques |
|---|---|
| Saisir | `jar_hand_anywhere`, `jar_hand_near_grasp` |
| Porter | `held_anywhere`, `held_in_jar`, `held_near_target` |
| Ranger | `held_anywhere`, `held_above_jar`, `held_partly_in_jar` |

### Réseau et logs
RSL-RL, acteur et critique MLP 512-256-128-64 ELU avec normalisation des observations, écart-type d'action
prédit (`HeteroscedasticGaussianDistribution`, log, initial 1, borné à [0,001 ; 2]), PPO (32 pas, 5 époques,
4 mini-lots, lr 1e-4 adaptatif, KL 0,01, clip 0,2, entropie 0,006, γ 0,99, λ 0,95). Expériences
`brush_grasp_so101`, `brush_carry_so101`, `brush_stow_so101` :
`./logs/rsl_rl/<expérience>/<horodatage>_<run_name>/model_<itération>.pt`. Métriques ajoutées :
`Metrics/maneuver/{distance, success, hold}` et `Metrics/bank/<banque>/success_rate` (100 derniers épisodes).

## `Leo-Paint-SO101` — v0 (brouillon)

Politique B : amener la toile de C_t à C_{t+1}, pinceau en main et chargé. Même scène que
`Leo-Brush-*-SO101`, plus la toile simulée.

### Toile
Image RGB posée sur la feuille blanche, en pixels de taille fixe. Un pas de contrôle dépose sous la
pointe une empreinte fonction de l'enfoncement des poils et de la charge, qui diminue d'autant.
Le dépôt est irréversible.

### Départ
Pinceau en prise standard (décalage de prise aléatoire), charge 1, couleur tirée, pointe au-dessus
de la feuille. C_t et C_{t+1} sont générés : C_{t+1} = C_t + 1 à 3 coups tirés (droites, courbes,
arcs), niveau réglé par le curriculum.

### Action
Déplacement relatif de la position de la pointe et de la direction du pinceau (IK différentielle sur les 5
articulations), mâchoire verrouillée fermée. Dimensions et échelles à fixer.

### Observations
| Groupe | Termes |
|---|---|
| `policy` | patch de la toile centré sur la zone à peindre : reste à faire (C_{t+1} − toile courante) et toile courante · pose de la pointe dans le repère de la toile · charge · dernière action |
| `proprio` | `joint_pos`, `joint_vel`, contact pointe/toile |

### Récompenses
| Terme | Rôle |
|---|---|
| `canvas_progress` | baisse de l'écart toile courante / C_{t+1} dans la zone à peindre |
| `off_target_paint` | pénalité de peinture déposée hors de la zone à peindre |
| `action_rate`, `joint_vel` | régularité du geste |

### Terminaisons
| Terme | Type |
|---|---|
| `time_out` | troncature |
| `canvas_reached` | succès : écart à C_{t+1} sous un seuil |
| `paint_exhausted` | fin neutre : charge épuisée, la main revient à l'orchestrateur |
| `brush_lost` | échec : pinceau lâché ou sorti de la prise |
