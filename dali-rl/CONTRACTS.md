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
| Politique A — manipulation (`Leo-Brush-Franka`) | RL | mission + cible | pinceau dans l'état demandé |
| Politique B — dessin (`Leo-Paint-Franka`) | RL | (C_t, C_{t+1}) | toile amenée de C_t à C_{t+1} |

- **Haut niveau.** Découpe I* en une suite de toiles C_1 … C_T. Chaque étape C_t → C_{t+1} est une
  *projection* sur ce que B sait faire : une seule couleur, une zone locale, quelques coups de
  pinceau (typiquement 1 à 3, pas forcément rectilignes). Il ne commande jamais le robot.
- **Orchestrateur.** Seul à décider de l'enchaînement : saisir le pinceau, changer de couleur
  (essuyer puis tremper), retremper quand la charge est jugée insuffisante, rendre la main à B.
  Ses décisions s'appuient sur un contrôle visuel (`rembrandt-vision`), pas sur les politiques RL.
- **A et B ne se connaissent pas.** Leur seul point commun est la *prise standard* : A la produit
  (mission `saisir`), B la suppose (à une tolérance près, randomisée à l'entraînement).

## `Leo-Brush-Franka` — v0

Prendre le pinceau, appuyé dans son bocal ou couché sur la table, et l'amener à une position cible
au-dessus de la palette.
Code : `isaaclab/src/leo/tasks/brush/config/franka/`. Hérite de la tâche Lift Franka d'Isaac Lab
(`isaaclab_tasks.core.lift.config.franka.franka_env_cfg.FrankaLiftEnvCfg`) : les termes non
listés comme modifiés sont ceux de cette tâche. Choix et chiffres : `docs/brush_v0.md`.

### Fréquences
| Grandeur | Valeur |
|---|---|
| Pas physique | 1/120 s (moteur Newton / MuJoCo-Warp) |
| Pas de contrôle | 1/30 s (décimation 4) |
| Durée d'épisode | 12 s (360 pas de contrôle) |

### Repères
- Environnement : origine au pied du robot, z vers le haut. Table de 0,8 × 1,5 m, dessus à z = 0,255 m.
- Base du robot : tournée de 180° autour de z, donc x_base = −x_env et y_base = −y_env.

### Scène
Objets statiques (cinématiques) posés sur la table. Leur disposition est tirée avec l'état de départ
et stockée dans la banque de resets (voir *Resets*). **Ajoutés par rapport à Lift.**

| Objet | Dimensions | Placement (repère env) |
|---|---|---|
| Feuille blanche | 0,5 × 0,7 m, 2 mm d'épaisseur | centre x ∈ [−0,62 ; −0,48] m, décalée de 0 à 0,12 m en y à l'opposé de la palette |
| Palette en bois | 16 × 12 cm, 8 mm, trois touches de peinture (rouge, jaune, bleu) | à gauche ou à droite de la feuille (tirage 50/50), 3 à 5 cm après son bord |
| Bocal | 8 pans, 7,6 cm de diamètre, 10 cm de haut | du même côté que la palette, devant ou derrière elle en x |

Palette et bocal partagent la bande x ∈ [−0,66 ; −0,24] m, dans un ordre tiré au hasard, à au moins
3 cm l'un de l'autre. Le pinceau est une capsule de 1 cm de rayon et 22 cm de long, axe = z de son repère.

### Physique
| Grandeur | Valeur |
|---|---|
| Masse du pinceau | densité du bois 600 kg/m³ × volume de la capsule, soit 40 g ; randomisée ×0,2 à ×2,5 par Lift (8 à 100 g). **Modifié** (Lift : 0,2 kg) |
| Contacts du pinceau | frottement tangentiel et de torsion (MuJoCo `condim` 4, coefficient de torsion par défaut de Newton, 0,005 m). **Ajouté** |
| Frottement du solveur MuJoCo-Warp | cône elliptique, `impratio` 10, pour tous les contacts. **Modifié** (Lift : cône pyramidal, `impratio` 1) |

### Action (dim 9)
Cibles de position articulaire **relatives** pour toutes les articulations du Franka (7 du bras +
2 des doigts), dans l'ordre de l'articulation, multipliées par 0,1 rad (ou m pour les doigts).

### Observations
Trois groupes, chacun avec un historique de 5 pas concaténé. L'acteur et le critique voient les trois.

| Groupe | Dim | Termes (dim par pas) |
|---|---|---|
| `policy` | 100 | `object_quat_b` (4) orientation du pinceau dans le repère base · `target_object_pose_b` (7) cible · `actions` (9) dernière action |
| `proprio` | 190 | `joint_pos` (9) · `joint_vel` (9) · `hand_tips_state_b` (14) pose des deux doigts · `contact` (6) forces de contact doigts/pinceau |
| `perception` | 960 | `object_point_cloud` (192) 64 points de la surface du pinceau, repère base |

### Commande
`object_pose` : position cible du centre du pinceau dans le repère base, tirée uniformément toutes
les 4 à 6 s dans une boîte qui suit la palette : ±5 cm en x et y autour de son centre, 0,2 à 0,4 m
au-dessus de la table. Position seule : l'orientation n'est pas suivie. **Modifié par rapport à Lift
(boîte relative à la palette au lieu d'une boîte fixe).**

### Récompenses
| Terme | Poids | Rôle |
|---|---|---|
| `action_l2` | −0,01 | pénalité sur l'amplitude de l'action |
| `fingers_to_object` | 0,05 | rapprochement doigts → pinceau |
| `position_tracking` | 5,0 | progrès vers la cible (payé une seule fois par gain) |
| `success` | 10 | pinceau tenu et à la cible |
| `early_termination` | −50 | fin d'épisode sur état anormal du robot |
| `action_rate` | −1e-4 → −0,1 | pénalité de variation d'action (poids augmenté par le curriculum) |
| `joint_vel` | −1e-4 → −0,1 | pénalité de vitesse articulaire (idem) |
| `good_finger_contact` | 0,75 | les deux doigts touchent le pinceau |
| `contact_count` | 0,1 | nombre de doigts en contact |

### Terminaisons
| Terme | Type |
|---|---|
| `time_out` | troncature (12 s) |
| `object_out_of_bound` | échec : pinceau hors de x ∈ [−1,5 ; 0,5], y ∈ [−2 ; 2], z ∈ [z_min ; 2] m (repère env), z_min réglé par le curriculum (0,27 m au départ, **modifié**) |
| `abnormal_robot` | échec : vitesses articulaires au-delà de la limite du solveur |

### Resets
Deux départs possibles pour le pinceau. **Remplace le tirage d'objet et les pré-prises de Lift.**
1. **Dans le bocal** : bas du manche 2,5 cm au-dessus de la table, au-dessus du centre du bocal,
   manche incliné de 0,02 à 0,1 rad vers un cap aléatoire ; la gravité le fait tomber au fond et
   s'appuyer contre le bord. C'est le départ stocké dans la banque d'états valides de Lift, avec la
   disposition de la scène et la pose du robot (pas d'interpénétration robot/pinceau, robot à 1 cm
   au moins du bocal, robot et pinceau à 2 cm au moins au-dessus de la table).
2. **Couché sur la table** : après la restauration de la banque, une part des environnements
   (`lay_brush_down`, réglée par le curriculum) sort le pinceau du bocal et le pose à plat, cap
   aléatoire, centre dans x ∈ [−0,6 ; −0,35], y ∈ [−0,12 ; 0,12], z = 0,29 m (repère env). Le robot
   des états de la banque reste à 2 cm au moins au-dessus de cette zone.

### Curriculum
Difficulté adaptative par environnement (`adr`, 0 → 10, promue sur succès). Interpolés avec la
difficulté moyenne :
| Grandeur | Difficulté 0 | Difficulté 10 |
|---|---|---|
| Gravité | 0 (le pinceau flotte) | −9,81 m/s² |
| Part des départs couchés | 0 (tous dans le bocal) | 0,5 |
| `object_out_of_bound` z_min | 0,27 m (pinceau poussé contre la table = échec) | 0 m |
| Bruit d'observation | nul | ±0,1 rad position, ±0,2 rad/s vitesse, ±1 cm doigts et nuage, ±0,03 quaternion |
| Poids `action_rate`, `joint_vel` | −1e-4 | −0,1 |

### Checkpoints et logs
RSL-RL, expérience `brush_franka` : `./logs/rsl_rl/brush_franka/<horodatage>_<run_name>/model_<itération>.pt`
plus les événements TensorBoard, relatif au dossier de lancement (un dossier de `dali-rl/outputs/`).

## `Leo-Brush-Franka` — v1 (brouillon)

Politique A : une seule politique de manipulation du pinceau, multi-missions. **Changement majeur
par rapport à la v0 : la commande `object_pose` est remplacée par la commande `mission`.** Scène,
fréquences, repères et action inchangés par rapport à la v0.

### Missions
| Mission | Cible (repère base) | Succès |
|---|---|---|
| `saisir` | aucune (zéros) | pinceau tenu en prise standard, soulevé au-dessus de la table |
| `porter` | position du centre du pinceau | pinceau tenu, à la cible (la v0) |
| `tremper` | centre de la touche de couleur choisie | pointe en contact avec la touche, puis relevée |
| `essuyer` | point du bord du bocal | pointe frottée contre le bord, puis relevée |
| `reposer` | centre du bocal | pinceau debout dans le bocal, doigts ouverts |

La couleur n'est pas vue par A : l'orchestrateur la traduit en position de touche.

### Commande
`mission` (dim 8) : one-hot de la mission (5) · position cible (3). À l'entraînement, une mission
est tirée au reset puis, à chaque succès, remplacée par une mission pouvant la suivre
(ex. `saisir` → `porter` | `tremper`), pour que A apprenne à démarrer depuis l'état laissé par la
précédente.

### Observations
Celles de la v0, avec `mission` (8) à la place de `target_object_pose_b` (7) dans le groupe `policy`.

### Récompenses
Termes de la v0, plus un terme de succès et un terme de progrès par mission, multipliés par le
masque de la mission active. Le curriculum pondère aussi le tirage des missions.

### État de peinture du pinceau
Grandeur de la scène partagée avec `Leo-Paint-Franka` : charge ∈ [0 ; 1] et couleur (one-hot 3).
`tremper` met la charge à 1 et la couleur à celle de la touche ; `essuyer` ramène la charge vers 0.
A ne l'observe pas.

## `Leo-Paint-Franka` — v0 (brouillon)

Politique B : amener la toile de C_t à C_{t+1}, pinceau en main et chargé. Même scène que
`Leo-Brush-Franka`, plus la toile simulée.

### Toile
Image RGB posée sur la feuille blanche, en pixels de taille fixe. Un pas de contrôle dépose sous la
pointe une empreinte fonction de l'enfoncement des poils et de la charge, qui diminue d'autant.
Le dépôt est irréversible.

### Départ
Pinceau en prise standard (décalage de prise aléatoire), charge 1, couleur tirée, pointe au-dessus
de la feuille. C_t et C_{t+1} sont générés : C_{t+1} = C_t + 1 à 3 coups tirés (droites, courbes,
arcs), niveau réglé par le curriculum.

### Action
Déplacement relatif de la pose de la pointe (espace opérationnel, IK différentielle), doigts
verrouillés fermés. Dimensions et échelles à fixer.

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
