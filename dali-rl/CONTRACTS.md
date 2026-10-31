# CONTRACTS — interfaces figées

Toute modification d'une ligne ci-dessous est un changement majeur : on incrémente la version de la
tâche concernée et on note le changement ici.

## `Leo-Brush-Franka` — v0

Saisir le pinceau et l'amener à une position cible au-dessus de la palette ; le curriculum mène
jusqu'au ramassage du pinceau tombé sur la table.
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
les 4 à 6 s dans x ∈ [0,45 ; 0,65], y ∈ [0,25 ; 0,45], z ∈ [0,45 ; 0,65] m (boîte au-dessus de la
palette). Position seule : l'orientation n'est pas suivie. **Modifié par rapport à Lift.**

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
| `object_out_of_bound` | échec : pinceau hors de x ∈ [−1,5 ; 0,5], y ∈ [−2 ; 2], z ∈ [z_min ; 2] m (repère env), z_min réglé par le curriculum |
| `abnormal_robot` | échec : vitesses articulaires au-delà de la limite du solveur |

### Resets
Banque d'états valides (pas d'interpénétration robot/pinceau, robot et pinceau au-dessus de la table
**et de la palette**). Le pinceau apparaît entre 0,35 et 0,75 m de haut, orientation aléatoire ;
75 % des tirages partent plutôt d'une pré-prise alignée (pinceau entre les doigts, ouverture
0,011 m). **Palette ajoutée aux obstacles par rapport à Lift.**

### Curriculum
Difficulté adaptative par environnement (`adr`, 0 → 10, promue sur succès). Interpolés avec la
difficulté moyenne :
| Grandeur | Difficulté 0 | Difficulté 10 |
|---|---|---|
| Gravité | 0 (le pinceau flotte) | −9,81 m/s² (le pinceau tombe sur la table) |
| `object_out_of_bound` z_min | 0,3 m (toucher la table = échec) | 0 m (ramasser sur la table) |
| Bruit d'observation | nul | ±0,1 rad position, ±0,2 rad/s vitesse, ±1 cm doigts et nuage, ±0,03 quaternion |
| Poids `action_rate`, `joint_vel` | −1e-4 | −0,1 |

### Checkpoints et logs
RSL-RL, expérience `brush_franka` : `./logs/rsl_rl/brush_franka/<horodatage>_<run_name>/model_<itération>.pt`
plus les événements TensorBoard, relatif au dossier de lancement (un dossier de `dali-rl/outputs/`).
