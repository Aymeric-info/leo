# Le monde simulé

Ce document décrit le monde commun aux politiques A (`POLICY_A.md`) et B (`POLICY_B.md`) : le bras
SO-101, ses repères, ses fréquences et sa commande, le pinceau et sa prise standard, la scène, la
physique et sa randomisation, la cinématique sans simulateur, et ce que tout cela coûte sur la
machine. Le monde vit dans le package `leo` (`isaaclab/src/leo/brush/scene.py` : dimensions, masses,
contacts, `BrushSceneCfg`) ; ce qui le règle côté tâche vit dans
`dali-rl/packages/isaacbrush/src/isaacbrush/` (chemins ci-dessous relatifs à ces deux racines). Les
interfaces figées sont dans `CONTRACTS.md`, les pathologies physiques déjà rencontrées dans la
section A de `.claude/skills/run-diagnosis/references/failure-modes.md`.

![Le SO-101 pinceau en main devant la feuille, le bocal et la touche de peinture](../media/policy_b/table.png)

## 1. Où vit quoi

| Fichier | Contenu |
|---|---|
| `leo/brush/scene.py`, `compound*.py` | constantes du monde, pinceau, props, `FRICTION_CONE`, `FRICTION_IMPRATIO`, `BrushSceneCfg` ; spawner `CompoundCfg` (plusieurs formes sous un corps rigide) |
| `tasks/so101/maneuver_env_cfg.py` | décimation, action, pince, profils de randomisation (`PLANT_DR`, `RMA_DR`), géométrie `GEOMETRY`, disposition `BANK_LAYOUT` |
| `dr/`, `cfg/dr/reference.yaml` | randomisation de domaine commune à A et B (`SIM2REAL.md`) |
| `tasks/so101/paint_env_cfg.py` | écarts de B : masse resserrée, touffe chargée, hauteur de feuille |
| `mdp/actions.py`, `mdp/events.py` | action cumulée `IncrementalJointPositionAction` ; `add_inertia`, `randomize_shape_friction`, `reset_table_layout` |
| `mdp/brush.py` | deux points du pinceau, centre des pads, prise standard, passage au repère base |
| `kinematics.py` | cinématique directe, jacobien, IK itérative et analytique, `reachable` |
| `leo/brush/canvas.py` | toile simulée hors MuJoCo, propre à B (`POLICY_B.md`) |

## 2. Repères

- **Environnement** : origine au sol sous la base du bras, x vers l'avant, z vers le haut ;
  environnements espacés de 2 m (`env_spacing`). **Table** : `TABLE_SIZE` 0,8 (x) × 1,5 (y) × 0,04 m,
  centrée en x = `TABLE_CENTER_X` 0,3 m, dessus à z = `TABLE_TOP_Z` 0,255 m.
- **Bras** : racine à z = `TABLE_TOP_Z + ARM_MOUNT_Z` = 0,22492 m, tourné de 90° autour de z
  (`rot = (0, 0, √½, √½)`, quaternions (x, y, z, w) d'Isaac Lab 3) : l'asset pointe vers −y à la pose
  nulle, le bras fait donc face à +x.
- **Repère base** : axes du monde, origine à la racine de l'articulation. Observations, cibles et
  cinématique y sont exprimées ; le bras ne tournant jamais, le passage est une soustraction
  (`BrushReader.to_base`, `mdp/brush.py`). Le dessus de la table y est à z = 0,03008 m.
- **Main** : corps `gripper` (`FIXED_JAW`, mâchoire fixe et dernier maillon) et `moving_jaw_so101_v1`
  (`MOVING_JAW`). Le repère du corps `gripper` simulé est le maillon URDF tourné de
  `GRIPPER_BODY_YAW` 0,0487 rad autour de z (`kinematics.py`).

## 3. Le SO-101

Asset `SO101_CFG` d'Isaac Lab : USD `so101_new_calib_SysID`, variante `physics` (identifiée sur le
servo Feetech STS3215, non validée sur le vrai bras). Un actionneur implicite unique
(`stiffness=None, damping=None`) : gains, frottement, armature, couple et vitesse maximaux sont ceux de
l'USD. Autocollisions désactivées. Butées douces : `soft_joint_pos_limit_factor` 0,98 autour du milieu.

| # | Articulation | Butées [rad] | Butées douces [rad] | `READY_JOINT_POS` [rad] |
|---|---|---|---|---|
| 0 | `shoulder_pan` | ±1,920 (±110°) | ±1,881 | 0 |
| 1 | `shoulder_lift` | ±1,745 (±100°) | ±1,710 | −0,8 |
| 2 | `elbow_flex` | ±1,690 (±96,8°) | ±1,656 | 1,1 |
| 3 | `wrist_flex` | ±1,658 (±95°) | ±1,625 | −0,3 |
| 4 | `wrist_roll` | −2,744 ; +2,841 | −2,688 ; +2,785 | −1,5 |
| 5 | `gripper` (mâchoire mobile) | −0,175 ; +1,745 | −0,155 ; +1,726 | 1,0 (ouverte) |

- L'ordre est celui de la chaîne (`ARM_JOINTS` puis `GRIPPER_JOINT`), donc de l'action et de
  `joint_pos`. Les butées de l'asset sont recopiées dans `LIMITS` (`tests/test_brush_maneuver.py`).
- Mâchoire (USD) : raideur 68,25 N·m/rad, amortissement 2,82, frottement 0,083 N·m, armature 0,078,
  couple maximal 3,35 N·m. Les gains des cinq articulations du bras ne sont lus que dans l'USD.
- Le bras atteint sa cible avec environ un pas de contrôle (100 ms) de retard et le coude s'affaisse
  d'environ 0,04 rad sous la gravité (failure-modes A8). `abnormal_robot`
  (`lift_mdp.abnormal_robot_state`) termine l'épisode au-delà de deux fois la vitesse limite.

## 4. Fréquences

| Grandeur | Valeur | Réglage |
|---|---|---|
| Pas physique | 1/120 s | `sim.dt` (`maneuver_env_cfg.py`), `PHYSICS_DT` (`paint_env_cfg.py`) |
| Sous-pas du solveur | 2, soit 1/240 s | `num_substeps` de `lift.PhysicsCfg` |
| Pas de contrôle | 0,1 s (10 Hz), décimation 12 | `CONTROL_DECIMATION` (`maneuver_env_cfg.py`) |
| Rendu | une image par pas de contrôle | `sim.render_interval = decimation` |
| Épisode | A : 16 s (160 pas) ; B : 20 s (200 pas) ; troncature non terminale | `EPISODE_LENGTH` de chaque fichier |

## 5. Action : position articulaire cumulée et pince

Dimension 6, la même pour A et B (`ManeuverActionsCfg`, reprise par `PaintEnvCfg`). Ce que chaque
politique fait de la pince (fin d'épisode sur ouverture, pénalités) est dans son document.

- **Bras (5)**, `IncrementalJointPositionAction` : q*ₜ₊₁ = clamp(q*ₜ + `ARM_ACTION_SCALE` · aₜ, butées
  douces), `ARM_ACTION_SCALE` 0,05 rad. La cible est cumulée : une action nulle la garde, comme un
  servo qui garde sa position but, et le PD rattrape l'affaissement. L'action relative d'Isaac Lab
  (cible = position mesurée + incrément) repartirait à chaque pas de la pose affaissée.
- Au reset, la cible repart de la position mesurée (`_restart`), sauf si la tâche la restaure
  (`restore`, départs de B) ; elle se lit par `.target`. Les actions ne sont pas bornées (ni `clip`,
  ni `clip_actions` côté agent) : une action de 1 avance la cible de 0,5 rad/s.
- **Pince (1)**, `BinaryJointPositionActionCfg` d'Isaac Lab, cible directe non cumulée : a < 0 →
  `GRIPPER_CLOSED` −0,10 rad, a ≥ 0 → `GRIPPER_OPEN` 1,0 rad (`maneuver_env_cfg.py`). La mâchoire
  touche le pinceau vers `GRIP_HOLD_ANGLE` 0,002 rad ; la consigne vise au-delà, et l'écart (≈ 0,1 rad
  × 68,25 N·m/rad) sature le couple de la mâchoire à 3,35 N·m : c'est ce qui serre (failure-modes A3).

## 6. Le pinceau et la prise standard

Un seul `RigidObject` (`object`), seul corps mobile hors du bras, fait de trois formes sous un même
corps (`BRUSH_SPAWN_CFG`, spawner `CompoundCfg`) :

| Partie | Forme de collision | Le long de l'axe, depuis le haut | Contact |
|---|---|---|---|
| Manche | capsule maillée en enveloppe convexe, rayon `BRUSH_RADIUS` 1 cm | 0 à 16,8 cm (`HANDLE_LENGTH`) | `BRUSH_CONTACT` |
| Virole | cylindre, `FERRULE_SIZE` 4 mm de rayon × 2,8 cm | 16,8 à 19,6 cm | `BRUSH_CONTACT` |
| Touffe | capsule primitive, `TUFT_SIZE` 3,5 mm de rayon, 2,4 cm | 19,6 à 22 cm (la pointe) | `TUFT_CONTACT` |

- **Deux points** sur l'axe (z du repère du pinceau, origine au milieu) : le haut (+z) et la pointe
  (−z), à `2 · BRUSH_HALF_LENGTH` = 22 cm (`GEOMETRY.brush_length`, `brush_points`). La rotation autour
  de l'axe n'est pas décrite.
- **Masse** : `BRUSH_MASS` = `WOOD_DENSITY` 600 kg/m³ × `BRUSH_VOLUME`, soit 31,7 g. Inertie tirée des
  formes (≈ 1,3e-4 kg·m² en travers, ≈ 2e-6 autour de l'axe), plus `BRUSH_ADDED_INERTIA` 3e-4 kg·m² sur
  les trois termes diagonaux, ajouté après la randomisation de masse (failure-modes A4, A5).
- **Touffe** en capsule (le solveur MuJoCo de Newton n'a pas de cône), sans matériau lié : rien ne
  prend le pas sur son `solref`.
- **Prise standard** (`GEOMETRY`) : pinceau en travers des mâchoires, serré dans leur poche, axe le
  long de y du corps `gripper` (`grasp_axis`, haut côté +y), passant par `grasp_point`
  (0 ; 0 ; −0,0915) m, le centre des pads, haut à `grasp_from_top` 3 cm des pads
  (`standard_grasp_points`). Pinceau vertical, l'approche est horizontale ; pads (3) et axe (2) fixent
  les cinq articulations. La main ouverte vient à `grasp_point` ; en se fermant, la mâchoire mobile
  décale le pinceau d'environ 3 mm dans la poche (failure-modes A12).
- **Pinceau tenu** : force normale au-delà de `hold_force` 0,1 N (`mdp/maneuver_cfg.py`) sur chacun des
  capteurs `fixed_jaw_object_s` et `moving_jaw_object_s`, filtrés sur le pinceau ; ils lisent l'état
  d'avant au premier pas après un reset, d'où `hold_grace_steps` 2 (failure-modes A9). Le vrai SO-101
  n'a pas ces capteurs (`CONTRACTS.md`, *Hiérarchie de contrôle*).

## 7. La scène

`BrushSceneCfg` : robot, pinceau, table, feuille, palette, bocal, les deux capteurs des mâchoires, un
sol (`collision_group` −1) et un dôme lumineux. Table, feuille, palette et bocal sont cinématiques
(`STATIC`) : posés sur la table, ils ne bougent ni ne s'enfoncent.

| Objet | Dimensions (`scene.py`) | Placement (repère env) |
|---|---|---|
| Feuille A4 | `SHEET_SIZE` 0,21 (x) × 0,297 (y) × 0,002 m | centre x ∈ `SHEET_X_RANGE` [0,26 ; 0,30] m, décalé en y de `SHEET_SHIFT_RANGE` 0 à 3 cm à l'opposé de la palette |
| Palette | planche `PALETTE_SIZE` 12 × 9 × 0,8 cm ; touche noire `PAINT_SIZE` 1,2 cm de rayon × 3 mm au centre (`PAINT_POS`), sans collision | côté +y ou −y de la feuille (50/50), bord intérieur à `PROP_GAP_RANGE` 3 à 5 cm du bord de la feuille |
| Bocal | 8 pans (`JAR_SIDES`), apothème intérieur `JAR_INNER_RADIUS` 3 cm ; `JAR_WALL` : paroi 5 mm, hauteur 10 cm, fond 8 mm ; cercle circonscrit `JAR_RADIUS` 3,79 cm | même côté et même bord intérieur que la palette |

- Palette et bocal se partagent la bande x ∈ `PROP_X_RANGE` [0,08 ; 0,34] m, dans un ordre tiré au
  hasard, à 3 cm au moins l'un de l'autre. La touche n'a pas de collision : la pointe appuie sur le
  bois, et l'enfoncement se mesure sous le dessus de la planche (`GEOMETRY.paint_pos`, z = 8 mm).
- **Pinceau dans le bocal** : dressé au-dessus du centre du bocal, bas à 2,5 cm au-dessus de la table
  (`BRUSH_IN_JAR_Z`), incliné de `BRUSH_IN_JAR_TILT_RANGE` 0,02 à 0,1 rad vers un cap aléatoire autour
  du centre de son bout arrondi, puis lâché : il se pose au fond contre la paroi (failure-modes A11).
- La disposition (`reset_table_layout`, `BANK_LAYOUT`) est tirée à l'enregistrement des banques de A
  et de la bibliothèque de B ; un reset restaure l'état enregistré, props compris.

## 8. Physique

**Solveur.** Newton / MuJoCo-Warp, preset `newton_mjwarp` de `lift.PhysicsCfg` : solveur `newton`,
intégrateur `implicitfast`, 100 itérations (50 de recherche linéaire), `njmax` 300, `nconmax` 200,
contacts du pipeline de Newton (`use_mujoco_contacts=False`), 2 sous-pas. Chaque tâche y impose
`cone` = `FRICTION_CONE` `"elliptic"` et `impratio` = `FRICTION_IMPRATIO` 10 pour tous les contacts
(failure-modes A1). Les presets PhysX de Lift ne sont pas utilisés.

| Contact | `condim` | `solref` ; `solimp` | `priority` | Effet |
|---|---|---|---|---|
| Manche, virole (`BRUSH_CONTACT`) | 4 | défaut | 0 | frottement tangentiel et de torsion (`mu_torsional` par défaut de Newton, 0,005 m) : le manche ne tourne pas entre les mâchoires (failure-modes A2) |
| Touffe (`TUFT_CONTACT`) | 4 | (0,04 s ; 1) ; (0,5 ; 0,95 ; 4 mm ; 0,5 ; 2) | 1 | contact souple, ses paramètres s'imposent à la surface touchée |

Le contact de MuJoCo est en accélération : posé sur sa touffe, le pinceau s'enfonce d'environ 2,5 mm
quelle que soit sa masse, mais sous appui la raideur suit la masse et un pinceau léger s'enfonce
davantage (failure-modes A6). La touffe, rigide, ne plie pas ; elle adhère à la feuille et peut faire
pivoter le pinceau dans la prise lors d'un long contact (failure-modes A7).

**Randomisation physique** (au démarrage sauf mention), par le randomiseur de domaine commun
(`isaacbrush/dr/`, profil `cfg/dr/reference.yaml`, [`SIM2REAL.md`](SIM2REAL.md)) ; tâches sans suffixe :

| Grandeur | A (`PLANT_DR`) | B (`PAINT_DR`) |
|---|---|---|
| Frottement μ de chaque forme du robot | U[0,5 ; 1] | idem |
| Frottement μ de chaque forme du pinceau | U[0,5 ; 1] | idem, puis touffe (`TUFT_SHAPE` 0) U[0,2 ; 0,4] (`state.tuft`) |
| Restitution | 0 | 0 |
| Masse du pinceau | × U[0,2 ; 2,5], 6 à 79 g | × U[0,5 ; 1,5] (`BRUSH_MASS_SCALE`), 16 à 48 g |
| Inertie ajoutée | `add_inertia`, `BRUSH_ADDED_INERTIA`, après la masse | idem |
| Hauteur de la surface de la feuille | — | ±1 mm par épisode (`SHEET_SHIFT`) |

- Sous Newton, un seul μ par forme, tiré en continu (`dynamic_friction_range`, `num_buckets` ignorés).
  `randomize_rigid_body_mass` remet l'inertie à l'échelle (`recompute_inertia`), d'où `add_inertia`
  après lui (A5) ; `randomize_shape_friction` ne compte que les formes de collision (A10).
- Les tâches sans suffixe ne randomisent ni gains, frottements et armatures des servos, ni retard
  d'action, ni bruit d'observation, ni géométrie du pinceau et des props. Leurs variantes `-RMA`
  ajoutent servos, retard et zéro des codeurs, bruit des capteurs articulaires et caméra
  ([`SIM2REAL.md`](SIM2REAL.md)).

## 9. Cinématique sans simulateur

`kinematics.py` : PyTorch pur, par lots, repère base. La chaîne enchaîne les origines URDF des cinq
articulations (`JOINT_ORIGINS`, depuis `BASE_LINK_IN_BASE`) puis `GRIPPER_BODY_YAW`, et colle à la
simulation à 0,06 mm près en position. Point et axe visés sont ceux de la prise standard.

| Fonction | Ce qu'elle fait | Utilisée par |
|---|---|---|
| `joint_frames`, `forward_kinematics` | repères des articulations ; point de prise, axe et rotation de la main | `mdp/paint_model.py` (pads, écart à la prise) |
| `jacobian` | point (3 lignes) et vecteur d'axe (3 lignes) par articulation, (N, 6, 5) | peintre scripté `banks/painter.py` |
| `inverse_kinematics` | moindres carrés amortis : 200 itérations, amortissement 0,05, pas ≤ 0,2 rad, bornée aux butées | placement des banques (`banks/samplers.py`, `ik_margin` 0,05 rad) |
| `analytic_inverse_kinematics` | forme close : le pan place le plan du bras, l'axe fixe roulis et inclinaison de la main, reste un bras plan à deux segments ; 4 branches (2 sens de roulis × 2 coudes) ; géométrie lue sur la pose zéro, `ValueError` si le bras n'est pas plan ; bras repassant au-dessus de sa base exclu | `reachable` |
| `reachable` | une branche au moins dans les butées, à `margin` près | cibles de *porter* (`grasp_reachable`, `carry_limit_margin` 0,05 rad), fenêtres de B (`banks/painter.py`) |

Face à l'IK itérative (8 192 cibles), `reachable` n'accepte aucune cible à tort et en refuse 1,5 % que
l'itérative accepte (failure-modes C8). CPU : ≈ 20 ms pour 65 536 candidats (4 096 env × 16), contre
≈ 0,26 s pour 30 itérations d'IK itérative sur 4 096 cibles.

**Portée** (`reachable`, butées douces, marge 0,05 rad, prise standard, pinceau de 22 cm) : distance
horizontale de la pointe à la racine, vers l'avant (+x). Côté −y, les plages descendent d'environ
4 cm (le plan du bras est décalé de l'axe du pan).

| Pointe | Pinceau vertical | Axe à 7,8° au plus (`max_lean` 3 cm de *porter*) |
|---|---|---|
| 5 mm au-dessus de la table | 0,21 à 0,44 m | 0,17 à 0,48 m |
| 15 cm au-dessus de la table | 0,12 à 0,32 m | — |

Le centre des pads s'éloigne au plus d'environ 0,46 m de la racine à l'horizontale. Sur la feuille,
pointe à 5 mm et axe à 7,8° au plus, tout est atteint quand son centre est à x = 0,30 m ; à x = 0,26 m,
la bande la plus proche de la base (x < 0,17 m, environ 4 % de la feuille) ne l'est pas. Axe jusqu'à
20° : toute la feuille ; pinceau strictement vertical : 82 à 96 % des points.

## 10. Budgets machine

RTX 5070, 12 Go (sous le minimum d'Isaac Sim). Environnements par défaut : 1 024 (experts de A, B),
4 096 (`Leo-Brush-SO101`), 16 en lecture (`play_mode`).

| Poste | Valeur | Référence |
|---|---|---|
| Affichage et bureau, avant tout lancement | ≈ 2 Go | failure-modes F2 |
| A : trois experts de 1 024 environnements en parallèle | 4,8 Go au total | failure-modes F1 |
| B : 1 024 environnements, entraînement | ≈ 7,5 Go (9,1 à 9,7 Go en pointe, affichage compris) | failure-modes F2 |
| Simulations simultanées | trois tiennent, cinq ont fait tomber le GPU | failure-modes F1 |
| Débit de A à 1 024 environnements | ≈ 17 000 pas/s (expert *porter*), ≈ 11 700 pas/s (`Leo-Brush-SO101`) | — |
| Démarrage | premier lancement : compilation des shaders et kernels Warp, plusieurs minutes ; ensuite ≈ 1 min jusqu'au premier pas ; B ajoute ≈ 5 min de préchauffage de son modèle du monde | failure-modes F3 |
