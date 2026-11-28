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
| Politique A — manipulation (`Leo-Brush-SO101` ; un expert par manœuvre : `Leo-Brush-{Grasp,Carry,Stow}-SO101` ; évaluée en chaîne par `Leo-Brush-Mission-SO101`) | RL | manœuvre + cible du haut et de la pointe du pinceau | pinceau dans l'état demandé |
| Politique B — dessin (`Leo-Paint-SO101`) | RL | (C_t, C_{t+1}) | toile amenée de C_t à C_{t+1} |

- **Haut niveau.** Découpe I* en une suite de toiles C_1 … C_T. Chaque étape C_t → C_{t+1} est une
  *projection* sur ce que B sait faire : une seule couleur, une zone locale, quelques coups de
  pinceau (typiquement 1 à 3, pas forcément rectilignes). Il ne commande jamais le robot.
- **Orchestrateur.** Seul à décider de l'enchaînement : saisir le pinceau, changer de couleur
  (essuyer puis tremper), retremper quand la charge est jugée insuffisante, rendre la main à B.
  Ses décisions s'appuient sur un contrôle visuel (`rembrandt-vision`), pas sur les politiques RL.
- **A et B ne se connaissent pas.** Leur seul point commun est la *prise standard* : A la produit
  (mission `saisir`), B la suppose (à une tolérance près, randomisée à l'entraînement).

## Origine des observations

Sur le vrai bras, la majorité des observations des politiques viendra de la vision par ordinateur
(`rembrandt-vision`), pas de capteurs. Le SO-101 n'a ni capteur de force ni capteur de contact.

| Source | Grandeurs |
|---|---|
| Vision | pose du pinceau (haut et pointe), bocal, feuille, palette, toile, et tout ce qui s'en déduit (écarts à la cible, pinceau tenu ou non, charge de peinture) |
| Servos | positions articulaires, et par cinématique directe la position et la vitesse de la main |

- Le groupe d'observations de l'acteur ne contient que des grandeurs que la vision ou les servos fournissent.
  Contacts, forces, masses, frottements et vitesses du pinceau ne vont qu'au critique.
- Une grandeur venant de la vision est entachée d'erreur, de retard et de pertes (pinceau caché par la pince) :
  ces défauts seront modélisés à l'entraînement avant le transfert (chiffres à fixer).
- Écart connu : `brush_hold` (acteur, politique A) est calculé dans la simulation à partir des capteurs de contact
  des mâchoires. Il sera remplacé par une grandeur que la vision fournit.

## Répartition du code

| Où | Contenu | Interface |
|---|---|---|
| `isaaclab/` (package `leo`) | Monde simulé seulement : scène `leo.brush.scene.BrushSceneCfg` (SO-101 sur une table, pinceau, feuille, palette, bocal, capteurs de contact des mâchoires), dimensions et masses des objets, modèle de contact du solveur (`FRICTION_CONE`, `FRICTION_IMPRATIO`), toile simulée `leo.brush.canvas` (dépôt de peinture, PyTorch pur). Aucune tâche, aucun terme MDP. | constantes et `BrushSceneCfg` de `leo.brush.scene`, fonctions de `leo.brush.canvas` |
| `dali-rl/packages/isaacbrush` | Tâches : enregistrement gym (point d'entrée `isaaclab.tasks`), commandes, observations, actions, récompenses, terminaisons, événements, banques de départ. Importe `leo`, jamais l'inverse. | identifiants `Leo-Brush-*` |
| `dali-rl/packages/dali` | Configurations de l'agent (runner RSL-RL : réseau, PPO) ; runner d'imagination de la politique B (modèle du monde, acteur-critique à gradient analytique). | nommées par chaîne (`dali.rsl_rl_ppo_cfg:<Classe>`, `dali.paint_cfg:<Classe>`) dans l'enregistrement des tâches, chargées par Isaac Lab ; aucun import entre `dali` et `isaacbrush` : le runner d'imagination reçoit le modèle de la mission par l'environnement (attribut `model` d'un terme de commande) |

## Politique A — v2.2 : `Leo-Brush-SO101`, et les experts `Leo-Brush-Grasp-SO101`, `Leo-Brush-Carry-SO101`, `Leo-Brush-Stow-SO101`

Une politique pour les trois manœuvres (saisir, porter, ranger) : `Leo-Brush-SO101`. Une tâche réduite à une
manœuvre entraîne un expert, par le même code. Toutes partagent scène, action, observations et récompenses ; les
manœuvres ne diffèrent que par la cible et les banques de départ. Code (dans `dali-rl/packages/isaacbrush/src/isaacbrush/`) :
`tasks/so101/maneuver_env_cfg.py`, termes dans `mdp/`, banques dans `banks/` ; agent dans
`dali-rl/packages/dali/src/dali/rsl_rl_ppo_cfg.py`. Choix et chiffres : `docs/so101.md` (le Franka et ses
chiffres : `docs/policy_a_v0.md`). Part de `ManagerBasedRLEnvCfg` : rien n'est hérité de Lift hormis la
configuration de physique (`lift.PhysicsCfg`) et la terminaison `abnormal_robot_state`.

**v1 (SO-101)** remplace la v0 (Franka). Changent : le bras, l'action (7 → 6), les observations (30 → 28 pour
l'acteur, 40 → 38 pour le critique), les repères, les dimensions du monde, la prise standard, la portée des
cibles *porter*, les noms des tâches et des expériences. La tâche `Leo-Brush-Franka` v0 est supprimée.

**v1.1** (03/11/2026) : la consigne de fermeture de la pince passe de 0 à −0,10 rad, au-delà du pinceau, pour
que la mâchoire mobile le serre au lieu de s'arrêter à son contact. Changent : la ligne `gripper` de l'action, la
prise standard (pinceau serré) et les banques de départ, ré-enregistrées. Observations, récompenses, cibles,
succès et réseau sont inchangés.

**v1.2** (03/11/2026) : dans *porter* et *ranger*, lâcher le pinceau avant que le lâcher soit demandé (h = 1) met
fin à l'épisode (`brush_dropped`) avec la pénalité `dropped`. *Saisir* est inchangé. Observations, action, cibles,
succès, banques et réseau sont inchangés.

**v1.3** (04/11/2026) : *ranger* perd sa banque `held_anywhere` et ne part plus que d'un pinceau dans le bocal ou
au-dessus ; amener le pinceau au-dessus du bocal revient à *porter*, comme *saisir* ne part que d'une main proche
du bocal. Dans *porter* et *ranger*, commander l'ouverture de la pince alors que h = 1 met fin à l'épisode dès le
premier pas (`brush_dropped`) : le délai de 2 pas ne vaut plus que pour un pinceau qui glisse de la pince fermée.
Nouveau terme `release` : un bonus unique quand la pince s'ouvre alors que la pointe est à moins de 2 cm de sa cible
de *ranger*. Observations, action, cibles, succès et réseau sont inchangés.

**v1.4** (13/11/2026) : mesures et raisons dans `docs/so101.md` (*v1.4*).
- *Porter* déplace aussi la main vide : une part des épisodes part de la banque `jar_hand_anywhere` (pinceau dans le
  bocal, main n'importe où) et ce sont alors les deux points d'un pinceau que la main tiendrait en prise standard qui
  vont à la cible. `brush_hold` dit à la politique lequel des deux cas elle joue.
- Les cibles de *porter* sont tirées parmi les poses que le bras atteint (cinématique inverse analytique, butées
  comprises) : le test de distance à l'épaule est supprimé. Un épisode de *porter* a deux cibles, la seconde tirée
  quand la première est atteinte.
- *Ranger* : la consigne h et la demande de lâcher sont celles de l'état sur lequel l'action a été choisie, et non
  plus de l'état après le pas de physique. Le bonus `release` n'est versé qu'une fois par épisode (il l'était à chaque
  réouverture de la pince), il décroît avec la vitesse à laquelle le pinceau lâché arrive au fond, et le succès exige
  un lâcher doux. La cible de la pointe descend de 1 cm à 3 mm du fond, le rayon de
  succès du haut passe de 6 à 8 cm.
- Nouveau terme `gripper_switch` : pénalité à chaque bascule de la commande de pince.
- `brush_hold` vaut, pendant les 2 premiers pas d'un épisode, l'état du départ (tenu ou non) au lieu de la lecture
  des capteurs de contact, en retard d'un pas après un reset.
- Arrêt anticipé à 0,95 (au-dessus du critère de passage) ; l'évaluation ajoute `final_success_rate` et
  `dropped_rate`, et `abnormal_rate` ne compte plus les pinceaux lâchés.
- Dimensions des observations, action, réseau : inchangés. Les checkpoints de *porter* et de *ranger* antérieurs ne
  répondent plus à ce contrat.

**v1.5** (14/11/2026) : le pinceau a une pointe, *porter* trempe. Raisons et chiffres dans `docs/so101.md` (*v1.5*).
- Pinceau en trois parties sous un même corps rigide : manche, virole, touffe à contact souple. La distance du haut à
  la pointe reste 22 cm, la prise standard est inchangée ; la masse passe de 40 à 32 g.
- Palette : une seule touche de peinture, noire, au centre.
- *Tremper* n'est pas une manœuvre de plus : c'est un épisode de *porter* parti de la banque `held_above_paint`, dont
  la première cible est dans la peinture et la seconde au-dessus.
- Le succès avec h = 1 exige un pinceau resté près de la prise standard (`grasp_tolerance`).
- Inertie ajoutée au pinceau : 3e-4 kg·m² sur chaque terme diagonal (au lieu de 0,01), appliquée après la
  randomisation de masse, qui ne la met plus à l'échelle.
- Dimensions des observations, action, réseau, récompenses : inchangés. Toutes les banques sont à ré-enregistrer et
  aucun checkpoint antérieur ne répond à ce contrat.

**v1.6** (14/11/2026) : bras lent, épisodes courts. Mesures dans `docs/so101.md` (*v1.6*).
- Nouveau terme `joint_overspeed` : pénalité de la vitesse de chaque articulation du bras au-delà de 0,5 rad/s.
- Durée d'épisode : 16 → 10 s.
- `jar_hand_anywhere` part pince fermée une fois sur deux (toujours ouverte avant), comme `jar_hand_near_grasp`.
- Dimensions des observations, action, réseau : inchangées. Les checkpoints v1.5 ne répondent plus à ce contrat.

**v2** (14/11/2026) : une politique pour toutes les manœuvres, entraînée par DRATS. Raisons et chiffres dans
`docs/drats.md`.
- Nouvelle tâche `Leo-Brush-SO101` : chaque épisode joue une manœuvre, tirée avec sa banque de départ ; la manœuvre
  est tirée par DRATS (*Tirage des manœuvres*), la banque par le curriculum de cette manœuvre. 4 096 environnements.
- Les trois tâches de la v1 restent, chacune réduite à sa manœuvre : ce sont les experts, par le même code.
- Le one-hot `maneuver`, la cible, le rayon de succès, h, le lâcher demandé, `brush_dropped` et le lâcher doux du succès
  valent par environnement, selon la manœuvre qu'il joue.
- Observations, récompenses et durée d'épisode de la v1.5 : `joint_overspeed` est retiré et l'épisode revient de 10 à
  16 s (v1.6 annulée) ; les observations `target_gap` et `last_action`, ajoutées un temps en v2, sont retirées
  (`docs/drats.md`, *Experts v2*). Acteur 28, critique 38.
- Banques nommées `<manœuvre>/<banque>` dans les logs, l'évaluation et les options des scripts ; un niveau de
  curriculum par manœuvre.
- Agent de `Leo-Brush-SO101` : avantages normalisés par manœuvre (`TaskBalancedPPO` d'Isaac Lab), expérience
  `brush_so101`. Les experts gardent PPO.
- Cibles de *porter* : le haut est à 3 cm au plus de la verticale de la pointe (au lieu de 30° et 0,35 rad).
- `reach` : échelle de 1 à 4 cm, la tolérance du succès (`grasp_tolerance`) : fermée sur le pinceau debout dans le
  bocal, la pince l'écarte de 1 à 2 cm de la prise standard, et le bonus de tenue ne payait plus (`docs/drats.md`).
- Main vide : rayon de succès de la pointe à 3 cm (`free_hand_tip_radius`), celui du haut reste 1,5 cm ; la pointe
  d'un pinceau virtuel à 19 cm des pads ne demande qu'un axe à peu près juste.
- Aucun checkpoint antérieur ne répond à ce contrat (dimension d'entrée).

**v2.1** (17/11/2026) : trois corrections, mesures dans `docs/objectives/bilan_politique_a.md` (*0 bis*).
- *Ranger* réussit dès que la pointe est au fond du bocal (dans le bocal, 1 cm au plus au-dessus du fond,
  `stow_floor_height`), pinceau tenu ou lâché : plus de rayon du haut, de tenue ni de lâcher doux dans le succès. Le
  lâcher reste demandé à la pointe à 2 cm de sa cible : le demander au fond faisait éviter le fond (h = 0 y retire
  `reach` au pinceau encore tenu).
- `brush_hold` (acteur) vaut 1 pour la main vide portée : le pinceau suivi, virtuel, est dans la main. Le succès, h et
  les récompenses lisent toujours le contact réel.
- Nouveau terme `paint_precision` : précision de la pointe sur une cible dans la peinture, puis son maximum une fois
  la pointe trempée, pour que valider le trempage rapporte plus que rester dans la peinture.
- Dimensions des observations, action, réseau : inchangées ; les checkpoints v2 se chargent.

**v2.2** (18/11/2026) : trois corrections, mesures dans `docs/objectives/bilan_politique_a.md` (*0 ter*).
- Nouveau groupe d'observations `balance` (4), lu par l'algorithme seul : les avantages de `Leo-Brush-SO101` sont
  normalisés par groupe — *saisir*, *porter*, *tremper* (un épisode de *porter* qui trempe le pinceau), *ranger* — au
  lieu de l'être par manœuvre ; les retours du trempage, environ 2,5 fois ceux du reste de *porter*, écrasaient ses
  autres banques.
- Seuil du curriculum par manœuvre : 0,5 pour *porter*, 0,7 pour *saisir* et *ranger*. Le succès d'entraînement de
  *porter*, bruit d'exploration compris, plafonnait vers 0,5 sous 0,7 : son niveau restait bloqué avant le trempage.
- Banque `held_above_paint` : pointe 1 à 6 cm au-dessus de la touche (au lieu de 1 à 4 cm), pour couvrir le départ
  du trempage dans une mission, laissé par la cible au-dessus de la peinture (3 à 6 cm).
- Acteur, critique, action : inchangés ; les checkpoints v2.1 se chargent.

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
| Palette en bois | 12 × 9 cm, 8 mm, une touche de peinture noire de 2,4 cm de diamètre et 3 mm d'épaisseur au centre, sans collision | à gauche ou à droite de la feuille (tirage 50/50), 3 à 5 cm après son bord |
| Bocal | 8 pans, 7,6 cm de diamètre, 10 cm de haut | du même côté que la palette, devant ou derrière elle en x |

Palette et bocal partagent la bande x ∈ [0,08 ; 0,34] m, dans un ordre tiré au hasard, à au moins 3 cm l'un
de l'autre.

Le pinceau est un seul corps rigide, axe = z de son repère, origine au milieu du haut et de la pointe :
| Partie | Forme | Le long de l'axe, depuis le haut |
|---|---|---|
| Manche | capsule de 1 cm de rayon | 0 à 16,8 cm |
| Virole | cylindre de 4 mm de rayon | 16,8 à 19,6 cm |
| Touffe | capsule de 3,5 mm de rayon, contact souple | 19,6 à 22 cm (la pointe) |

### Physique
| Grandeur | Valeur |
|---|---|
| Masse du pinceau | densité du bois 600 kg/m³ × volume des trois parties, soit 32 g ; randomisée ×0,2 à ×2,5 (6 à 80 g) |
| Contact de la touffe | MuJoCo `solref` (0,04 s ; 1), `solimp` (0,5 ; 0,95 ; 4 mm ; 0,5 ; 2), `priority` 1 : ses paramètres s'imposent à la surface touchée. Au repos sur sa touffe, la pointe s'enfonce de 2,5 mm |
| Contacts du pinceau | frottement tangentiel et de torsion (MuJoCo `condim` 4, coefficient de torsion par défaut de Newton, 0,005 m) |
| Frottement du solveur MuJoCo-Warp | cône elliptique, `impratio` 10, pour tous les contacts |
| Articulations | gains, frottements, armatures et couples maximaux de l'USD `so101_new_calib_SysID` (variante `physics`) |

### Pinceau, prise standard
- Deux points sur l'axe du pinceau, à 22 cm l'un de l'autre : le **haut** (+z du repère du pinceau) et la
  **pointe** (−z).
- **Prise standard** : le pinceau est tenu en travers des mâchoires, serré dans la poche qu'elles forment. Son
  axe est celui de pivot de la mâchoire (y du repère du corps `gripper`, le haut du côté +y), il passe par le
  point (0 ; 0 ; −0,0915) m du repère du corps `gripper` (centre des pads), le haut à 3 cm du centre des pads,
  la pointe de l'autre côté. C'est la position où la main ouverte vient se placer ; en se fermant, la mâchoire
  mobile serre le pinceau contre la mâchoire fixe et le décale de quelques millimètres dans la poche.
- **Pinceau tenu** (`brush_hold`) : force normale de contact pinceau/mâchoire > 0,1 N sur la mâchoire fixe
  (`gripper`) et sur la mâchoire mobile (`moving_jaw_so101_v1`).

### Cibles (commande `maneuver`, repère base)
| Manœuvre | `maneuver` | Haut et pointe visés |
|---|---|---|
| Saisir | `grasp` | leur position en prise standard dans la main courante (la cible suit la main) |
| Porter | `carry` | pointe en B, haut à 22 cm de B, à 3 cm au plus de la verticale de B (`max_lean`, toutes les cibles de *porter*) ; B au-dessus de la feuille, de la palette ou du bocal (une région au hasard, à parts égales), pointe 3 à 15 cm au-dessus de la table, à 3 cm au moins au-dessus du bord du bocal. La cible est gardée si le bras peut tenir le pinceau à cette pose en prise standard, à 0,05 rad au moins de ses butées douces (16 tirages, d'abord dans la région tirée, sinon dans une autre). Deux cibles par épisode : la seconde est tirée quand la première est atteinte (condition de succès tenue 10 pas). Pour la banque `held_near_target`, chaque cible est tirée à ±3 cm de la pointe et ±0,1 de l'axe courants, puis redressée à `max_lean`. Pour la banque `held_above_paint` (*tremper*), la première cible a la pointe dans la touche de peinture, à 4 mm au moins de son bord, 3,5 mm sous le dessus de la palette, et la seconde la pointe 3 à 6 cm au-dessus |
| Ranger | `stow` | pointe 3 mm au-dessus du centre du fond du bocal, haut à la verticale |

**Points suivis.** Les deux points amenés à la cible sont ceux du pinceau. Dans un épisode de *porter* parti main vide
(banque `jar_hand_anywhere`), ce sont ceux d'un pinceau que la main tiendrait en prise standard : la main va là où elle
tiendrait le pinceau à la cible, et le vrai pinceau reste dans son bocal.

**Pointe dans la peinture.** La pointe est au-dessus de la touche (à moins de 1,2 cm de son centre, à l'horizontale)
et enfoncée de 1 à 6 mm sous le dessus de la palette : la touffe est appuyée sur le bois. L'enfoncement est la hauteur
du dessus de la palette moins celle de la pointe.

### Action (dim 6)
| Terme | Dim | Contenu |
|---|---|---|
| `arm` | 5 | incrément de la cible de position de `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll` : ×0,05 rad ; la cible est cumulée et bornée aux butées douces, une action nulle la garde |
| `gripper` | 1 | binaire : < 0 ferme la mâchoire mobile (cible −0,10 rad, au-delà du pinceau : la mâchoire le serre), ≥ 0 l'ouvre (cible 1,0 rad) |

### Observations
Groupe `policy` (acteur, dim 28), sans bruit ni historique, repère base :
| Terme | Dim | Contenu |
|---|---|---|
| `target_offset` | 6 | cible − position des points suivis, haut (3) puis pointe (3) [m] |
| `brush_hold` | 1 | pinceau suivi dans la main (0/1) : pinceau tenu (contact), ou 1 pour la main vide portée ; pendant les 2 premiers pas de l'épisode, l'état du départ |
| `arm_pos` | 3 | centre des pads [m] |
| `jar_pos` | 6 | centre de l'ouverture (3) puis du fond intérieur (3) du bocal [m] |
| `joint_pos` | 6 | `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper` [rad] |
| `maneuver` | 3 | one-hot de la manœuvre de l'environnement : `grasp` · `carry` · `stow` |
| `arm_vel` | 3 | vitesse linéaire du centre des pads [m/s] |

Groupe `balance` (dim 4), lu par l'algorithme seul, d'aucun réseau : `advantage_group`, one-hot du groupe
d'avantages de l'environnement, `grasp` · `carry` · `dip` · `stow`. `dip` : l'environnement joue *porter* et sa
cible courante est dans la peinture ou y a été atteinte dans la manœuvre (épisodes de `held_above_paint`, étape de
trempage d'une mission). `ADVANTAGE_GROUPS` de `isaacbrush.mdp.maneuver_cfg` et de `dali.rsl_rl_ppo_cfg`, accord
vérifié par `dali-rl/tests/test_registration.py`.

Groupe `critic` (dim 38) : ceux de l'acteur, puis `brush_vel` (6 : vitesse linéaire puis angulaire du
pinceau), `finger_forces` (2 : force normale pinceau/mâchoire fixe puis mobile [N]), `brush_mass` (1 [kg]),
`brush_friction` (1).

### Récompenses
| Terme | Poids | Formule |
|---|---|---|
| `target_dist` | 1,0 | 1 − tanh(d / 0,1 m), d = moyenne des normes des deux écarts de `target_offset` |
| `reach` | 0,5 | h · tenu · (1 − tanh(g / 0,04 m)) + (1 − h) · (1 − tenu), g = écart moyen des deux points du pinceau à leur position en prise standard |
| `paint_precision` | 2,0 | 1 − tanh(e / 0,01 m) tant que la cible est dans la peinture, 1 une fois cette cible atteinte (jusqu'à la fin de la manœuvre ou de l'étape), 0 sinon ; e = distance de la pointe à sa cible |
| `action_rate` | −1e-2 | ‖aₜ − aₜ₋₁‖² |
| `joint_vel` | −1e-1 | Σ q̇² sur les 5 articulations du bras |
| `gripper_switch` | −0,2 | 1 à chaque pas où la commande de pince change (ouverte ↔ fermée) ; le premier pas de l'épisode ne compte pas |
| `release` | 10 | 1 − tanh(v / 0,4 m/s) au premier pas de l'épisode où la commande de pince passe de fermée à ouverte alors que le lâcher est demandé (ranger seulement), une seule fois par épisode ; v = vitesse d'arrivée au fond |
| `dropped` | −50 | 1 au pas où l'épisode finit par `brush_dropped` (porter et ranger seulement) |

- **h** (pinceau à tenir) : 1 dans *saisir* ; dans *porter*, 1 si l'épisode part pinceau en main, 0 s'il part main
  vide ; dans *ranger*, 1 puis 0 dès que le lâcher est demandé.
- **Lâcher demandé** : dans *ranger* seulement, quand la pointe est à 2 cm au plus de sa cible.
- **Pointe au fond du bocal** : à moins du rayon intérieur du bocal de son axe, à 1 cm au plus au-dessus du fond
  (`stow_floor_height`).
- **v**, vitesse d'arrivée au fond : √(‖vitesse de la pointe‖² + 2 · g · hauteur de la pointe au-dessus du fond du
  bocal), la vitesse qu'aurait la pointe en touchant le fond si le pinceau était lâché à cet instant.
- h, le lâcher demandé et v sont calculés une fois par pas de contrôle, après la physique. Récompenses et terminaisons
  du pas suivant lisent ces valeurs : une action est jugée sur l'état que la politique a observé pour la choisir.

### Succès (métrique, sans effet sur l'épisode)
Points suivis à moins de leur rayon de la cible et pinceau tenu (contact) égal à h pendant 10 pas consécutifs, sur la dernière
cible de l'épisode ; collant sur l'épisode. Quand h = 1, l'écart moyen g des deux points du pinceau à leur position en
prise standard doit rester sous 4 cm (`grasp_tolerance`) : un pinceau qui a pivoté dans la pince n'est pas un succès.
Pour une cible dans la peinture, la condition sur la pointe est « pointe dans la peinture » au lieu du rayon ; la
cible suivante n'est tirée qu'une fois cette condition tenue 10 pas. *Ranger* a sa propre condition, seule : la pointe
au fond du bocal (voir *Récompenses*) pendant 10 pas, pinceau tenu ou lâché.
| Manœuvre | Rayon haut | Rayon pointe | `brush_hold` final |
|---|---|---|---|
| Saisir | 1,5 cm | 1,5 cm | 1 |
| Porter | 1,5 cm | 1,5 cm, 3 cm main vide | 1 pinceau en main, 0 main vide |
| Ranger | — | au fond du bocal | indifférent |

**Succès final** : la même condition, encore vraie depuis 10 pas quand l'épisode se termine. Il est mesuré à côté du
succès collant, sans le remplacer.

### Terminaisons
| Terme | Type |
|---|---|
| `time_out` | troncature (16 s) |
| `abnormal_robot` | échec : vitesse d'une articulation du bras au-delà de la limite du solveur |
| `brush_dropped` | échec, porter et ranger seulement, alors que h = 1 quand l'action a été choisie : pince commandée ouverte (action `gripper` ≥ 0), ou `brush_hold` = 0 |

### Événements
- Au démarrage : frottement du robot et du pinceau tiré dans [0,5 ; 1] (chaque partie du pinceau a son tirage), masse
  du pinceau ×0,2 à ×2,5, puis 3e-4 kg·m² ajouté à chaque terme diagonal de son inertie (`BRUSH_ADDED_INERTIA` : deux
  termes transverses puis terme axial). L'ajout vient après la masse et ne varie pas avec elle.
- Au reset : `reset_from_banks`, une manœuvre parmi celles de la tâche (voir *Tirage des manœuvres*), une banque de
  cette manœuvre selon son curriculum (voir *Curriculum*), puis un état de cette banque. La manœuvre de l'épisode est
  celle de sa banque.

### Banques de départ
Fichiers `dali-rl/outputs/politic_a/reset_banks/<manœuvre>/<banque>.pt` (non versionnés), nommés `<manœuvre>/<banque>` dans les
logs, l'évaluation et les options des scripts :
`{"assets": [noms des assets], "state": Tensor[n, d], "bank", "candidates", "failures"}`, états au format de
`get_reset_state` de Lift (robot puis objets rigides, positions relatives à l'origine de l'environnement).
| Manœuvre | Banques |
|---|---|
| Saisir | `jar_hand_near_grasp`, `jar_hand_anywhere` |
| Porter | `held_near_target`, `jar_hand_anywhere` (main vide), `held_anywhere`, `held_in_jar`, `held_above_paint` (tremper : pointe 1 à 6 cm au-dessus de la touche, à ±1 cm, axe à moins de 15°) |
| Ranger | `held_partly_in_jar`, `held_above_jar` |

L'ordre est celui du curriculum : de la banque la plus proche du but à la plus lointaine.

Dans `jar_hand_near_grasp` et `jar_hand_anywhere`, la main vide part pince fermée une fois sur deux, ouverte sinon.

### Curriculum
Les banques d'une manœuvre entrent dans le tirage de proche en proche (`docs/curriculum.md`). Niveau `L` entre 0 et
`K − 1` pour `K` banques : la banque `i` (à partir de 0) a le poids `clip(L − i + 1, 0, 1)` ; le tirage mélange ces
poids normalisés et le tirage à parts égales, avec la part `u = (1 − initial_share) · K / (K − 1)` pour les parts
égales. La première banque démarre ainsi à `initial_share` (0,8) des épisodes, les autres se partagent le reste, et sa
part baisse à mesure que `L` monte ; l'ordre des banques par difficulté est gardé. `L` démarre à `initial_level` (0) et monte de `step` (0,05) quand le succès collant d'une fenêtre de
`window` (512) épisodes terminés atteint `threshold`, propre à chaque manœuvre (*saisir* 0,7, *porter* 0,5,
*ranger* 0,7) ; la fenêtre est ensuite vidée, `L` ne baisse pas. À
`L = K − 1` le tirage est à parts égales. Réglages : `CURRICULUM` de `maneuver_env_cfg.py`, paramètre `curriculum` de
l'événement `reset_from_banks` (`None` : pas de curriculum, parts égales). Désactivé en lecture. Un niveau par
manœuvre, monté par les seuls épisodes de cette manœuvre. Logs : `Curriculum/<manœuvre>/level` (en banques),
`Curriculum/<manœuvre>/success` (taux de la dernière fenêtre pleine).

### Tirage des manœuvres (DRATS)
`Leo-Brush-SO101` tire la manœuvre de chaque épisode avec les probabilités q de DRATS (Corrado, Huang et Hanna, 2026 ;
`docs/drats.md`) ; un expert joue toujours sa manœuvre. q démarre à parts égales et change une fois que `window`
(1 024) épisodes se sont terminés depuis la dernière mise à jour :
- par manœuvre i ayant des épisodes dans la fenêtre : J_i, retour moyen de ses épisodes (somme des récompenses du pas
  × 0,1 s) ; J_rand_i, celui de sa première fenêtre ; J_ref_i, le plus grand du retour de son expert
  (`references` = `EXPERT_RETURNS` : retour moyen des épisodes réussis, banques à parts égales ; *saisir* 20,12, *porter* 26,61, *ranger* 20,07) et du meilleur J_i atteint. Une
  manœuvre sans épisode garde ses valeurs ;
- écart g_i = (J_ref_i − J_i) / (J_ref_i − J_rand_i), borné à [0 ; 1] ;
- pas de montée miroir : q_i ← q_i · exp(`step` · (g_i − log(k · q_i) / `temperature`)), normalisé, avec
  `temperature` 0,2, `step` 0,1, k le nombre de manœuvres : q reste à 1/3 ± 5 points quels que soient les écarts ;
- projection (au sens de KL) sur q_i ≥ `floor` (1/12) : q_i = max(`floor`, c · q_i), c tel que Σ q = 1.

Réglage : `DRATS` de `maneuver_env_cfg.py`, paramètre `drats` de `reset_from_banks` (`None` : parts égales, cas des
experts). Désactivé en lecture. Logs : `DRATS/<manœuvre>/{prob, gap, return}`. Le tirage ne touche pas la perte.

### Réseau et logs
RSL-RL, acteur et critique MLP 512-256-128-64 ELU avec normalisation des observations, écart-type d'action
prédit (`HeteroscedasticGaussianDistribution`, log, initial 1, borné à [0,001 ; 2]), PPO (32 pas, 5 époques,
4 mini-lots, lr 1e-4 adaptatif, KL 0,01, clip 0,2, entropie 0,006, γ 0,99, λ 0,95). Pour `Leo-Brush-SO101`, les
avantages sont normalisés séparément pour chaque groupe d'avantages, lu dans le groupe d'observations `balance`
(`TaskBalancedPPO` de `isaaclab_tasks.contrib.multitask_manipulation`, nommé par chaîne), au lieu de l'être sur tout
le lot. Expériences
`brush_so101`, `brush_grasp_so101`, `brush_carry_so101`, `brush_stow_so101` :
`./logs/rsl_rl/<expérience>/<horodatage>_<run_name>/model_<itération>.pt`. Métriques ajoutées :
`Metrics/maneuver/{distance, success, final_success, hold}` (toutes manœuvres confondues),
`Metrics/maneuver/soft_release` (tâche avec *ranger* : part des épisodes au lâcher doux, 1 pour les autres manœuvres),
`Metrics/bank/<manœuvre>/<banque>/success_rate` (100 derniers épisodes), `Curriculum/<manœuvre>/{level, success}`,
`DRATS/<manœuvre>/{prob, gap, return}`, et pour `Leo-Brush-SO101` `Loss/<groupe>_{advantage_std, return_std}`
(`grasp`, `carry`, `dip`, `stow`).

### Meilleur modèle
`scripts/train.py` garde aussi `model_best.pt`, à côté des checkpoints périodiques : le modèle de l'itération où le
retour moyen des 100 derniers épisodes finis (`Train/mean_reward`) a été le plus haut, lu dès que 100 épisodes sont
finis. Même format que `model_<n>.pt` (`iter` = l'itération), `infos` = `{"best_return", "best_iteration"}`. Il est
réécrit à chaque nouveau record. Pour `Leo-Brush-SO101`, ce retour mêle les manœuvres dans les proportions de DRATS :
le critère de passage reste l'évaluation par banque. Code : `dali.early_stop.EarlyStopRunner`.

### Arrêt anticipé
L'entraînement s'arrête quand chaque `Metrics/bank/<manœuvre>/<banque>/success_rate` (moyenne sur l'itération) est resté au-dessus de
`threshold` (0,95, au-dessus du critère de passage de l'évaluation) pendant `patience` (50) itérations consécutives ; le dernier modèle est sauvegardé comme en fin normale,
et le log affiche `Early stop at iteration <n>`. Toutes les banques étant tirées dès le départ (`initial_share` < 1), le
critère porte sur toutes. Réglage : `early_stop` de la configuration du runner (`dali.rsl_rl_ppo_cfg.EARLY_STOP` ;
`None` : pas d'arrêt), lu par `dali.early_stop.EarlyStopRunner`. Lancement par `scripts/train.py`, mêmes arguments
qu'`isaaclab train --rl_library rsl_rl` (qui, lui, ignore l'arrêt anticipé).

### Évaluation
`scripts/evaluate_policy.py --task <tâche> --checkpoint <…>/model_<n>.pt` joue des épisodes complets de la
tâche, politique déterministe, chaque banque de chaque manœuvre seule (1 024 épisodes par banque par défaut). Une
banque est **passée** quand son taux de succès dépasse 90 %, la politique quand toutes ses banques sont passées. Écrit
`eval_model_<n>.json` à côté du checkpoint :
`{"task", "checkpoint", "seed", "pass_rate", "success_scale", "passed", "banks": {<manœuvre>/<banque>: {"bank", "episodes", "success_rate",
"success_low", "success_high", "final_success_rate", "hold_rate", "distance", "abnormal_rate", "dropped_rate",
"passed", "episode_return", "max_return", "return_terms"}}}`.
`success_rate` est la part d'épisodes au succès collant (métrique *Succès* ci-dessus), `[success_low,
success_high]` son intervalle de Wilson à 95 %, `final_success_rate` la part d'épisodes au succès final, `hold_rate`
la part d'épisodes où `brush_hold` vaut 1 au dernier pas, `distance` la moyenne de la distance finale [m],
`abnormal_rate` la part d'épisodes finis par `abnormal_robot`, `dropped_rate` celle des épisodes finis par
`brush_dropped`. `episode_return` est le retour moyen d'un épisode (somme des récompenses du pas × 0,1 s, comme
l'entraînement), `return_terms` sa part pour chaque terme de récompense, `max_return` sa borne haute : chaque terme
de poids positif payé à son maximum (1) à chaque pas de l'épisode, et `release` une fois quand la manœuvre est
*ranger*, et `paint_precision` sur tout l'épisode quand l'épisode trempe (banque `held_above_paint`, mission avec
une cible dans la peinture) : 24 pour *saisir* et *porter*, 56 pour *tremper*, 25 pour *ranger*.
`--success_scale <k>` (1 par défaut) multiplie, pour cette évaluation seulement, les bornes du succès de la commande
`maneuver` : `success_radius`, `grasp_tolerance`, `free_hand_tip_radius` et `stow_floor_height` ; `success_scale` du JSON
le rappelle. Une évaluation à `k ≠ 1` est un aperçu, pas un critère de passage.

## Mission de test — v0 : `Leo-Brush-Mission-SO101`

Évalue la politique de `Leo-Brush-SO101` sur un enchaînement **continu** de manœuvres : un épisode joue les étapes de
la mission l'une après l'autre, sans reset, chacune partant de l'état où la précédente a laissé le bras et le pinceau.
Tâche d'évaluation et de lecture, pas d'entraînement. Raisons et chiffres : `docs/missions.md`. Code :
`MISSION` et `BrushMissionEnvCfg` de `tasks/so101/maneuver_env_cfg.py`, `mission` de la commande `maneuver`
(`mdp/maneuver_cfg.py`, `mdp/maneuver.py`), évaluation dans `evaluation.py`.

Tout ce qui n'est pas dit ici est celui de la politique A v2.1 : scène, action, observations (28 et 38), récompenses,
terminaisons, succès de chaque manœuvre. L'agent est celui de `Leo-Brush-SO101` (`BrushPPORunnerCfg`) : ses
checkpoints se chargent tels quels.

### Étapes
| Étape | Manœuvre | Cibles de l'étape, dans l'ordre |
|---|---|---|
| `grasp` | saisir | prise standard de la main courante |
| `to_paint` | porter | au-dessus de la peinture |
| `dip` | porter | dans la peinture, puis au-dessus (l'épisode de la banque `held_above_paint`) |
| `to_sheet` | porter | au-dessus de la feuille, pointe 3 à 6 cm au-dessus de la table (`SHEET_POINT_HEIGHT`) |
| `to_jar` | porter | au-dessus du bocal |
| `stow` | ranger | pointe 3 mm au-dessus du fond du bocal, haut à la verticale |

Cibles de *porter* (repère et tirage de *Cibles* de la politique A) : « au-dessus de la feuille, de la palette ou du
bocal » est le tirage de *porter* restreint à cette région (hauteur de pointe 3 à 15 cm au-dessus de la table sauf
mention, toujours 3 cm au moins au-dessus du bord du bocal) ; « dans la peinture » et « au-dessus de la peinture » sont
les deux cibles de *tremper*.

### Enchaînement
- **Départ** : banques de *saisir* (`grasp/jar_hand_near_grasp`, `grasp/jar_hand_anywhere`), sans curriculum ni DRATS.
- **Passage à l'étape suivante** : quand la condition de succès de la dernière cible de l'étape est tenue 10 pas (le
  succès de sa manœuvre seule, sans le caractère collant). Le passage met à jour, au même pas de contrôle, le one-hot
  `maneuver`, la cible, h et le lâcher demandé ; l'état physique n'est pas touché. Plus tard, un orchestrateur (LLM
  guidé par la vision) commandera ce passage à la place du critère de succès.
- **Durée d'épisode** : la durée d'un épisode de la politique A par étape, 16 s, soit 96 s (960 pas), troncature non
  terminale. Pas de limite par étape.
- **Succès** de la mission : succès de la dernière étape, collant ; c'est lui que portent `Metrics/maneuver/success` et
  `final_success`, et que la banque de départ reçoit.

### Évaluation
`scripts/evaluate_policy.py --task Leo-Brush-Mission-SO101 --checkpoint <…>/model_<n>.pt` joue chaque banque de départ
comme pour la politique A et écrit `eval_mission_model_<n>.json` à côté du checkpoint : le format de *Évaluation*
ci-dessus (`success_rate` y est la part des missions complètes), plus, par banque, `"steps": [{"step", "maneuver",
"completed_rate", "time"}]` dans l'ordre de la mission : part des épisodes ayant terminé l'étape et durée moyenne de
l'étape sur ceux-là [s] (`null` si aucun). L'étape de rupture est celle où `completed_rate` chute. Une banque est
**passée** quand plus de 80 % des missions sont complètes (`MISSION_PASS_RATE`).

**Mode solo** : `--solo <dossier>` à la place de `--checkpoint` joue chaque manœuvre avec l'expert de sa tâche seule
(`Leo-Brush-<Manœuvre>-SO101`), checkpoint unique `<dossier>/<manœuvre>/model_<n>.pt` ; le réseau entier change avec
la manœuvre (au passage d'étape), au lieu du seul one-hot. Même format, écrit dans `<dossier>/eval_mission_solo.json`
(`eval_solo.json` sans mission), `"checkpoint"` y étant `{<manœuvre>: <chemin>}`. Dossier courant : `outputs/politic_a/solo/`.

**Politique unifiée** : sans `--checkpoint` ni `--solo`, le checkpoint évalué est l'unique `model_*.pt` de
`outputs/politic_a/multi/` (checkpoint retenu de `Leo-Brush-SO101`, sa run d'origine dans `source.txt`), et le résultat est
écrit à côté.

## Politique B — v1 : `Leo-Paint-SO101` et `Leo-Paint-Straight-SO101`

**v1** remplace la v0 (16/11/2026). Changent : l'épisode (16 → 20 s, 200 pas), la forme `circle` (un tour complet)
ajoutée aux formes des traits et donc aux familles, les parts du nombre de traits du tirage `default`
(50, 30, 20 % → 20, 40, 40 %), le relèvement des vitesses quand le chemin ne tient pas dans sa durée (répété sur
les traits restés sous la vitesse maximale), et la bibliothèque `default` réenregistrée (6 000 peintures). La
bibliothèque `straight`, enregistrée en v0 sur 160 pas, reste lue telle quelle.

Politique B, phase 1 : amener la toile d'une fenêtre de la feuille à une cible de couverture, pinceau en main et
chargé. `Leo-Paint-Straight-SO101` est la même tâche sur la bibliothèque `straight` (un trait droit d'enfoncement
constant), celle du premier entraînement de la boucle ; tout ce qui suit vaut pour les deux. Même scène que `Leo-Brush-*-SO101`, plus la toile simulée, tenue hors de MuJoCo. Raisons, sources et plan :
`docs/objectives/politique_b.md` ; chiffres mesurés : `docs/paint_v0.md` et `docs/paint_v1.md`. Code (dans
`dali-rl/packages/isaacbrush/src/isaacbrush/`) : `tasks/so101/paint_env_cfg.py`, commande `mdp/paint.py`, modèle de la
mission `mdp/paint_model.py`, configuration `mdp/paint_cfg.py`, départs `mdp/paint_library.py`, peintre scripté et
bibliothèque `banks/strokes.py`, `banks/painter.py` ; toile `isaaclab/src/leo/brush/canvas.py` ; agent
`dali-rl/packages/dali/src/dali/{paint_cfg, imagination_runner, imagination, world_model, networks, replay}.py`.
Part de `ManagerBasedRLEnvCfg` ; hérite de la politique A v2 la scène, l'action, la physique, la randomisation au
démarrage (masse du pinceau resserrée, touffe chargée) et la terminaison `abnormal_robot`.

### Fréquences
Pas physique 1/120 s, pas de contrôle 1/10 s (décimation 12), épisode de 20 s (200 pas), troncature non terminale.

### Toile (`leo.brush.canvas`)
- **Fenêtre** : carré de 96 × 96 pixels de 1 mm, axes du repère base, posé sur la feuille. **Repère fenêtre** :
  origine au centre de la fenêtre sur la surface de la feuille, z vers le haut ; lignes de la toile le long de x,
  colonnes le long de y. Toutes les positions données à B y sont exprimées.
- **Couverture** : D (déposé depuis le début de l'épisode) et T (cible), un scalaire dans [0 ; 1] par pixel.
- **Dépôt** d'un pas de contrôle, pointe de a à b (positions avant et après le pas), enfoncement δ = −z :
  r(δ) = r_max · rampe(δ / δ_sat) (rampe lissée sur 0,1 mm) ; recouvrement c(p) = sigmoïde((r − d) / τ) ·
  tanh(r / τ), d distance de p au segment [a, b], r interpolé le long du segment ; opacité α = min(ℓ / 0,2, 1) ;
  D' = D + (1 − D) · α · c ; ℓ' = max(ℓ − aire déposée / A_charge, 0). Le dépôt n'est calculé que sur un carré de
  32 pixels centré sur le milieu du segment.
- r_max = 3,5 mm, δ_sat = 6 mm, τ = 0,5 pixel, A_charge = 15 cm² ; r_max et A_charge sont multipliés à chaque
  épisode par un facteur tiré dans [0,8 ; 1,2] (`brush_scale`).
- **`outside`** : la part du dépôt qui tombe hors de la fenêtre, cumulée en pixels, comptée comme excès.

### Commande `paint`
Une seule manœuvre, pas de one-hot. Commande : centre de la fenêtre sur la surface de la feuille (repère base),
avec sa cible T, fixes pendant l'épisode. L'état de peinture de chaque environnement (toile, charge, erreur) avance
une fois par pas de contrôle, après la physique, à partir de l'état rigide lu dans le simulateur.
En lecture (`play_mode`), `debug_vis` dessine sur la feuille un marqueur par pixel de la fenêtre dont la couverture
dépasse `visualizer_threshold` (0,3) : la cible, la peinture déposée et le bord de la fenêtre (`visualizer_cfg`).

**État rigide x (29, repère base)** : `joint_pos` (6 : 5 articulations du bras puis la mâchoire mobile),
`joint_vel` (6), cible articulaire cumulée du bras (5), haut du pinceau (3), pointe (3), vitesse du haut (3) puis de
la pointe (3).

**Contexte ξ (8)** : masse du pinceau (1), frottement moyen des deux mâchoires (1), frottement de la touffe, de la
virole et du manche (3, ordre des formes de collision), centre de la feuille (2, repère base), hauteur de la surface de
la fenêtre (1).

### Départs (`reset_from_library`)
Chaque épisode part d'un instant enregistré d'une exécution de référence de la bibliothèque : état complet du
simulateur, cible T = peinture finale de l'exécution, D = les pixels de T peints jusqu'à cet instant, charge et
`outside` de l'instant, cible articulaire du bras de l'instant.

| Départ | Part | Instants |
|---|---|---|
| `begin` | 40 % | le premier pas de l'exécution (pointe en l'air, rien de peint) |
| `anywhere` | 60 % | 7 instants tirés avant la fin du chemin de la pointe |

**Familles** `<traits>_<forme>/<départ>` (1 à 3 traits × `segment`, `arc`, `quadratic`, `cubic`, `circle` × `begin`,
`anywhere`). Probabilités : 0,5 × parts fixes (départs ci-dessus, familles présentes à parts égales) + 0,4 ×
softmax(−F / 0,1) + 0,1 × probabilités précédentes, F fidélité moyenne glissante de la famille (inertie 0,9) ; mises à
jour toutes les 1 024 fins d'épisode. Une famille sans score compte comme la pire. Les peintures mises de côté
(`holdout`) ne sont jamais tirées à l'entraînement. Réglages : `START_SHARES`, `FAMILY_SAMPLING` de
`paint_env_cfg.py`.

### Bibliothèque de peintures
`scripts/record_paint_library.py --preset <tirage> --num_envs <n> --num_paintings <n>` écrit
`dali-rl/outputs/politic_b/paint_library/<tirage>.pt` (non versionné, `--name` pour un autre nom) ; `Leo-Paint-SO101`
lit `default.pt` (`LIBRARY`), `Leo-Paint-Straight-SO101` lit `straight.pt` (`STRAIGHT_LIBRARY`). Contenu,
N peintures, S pas (la durée d'épisode de l'enregistrement : 200 pour `default`, 160 pour `straight`) :

| Clé | Forme | Contenu |
|---|---|---|
| `target` | (N, 96, 96) uint8 | peinture finale × 255 |
| `stamp` | (N, 96, 96) uint8 | pas (à partir de 1) où chaque pixel a reçu de la peinture, 255 jamais |
| `rigid` | (N, S + 1, 29) | état rigide à chaque pas |
| `action` | (N, S, 6) | actions jouées |
| `plan` | (N, S + 1, 3) | chemin visé de la pointe, repère fenêtre |
| `length` | (N,) | pas où le chemin atteint le repos |
| `load`, `outside` | (N, S + 1) | charge et dépôt hors fenêtre à chaque pas |
| `context` | (N, 8) | contexte ξ |
| `window` | (N, 3) | centre de la fenêtre, repère base |
| `brush` | (N, 2) | r_max et A_charge de l'exécution |
| `start_step` | (N, 8) | pas des instants de départ, le premier à 0 |
| `start_state` | (N, 8, d) | état du simulateur à ces instants, format `get_reset_state` de Lift (relatif) |
| `strokes`, `shape` | (N,) | nombre de traits, indice de la forme |
| `holdout` | (N,) bool | peinture mise de côté |
| `assets`, `executions`, `failures` | — | assets de la scène, exécutions jouées, exécutions écartées par contrôle |

Tirages (`STROKE_PRESETS` de `paint_env_cfg.py`) : `straight`, un trait, segment, profil constant, le reste comme
`default`. `default` (`StrokeCfg`) : 1, 2 ou 3 traits (20, 40, 40 %), une forme à parts égales pour toute la peinture
(segment, arc d'au plus trois quarts de tour, Bézier quadratique, Bézier cubique, cercle), longueur 1,5 à 7 cm hors
cercle, cercle d'un tour complet de rayon 1 à 2 cm (`circle_radius`), rayon de courbure ≥ 1 cm, à 8 mm au moins du
bord de la fenêtre ; enfoncement visé 1 à 6 mm, profil constant, effilé ou renflé ; vitesse 1 à 4 cm/s (relevée,
jusqu'à 4 cm/s, si le chemin ne tient pas dans l'épisode moins 1 s, soit 19 s) ; trajets
en l'air à 6 cm/s, 1,5 à 3 cm au-dessus de la feuille, 0,5 s pour poser et lever ; repos final 4 cm au-dessus du bout
du dernier trait ; charge initiale 0,6 à 1. Une exécution est gardée si la fenêtre est atteignable, le pinceau tenu
de bout en bout, au moins 20 pixels peints, `outside` ≤ 1 pixel et la pointe levée de plus de 1 cm à la fin ; 10 % des
peintures sont mises de côté.

**Peintre scripté** (`banks.painter.Painter`) : par l'action de la tâche, déplace à chaque pas la pointe du pas du
chemin plus une part de l'écart entre la pointe mesurée et le chemin un pas plus loin (`lead`, qui compense le retard
du bras sur sa cible ; gains 0,5 ; 2,5 en hauteur pointe enfoncée), axe du pinceau gardé, moindres carrés amortis sur
le jacobien du bras. Quand la pointe s'écarte de sa place dans la main d'un pas à l'autre (pinceau
qui pivote dans la prise, touffe collée à la feuille), la hauteur visée est relevée de 1,5 × cet écart (au plus
8 mm), relèvement qui décroît de 20 % par pas.

### Action (dim 6)
Celle de la politique A v2 : 5 incréments de cible articulaire (×0,05 rad, cumulés, bornés aux butées douces) et la
pince (< 0 ferme). **Commander l'ouverture met fin à l'épisode** (`brush_lost`).

### Observations
Sans bruit en phase 1. Acteur :
| Groupe | Forme | Contenu |
|---|---|---|
| `fovea` | 2 × 32 × 32 | T puis D, recadrés autour de la pointe à 1 pixel par pixel (interpolation bilinéaire, 0 hors fenêtre) |
| `periphery` | 2 × 16 × 16 | T puis D de toute la fenêtre, moyennés par blocs de 6 pixels |
| `policy` | 81 | les 3 derniers vecteurs de 27, le plus ancien d'abord : pointe − fenêtre (3), direction pointe → haut (3), centre des pads − fenêtre (3, cinématique directe), `joint_pos` (6), cible articulaire du bras − position (5), action précédente (6), charge (1) |

Critique et modèle du monde : `state` (29) = x, `context` (8) = ξ. En début d'épisode, l'historique est rempli du
premier vecteur et l'action précédente est nulle.

### Objet remis à l'agent
L'attribut `model` du terme de commande `paint` (`isaacbrush.mdp.paint_model.PaintModel`) ; `dali` n'en connaît que
cette interface, l'état est un `TensorDict` (clés : `rigid`, `context`, `window`, `target`, `canvas`, `load`,
`outside`, `brush`, `history`, `action`, `error`, `potential`, `target_sum`).
| Méthode | Rôle |
|---|---|
| `read()` | état de tous les environnements simulés, au dernier pas de contrôle |
| `observe(state)` | les 5 groupes d'observation sans bruit |
| `project(rigid, action, rigid_next)` | état rigide prédit, avec la cible articulaire cumulée exacte et le haut ramené à une longueur de pinceau de la pointe |
| `advance(state, action, rigid_next)` | état suivant, récompense du pas (pondérée, × 0,1 s), probabilité de fin, termes avant poids |
| `begin(rigid, context, window, target, canvas, load, outside, brush)` | état de début d'épisode |
| `metrics(state)` | `fidelity`, `lack`, `excess`, `overlap`, `height`, `success` |
| `recorded()` | exécutions enregistrées par la tâche (peintures d'entraînement de la bibliothèque), `None` sans bibliothèque : `rigid` (N, S + 1, 29), `action` (N, S, 6), `context` (N, 8), `window` (N, 3), `brush` (N, 2), `load` (N, S + 1) ; chacune est un épisode sans reset |
| `cfg` | `PaintModelCfg` (dont `canvas.size`) |

Les termes de récompense, d'observation et de fin de l'environnement appellent ces mêmes fonctions.

### Récompenses
Erreur de toile : pour chaque taille de bloc s parmi (1, 4, 16) pixels, v = moyenne de T − D sur le bloc,
e_s = Σ_blocs s² · (max(v, 0) + β · max(−v, 0)) ; E = [(e_1 + e_4 + e_16) / 3 + β · `outside`] / ΣT, β = 2. E vaut
1 sur une toile vierge, 0 sur une copie parfaite. Les termes sont pondérés puis multipliés par le pas (0,1 s), comme
le fait le gestionnaire de récompenses.
| Terme | Poids | Formule |
|---|---|---|
| `canvas` | 10 | E_t − E_{t+1} |
| `reach` | 3 | A_{t+1} − A_t ; A = Σ_blocs 9 · R_b / (1 + ‖pointe − c_b‖ / 1 cm) / ΣT, R_b = max(moyenne de T − D, 0) sur des blocs de 3 pixels de centre c_b (sur la feuille), pointe en 3D |
| `rest` | 0,02 | (1 − w) · min(max(z, 0) / 3 cm, 1), z hauteur de la pointe, w = min(manque / (0,05 · ΣT), 1) · min(ℓ / 0,2, 1) |
| `over_press` | −0,1 | max(δ − δ_sat, 0) / δ_sat |
| `action_rate` | −0,01 | ‖a_t − a_{t−1}‖² |
| `brush_lost` | −10 | 1 au pas où l'épisode finit par `brush_lost` (dans le modèle : sa probabilité lisse) |

### Terminaisons
| Terme | Type | Simulateur | Modèle (imagination) |
|---|---|---|---|
| `time_out` | troncature | 20 s | sans objet |
| `brush_lost` | échec | action `gripper` ≥ 0, ou écart moyen du haut et de la pointe à leur position en prise standard (cinématique directe) > 4 cm | 1 − (1 − σ(a_5 / 0,1)) · (1 − σ((g − 4 cm) / 2 mm)) |
| `abnormal_robot` | échec | vitesse d'une articulation du bras au-delà de la limite du solveur | non modélisé |

### Succès (métrique, sans effet sur l'épisode)
Au dernier pas : fidélité 1 − E ≥ `SUCCESS_FIDELITY`, excès (manque fin compté à part ; excès = (e_1 en excès +
`outside`) / ΣT) ≤ `SUCCESS_EXCESS`, pointe à plus de 2 cm au-dessus de la feuille, pinceau à moins de 4 cm de la
prise standard. Seuils réglés sur le peintre scripté rejouant les peintures mises de côté sous une autre
randomisation (`docs/paint_v0.md`) : excès ≤ 0,45 (son neuvième décile) ; fidélité ≥ 0,5 (sa moyenne : son premier
décile, 0,07, ne distinguerait pas un succès de l'inaction).

### Randomisation
Au démarrage : frottements du robot et du pinceau dans [0,5 ; 1] (politique A), puis celui de la touffe (forme 0 du
pinceau) retiré dans [0,2 ; 0,4] (`TUFT_FRICTION` : touffe chargée de peinture), masse du pinceau ×0,5 à ×1,5 puis
l'inertie ajoutée de la politique A. Par épisode : hauteur de la surface de la feuille ±1 mm (appliquée à l'état
restauré et à la fenêtre), r_max et A_charge ×0,8 à ×1,2. La prise est celle de l'état enregistré.

### Agent : `dali.imagination_runner.ImaginationRunner`
Configurations `dali.paint_cfg:PaintRunnerCfg` et `PaintStraightRunnerCfg` (expérience `paint_straight_so101`,
5 000 itérations ; nommées par chaîne dans l'enregistrement, construite par
`dali.early_stop.create_runner`) ; lancement par `scripts/train.py`, lecture par `scripts/play.py` (mêmes arguments
qu'`isaaclab train` / `isaaclab play`, qui ne connaissent pas ce runner).
- **Modèle du monde** : x' = projet(x + σ_Δ · f(x̂, a, ξ̂) + μ_Δ), MLP 3 × 512 ELU, entrées normalisées par
  statistiques courantes ; ajusté sur des fenêtres de 8 pas déroulées sur ses propres sorties, perte = écart
  quadratique divisé par l'écart-type du changement d'un pas ; Adam 1e-3, 4 lots de 1 024 fenêtres par itération,
  20 000 lots après le préchauffage. Chaque lot tire 25 % de ses fenêtres des exécutions enregistrées (`recorded()`),
  le reste du tampon (tout, tant que le tampon est vide) ; la normalisation part de ces exécutions.
- **Acteur** : convolutions par groupe d'image (`fovea` 16-32-32, `periphery` 16-32, pas 2), `policy` normalisé,
  MLP 512-256-128 ELU, tanh ; déterministe ; biais initial de la pince −2. **Critique** : même forme, poids séparés,
  groupes `fovea`, `periphery`, `policy`, `state`, `context`.
- **Boucle** : 64 pas de préchauffage, puis par itération un pas de collecte (bruit d'action N(0 ; 0,1²)), l'ajustement
  du modèle, un pas de l'acteur sur 1 024 déroulés de H = 16 pas depuis le tampon de départs (Ĵ, γ 0,99, poids de
  survie), gradient borné en norme (1) puis par composante (0,1), puis le critique (5 époques, 4 mini-lots) sur les
  λ-retours (λ 0,95) des mêmes déroulés. Adam 2e-4, décroissance cosinus. Tampons : 500 pas par environnement pour la
  dynamique, 32 états complets par environnement (cible et toile sur 8 bits) pour les départs.
- **Checkpoints** `./logs/rsl_rl/paint_so101/<horodatage>_<run_name>/model_<itération>.pt` :
  `{"actor_state_dict", "critic_state_dict", "world_model_state_dict", "actor_optimizer_state_dict",
  "critic_optimizer_state_dict", "world_model_optimizer_state_dict", "iter", "infos"}`.
- **Logs** : `Metrics/paint/{fidelity, lack, excess, overlap, success, load, duration}` (fin d'épisode),
  `Metrics/family/<famille>/fidelity`, `Library/<famille>/prob`, `Train/{mean_reward, mean_episode_length}`,
  `Loss/{world_model, critic, actor_learning_rate}`, `Imagination/{objective, reward, survival, actor_grad_norm}`,
  `WorldModel/tip_error_{8,16}_{contact,air}_mm`, `WorldModel/canvas_overlap_16`, `Perf/iteration_time`.

## Orchestrateur — v1 (`packages/orchestrator`)

**v1** (17/11/2026) : ajoute la démo de la politique A (plan `demo_plan`, états `to_point` et `home`), les articulations
du bras dans l'état observé (`joints`, `ready`) et la politique `script` des commandes ; le plan d'états est donné à
l'orchestrateur (`Orchestrator(states, cfg, seed)`) au lieu du nombre de toiles. La peinture des toiles est inchangée.

Machine à états non apprise qui peint les toiles C_1 … C_N du haut niveau, dans l'ordre, en trempant le pinceau dans
la peinture noire avant chacune. Hypothèse de la v0 : B généralise à une étape entière du haut niveau, qu'il reçoit telle
quelle (toile courante, C_k). Code : `orchestrator.machine` (états, commandes), `orchestrator.guard` (critère de
bascule), `orchestrator.config` (cibles et réglages, `OrchestratorCfg`), `orchestrator.canvases` (images du haut
niveau → toile de la feuille), `orchestrator.sim` (boucle sur la tâche `Leo-Paint-Mission-SO101`). N'importe aucun
autre package du dépôt : la boucle n'atteint l'environnement que par ses commandes `maneuver` et `paint`. Raisons et
chiffres : `docs/orchestrator.md`.

### États
Peinture (`plan(N)`) : `grasp → [to_paint → dip → lift → to_sheet → paint(k)] × N → to_jar → stow`.
Démo de la politique A (`demo_plan()`), sans B ni toile : `grasp → to_paint → dip → lift → to_point → to_jar → stow →
home`. Repère base, positions en m. Les cibles sont fixées à l'entrée dans l'état ; le haut visé est à `brush_length` à
la verticale de la pointe visée.
| État | Politique | Manœuvre | Pointe visée | Erreur | Condition dure |
|---|---|---|---|---|---|
| `grasp` | A | `grasp` | prise standard dans la main (pas de cible donnée) | écart moyen à la prise standard | pinceau tenu |
| `to_paint` | A | `carry` | `paint_height` au-dessus du centre de la peinture | moyenne des distances du haut et de la pointe à leur cible | — |
| `dip` | A | `carry` | `dip_depth` sous le dessus de la peinture | distance de la pointe à la région « dans la peinture » (à `paint_radius` du centre, enfoncée de `dip_depths`) | — |
| `lift` | A | `carry` | comme `to_paint` | comme `to_paint` | — |
| `to_sheet` | A | `carry` | `sheet_height` au-dessus du point de travail de C_k (l'indice k est celui du `paint(k)` qui suit) | comme `to_paint` | — |
| `paint(k)` | B | — | — (B reçoit l'indice k de la toile visée, à partir de 0) | erreur de toile E vers C_k | pointe à `raised_height` au moins au-dessus de la feuille |
| `to_point` | A | `carry` | point tiré au hasard au-dessus de la feuille : centre de la feuille ± `point_spread` en x et y, `point_heights` au-dessus (uniforme, graine `seed`, retiré à chaque reprise de l'état) | comme `to_paint` | — |
| `raise` | A | `carry` | à la verticale de la pointe, `raise_height` au-dessus de la feuille | comme `to_paint` | — |
| `to_jar` | A | `carry` | `jar_height` au-dessus du centre de l'ouverture du bocal | comme `to_paint` | — |
| `stow` | A | `stow` | `stow_height` au-dessus du centre du fond du bocal | distance de la pointe à sa cible | pinceau lâché |
| `home` | scriptée | — | — (cibles articulaires du bras menées en ligne droite vers la pose de repos du robot, `home_step` au plus par pas pour l'articulation la plus éloignée ; commande de pince gardée) | plus grand écart articulaire à la pose de repos [rad] | — |

### Critère de bascule (`GuardCfg` par état)
À chaque pas de contrôle, l'état reçoit son erreur et sa condition dure, et se termine :
| Issue | Condition |
|---|---|
| `strict` | erreur ≤ `strict` et condition dure, tenues `hold` pas consécutifs (`strict` = `None` : jamais) |
| `stalled` | erreur ≤ `soft`, condition dure, et aucun progrès depuis `stall` pas |
| `budget` | `budget` pas écoulés, erreur ≤ `soft` et condition dure |
| `failed` | `budget` pas écoulés sinon |

Un progrès est une baisse d'au moins `progress` de la meilleure erreur vue dans l'état.
| État | `strict` | `soft` | `hold` | `stall` | `progress` | `budget` |
|---|---|---|---|---|---|---|
| `grasp` | 1,5 cm | 4 cm | 10 | 20 | 2 mm | 160 |
| `to_paint`, `lift`, `to_sheet`, `to_point`, `raise`, `to_jar` | 1,5 cm | 3 cm | 10 | 20 | 2 mm | 160 |
| `dip` | — | 4 mm | — | 3 | 1 mm | 160 |
| `paint` | — | ∞ | — | 80 | 0,005 | 600 |
| `stow` | 2 cm | 3 cm | 10 | 20 | 2 mm | 160 |
| `home` | 0,05 rad | 0,1 rad | 5 | 10 | 0,005 rad | 120 |

Géométrie (`OrchestratorCfg`, m) : `drawing_width` 0,25, `brush_length` 0,22, `paint_height` 0,04, `dip_depth` 0,0035, `dip_depths`
(0,001 ; 0,006), `paint_radius` 0,012, `sheet_height` 0,04, `work_block` 32 pixels, `work_stride` 8 pixels, `raised_height` 0,02, `raise_height` 0,05, `jar_height`
0,04, `stow_height` 0,003, `point_spread` (0,05 ; 0,08), `point_heights` (0,04 ; 0,10), `home_step` 0,04 rad, `lost_gap` 0,04,
`lost_steps` 3, `recoveries` 3.

### Échecs
- `failed` d'un état de A : l'état est rejoué (cibles refixées), au plus `retries` (1) fois, puis la mission s'arrête
  (`aborted`).
- `failed` de `paint(k)` : `raise` est inséré, puis la mission continue ; la toile k + 1 part de la toile réelle.
- Pinceau perdu pendant `to_paint`, `dip`, `lift`, `to_sheet`, `paint`, `raise` ou `to_jar` (non tenu ; ou, en
  `to_sheet` et `paint` seulement, écart moyen à la prise standard > `lost_gap` ; pendant `lost_steps` (3) pas
  consécutifs) : issue `lost`, l'erreur journalisée est
  l'écart à la prise standard. Dans le cycle d'une toile k, une **reprise** commence : pinceau encore tenu, `raise` (si
  l'état perdu est `paint`), `to_jar`, `stow`, puis `grasp` ; pinceau lâché, `grasp` seul ; puis le cycle de k est rejoué
  en entier depuis la toile réelle (ce qui restait du cycle, et d'une reprise en cours, est retiré). Pendant les états
  de la reprise, seul un pinceau non tenu compte comme perdu. Au plus `recoveries` (3) reprises par mission ; hors des
  cycles (`grasp` initial, `to_jar` et `stow` finaux) ou au-delà, la mission s'arrête (`aborted`).
- Tous les états d'un cycle portent l'indice k de sa toile (`canvas` des transitions et des commandes).
- Pendant ces mêmes états, la commande de pince est forcée fermée, quelle que soit l'action de la politique.

### Interface
- Entrée par pas (`Observed`), lue après l'action du pas précédent : pointe, haut, pinceau tenu, écart moyen à la prise
  standard, centre de la peinture (sur son dessus), centre de la feuille (sur sa surface), centres de l'ouverture et du
  fond du bocal, erreur de toile de l'état `paint` en cours, et, pour chaque toile C_k, son **point de travail** : le
  centre, sur la surface de la feuille, du carré de `work_block` (32) pixels, pris au pas de `work_stride` (8), où la
  peinture manquante (C_k − toile, positive) est la plus grande ; le centre de la toile quand rien ne manque ;
  positions articulaires des 5 articulations du bras et leur pose de repos (`default_joint_pos` du robot) [rad].
- Sortie par pas (`Command`) : état, politique (`a`, `b`, ou `script` pour un mouvement scripté), manœuvre de A, cibles de la pointe et du haut, indice k de
  la toile du cycle (celle que `paint(k)` vise, au-dessus de laquelle `to_sheet` amène le pinceau), `entered` (premier pas de l'état : B commence son
  épisode, A sa cible). `None` une fois la mission finie.
- Journal (`Orchestrator.log`) : une `Transition` par état terminé : `state`, `canvas`, `outcome` (`strict`, `stalled`,
  `budget`, `failed`, `lost`), `steps`, `error` (erreur au dernier pas). `status` : `running`, `done`, `aborted`.

### Toiles du haut niveau (`orchestrator.canvases`)
Une toile est une image, sombre là où la peinture est voulue (couverture = 1 − niveau de gris). Toutes les toiles d'une
mission sont placées de la même façon : le cadre de la peinture de la dernière toile est mis à l'échelle pour que son
grand côté fasse `drawing_width` (0,25 m), centré sur la toile de la feuille, et tourné d'un demi-tour (haut de
l'image vers +x, loin du bras ; gauche de l'image vers +y). Rééchantillonnage par moyenne de surface.

### Tâche `Leo-Paint-Mission-SO101` — v0
A et B dans un même environnement, sans reset, pilotés de l'extérieur par l'orchestrateur. Code :
`tasks/so101/paint_mission_env_cfg.py` ; boucle `orchestrator.sim.SimMission` ; lancement `scripts/paint_mission.py`.
- **Scène, action, physique, randomisation au démarrage** : celles de la politique A v2.
- **Départ** : banques de *saisir* (`grasp/jar_hand_near_grasp`, `grasp/jar_hand_anywhere`), sans curriculum ni DRATS.
- **Commandes** : `maneuver` (les trois manœuvres ; rien ne change seul pendant l'épisode : chaque manœuvre est lancée par
  `ManeuverCommand.set_maneuver(env_ids, manœuvre, cibles)`, cibles haut puis pointe en repère base, aucune pour
  *saisir*) et `paint` (lancée par `PaintCommand.set_episode` à l'entrée de chaque `paint(k)` : fenêtre = la feuille,
  cible C_k, toile = la peinture posée depuis le début de l'épisode, charge 1, `outside` courant ; r_max et A_charge
  retirés comme à chaque épisode de B).
- **Toile de la feuille** : carré de 288 × 288 pixels de 1 mm centré sur la feuille ; `periphery` moyennée par blocs de
  18 pixels, soit 16 × 16 comme sur la fenêtre de B ; `fovea` inchangée. La toile avance à chaque pas, quelle que soit la
  politique qui joue.
- **Observations** : groupes `policy` (28) et `critic` (38) de la politique A ; B lit les groupes du modèle de la
  commande `paint`.
- **Récompenses** : aucune. **Terminaisons** : `time_out` seul (3 600 s).
- **Politiques** (`scripts/paint_mission.py`) : experts de A par manœuvre (`outputs/politic_a/solo/<manœuvre>/`) et B
  (`outputs/politic_b/solo/paint/`), déterministes, chacun construit par le runner de sa tâche d'entraînement. Une
  mission finie garde sa cible articulaire et sa commande de pince. Graine de l'orchestrateur de l'environnement i :
  `--seed` + i.
- **Démo** (`--demo`) : `demo_plan()`, experts de A seuls, aucune toile ; départ de la seule banque
  `grasp/jar_hand_anywhere` (main n'importe où, pinceau dans le bocal).
- **Sorties** (dossier `--out`) : `mission.json` = `{"task", "checkpoints", "envs": [{"status", "steps",
  "transitions", "paintings": [{"canvas", "fidelity", "lack", "excess", "load"}]}]}`, mesures du modèle de B à la fin de
  chaque `paint(k)` contre C_k (vide en démo) ; `env<i>_canvas<k>.png`, la toile à cet instant sur sa cible ; avec `--video`,
  `mission.mp4` : le premier environnement filmé par le rendu RTX à chaque pas de contrôle (vue large du bras et vue de
  la feuille, `isaacbrush.paint_video`, marqueurs de la cible et de la peinture), à côté de la cible de B et de la toile,
  avec l'état, la politique, la fidélité et la charge, à `--speed` (2) fois le temps réel.
