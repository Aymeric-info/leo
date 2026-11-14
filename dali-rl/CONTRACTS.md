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
| `isaaclab/` (package `leo`) | Monde simulé seulement : scène `leo.brush.scene.BrushSceneCfg` (SO-101 sur une table, pinceau, feuille, palette, bocal, capteurs de contact des mâchoires), dimensions et masses des objets, modèle de contact du solveur (`FRICTION_CONE`, `FRICTION_IMPRATIO`). Aucune tâche, aucun terme MDP. | constantes et `BrushSceneCfg` de `leo.brush.scene` |
| `dali-rl/packages/isaacbrush` | Tâches : enregistrement gym (point d'entrée `isaaclab.tasks`), commandes, observations, actions, récompenses, terminaisons, événements, banques de départ. Importe `leo`, jamais l'inverse. | identifiants `Leo-Brush-*` |
| `dali-rl/packages/dali` | Configurations de l'agent (runner RSL-RL : réseau, PPO). | nommées par chaîne (`dali.rsl_rl_ppo_cfg:<Classe>`) dans l'enregistrement des tâches, chargées par Isaac Lab ; aucun import entre `dali` et `isaacbrush` |

## Politique A — v2 : `Leo-Brush-SO101`, et les experts `Leo-Brush-Grasp-SO101`, `Leo-Brush-Carry-SO101`, `Leo-Brush-Stow-SO101`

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
| `brush_hold` | 1 | pinceau tenu (0/1) ; pendant les 2 premiers pas de l'épisode, l'état du départ |
| `arm_pos` | 3 | centre des pads [m] |
| `jar_pos` | 6 | centre de l'ouverture (3) puis du fond intérieur (3) du bocal [m] |
| `joint_pos` | 6 | `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper` [rad] |
| `maneuver` | 3 | one-hot de la manœuvre de l'environnement : `grasp` · `carry` · `stow` |
| `arm_vel` | 3 | vitesse linéaire du centre des pads [m/s] |

Le one-hot occupe les colonnes 22 à 24 du groupe : `MANEUVER_SLICE` de `dali.rsl_rl_ppo_cfg`, vérifié par
`dali-rl/tests/test_registration.py`.

Groupe `critic` (dim 38) : ceux de l'acteur, puis `brush_vel` (6 : vitesse linéaire puis angulaire du
pinceau), `finger_forces` (2 : force normale pinceau/mâchoire fixe puis mobile [N]), `brush_mass` (1 [kg]),
`brush_friction` (1).

### Récompenses
| Terme | Poids | Formule |
|---|---|---|
| `target_dist` | 1,0 | 1 − tanh(d / 0,1 m), d = moyenne des normes des deux écarts de `target_offset` |
| `reach` | 0,5 | h · tenu · (1 − tanh(g / 0,04 m)) + (1 − h) · (1 − tenu), g = écart moyen des deux points du pinceau à leur position en prise standard |
| `action_rate` | −1e-2 | ‖aₜ − aₜ₋₁‖² |
| `joint_vel` | −1e-1 | Σ q̇² sur les 5 articulations du bras |
| `gripper_switch` | −0,2 | 1 à chaque pas où la commande de pince change (ouverte ↔ fermée) ; le premier pas de l'épisode ne compte pas |
| `release` | 10 | 1 − tanh(v / 0,4 m/s) au premier pas de l'épisode où la commande de pince passe de fermée à ouverte alors que le lâcher est demandé (ranger seulement), une seule fois par épisode ; v = vitesse d'arrivée au fond |
| `dropped` | −50 | 1 au pas où l'épisode finit par `brush_dropped` (porter et ranger seulement) |

- **h** (pinceau à tenir) : 1 dans *saisir* ; dans *porter*, 1 si l'épisode part pinceau en main, 0 s'il part main
  vide ; dans *ranger*, 1 puis 0 dès que le lâcher est demandé.
- **Lâcher demandé** : dans *ranger* seulement, quand la pointe est à 2 cm au plus de sa cible.
- **v**, vitesse d'arrivée au fond : √(‖vitesse de la pointe‖² + 2 · g · hauteur de la pointe au-dessus du fond du
  bocal), la vitesse qu'aurait la pointe en touchant le fond si le pinceau était lâché à cet instant.
- h, le lâcher demandé et v sont calculés une fois par pas de contrôle, après la physique. Récompenses et terminaisons
  du pas suivant lisent ces valeurs : une action est jugée sur l'état que la politique a observé pour la choisir.

### Succès (métrique, sans effet sur l'épisode)
Points suivis à moins de leur rayon de la cible et `brush_hold` égal à h pendant 10 pas consécutifs, sur la dernière
cible de l'épisode ; collant sur l'épisode. Quand h = 1, l'écart moyen g des deux points du pinceau à leur position en
prise standard doit rester sous 4 cm (`grasp_tolerance`) : un pinceau qui a pivoté dans la pince n'est pas un succès.
Pour une cible dans la peinture, la condition sur la pointe est « pointe dans la peinture » au lieu du rayon ; la
cible suivante n'est tirée qu'une fois cette condition tenue 10 pas. *Ranger* exige en plus un lâcher doux : v ≤ 0,4 m/s au premier lâcher de
l'épisode.
| Manœuvre | Rayon haut | Rayon pointe | `brush_hold` final |
|---|---|---|---|
| Saisir | 1,5 cm | 1,5 cm | 1 |
| Porter | 1,5 cm | 1,5 cm, 3 cm main vide | 1 pinceau en main, 0 main vide |
| Ranger | 8 cm | 2 cm | 0 |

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
Fichiers `dali-rl/outputs/reset_banks/<manœuvre>/<banque>.pt` (non versionnés), nommés `<manœuvre>/<banque>` dans les
logs, l'évaluation et les options des scripts :
`{"assets": [noms des assets], "state": Tensor[n, d], "bank", "candidates", "failures"}`, états au format de
`get_reset_state` de Lift (robot puis objets rigides, positions relatives à l'origine de l'environnement).
| Manœuvre | Banques |
|---|---|
| Saisir | `jar_hand_near_grasp`, `jar_hand_anywhere` |
| Porter | `held_near_target`, `jar_hand_anywhere` (main vide), `held_anywhere`, `held_in_jar`, `held_above_paint` (tremper : pointe 1 à 4 cm au-dessus de la touche, à ±1 cm, axe à moins de 15°) |
| Ranger | `held_partly_in_jar`, `held_above_jar` |

L'ordre est celui du curriculum : de la banque la plus proche du but à la plus lointaine.

Dans `jar_hand_near_grasp` et `jar_hand_anywhere`, la main vide part pince fermée une fois sur deux, ouverte sinon.

### Curriculum
Les banques d'une manœuvre entrent dans le tirage de proche en proche (`docs/curriculum.md`). Niveau `L` entre 0 et
`K − 1` pour `K` banques : la banque `i` (à partir de 0) a le poids `clip(L − i + 1, 0, 1)` ; le tirage mélange ces
poids normalisés et le tirage à parts égales, avec la part `u = (1 − initial_share) · K / (K − 1)` pour les parts
égales. La première banque démarre ainsi à `initial_share` (0,8) des épisodes, les autres se partagent le reste, et sa
part baisse à mesure que `L` monte ; l'ordre des banques par difficulté est gardé. `L` démarre à `initial_level` (0) et monte de `step` (0,05) quand le succès collant d'une fenêtre de
`window` (512) épisodes terminés atteint `threshold` (0,7) ; la fenêtre est ensuite vidée, `L` ne baisse pas. À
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
  (`references` = `EXPERT_RETURNS` : *saisir* 20,12, *porter* 20,61, *ranger* 19,08) et du meilleur J_i atteint. Une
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
avantages sont normalisés séparément pour chaque manœuvre, lue dans le one-hot de l'acteur (`TaskBalancedPPO` de
`isaaclab_tasks.contrib.multitask_manipulation`, nommé par chaîne), au lieu de l'être sur tout le lot. Expériences
`brush_so101`, `brush_grasp_so101`, `brush_carry_so101`, `brush_stow_so101` :
`./logs/rsl_rl/<expérience>/<horodatage>_<run_name>/model_<itération>.pt`. Métriques ajoutées :
`Metrics/maneuver/{distance, success, final_success, hold}` (toutes manœuvres confondues),
`Metrics/maneuver/soft_release` (tâche avec *ranger* : part des épisodes au lâcher doux, 1 pour les autres manœuvres),
`Metrics/bank/<manœuvre>/<banque>/success_rate` (100 derniers épisodes), `Curriculum/<manœuvre>/{level, success}`,
`DRATS/<manœuvre>/{prob, gap, return}`, et pour `Leo-Brush-SO101` `Loss/<manœuvre>_{advantage_std, return_std}`.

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
"passed"}}}`.
`success_rate` est la part d'épisodes au succès collant (métrique *Succès* ci-dessus), `[success_low,
success_high]` son intervalle de Wilson à 95 %, `final_success_rate` la part d'épisodes au succès final, `hold_rate`
la part d'épisodes où `brush_hold` vaut 1 au dernier pas, `distance` la moyenne de la distance finale [m],
`abnormal_rate` la part d'épisodes finis par `abnormal_robot`, `dropped_rate` celle des épisodes finis par
`brush_dropped`.
`--success_scale <k>` (1 par défaut) multiplie, pour cette évaluation seulement, les bornes du succès de la commande
`maneuver` : `success_radius`, `grasp_tolerance`, `free_hand_tip_radius` et `landing_speed` ; `success_scale` du JSON
le rappelle. Une évaluation à `k ≠ 1` est un aperçu, pas un critère de passage.

## Mission de test — v0 : `Leo-Brush-Mission-SO101`

Évalue la politique de `Leo-Brush-SO101` sur un enchaînement **continu** de manœuvres : un épisode joue les étapes de
la mission l'une après l'autre, sans reset, chacune partant de l'état où la précédente a laissé le bras et le pinceau.
Tâche d'évaluation et de lecture, pas d'entraînement. Raisons et chiffres : `docs/missions.md`. Code :
`MISSION` et `BrushMissionEnvCfg` de `tasks/so101/maneuver_env_cfg.py`, `mission` de la commande `maneuver`
(`mdp/maneuver_cfg.py`, `mdp/maneuver.py`), évaluation dans `evaluation.py`.

Tout ce qui n'est pas dit ici est celui de la politique A v2 : scène, action, observations (39 et 49), récompenses,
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
- **Durée d'épisode** : 10 s par étape, soit 60 s (600 pas), troncature non terminale. Pas de limite par étape.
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
(`eval_solo.json` sans mission), `"checkpoint"` y étant `{<manœuvre>: <chemin>}`. Dossier courant : `outputs/solo/`.

**Politique unifiée** : sans `--checkpoint` ni `--solo`, le checkpoint évalué est l'unique `model_*.pt` de
`outputs/multi/` (meilleur checkpoint de `Leo-Brush-SO101`, sa run d'origine dans `source.txt`), et le résultat est
écrit à côté.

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
