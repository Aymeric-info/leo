# Bilan de la politique A et plan pour finir la phase « politique de conduite »

Écrit le 13/11/2026, sur la branche `feat/brush-env-v0`. Ce document fait le point sur la politique A
(manipulation du pinceau), la compare à ce qui se fait en 2026, traite la modélisation du pinceau (la pointe
manque) et liste ce qu'il faut changer pour finir la phase. Il ne modifie aucun contrat : chaque changement
proposé ici passera par `CONTRACTS.md` au moment où il sera codé.

But de la phase : **une seule politique, plusieurs missions primaires** — déplacer la pince de A à B, saisir
le pinceau, le porter, le tremper dans la peinture (une couleur, noire), le reposer doucement dans le bocal.

## 0. Suite donnée (14/11/2026)

Ce bilan décrit l'état d'avant la v1.4. Depuis :

| Point du bilan | État | Où |
|---|---|---|
| Étape 1 (arrêt anticipé, cibles atteignables, évaluation de *ranger*, succès final) | fait en v1.4 | `so101.md`, *v1.4* |
| *Ranger* doux, cible qui change, `move` main vide | fait en v1.4 ; `move` est une banque de *porter* (`jar_hand_anywhere`) | `so101.md`, *v1.4* |
| Étape 2, pinceau à pointe et palette noire | fait en v1.5 ; sonde de contact et d'inertie mesurée, inertie ajoutée ramenée à 3e-4 kg·m² après la masse | `so101.md`, *v1.5* |
| Étape 3, *tremper* | fait en v1.5, comme une banque de *porter* (`held_above_paint`) | `so101.md`, *v1.5* |
| Bras lent, épisodes de 10 s | fait en v1.6 | `so101.md`, *v1.6* |
| Experts par manœuvre | jugés bons sur toutes les missions (14/11). Dernières évaluations dans `outputs/` : *saisir* 98,8 % et 98,6 % (v1.4, `2026-11-13_grasp-switch`), *ranger* 99,8 % et 99,1 % (v1.4, `2026-11-13_stow-soft`), *porter* 93 à 99,6 % sur ses trois banques tenues, main vide 99,8 % pince fermée, *tremper* 75,7 % (v1.5, `2026-11-14_carry-tip`, `model_1100`) | `so101.md`, *v1.5* |
| Étape 4, fusion et observations v2 | **codée en v2** : `Leo-Brush-SO101`, manœuvre de chaque épisode tirée par DRATS, avantages normalisés par manœuvre, `target_gap` et `last_action` ; smoke passé, **non entraînée** | `drats.md`, `CONTRACTS.md` *v2* |
| Étape 4, historique court et `brush_hold` hors capteurs de contact | reportés à l'étape 5 : ce sont des grandeurs de transfert | `drats.md` |
| Étape 5 (durcissement) | non commencée | — |
| Étape 6.1, évaluation en chaîne | **codée** (14/11) : tâche `Leo-Brush-Mission-SO101`, passage d'étape au succès, sortie par étape ; en attente d'une politique unifiée entraînée | `missions.md` |

Prochaine action : ré-enregistrer les banques de *saisir* et *ranger* (encore celles du 03/11), puis la première run de
`Leo-Brush-SO101` (`drats.md`, *Avant la première vraie run*).

## 1. En bref

- **Le socle est sain.** Recette OmniReset (banques de départ, récompense commune, critique asymétrique),
  curriculum, arrêt anticipé, évaluation par banque avec intervalle de confiance : la méthode est celle de
  l'état de l'art et le code est propre. Rien n'est à jeter.
- **Une manœuvre sur trois est validée.** *Saisir* passe (98 %). *Porter* échoue de peu (87 % et 86 % sur deux
  banques, seuil à 90 %). *Ranger* n'a jamais été évalué et lâche le pinceau trop vite.
- **Il manque deux manœuvres** sur les cinq visées : *tremper* et *déplacer la main vide*.
- **La politique n'est pas encore multi-mission.** Le one-hot est dans l'observation, mais la commande, les
  banques, le succès et les récompenses sont réglés pour une manœuvre par tâche. C'est le plus gros chantier
  de code.
- **Le pinceau simulé n'est pas le vrai.** Un bâton de 2 cm de diamètre sans pointe, avec une inertie ajoutée
  60 fois supérieure à la sienne. La pointe est nécessaire pour *tremper* : sans elle, un contact rigide fait
  pivoter le pinceau dans la pince.
- **Rien n'est encore fait pour le transfert** : observations exactes, sans bruit ni retard ; la cible
  articulaire cumulée, que la politique commande, ne lui est pas montrée.

Ordre recommandé (détail en section 6) : fiabiliser l'existant, refaire le pinceau, ajouter les manœuvres,
fusionner, durcir, évaluer en chaîne. Le pinceau passe avant la fusion parce qu'il invalide les banques et
tous les checkpoints : autant ne payer ce prix qu'une fois.

## 2. Où en est la politique A

| Mission visée | Manœuvre | État | Mesure |
|---|---|---|---|
| Saisir le pinceau dans le bocal | `grasp` | **validée** | modèle 599 : 98,5 % et 98,2 % sur 1 024 épisodes par banque |
| Porter le pinceau de A à B | `carry` | **échoue de peu** | modèle 3000 : 96,1 % · 87,4 % · 86,0 % (`held_near_target`, `held_anywhere`, `held_in_jar`) |
| Reposer le pinceau dans le bocal | `stow` | **non évaluée** | arrêt anticipé à 2 993 itérations, 95,5 % et 89,7 % en entraînement ; aucun `eval_model_*.json` |
| Tremper dans la peinture | — | **absente** | — |
| Déplacer la pince vide de A à B | — | **absente** | couverte en partie par `grasp` (main n'importe où vers la prise) |
| Une seule politique pour tout | `Leo-Brush-SO101` v2 | **non commencée** | — |

Trois remarques sur ces chiffres :

- La run de *porter* (`2026-11-03_carry-clamp`) s'est arrêtée vers l'itération 3 043 sur 4 000 ; le dernier
  checkpoint est le 3000. Elle n'a pas été menée au bout.
- L'arrêt anticipé se déclenche à 0,85 (`EARLY_STOP` de `dali/rsl_rl_ppo_cfg.py`), le critère de passage est
  à 0,90 (`PASS_RATE` de `isaacbrush/evaluation.py`). L'entraînement peut donc s'arrêter sur une politique qui
  ne passe pas : c'est ce qui est arrivé à *ranger* (89,7 % sur `held_above_jar`).
- *Ranger* réussit par un lâcher à 3 cm du fond après une descente de 4 cm en 0,2 s (`docs/so101.md`). Le
  critère de succès ne regarde pas la vitesse : « doucement » n'est ni récompensé ni mesuré.

## 3. Analyse du code

### 3.1 Ce qui est solide

- **Deux points pour décrire le pinceau** (haut et pointe) et un `target_offset` commun aux manœuvres : la
  même observation et la même récompense servent partout. C'est ce qui rend la fusion possible.
- **Banques de départ validées par la simulation** et tirées par un curriculum qui garde les banques faciles
  dans le mélange. La part initiale de 0,8 règle le blocage observé sur *saisir* v1.
- **Action en incrément de cible articulaire** : une action nulle tient la pose, comme un servo. C'est aussi
  le mode de commande du seul transfert publié sur ce bras (voir 4.3).
- **Physique du contact mesurée, pas supposée** : cône elliptique, `impratio` 10, `condim` 4, consigne de
  fermeture au-delà du pinceau. Chaque réglage a sa mesure dans `docs/`.
- **Critique asymétrique** (vitesse du pinceau, forces, masse, frottement) et écart-type d'action prédit.
- **Évaluation déterministe par banque** avec intervalle de Wilson, séparée de l'entraînement.
- **Séparation monde / tâche / agent** respectée, tests sans simulateur pour la logique pure.

### 3.2 Manœuvres et commande

- `ManeuverCommand` (`mdp/maneuver.py`) porte **une manœuvre pour tous les environnements** : `cfg.maneuver`
  est une chaîne, et `target_points_b`, `hold_command` et `_resample_command` branchent dessus. Le one-hot est
  un tenseur constant. `success_radius` et `success_hold` sont des scalaires de la tâche.
- Les différences entre tâches sont faites en retirant des termes dans `__post_init__` (`BrushGraspEnvCfg`
  met `brush_dropped`, `dropped` et `release` à `None`). Une politique fusionnée demande que ces termes se
  masquent par environnement.
- `MultiResetManager` (`mdp/reset_banks.py`) lit un seul dossier de banques et tient un seul curriculum.
  `docs/curriculum.md` décrit déjà le tirage à deux niveaux à écrire (manœuvre, puis banque).
- La cible est tirée une fois par épisode (`resampling_time_range` à 1e6 s). La politique n'a donc jamais vu
  une cible changer en cours d'épisode, ce que l'orchestrateur fera en permanence.
- Un épisode dure 16 s et le succès ne le termine pas. Une manœuvre prend 2 à 4 s : les trois quarts des
  échantillons servent à tenir la pose finale. C'est utile (tenir fait partie de la mission) mais c'est du
  temps qui pourrait servir à enchaîner une seconde cible.

### 3.3 Observations

- **Aucun bruit, aucun retard, aucun historique** (`enable_corruption = False`). Le contrat annonce que les
  grandeurs de vision seront bruitées, retardées et parfois perdues ; rien n'est codé.
- **La cible articulaire cumulée n'est pas observée.** L'action ajoute un incrément à une cible interne
  (`IncrementalJointPositionAction._target`). La politique voit `joint_pos`, pas cette cible. Dès que le bras
  appuie sur quelque chose (paroi du bocal, palette), la cible s'éloigne de la position sans que la politique
  le sache : l'effort qu'elle applique lui est invisible. L'écart `cible − position` est connu sur le vrai
  bras (c'est la commande envoyée) et coûte 5 dimensions.
- **`arm_vel` est la vitesse exacte du simulateur.** Sur le vrai bras, ce sera une différence finie de
  cinématique directe à 10 Hz sur des encodeurs à jeu : une grandeur bruitée et en retard d'un pas.
- **`brush_hold` vient des capteurs de contact**, que le SO-101 n'a pas (écart déjà noté au contrat).
- La dernière action n'est pas observée. OmniReset, Lift d'Isaac Lab 3 et Hebero la donnent tous à l'acteur.

### 3.4 Récompenses, succès, terminaisons

- `target_dist` a une échelle de 10 cm : près du but, 1 mm vaut 0,01 de récompense. Suffisant pour *porter*
  (4 à 5 mm d'écart final), à surveiller pour *tremper* où la cible est une touche de 2,4 cm.
- **Aucun terme de vitesse du pinceau** : c'est la cause de la descente brusque de *ranger*.
- `release` (+10) et `dropped` (−50) donnent à *ranger* et *porter* des retours d'une autre échelle que
  *saisir*. Sans précaution, la manœuvre aux retours les plus dispersés dominera le gradient de la politique
  fusionnée (voir 4.2).
- Le succès est collant : 10 pas consécutifs n'importe quand dans l'épisode. Une politique qui réussit puis
  lâche compte comme un succès. L'orchestrateur, lui, reprend la main sur l'état **final**.
- `brush_dropped` termine l'épisode dès que la pince est commandée ouverte : net et efficace.

### 3.5 Physique et monde

- **Pinceau** (`leo/brush/scene.py`) : capsule de 2 cm de diamètre et 22 cm, 40 g. Un pinceau rond réel fait
  plutôt 7 à 10 mm de diamètre et 8 à 15 g (ordres de grandeur, à mesurer sur le pinceau acheté). La prise
  standard et la consigne de fermeture (−0,10 rad) ont été mesurées sur le manche de 2 cm : elles ne valent
  pas pour un manche de 8 mm.
- **Inertie ajoutée** : 0,01 kg·m² sur les trois termes diagonaux (`BRUSH_ADDED_INERTIA`). L'inertie
  transverse réelle du bâton est m·L²/12 = 1,6e-4 kg·m² : elle est multipliée par 60 (par 300 à la masse
  randomisée la plus basse). Le pinceau simulé résiste donc aux rotations bien plus que le vrai, et le couple
  qu'il renvoie dans la pince pendant un mouvement rapide est faux. La divergence d'origine venait de
  l'inertie **axiale** (2e-6 kg·m²) ; `policy_a_v0.md` note que 1e-3 suffisait.
- **Pas de pointe** : ni visuelle, ni physique.
- **Palette** : trois touches (rouge, jaune, bleu), purement visuelles, sans collision. La phase n'en demande
  qu'une, noire.
- **Randomisation** : frottement et masse au démarrage seulement. Rien sur les gains des servos, le retard de
  commande, ni la position perçue des objets.
- Les gains de l'USD `so101_new_calib_SysID` viennent d'une identification faite par d'autres sur un autre
  exemplaire du bras. À confronter au vôtre.

### 3.6 Cibles de *porter* : hypothèse sur le plafond à 87 %

Une cible est gardée si le centre des pads est à moins de 0,4 m de l'épaule (`sample_carry_targets`). Ce test
ne regarde ni les butées ni l'orientation. Or le bras a 5 articulations : la position des pads (3) et la
direction de l'axe (2) fixent toute la configuration, sans marge. Avec une inclinaison tirée jusqu'à 30° dans
un cap quelconque, une part des cibles est probablement hors d'atteinte. `so101.md` le signale : la portée
est vérifiée par IK jusqu'à 8 cm de hauteur, pas jusqu'à 15 cm.

Indice : sur `held_anywhere`, la distance finale moyenne est de 5 mm et le pinceau est tenu à 100 %, mais le
succès est de 87 %. Les échecs ne sont pas des pinceaux lâchés. **C'est une hypothèse** : elle se vérifie en
passant les cibles tirées dans `banks/kinematics.inverse_kinematics` (script dans le dossier de la run).

Pour `held_in_jar` (86 %, tenu à 96 %, distance 2,1 cm), l'échec vient plutôt de l'extraction : 4 % de
pinceaux perdus, sans doute contre la paroi.

### 3.7 Réseau et algorithme

MLP 512-256-128-64, PPO de RSL-RL 5.5.1, réglages d'OmniReset : rien à changer pour les tâches séparées.
*Saisir* converge en 20 minutes, *porter* tourne à 17 000 pas par seconde avec 1 024 environnements. La
mémoire mesurée (3,9 Go à 1 024, 5,2 Go à 4 096 sur la version Franka) laisse de la place pour 4 096
environnements, ce qui comptera pour la fusion.

## 4. Ce qui se fait en 2026

### 4.1 Départs diversifiés et RL à grande échelle

**OmniReset** (Yin et al., ICLR 2026), dont le projet reprend la recette : quatre familles de départs
(atteinte, près de l'objet, prise stable, près du but), générées hors ligne et validées par collision puis
quelques pas de simulation ; une récompense unique ; aucun curriculum ; aucune démonstration.

Ce que le papier fait et que le projet ne fait pas encore :

| OmniReset | Leo aujourd'hui |
|---|---|
| Acteur avec dernières actions et historique de 5 pas | ni l'un ni l'autre |
| Identification du bras réel (frottement, armature, retard moteur) par chirps, méthode PACE | gains de l'USD repris tels quels |
| Randomisation : retard moteur de 0 à 2 pas, gains ×0,8 à ×1,2, frottement et masse | frottement et masse seulement |
| Échelle d'action réduite pour le transfert, par un curriculum conditionné au succès | échelle fixe |
| Terme de succès dans la récompense | succès hors récompense (choix assumé dans `policy_a_v0.md`) |

Deux réserves. OmniReset entraîne **une politique par tâche** et les enchaîne par un script ; il ne dit rien
de l'entraînement multi-tâche. Et les chiffres de son annexe (poids, plages de randomisation) me sont
parvenus par un résumé automatique : à relire dans le papier avant d'en reprendre un.

Le papier rapporte aussi qu'un retard de 60 ms dégrade nettement ses politiques réelles. À 10 Hz, un pas de
retard vaut 100 ms : le retard doit être dans l'entraînement.

### 4.2 Une politique, plusieurs tâches

**Hebero / DGPO** (Zhang et al., NVIDIA, 2026) entraîne une politique sur 40 tâches hétérogènes dans Isaac
Lab. Résultats utiles ici :

- PPO multi-tâche naïf : 50,8 % de succès moyen. Avec pondération des pertes par le retard de succès de chaque
  tâche et clonage adaptatif : 90,1 %. **L'équilibrage entre tâches est ce qui compte**, pas l'architecture
  (un MLP 512-256-128 partagé, conditionné par un code de tâche).
- La pondération est tirée du taux de succès par tâche, « indépendant de l'échelle de récompense ».
- Sur le vrai robot : une politique **à entrée d'état**, alimentée par une perception externe (estimation de
  pose), atteint 82,5 % sur quatre tâches sans réentraînement. C'est exactement l'architecture de Leo
  (`rembrandt-vision` fournit l'état) : la distillation vers une politique image n'est pas un passage obligé.

**Isaac Lab 3 livre un exemple complet** dans le checkout local :
`isaaclab_tasks/contrib/multitask_manipulation/`. Trois tâches, un one-hot, et surtout `TaskBalancedPPO`
(`agents/ppo.py`, une centaine de lignes) : PPO qui **normalise les avantages séparément par tâche**, en
lisant le one-hot dans l'observation. Il fonctionne avec un MLP ordinaire et se branche par son nom de classe
dans la configuration du runner. C'est la réponse directe au déséquilibre noté en 3.4.

Deux voies pour fusionner :

| Voie | Principe | Pour | Contre |
|---|---|---|---|
| **Entraînement conjoint** (recommandé) | une run sur l'union des banques, manœuvre tirée par environnement, avantages normalisés par manœuvre, un curriculum par manœuvre | un seul mécanisme ; les manœuvres partagent déjà scène, action, observation et récompense ; chaque expert converge en 20 min à 1 h 30 | une manœuvre peut rester à la traîne |
| Distillation des experts | cloner les experts (RSL-RL fournit `Distillation`), puis PPO | part de politiques qui marchent | deux étapes, des experts à maintenir à chaque changement de contrat |

Le plan de `policy_a_v0.md` prévoyait la distillation. Je recommande d'essayer d'abord l'entraînement
conjoint : avec 5 manœuvres homogènes on est loin des 40 tâches hétérogènes où PPO naïf s'effondre, et la
distillation reste disponible en repli sans rien changer à l'environnement.

### 4.3 Transfert sur SO-100 / SO-101

Le résultat publié le plus proche est `lerobot-sim2real` (ManiSkill3) : PPO en simulation, déployé sans
réentraînement sur un SO-100 réel, avec une **commande en incrément de cible articulaire**, la même que la
nôtre. Le chiffre de 91,6 % de saisies réussies circule, mais je ne l'ai trouvé que dans un résumé tiers. Je
n'ai rien trouvé de publié sur le jeu mécanique ou le retard des servos STS3215 : ce sera à mesurer.

Isaac Lab 3 fournit le bras (`SO101_CFG`, gains identifiés) et note dans sa propre documentation que les 5
degrés de liberté interdisent une pose 6D : position exacte, orientation au mieux. C'est cohérent avec le
choix des deux points.

## 5. Le pinceau

### 5.1 Comment les robots peintres modélisent le pinceau

Aucun des travaux trouvés ne simule les poils pour apprendre :

- **FRIDA** (Schaldenbrand et al.) : pas de physique. Un modèle de trait différentiable, appris sur des
  photos de traits réels (*real2sim2real*).
- **Jia et Manocha, 2023** (RL pour manier un pinceau) : simulateur de traits fondé sur MyPaint, la largeur
  du trait est un paramètre d'action. La relation entre la hauteur du pinceau et la largeur du trait est
  **étalonnée sur le vrai robot** par analyse d'image, sans capteur de force. Limite rapportée : la plage de
  déformation utile du pinceau est étroite.
- **Calligraphie robotisée** (Wang et al., 2019 ; Lam et Yam) : pinceau « virtuel », une empreinte dont le
  rayon est une fonction de la hauteur du pinceau, parfois de son inclinaison.
- **Karimov et al., 2024** : le modèle le plus physique. Chaque poil est une poutre élastique ; le centre de
  l'empreinte **traîne derrière** l'outil pendant le mouvement ; étalonnage par empreintes. Je n'ai pas pu
  lire le texte complet (accès refusé), seulement son résumé.

Conclusion : le dépôt de peinture est une **fonction étalonnée** de l'enfoncement, de l'inclinaison, de la
vitesse et de la charge. La physique n'a à fournir que deux choses : une pointe qui **cède** au contact, et
un enfoncement mesurable.

### 5.2 Options dans Isaac Lab 3 / Newton

| Option | Ce que c'est | Verdict |
|---|---|---|
| A. Pointe visuelle seule | manche, virole et touffe en primitives, collision du manche inchangée | rendu propre en une heure, mais *tremper* reste un contact rigide |
| **B. Pointe rigide à contact souple** | la touffe est un collisionneur du même corps rigide, avec ses propres paramètres de contact MuJoCo (`solref`, `solimp`, `priority` de `MujocoCollisionCfg`) : elle s'enfonce de quelques millimètres sous une faible force | **recommandé pour cette phase** : aucun degré de liberté en plus, le pinceau reste un `RigidObject`, les banques gardent leur format |
| C. Touffe articulée | le pinceau devient une articulation : manche, puis 1 ou 2 segments de touffe liés par une rotule à ressort amorti (modèle pseudo-rigide d'une poutre) | pour la politique B : donne la flexion et la traînée. Change le format des banques, demande de l'armature sur les segments légers |
| D. Câbles Newton (VBD) | chaque mèche est une tige déformable | **à écarter** : d'après la documentation locale, une extrémité de câble se fixe par une rotule, pas par un encastrement — une mèche ne peut pas être tenue dans la virole ; un seul câble par objet ; expérimental |
| E. Volume déformable (VBD couplé à MJWarp) | la touffe est un maillage tétraédrique | à écarter pour l'instant : couplage expérimental, coût élevé à 1 024 environnements sur 12 Go |

L'option B s'appuie sur le fait que MuJoCo traite déjà le contact comme une contrainte souple. L'enfoncement
de la pointe sous la surface, qui se lit par simple géométrie (hauteur de la pointe moins hauteur de la
surface), joue le rôle de la compression des poils : la politique B en tirera la largeur du trait, *tremper*
en tire « la pointe est dans la peinture ». **À vérifier par une sonde avant tout** : que MJWarp, dans cette
version, applique bien les `solref` et `solimp` par collisionneur. La compétence
`prepare-assets-for-newton` les liste comme exposés et demande de mesurer.

### 5.3 Géométrie proposée

Le pinceau devient un `CompoundCfg` (le spawner de `leo.brush.compound`, déjà utilisé pour la palette et le
bocal), un seul corps rigide, trois parties :

| Partie | Forme | Collision | Matériau visuel |
|---|---|---|---|
| Manche | capsule ou cylindre au diamètre réel | oui, `condim` 4 comme aujourd'hui | bois laqué : `PreviewSurfaceCfg` peu rugueux, ou un MDL de bois (`MdlFileCfg`) |
| Virole | cylindre, 25 à 30 mm | oui | métal : `metallic` 1, rugosité 0,3 |
| Touffe | cône (`ConeCfg`), 20 à 28 mm | oui, contact souple, frottement plus faible | sombre et mat ; noire une fois chargée |

- Les dimensions sont celles du **pinceau acheté**, mesurées au pied à coulisse et à la balance. La masse et
  l'inertie se déduisent de la géométrie.
- La **pointe** du contrat devient l'extrémité de la touffe au repos ; le **haut** reste le bout du manche.
  Les deux points restent sur l'axe : les termes MDP ne changent pas, seule `brush_length` change.
- L'inertie ajoutée ne porte plus que sur le terme **axial**, à la plus petite valeur stable. À vérifier par
  la sonde d'actions aléatoires de `policy_a_v0.md` (160 pas, 256 environnements, aucun NaN).
- Pour un rendu plus fin (manche galbé), une forme de révolution faite dans Blender remplace les primitives
  **visuelles** ; les collisionneurs restent des primitives.
- Changer la couleur de la touffe par environnement quand elle est chargée demande deux prims de touffe dont
  on bascule la visibilité, ou de renoncer à `replicate_physics`. À ne faire que si une vidéo le demande.

### 5.4 Le manche fin et la pince : décision à prendre

La poche des mâchoires serre un cylindre de 2 cm. Un manche de 8 mm n'y sera pas tenu de la même façon.

- **Manchon imprimé** de 2 cm de diamètre sur la zone de prise du vrai pinceau (recommandé). La prise
  standard, les mesures de serrage et la géométrie de main restent valables ; un manchon à méplats peut même
  rendre la prise répétable en rotation.
- Sinon, refaire la mesure de prise de `so101.md` (84 départs, fermeture, levée) avec le manche fin, et
  accepter une prise différente.

### 5.5 Étalonnage sur le vrai pinceau

Deux mesures suffisent, sans capteur de force sur le bras :

1. Pinceau appuyé verticalement sur une balance de cuisine, à hauteurs connues : courbe force / enfoncement.
   Elle règle le contact souple.
2. Empreintes sur papier aux mêmes hauteurs : courbe largeur / enfoncement. Elle servira à la toile simulée
   de la politique B. C'est la méthode de Jia et Manocha et des modèles de calligraphie.

## 6. Ce qu'il faut faire

Chaque étape a un critère de passage. Les étapes 2 à 5 changent le contrat : elles forment ensemble la
**v2** (`Leo-Brush-SO101`), à écrire dans `CONTRACTS.md` au fur et à mesure.

### Étape 1 — Fiabiliser l'existant (pas de changement de contrat)

1. **Aligner l'arrêt anticipé sur le critère de passage** : `EARLY_STOP["threshold"]` au-dessus de
   `PASS_RATE` (par exemple 0,93 contre 0,90, l'entraînement étant stochastique et l'évaluation
   déterministe).
2. **Mesurer la part de cibles de *porter* hors d'atteinte** par IK (script dans le dossier de la run). Si
   l'hypothèse de 3.6 tient, filtrer les cibles tirées par l'IK analytique plutôt que par la seule distance à
   l'épaule.
3. **Évaluer *ranger*** (modèle 2993) avec `scripts/evaluate_policy.py`.
4. **Ajouter le succès final** à l'évaluation : condition de succès vraie au dernier pas, à côté du succès
   collant (un champ de plus dans `eval_model_<n>.json`, donc une ligne au contrat).

Passage : *porter* au-dessus de 90 % sur ses trois banques, ou la cause de l'échec identifiée.

### Étape 2 — Pinceau v2 (monde, `isaaclab/`)

1. Choisir et mesurer le vrai pinceau ; trancher le manchon (5.4).
2. Sonde de contact souple : un pinceau, une table, enfoncement mesuré contre force (dossier de run).
3. `leo/brush/scene.py` : pinceau en `CompoundCfg` à trois parties, masse et inertie déduites, inertie
   ajoutée réduite au terme axial ; palette à une touche noire, élargie si la précision de *tremper* le
   demande.
4. Si le manche change de diamètre sans manchon : refaire la mesure de prise standard.
5. Ré-enregistrer toutes les banques (`scripts/record_reset_banks.py`).

Passage : sonde d'actions aléatoires sans divergence ; taux de candidats gardés par banque comparable à
l'actuel ; pinceau tenu pendant une levée (mesure de serrage de `so101.md` refaite).

### Étape 3 — Manœuvres manquantes (`isaacbrush/mdp`)

Les trois ajouts gardent le formalisme des deux points : aucune observation propre à une manœuvre.

**`dip` — tremper.** Sur le modèle de *ranger*, dont la consigne `h` change en cours d'épisode : ici c'est la
cible qui change.

- Phase 1 : pointe sur la touche de peinture, enfoncée d'une profondeur visée, haut à la verticale.
- Quand la pointe est restée dans la touche, enfoncement dans sa plage, pendant N pas : le pinceau est
  **chargé**, et la cible passe à un point quelques centimètres au-dessus de la touche (phase 2).
- Succès : chargé, pointe et haut à leur cible finale, pinceau tenu, **et écart à la prise standard resté sous
  une tolérance** — la politique B suppose cette prise, un pinceau qui a pivoté en appuyant est un échec.
- Terminaison d'échec `brush_dropped`, comme *porter*.
- Banques : `held_above_palette` (proche), `held_anywhere` (loin). L'état chargé pourra aussi nourrir une
  banque de *porter*.
- Dans la réalité, « chargé » viendra de la vision (le contrat le prévoit déjà).

**`move` — main vide de A à B.** Les deux points suivis sont ceux du **pinceau virtuel** de la main : la
position qu'auraient le haut et la pointe en prise standard (`grasp_points_b`, déjà calculée). La cible est
tirée comme celle de *porter*, plus une pose de parking. Pince ouverte ou fermée selon la banque ; succès sans
condition sur `brush_hold`. Banques : main n'importe où, pinceau dans le bocal.

**`stow` doux.** Trois changements :

- `release` n'est payé que si la vitesse de la pointe est sous un seuil au moment de l'ouverture ;
- une pénalité sur la vitesse du pinceau quand la pointe est sous le bord du bocal (grandeur de simulation,
  utilisable en récompense) ;
- le succès exige une vitesse d'arrivée au fond sous un seuil, loguée dans l'évaluation.

**Cible qui change en cours d'épisode** (*porter* et *move*) : après un succès tenu, une nouvelle cible est
tirée. L'épisode de 16 s sert alors à deux ou trois trajets, et la politique apprend ce que l'orchestrateur
lui demandera.

Passage : chaque manœuvre nouvelle, entraînée seule, au-dessus de 90 % sur ses banques ; vitesse d'arrivée de
*ranger* sous le seuil dans plus de 90 % des épisodes.

### Étape 4 — Observations v2 et fusion

À faire **en même temps** : les deux changent la dimension d'entrée, donc tous les checkpoints.

Observations de l'acteur :

| Changement | Dim | Raison |
|---|---|---|
| `maneuver` : one-hot à 5 | +2 | *tremper*, *déplacer* |
| `target_gap` : cible articulaire cumulée − position, 5 articulations | +5 | rend l'effort de contact visible (3.3) |
| `last_action` | +6 | pratique commune ; nécessaire dès qu'il y a un retard d'action |
| historique court sur le groupe (3 à 5 pas), à la place de `arm_vel` exact | selon le choix | vitesse et retard se lisent dans l'historique ; `arm_vel` simulé n'existe pas tel quel sur le vrai bras |
| `brush_hold` remplacé par une grandeur de vision ou de servo | 0 | écart déjà au contrat ; candidat : mâchoire commandée fermée et arrêtée au-dessus de l'angle de contact |

Fusion :

1. **`ManeuverCommand` par environnement** : un indice de manœuvre par environnement ; cible, consigne `h`,
   rayon de succès et tenue finale indexés par cet indice ; tirage de cible par groupe de manœuvre.
2. **`MultiResetManager` à deux niveaux** : il tire la manœuvre, puis la banque avec le curriculum de cette
   manœuvre (une `BankCurriculum` par manœuvre, comme prévu dans `curriculum.md`). La commande lit la manœuvre
   tirée, comme elle lit déjà la banque pour `near_start_banks`.
3. **Termes masqués par manœuvre** au lieu d'être retirés par tâche : `brush_dropped`, `dropped`, `release`.
4. **Une seule tâche `Leo-Brush-SO101`** paramétrée par la liste de ses manœuvres. Une liste d'une manœuvre
   redonne un expert : les trois tâches actuelles deviennent des cas particuliers, pas un second mécanisme.
5. **Agent** (`dali/rsl_rl_ppo_cfg.py`) : `TaskBalancedPPO` d'Isaac Lab, nommé par sa chaîne, avec la tranche
   du one-hot dans l'observation. `dali` n'importe toujours pas `isaacbrush`. 4 096 environnements.
   *Fait le 14/11/2026, avec en plus le tirage des manœuvres par DRATS au lieu des parts égales : `drats.md`.*
6. **Arrêt anticipé et logs** : `Metrics/<manœuvre>/bank/<banque>/success_rate`,
   `Curriculum/<manœuvre>/level`.

Passage : chaque manœuvre de la politique fusionnée au-dessus de 90 % sur chacune de ses banques, en
évaluation déterministe. Repli si une manœuvre reste à la traîne : pondérer le tirage des manœuvres par leur
retard de succès (l'idée de DGPO), puis seulement la distillation.

### Étape 5 — Durcissement pour le transfert

Activé par un curriculum conditionné au succès, pour ne pas casser l'apprentissage initial (le mécanisme
`modify_term_cfg` de Lift, dans le checkout, fait exactement cela pour le bruit d'observation).

| Quoi | Comment | Chiffres |
|---|---|---|
| Bruit sur les grandeurs de vision (pinceau, bocal, palette) | bruit par terme d'observation | à fixer avec `rembrandt-vision` |
| Perte du pinceau (caché par la pince) | dernière valeur vue gardée, avec une probabilité par pas | à fixer |
| Bruit sur `joint_pos` | bruit par terme | résolution et jeu des STS3215, à mesurer |
| Retard d'action | 0 à 2 pas de contrôle, tiré par épisode | plage d'OmniReset, à confronter à la mesure |
| Gains des servos, frottement articulaire, armature | randomisation au démarrage | ×0,8 à ×1,2 comme point de départ |
| Position des objets perçue ≠ réelle | décalage par épisode sur `jar_pos` et les cibles | à fixer |
| Critique | garde les valeurs exactes | — |

Et sur le vrai bras, dès qu'il est disponible : rejouer des chirps articulaires et comparer à la simulation
(l'identification PACE d'OmniReset ramène l'erreur de suivi de 7° à moins de 2°).

Passage : succès au-dessus de 85 % par banque sous randomisation complète.

### Étape 6 — Évaluation en chaîne et gel

L'orchestrateur enchaînera les manœuvres sans reset. Or les banques sont construites analytiquement : rien ne
garantit que l'état où *saisir* s'arrête ressemble à un état de `held_in_jar`.

1. **Évaluation en chaîne** dans `isaacbrush/evaluation.py` : *saisir*, *porter* au-dessus de la palette,
   *tremper*, *porter* au-dessus de la feuille, *porter* au-dessus du bocal, *ranger*, la consigne changeant
   quand le succès de l'étape est tenu. Sortie : succès de la chaîne complète et étape de rupture.
2. Si une transition casse : enregistrer une banque à partir des états finaux réels de la manœuvre précédente
   (le chaînage par la simulation, que `policy_a_v0.md` avait écarté parce que la prise était connue
   analytiquement).
3. Geler le contrat v2 ; test de contrat dans `dali-rl/tests/` (dimensions d'observation et d'action,
   ordre du one-hot).

Passage de la phase : **chaîne complète réussie dans plus de 80 % des essais**, chaque manœuvre au-dessus de
90 % isolément.

### Ce qu'il ne faut pas faire maintenant

- Simuler les poils (câbles, volumes déformables) : expérimental, coûteux, et la littérature s'en passe.
- Distiller vers une politique image : `rembrandt-vision` fournit l'état, et Hebero montre qu'une politique à
  entrée d'état avec perception externe se transfère.
- Passer à un contrôle cartésien : 5 degrés de liberté, et la commande articulaire incrémentale est celle du
  seul transfert publié sur ce bras.
- *Essuyer* et le changement de couleur : hors de la phase (une seule couleur).

## 7. Décisions à prendre

| Question | Recommandation |
|---|---|
| Quel pinceau réel, et manchon de 2 cm ou prise sur manche fin ? | manchon imprimé (5.4) |
| « Déposer doucement au-dessus du bocal » : ranger **dans** le bocal en douceur, ou poser en travers du bord ? | j'ai supposé « dans le bocal » ; l'autre lecture est une manœuvre de plus |
| Peinture : touche plate sur la palette, ou godet ? | touche unique élargie d'abord ; un godet est plus simple dans la réalité mais ajoute des parois à éviter |
| Fusion : entraînement conjoint ou distillation ? | conjoint, distillation en repli (4.2) — **décidé** : conjoint, manœuvres tirées par DRATS (`drats.md`) |
| `move` main vide : dans la phase ? | oui, c'est la première mission de la liste et elle coûte peu |

## 8. Sources

- Yin, Westenbroek et al., *Emergent Dexterity via Diverse Resets and Large-Scale Reinforcement Learning*
  (OmniReset), ICLR 2026 — <https://arxiv.org/abs/2603.15789>. Annexes lues par résumé automatique.
- Zhang et al., *A GPU-Parallel Framework for Heterogeneous Multi-Task Reinforcement Learning* (Hebero, DGPO),
  2026 — <https://arxiv.org/abs/2606.03335>. Sections tardives lues par résumé automatique.
- Jia et Manocha, *Sim-to-Real Brush Manipulation using Behavior Cloning and Reinforcement Learning*, 2023 —
  <https://arxiv.org/abs/2309.08457>.
- Corrado, Huang et Hanna, *Distributionally Robust Multi-Task Reinforcement Learning via Adaptive Task Sampling*
  (DRATS), 2026 — <https://arxiv.org/abs/2605.14350>. Lu en entier pour la v2 (14/11/2026).
- Schaldenbrand et al., *FRIDA: A Collaborative Robot Painter with a Differentiable, Real2Sim2Real Planning
  Environment* — <https://arxiv.org/abs/2210.00664>. Non relu pour ce bilan.
- Karimov et al., *Physically Motivated Model of a Painting Brush for Robotic Painting and Calligraphy*,
  Robotics 2024 — <https://www.mdpi.com/2218-6581/13/6/94>. Résumé seulement.
- Wang et al., modèle de pinceau virtuel pour la calligraphie robotisée — <https://arxiv.org/abs/1911.08002>.
  Résumé seulement.
- Tao et al., *ManiSkill3* (transfert sans réentraînement sur SO-100, commande en incrément de cible
  articulaire) — <https://arxiv.org/abs/2410.00425>.
- Checkout local d'Isaac Lab 3 (`C:\il_test\IsaacLab`, commit du 28/10/2026) :
  `isaaclab_tasks/contrib/multitask_manipulation/`, `isaaclab_tasks/core/lift/`, `isaaclab_assets/robots/so101.py`,
  `docs/source/concepts/deformables.rst`, `docs/source/concepts/coupled_solvers.rst`,
  `skills/user/prepare-assets-for-newton/`.
- Runs lues : `outputs/2026-11-03_exp_grasp-clamp`, `2026-11-03_carry-clamp`, `2026-11-04_stow-release`.
