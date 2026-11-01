# Politique A v0 — manœuvres, observations, récompenses, entraînement

> **Version Franka.** Les choix de méthode (banques de départ, récompense, réseau, plan des runs) restent valables ; la géométrie de la main, l'action OSC, les observations (30 dimensions) et les chiffres mesurés sont ceux du Franka. Version SO-101 : `so101.md` et `CONTRACTS.md`.

Codée le 31/10/2026, pas encore entraînée. La politique A manipule le pinceau : le saisir, le porter, le
ranger. On reprend la recette OmniReset d'UWLab (resets diversifiés, récompense commune, action cartésienne,
MLP + PPO) en gardant la scène et la physique de la tâche v0 (`docs/brush_v0.md`). Le contrat est dans
`CONTRACTS.md` (*Politique A — v0*). Ce qui a changé en route par rapport à cette proposition est regroupé
dans *Mise en œuvre*, en fin de document.

## Ce qu'on reprend d'UWLab
OmniReset ([papier ICLR 2026](https://arxiv.org/abs/2603.15789), code dans
`uwlab_tasks/manager_based/manipulation/omnireset/`) : la couverture des états de départ compte plus
que le réglage de la récompense. Des banques de départs générées hors ligne (objet n'importe où,
main près d'une prise, objet tenu, objet presque à la cible) sont tirées à parts égales à chaque reset.

| Élément | Décision | Raison |
|---|---|---|
| Banques de resets + `MultiResetManager` | repris, porté dans `isaacbrush` (licence BSD-3) | cœur de la méthode ; remplace l'ADR et les curriculums de la v0 |
| Récompense commune à toutes les tâches | repris, simplifié : pas de terme de succès | une base commune aux manœuvres |
| Observations relatives à la cible | repris, réduit à 30 dimensions | c'est le `target_offset` |
| Action cartésienne + pince binaire à 10 Hz | repris, avec l'OSC d'Isaac Lab | l'OSC d'UWLab utilise un jacobien analytique propre à l'UR5e ; celui d'Isaac Lab lit jacobien et matrice de masse de Newton |
| MLP + PPO, écart-type d'action prédit | repris tel quel | `HeteroscedasticGaussianDistribution` est dans notre RSL-RL 5.5.1 |
| Critique asymétrique | repris, réduit | sans coût à l'exécution |
| Générateur de prises (Mittal 2023) | remplacé | une seule prise, la prise standard, définie analytiquement |
| Réglages PhysX | laissé | on reste sur Newton / MuJoCo-Warp, validé en v0 |
| Finetune sysid, distillation RGB | plus tard | pas encore de bras réel |
| Héritage de Lift (ADR, gravité progressive, nuage de points, contacts) | retiré | doublonne les banques ; les tâches partent de `ManagerBasedRLEnvCfg` avec la scène v0 |

On porte les fichiers utiles plutôt que d'installer `uwlab_tasks`, qui vise Isaac Sim 6.1, PhysX et
l'UR5e.

## Décisions communes
- Trois tâches entraînées séparément, puis fusionnées en une politique A.
- Contrôle à 10 Hz (décimation 12 sur une physique à 120 Hz), épisodes de 16 s (160 pas).
- **Une seule commande de pince**, symétrique sur les deux doigts : la pince s'ouvre ou se resserre,
  et on n'observe qu'un degré de liberté pour les deux doigts.
- Outil : le pinceau v0 (capsule de 22 cm).
- Banques stockées dans `dali-rl/outputs/reset_banks/<tâche>/`, non versionnées : elles sont
  générées une fois et servent à plusieurs runs.

## 1. Manœuvres

### Deux points pour décrire le pinceau
Le pinceau est décrit par deux points : son **haut** (bout du manche) et sa **pointe** (côté poils).
Toutes les cibles et tous les écarts portent sur ces deux points, qui donnent la position et l'axe
du pinceau sans dépendre de sa forme. Changer de pinceau ne change que ces deux points. Sur la capsule
v0, ce sont les deux extrémités de l'axe, à 22 cm l'une de l'autre. La rotation autour de l'axe n'est
pas décrite : le manche est symétrique.

### Prise standard
L'axe du pinceau est aligné avec l'axe d'approche de la main, les patins serrent le manche à environ
3 cm du haut (à fixer avec la géométrie des doigts), et la pointe sort sous les doigts. Main tournée
vers le bas, le pinceau a donc la pointe en bas, prêt à peindre. A produit cette prise, B la suppose,
à une tolérance près.

Elle fixe le sens de rangement : le pinceau est rangé **pointe au fond du bocal**, le haut dépasse de
12 cm, et la main le reprend par le haut, dans l'axe.

### Les trois manœuvres
| Manœuvre | Tâche Isaac Lab | `maneuver` | Cible du haut et de la pointe |
|---|---|---|---|
| Saisir | `Leo-Brush-Grasp-Franka` | `grasp` | leur position s'ils étaient en prise standard dans la main actuelle (la cible suit la main) |
| Porter A → B | `Leo-Brush-Carry-Franka` | `carry` | pointe en B, haut à 22 cm au-dessus le long d'une direction tirée (jusqu'à 30° de la verticale) |
| Ranger dans le bocal | `Leo-Brush-Stow-Franka` | `stow` | pointe 1 cm au-dessus du centre du fond du bocal, haut à la verticale au-dessus |

B est tiré au-dessus de la feuille, de la palette ou du bocal, avec la pointe entre 3 et 30 cm
au-dessus de la table.

```mermaid
flowchart LR
    J[pinceau dans le bocal] -->|saisir| H[en prise standard]
    H -->|porter A → B| B[pointe en B]
    B -->|porter| B
    B -->|ranger| J
```

L'état d'arrivée de chaque manœuvre est un état de départ de la suivante, ce qui permet de construire
les banques par chaînage.

### Banques de départ
Chaque banque est tirée à parts égales.

| Manœuvre | Banques |
|---|---|
| Saisir | pinceau dans le bocal, main n'importe où, pince ouverte · pinceau dans le bocal, main près de la prise standard ± bruit, pince ouverte ou fermée |
| Porter | pinceau en prise standard ± bruit, main n'importe où · pinceau tout juste saisi, encore dans le bocal · pinceau tenu près de B |
| Ranger | pinceau tenu n'importe où au-dessus de la table · pointe au-dessus de l'ouverture du bocal · pinceau partiellement dans le bocal |

Le bruit de prise (de l'ordre de ±1 cm le long du manche et ±10° d'inclinaison) donne à apprendre une
tenue correcte, et à B la tolérance qu'il doit accepter. Chaque état est validé comme dans UWLab :
pas de collision, puis quelques pas de simulation sans que le pinceau tombe.

**Changement par rapport à la v0 : pas de départ couché sur la table.** On ne peut pas atteindre la
prise standard par le dessus sur un manche couché. Ce départ demande une autre prise suivie d'une
réorientation, qui sera une manœuvre à part (voir *Questions ouvertes*).

## 2. Action, observations, récompenses

### Action (dim 7)
| Terme | Dim | Contenu |
|---|---|---|
| déplacement de la main | 6 | delta de pose dans le repère base (OSC d'Isaac Lab) : 2 cm et 0,02 rad par pas en translation et inclinaison, 0,2 rad autour de l'axe de la main (échelles d'OmniReset) |
| pince | 1 | binaire : ouvrir ou serrer, même consigne sur les deux doigts |

Remplace les 9 cibles articulaires relatives de la v0. Un écart cartésien se traduit directement en
déplacement de la main, et B aura la même forme d'action.

### Observations de l'acteur (dim 30)
Tout est exprimé dans le repère base du robot.

| Terme | Dim | Contenu |
|---|---|---|
| `target_offset` | 6 | cible − position actuelle, pour le haut (3) puis la pointe (3) du pinceau |
| `brush_hold` | 1 | pinceau tenu : les deux doigts en contact avec le manche |
| `arm_pos` | 3 | position de la main (centre entre les patins) |
| `jar_pos` | 6 | centre de l'ouverture (3) et centre du fond (3) du bocal |
| `joint_pos` | 8 | 7 articulations du bras + 1 ouverture de pince |
| `maneuver` | 3 | one-hot `grasp` · `carry` · `stow` |
| `arm_vel` | 3 | vitesse linéaire de la main |

- `target_offset` est l'observation principale et la même formule sert aux trois manœuvres : seule la
  cible change. Dans *saisir*, la cible est attachée à la main, donc l'écart mesure la distance entre
  le pinceau et la prise standard.
- `brush_hold` est calculé par les capteurs de contact en simulation. Sur le robot réel, l'équivalent
  est : pince serrée et doigts arrêtés au-dessus d'une ouverture minimale.
- `maneuver` est présent dès les tâches séparées, où il est constant. Les trois experts et la
  politique fusionnée ont donc la même entrée, et la fusion ne change pas le réseau.
- Pas d'historique ni de dernière action : `arm_vel` donne la dynamique, comme le code d'UWLab, qui
  n'utilise pas d'historique malgré ce qu'annonce le papier.
- Retirés par rapport à la v0 : nuage de 64 points, quaternion du pinceau, positions des doigts,
  forces de contact, vitesses articulaires, dernière action (on passe de 1250 à 30 dimensions).

### Observations du critique (dim 40)
Celles de l'acteur, plus des grandeurs qu'on n'a pas sur le robot réel : vitesse linéaire et
angulaire du pinceau (6), force normale sur chaque doigt (2), masse du pinceau (1) et son frottement
(1). Elles aident à estimer la valeur quand la physique est randomisée, sans rien coûter à
l'exécution.

### Récompenses
Les mêmes termes et les mêmes poids servent aux trois manœuvres. **Pas de terme de succès** : le
succès est une métrique, mesurée à part (voir *Succès*).

| Terme | Poids | Formule | Rôle |
|---|---|---|---|
| `target_dist` | 1,0 | 1 − tanh(d / 10 cm), où d est la moyenne des deux normes de `target_offset` | macro : amener le pinceau à la cible |
| `reach` | 0,5 | h · `brush_hold` · (1 − tanh(g / 1 cm)) + (1 − h) · (1 − `brush_hold`) | micro : tenir le pinceau en prise standard, ou le lâcher quand c'est demandé |
| `action_rate` | −1e-2 | ‖aₜ − aₜ₋₁‖² | régularité de la commande |
| `joint_vel` | −1e-1 | Σ q̇² sur les 7 articulations du bras | vitesse réelle du bras |

- g est l'écart moyen entre les deux points du pinceau et leur position en prise standard dans la
  main. Dans *saisir*, g = d : `target_dist` amène la main de loin, `reach` paie la fermeture et la
  précision de la prise.
- h est la consigne de tenue : 1 dans *saisir* et *porter*. Dans *ranger*, h vaut 1 jusqu'à ce que
  le pinceau soit dans le bocal (d < 2 cm), puis 0 : `reach` paie alors le lâcher, et `target_dist`
  continue de payer tant que le pinceau reste en place. On résout ainsi en un seul terme le conflit
  entre « tenir » et « lâcher ».
- Les poids sont des valeurs de départ, qui gardent les rapports d'OmniReset entre termes denses et
  pénalités. On les vérifie au smoke test sur les ordres de grandeur.

**Pourquoi garder les deux pénalités.**
- `action_rate` évite une commande qui oscille d'un pas à l'autre. Une OSC stable et une pince qui ne
  claque pas en dépendent, et c'est la condition d'un passage au robot réel.
- `joint_vel` porte sur la vitesse réelle et non sur la commande. Sur un bras à 7 articulations, une
  OSC à 6 dimensions laisse un degré de liberté non commandé (le coude peut tourner sans que la main
  bouge) : seule cette pénalité l'amortit. Elle limite aussi les accélérations qui font glisser le
  pinceau dans la pince.

**Ce qu'on retire.**
- `success` et le succès dense d'OmniReset : objectif et métrique sont dissociés.
- `action_l2` : avec une action en delta de pose, son amplitude est une vitesse, déjà pénalisée par
  `joint_vel`.
- Les récompenses de contact de la v0 (`fingers_to_object`, `good_finger_contact`,
  `contact_count`) : remplacées par `reach`.
- La pénalité `abnormal_robot` (−100 dans OmniReset) : on garde la terminaison seule. Avec des
  récompenses positives, finir tôt coûte déjà toute la suite de l'épisode.

### Succès (métrique, hors récompense)
Une manœuvre est réussie quand les deux points sont à moins de ε de leur cible et que `brush_hold`
vaut la consigne finale, pendant 1 s (10 pas).

| Manœuvre | ε | `brush_hold` final |
|---|---|---|
| Saisir | 1,5 cm | 1 |
| Porter | 1,5 cm | 1 |
| Ranger | 2 cm | 0 |

On logue le taux de succès par banque (`MultiResetManager`), et ce taux sert de critère de passage
entre les runs. Un succès ne termine pas l'épisode : la politique doit tenir l'état atteint.

### Terminaisons
| Terme | Type |
|---|---|
| `time_out` | troncature (16 s) |
| `abnormal_robot` | échec : vitesses articulaires au-delà de la limite du solveur |

Pas de terminaison quand le pinceau tombe : `reach` et `target_dist` tombent à zéro d'eux-mêmes.
Si l'apprentissage stagne, on pourra ajouter `brush_dropped`, un échec dans *porter* et *ranger*.

## 3. Réseau et premiers entraînements

### Réseau (OmniReset)
| Élément | Valeur |
|---|---|
| Acteur | MLP 512-256-128-64, ELU, normalisation des observations |
| Distribution d'action | gaussienne dont l'écart-type est prédit par l'acteur (`HeteroscedasticGaussianDistribution`), initialisé à 1,0, borné à [0,001 ; 2] |
| Critique | MLP 512-256-128-64, ELU, normalisation, 40 entrées |
| PPO | 32 pas par environnement et par itération, 5 époques, 4 mini-lots, lr 1e-4 adaptatif (KL visée 0,01), clip 0,2, entropie 0,006, γ 0,99, λ 0,95, coefficient de valeur 1,0, norme de gradient max 1,0 |

Ce réseau remplace le runner Lift de la v0 dans `agents/rsl_rl_ppo_cfg.py`.

### Plan des runs
Chaque étape a un critère de passage, et on ne lance la suivante qu'une fois ce critère atteint.
1. **Génération des banques**, manœuvre par manœuvre. Passage : quelques milliers d'états valides par
   banque, vérifiés à l'œil.
2. **Smoke test** de chaque tâche : 256 environnements, 10 itérations. Passage : aucune erreur, des
   ordres de grandeur cohérents pour chaque terme de récompense, et la mémoire GPU mesurée, qui fixe
   `--num_envs`.
3. **Porter** (`<date>_exp_carry`) en premier : le départ est déjà en main et il n'y a pas de prise à
   apprendre, ce qui valide la chaîne OSC + Newton + récompense. Passage : plus de 90 % de succès sur
   chaque banque.
4. **Saisir** (`<date>_exp_grasp`). Passage : plus de 90 % de succès sur chaque banque.
5. **Ranger** (`<date>_exp_stow`), la plus délicate (insertion puis lâcher). Passage : plus de 90 %.
6. **Fusion** en politique A (`Leo-Brush-Franka` v1) : clonage des trois experts et PPO sur l'union
   des banques (`Base_DAggerRunnerCfg` d'UWLab), le one-hot étant tiré avec la banque. Passage :
   chaque manœuvre garde au moins 90 % de son succès d'expert.

Nombre d'environnements : la v0 tournait à 0,65 s par itération avec 256 environnements, nuage de
points compris. Sans le nuage, on vise 1024 environnements, puis 2048 si les 12 Go le permettent ;
l'ablation d'OmniReset montre que ce nombre compte. Le plafond d'itérations se fixe au smoke test,
d'après le temps mesuré par itération.

## Mise en œuvre (31/10/2026)

Écarts à la proposition et chiffres fixés en codant. Sondes dans le run `2026-10-31_exp_policy_a_probe`
(non versionné).

### Géométrie de la main
- Collisionneurs du Franka (variante `primitives`) dans le repère de la main : la paume s'arrête à 7,0 cm
  le long de l'axe d'approche, les patins vont de 9,54 à 11,19 cm. Centre des patins : 10,34 cm (le TCP
  standard du Franka).
- Prise standard avec le haut à 3 cm du centre des patins : il reste 3,4 mm entre le bout du manche et la
  paume. Le bruit de prise le long du manche est donc **asymétrique** : jusqu'à 1 cm vers la pointe, 3 mm
  vers la paume.
- La cinématique analytique du Franka (paramètres de Denavit-Hartenberg) colle à celle de la simulation à
  1e-6 près ; elle sert à placer la main par IK pour générer les banques.

### Action : OSC d'Isaac Lab
- **Armature.** La matrice de masse que rend Newton n'inclut pas l'armature des articulations (0,2 à 0,6
  dans la config du Franka de Lift, reprise par la v0), alors que la dynamique simulée en tient compte :
  au poignet, 0,007 kg·m² annoncé pour environ 0,1 à 0,2 mesuré. Le découplage inertiel sous-estimait
  donc l'inertie : une commande de rotation ne tournait la main que de 5 à 10 % de l'angle visé, et une
  translation la faisait tourner de 0,1 à 0,2 rad. L'action ajoute l'armature à la diagonale de la matrice
  de masse ; la rotation suit ensuite.
- **Pas de contrôle de l'espace nul.** Avec un rappel vers le centre des butées, la main dérivait de 1 cm
  (jusqu'à 7 cm) en 1 s à action nulle. Sans, la dérive est nulle. Comme dans OmniReset, seule la pénalité
  `joint_vel` amortit le coude.
- **Gains.** Raideur 150 (translation) et 100 (rotation) après découplage, amortissement critique. Plus
  raide (250, 400) ou plus amorti (ζ = 2), le contrôleur oscille et sature les couples.
- **Vitesse réelle.** La cible est la pose courante plus le delta, comme dans OmniReset. Une action
  unitaire tenue 10 pas déplace la main de 6 à 8 cm (et non 20 cm), avec une alternance d'un pas sur
  l'autre (environ 7 puis 4,5 mm), et la tourne d'environ 0,07 rad en inclinaison et 0,68 rad autour de z.
  Une translation entraîne encore 2 à 4 cm d'écart hors axe sur 10 pas.
- La rotation de 0,2 rad par pas est autour de z du repère base, comme dans OmniReset ; c'est l'axe de la
  main quand elle pointe vers le bas.

### Tenue du pinceau
- Fermer la pince sur un pinceau posé entre des doigts ouverts de 0,5 mm ne suffit pas : la pince se ferme
  à 0,01 à 0,2 m/s (vitesse randomisée de la v0) et le pinceau tombe avant le contact. Les états « tenu »
  des banques partent donc avec les doigts déjà en appui (0,3 mm sous le rayon du manche, consigne
  fermée) : 1,7 à 1,9 N par patin, comme en v0, et le pinceau reste en main pendant un déplacement.
- `brush_hold` : force normale > 0,1 N sur chaque doigt.

### Ranger
- Une fois lâché, le pinceau tombe au fond et s'appuie contre la paroi à 13–15° (mesuré en v0) : son haut
  est alors à environ 5 cm de la cible verticale. Le succès de *ranger* demande donc la pointe à moins de
  2 cm et le haut à moins de **6 cm** de leur cible. Avec le critère commun de 2 cm, aucun rangement ne
  pouvait réussir.
- La consigne h passe à 0 quand la **pointe** est à moins de 2 cm de sa cible (et non la moyenne d des deux
  points, que la bascule contre la paroi porte au-delà de 2 cm, ce qui ramènerait h à 1 aussitôt lâché).

### Porter
- Au-dessus du bocal, la pointe visée reste à 3 cm au moins au-dessus du bord (13 à 30 cm au-dessus de la
  table) : plus bas, le pinceau incliné toucherait la paroi.
- La feuille dépasse l'atteinte du Franka : chaque cible est tirée parmi 16 candidates et on garde la
  première dont la main de la prise standard est à moins de 0,8 m de l'épaule.
- Banque `held_near_target` : l'état de départ est tiré comme une cible de *porter*, et la cible de
  l'épisode est tirée à ±3 cm de la pointe de départ et ±0,1 de son axe.

### Banques
- Générées par `dali-rl/scripts/record_reset_banks.py`, sans chaînage par la simulation : la prise
  standard est connue analytiquement, donc un état « tenu » se construit directement (main par IK, pinceau
  en prise bruitée, doigts en appui). Le pinceau « dans le bocal » est celui de la v0, laissé 1 s se poser.
- Validation : main par IK à 3 mm et 0,03 rad près, à 0,05 rad des butées ; robot à 5 mm au moins de la
  table, du bocal et de la palette (contrôle de Lift) ; pinceau hors de la table, de la paroi et du fond du
  bocal, et de la palette (contrôle géométrique sur son axe) ; puis 1 s de simulation, main immobile :
  main déplacée de moins de 2 cm, pinceau tenu et déplacé de moins de 1 cm dans la main (ou, non tenu, de
  moins de 1 cm). Les prises qui pivotent dans la pince sont donc rejetées.
- Le contrôle robot/pinceau de Lift ne vaut pas pour un pinceau tenu : il rattache les doigts à la main
  (corps sélectionné le plus proche dans la hiérarchie), qui serrent le pinceau exprès. Pour les états
  tenus, seul l'écart paume/manche est vérifié.
- *Porter* et *ranger* ont chacune leur banque `held_anywhere`, tirée de la même façon.

### Inertie du pinceau
- Tenu par la pince et secoué, le pinceau s'emballait en rotation jusqu'à diverger (état en NaN, 6
  environnements sur 256 dès les 7 premiers pas d'actions aléatoires, même bras immobile). Son inertie
  autour de son axe est minuscule (environ 2e-6 kg·m², jusqu'à 5 fois moins avec la randomisation de
  masse). La v0 héritait de Lift un ajout de 0,01 kg·m² à la diagonale d'inertie du pinceau ; retiré avec
  le reste de l'héritage, il est remis tel quel. Sur 160 pas d'actions aléatoires (256 environnements), 1e-3
  suffit aussi, 1e-4 non.
- *Saisir* (pinceau non tenu) ne divergeait pas.

### Mesures
- Banques (4 000 états chacune, 512 candidats par tour, 4 min pour les huit) : part des candidats gardés
  de 22 % (`held_anywhere` : la moitié hors d'atteinte, et des prises qui pivotent) à 68 % (`held_in_jar`).
  `jar_hand_near_grasp` : moitié pince ouverte, moitié pince fermée, la main fermée étant alors au-dessus
  du manche (fermée près de la prise, elle traverse le manche).
- Smoke test, 256 environnements, 10 itérations, politique initiale : aucune erreur, aucune terminaison
  `abnormal_robot`. Par épisode : `target_dist` 0,02 à 0,42 (au plus 16), `reach` 0 à 0,17 (au plus 8),
  `action_rate` −0,14, `joint_vel` −1,1. Les pénalités pèsent peu devant ce que rapportent les termes de
  tâche, sans être négligeables au départ.
- *Ranger* réussit déjà 45 % des épisodes au hasard (25 % au-dessus du bocal, 39 % à moitié dedans) :
  lâcher suffit quand la pointe est déjà dans le bocal.
- Temps et mémoire (*porter*, mémoire totale du GPU, bureau compris, environ 2,2 Go au repos) :
  | Environnements | s / itération | Mémoire max |
  |---|---|---|
  | 256 | 1,4 à 1,55 | 3,5 Go |
  | 1024 | 2,3 | 3,9 Go |
  | 2048 | 2,5 | 4,3 Go |
  | 4096 | 3,6 à 4,0 | 5,2 Go |

## Questions ouvertes
- **Saisir sur la table.** Couché sur la table, le pinceau ne peut pas être pris en prise standard.
  Recommandé : la v0 ne part que du bocal, et le départ couché devient plus tard une manœuvre
  « redresser » : prise transverse, puis *ranger*, dont l'arrivée est un départ de *saisir*.
- **`arm_vel` à 3 ou à 6 dimensions.** Recommandé : 3, par symétrie avec `arm_pos`. L'orientation
  de la main se lit dans `joint_pos`.
- **Critique privilégié.** Recommandé : garder les 10 dimensions en plus. Sinon, on prend un critique
  symétrique de 30 dimensions, plus simple.
- **Lever le pinceau dans *saisir*.** Recommandé : non, c'est *porter* qui le sort du bocal. Ajouter
  le levage demanderait une cible de plus.

## Sources
- [UW-Lab/UWLab](https://github.com/UW-Lab/UWLab), commit du 28 septembre 2026 :
  `omnireset/config/ur5e_robotiq_2f85/rl_state_cfg.py`, `actions.py`, `agents/rsl_rl_cfg.py`,
  `mdp/rewards.py`, `mdp/events.py`.
- [Emergent Dexterity via Diverse Resets and Large-Scale Reinforcement Learning](https://arxiv.org/abs/2603.15789),
  ICLR 2026.
- `dali-rl/CONTRACTS.md`, `dali-rl/docs/brush_v0.md`, `dali-rl/packages/isaacbrush/`.
