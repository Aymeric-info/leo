# Politique A v0 — manœuvres, observations, récompenses, entraînement

Proposition, pas encore codée. La politique A manipule le pinceau : le saisir, le porter, le ranger.
On reprend la recette OmniReset d'UWLab (resets diversifiés, récompense commune, action cartésienne,
MLP + PPO) en gardant la scène et la physique de la tâche v0 (`docs/brush_v0.md`). Le contrat sera
écrit dans `CONTRACTS.md` à l'implémentation, à la place du brouillon v1 de `Leo-Brush-Franka`.

## Ce qu'on reprend d'UWLab
OmniReset ([papier ICLR 2026](https://arxiv.org/abs/2603.15789), code dans
`uwlab_tasks/manager_based/manipulation/omnireset/`) : la couverture des états de départ compte plus
que le réglage de la récompense. Des banques de départs générées hors ligne (objet n'importe où,
main près d'une prise, objet tenu, objet presque à la cible) sont tirées à parts égales à chaque reset.

| Élément | Décision | Raison |
|---|---|---|
| Banques de resets + `MultiResetManager` | repris, porté dans `leo` (licence BSD-3) | cœur de la méthode ; remplace l'ADR et les curriculums de la v0 |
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
- `dali-rl/CONTRACTS.md`, `dali-rl/docs/brush_v0.md`, `isaaclab/src/leo/tasks/brush/`.
