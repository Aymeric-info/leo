# ARCHITECTURE — dali-rl

Dépôt d'entraînement RL : définition des tâches (`isaacbrush`), configuration de l'agent (`dali`), scripts et runs. Le monde simulé (scène, objets, physique) vit à part, dans `../isaaclab/` (package `leo`). Ce document décrit le **rôle** de chaque dossier et document.

## Vue d'ensemble

```
dali-rl/
├── ARCHITECTURE.md
├── CONTRACTS.md
├── README.md
├── docs/
├── notebooks/
├── outputs/
├── packages/
│   ├── isaacbrush/
│   │   ├── cfg/
│   │   ├── src/
│   │   ├── tests/
│   │   └── pyproject.toml
│   ├── dali/
│   │   ├── cfg/
│   │   ├── src/
│   │   ├── tests/
│   │   └── pyproject.toml
│   └── orchestrator/
│       ├── cfg/
│       ├── src/
│       ├── tests/
│       └── pyproject.toml
├── scripts/
├── tests/
└── tools/
```

## Documents à la racine

| Document | Rôle |
|---|---|
| `README.md` | Porte d'entrée : objectif du projet, prérequis (GPU, Isaac Lab, Python), installation, commandes minimales pour lancer un entraînement et rejouer une politique. Court, pointe vers `docs/` et ce fichier pour le détail. |
| `ARCHITECTURE.md` | Ce fichier : carte du dépôt, responsabilités de chaque dossier/package, sens des dépendances entre packages, flux de données (simulation → entraînement → artefacts). Il se met à jour à chaque ajout de module structurant. |
| `CONTRACTS.md` | Les **interfaces figées** entre composants : espace d'observation et d'action (noms, dimensions, unités, repères, ordre des articulations), fréquences (pas de simulation, pas de contrôle), signature de la récompense et des termes de terminaison, format des configs, format des checkpoints et des logs, interface avec `rembrandt-vision` et avec le repo `isaaclab`. Toute modification d'un contrat est un changement majeur versionné : c'est ce qui permet de faire évoluer l'environnement et l'algo indépendamment. |

## Dossiers à la racine

| Dossier | Rôle |
|---|---|
| `docs/` | Documentation longue : choix de conception, reward design, protocole d'évaluation, journal d'expériences, procédures d'installation détaillées, notes sur le passage sim-to-real. |
| `notebooks/` | `politique_b.ipynb` : présentation de la politique B (images Isaac, toile, récompense, bibliothèque, agent, mesures). `launch.ipynb` : formulaire pour lancer un entraînement de la politique A ou B (`scripts/train.py`) dans `outputs/politic_<a|b>/exp/<MM-JJ-AAAA-hh-mm>-<nom>`, avec son journal lisible `metrics.log` et ses courbes. Exploration jetable : analyse des courbes d'entraînement, inspection des trajectoires, prototypage de récompenses, visualisation des résultats. Aucune logique réutilisable ici : tout ce qui devient stable migre dans `packages/`. |
| `outputs/` | Tout ce que produisent les entraînements : checkpoints, logs (TensorBoard/W&B), vidéos, métriques d'évaluation, configs résolues de chaque run. **Non versionné** (contenu ignoré par git, seul le dossier est conservé) ; rangé par politique, `outputs/politic_<a|b>/` ; un run = un sous-dossier horodaté/nommé, reproductible grâce à la config sauvegardée ; les runs d'essai vont dans `outputs/politic_<a|b>/exp/<MM-JJ-AAAA-hh-mm>-<nom>`, et les missions de l'orchestrateur, qui jouent A et B ensemble, dans `outputs/orchestrator/exp/<MM-JJ-AAAA-hh-mm>-<nom>`. Exceptions : `outputs/politic_a/reset_banks/<manœuvre>/`, les banques de départ de la politique A, et `outputs/politic_b/paint_library/`, les bibliothèques de peintures de la politique B, générées une fois et partagées par plusieurs runs. |
| `packages/` | Code réutilisable, découpé en packages Python installables séparément (voir ci-dessous). |
| `scripts/` | Points d'entrée exécutables, fins : lancer un entraînement, évaluer un checkpoint, rejouer une politique, exporter un modèle (ONNX/TorchScript). Aujourd'hui : entraîner avec l'arrêt anticipé ou le runner d'imagination (`train.py`, le point d'entrée RSL-RL d'Isaac Lab avec les runners de `dali`), rejouer une politique (`play.py`, idem pour la lecture), enregistrer les banques de départ (`record_reset_banks.py`) et la bibliothèque de peintures de la politique B (`record_paint_library.py`), filmer un checkpoint de la politique B avec le rendu RTX d'Isaac Sim (`record_paint_video.py`), évaluer un checkpoint sur les banques de ses manœuvres ou sur une mission (`evaluate_policy.py`, contrat dans `CONTRACTS.md`), et peindre les toiles du haut niveau avec l'orchestrateur, les experts de A et B, ou jouer la démo de A seule (`paint_mission.py`). Ils parsent les arguments, chargent la config et appellent les packages ; aucune logique métier. |
| `tests/` | Tests d'intégration et de bout en bout transverses aux packages : smoke test d'entraînement (quelques itérations), cohérence des contrats de `CONTRACTS.md`, reproductibilité à graine fixée. Aujourd'hui : enregistrement des tâches, chargement des configs d'agent, place du one-hot de manœuvre lue par l'agent, groupes d'observation de la politique B lus par son agent (`test_registration.py`). |
| `tools/` | Utilitaires de développement et d'exploitation, hors chemin d'entraînement : conversion d'assets, vérification de l'environnement (version Isaac Lab, driver, CUDA), nettoyage de `outputs/`, agrégation de résultats, lint/format. `run_log.py` : journal lisible d'une run (`metrics.log` : réglages, tableau des métriques de la politique, bilan), rendu depuis ses événements TensorBoard. |

## Packages

Chaque package a la même structure interne :

| Élément | Rôle |
|---|---|
| `cfg/` | Configurations déclaratives (YAML/Hydra ou dataclasses) : hyperparamètres, paramètres d'environnement, randomisation de domaine, presets d'expériences. Séparer la config du code permet de lancer des variantes sans toucher aux sources. |
| `src/` | Code source du package (importable une fois installé). |
| `tests/` | Tests unitaires propres au package, exécutables sans le reste du dépôt. |
| `pyproject.toml` | Métadonnées, dépendances et version du package ; permet une installation éditable (`pip install -e`) et des dépendances explicites entre packages. |

### `packages/isaacbrush`
Côté **tâches** : tout ce qui définit une mission sur le monde de `leo`. Enregistre les tâches `Leo-Brush-*` et `Leo-Paint-*` auprès de la commande `isaaclab` (point d'entrée `isaaclab.tasks`). Ne contient **aucun algorithme d'apprentissage**.

| Chemin (`src/isaacbrush/`) | Rôle |
|---|---|
| `tasks/so101/` | Enregistrement gym et configurations des tâches : politique A dans `maneuver_env_cfg.py` (`Leo-Brush-SO101`, toutes les manœuvres ; `Leo-Brush-{Grasp,Carry,Stow}-SO101`, une manœuvre chacune, les experts ; `Leo-Brush-Mission-SO101`, la mission de test : les manœuvres enchaînées sans reset, pour l'évaluation) ; politique B dans `paint_env_cfg.py` (`Leo-Paint-SO101`, peindre une cible dans une fenêtre de la feuille ; `Leo-Paint-Straight-SO101`, la même sur un trait droit, le premier entraînement) ; A et B ensemble dans `paint_mission_env_cfg.py` (`Leo-Paint-Mission-SO101`, sans reset ni récompense, toile sur toute la feuille, joué par l'orchestrateur). |
| `mdp/` | Termes MDP : disposition de la table (`events.py`), lecture du pinceau et de la prise standard partagée par les commandes (`brush.py`), cible du haut et de la pointe du pinceau, consigne de tenue et de lâcher, succès, étapes d'une mission (`maneuver.py`), observations, récompenses, action en position articulaire cumulée (`actions.py`), fin d'épisode sur lâcher prématuré (`terminations.py`), départs tirés des banques, manœuvre puis banque (`reset_banks.py`), curriculum sur l'ordre des banques d'une manœuvre (`curriculum.py` : niveau et pondération, sans simulateur), tirage des manœuvres par DRATS (`drats.py` : écarts de retour et montée miroir, sans simulateur). Politique B : la mission en fonctions de tenseurs, partagée par l'environnement et l'imagination de l'agent (`paint_model.py` : observations, récompenses, fin, sans simulateur), la commande qui tient la toile de chaque environnement, remet ce modèle à l'agent et dessine cible et peinture sur la feuille en lecture (`paint.py`), sa configuration (`paint_cfg.py`), les départs tirés de la bibliothèque de peintures par famille (`paint_library.py`). |
| `kinematics.py` | Cinématique du SO-101 sans simulateur : directe, jacobien, inverse itérative (placement de la main des banques) et inverse analytique (test d'atteignabilité des cibles de *porter* et des fenêtres de peinture). Sert à `mdp/` et à `banks/`. |
| `banks/` | Génération des départs : banques de la politique A (tirage des états candidats, enregistrement et relecture) ; bibliothèque de peintures de la politique B (tirage des traits et du chemin de la pointe, `strokes.py`, sans simulateur ; peintre scripté et enregistrement, `painter.py`). |
| `evaluation.py` | Évaluation d'une politique : épisodes complets joués banque par banque, pour chaque manœuvre de la tâche, taux de succès et intervalle de confiance ; pour une mission, part des épisodes ayant terminé chaque étape et sa durée. Reçoit la politique en argument, ne charge aucun checkpoint. |
| `paint_video.py` | Vidéo d'une politique de peinture : épisodes du premier environnement filmés par le visualiseur, vue large et gros plan placés par rapport à la fenêtre, à côté des images de la cible et de la toile avec la fidélité en direct ; la peinture sur la feuille est dessinée par les marqueurs de débogage de la commande `paint`. Reçoit la politique en argument, ne charge aucun checkpoint. |

### `packages/dali`
Côté **apprentissage**. Aujourd'hui, les configurations du runner RSL-RL (`rsl_rl_ppo_cfg.py` : réseau, PPO, arrêt anticipé ; pour la politique de toutes les manœuvres, PPO aux avantages normalisés par groupe — les manœuvres, le trempage à part —, le `TaskBalancedPPO` d'Isaac Lab nommé par chaîne) et le runner qui arrête l'entraînement quand chaque banque est maîtrisée (`early_stop.py`) ; l'algorithme lui-même est celui de RSL-RL, lancé par `scripts/train.py`. Le tirage des manœuvres par DRATS change la collecte des données, pas la perte : il vit côté tâche (`isaacbrush/mdp/drats.py`). Ne dépend de l'environnement que par l'interface décrite dans `CONTRACTS.md`, jamais par les détails internes d'`isaacbrush`.

Pour la politique B, un algorithme propre, hors RSL-RL : acteur-critique à gradient analytique sur des déroulés imaginés dans un modèle de dynamique appris (SuperMimic transposé à la peinture).

| Chemin (`src/dali/`) | Rôle |
|---|---|
| `paint_cfg.py` | Configuration de l'agent de `Leo-Paint-SO101`, nommée par chaîne dans l'enregistrement de la tâche. |
| `imagination_runner.py` | Le runner : collecte dans le simulateur, ajustement du modèle, mise à jour de l'acteur et du critique, journaux, checkpoints ; interface des points d'entrée RSL-RL d'Isaac Lab. |
| `imagination.py` | Déroulé imaginé, objectif à maximiser (retour à poids de survie plus valeur terminale), cibles λ du critique. |
| `world_model.py` | MLP de dynamique de l'état rigide, normalisation courante, perte sur fenêtres de plusieurs pas. |
| `networks.py` | Acteur et critique : encodeurs convolutifs des images, normalisation des vecteurs, MLP. |
| `replay.py` | Tampon de transitions (dynamique) et tampon d'états complets (départs de l'imagination). |

Le modèle de la mission (toile, observations, récompenses, fin) n'est pas importé : l'environnement le remet au runner à l'exécution (attribut `model` du terme de commande nommé dans la configuration), et le runner n'en connaît que l'interface de `CONTRACTS.md`. `early_stop.create_runner` construit les runners nommés `<module>:<Classe>` par leur configuration.

### `packages/orchestrator`
L'**orchestrateur** non appris de la hiérarchie de contrôle (`CONTRACTS.md`) : reçoit les toiles C_1 … C_T du haut
niveau et en fait une suite d'appels à la politique A (saisir, porter, tremper, ranger) et à la politique B (peindre une
fenêtre), en décidant quand passer de l'une à l'autre. Python pur, sans simulateur ; ne dépend ni de `dali` ni
d'`isaacbrush` : il lit un état observé et rend une commande.

| Chemin (`src/orchestrator/`) | Rôle |
|---|---|
| `machine.py` | La machine à états : suite des états de la mission (peinture des toiles, ou démo de la politique A seule jusqu'au retour du bras au repos), cibles de A fixées à l'entrée de chaque état, commande de chaque pas, reprise des échecs, journal des bascules. |
| `guard.py` | Le critère de bascule d'un état : succès strict, ou arrêt dans une tolérance souple (stagnation, budget), ou échec. |
| `config.py` | Géométrie des cibles et critère de chaque état (`OrchestratorCfg`). |
| `canvases.py` | Les toiles du haut niveau (images) placées sur la toile de la feuille, et l'inverse pour les relire. |
| `sim.py` | La boucle sur la tâche `Leo-Paint-Mission-SO101` : un orchestrateur par environnement, état lu et manœuvres ou peintures lancées par les commandes `maneuver` et `paint`, action de la politique de chaque état ou du retour scripté au repos. Reçoit l'environnement et les politiques en argument. |

### Sens des dépendances
`isaacbrush` → `leo` (monde simulé, `../isaaclab/`) → Isaac Lab ; dans `isaacbrush`, `banks/` → `mdp/` → `kinematics.py`. `dali` → `isaaclab_rl`. `dali` et `isaacbrush` ne s'importent pas : l'enregistrement d'une tâche nomme la config de l'agent par une chaîne (`dali.rsl_rl_ppo_cfg:<Classe>`, `dali.paint_cfg:<Classe>`), qu'Isaac Lab résout au lancement ; le runner de la politique B reçoit le modèle de la mission par l'environnement. `scripts/` → `isaacbrush` et `dali`, jamais l'inverse. `orchestrator` n'importe aucun autre package du dépôt.

## Points à confirmer
- Les dossiers vides contiennent un fichier `.gitkeep` pour être conservés par git ; à supprimer dès qu'ils contiennent un vrai fichier.
