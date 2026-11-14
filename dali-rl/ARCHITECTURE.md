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
│   └── dali/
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
| `notebooks/` | `launch.ipynb` : formulaire pour lancer un entraînement (`isaaclab train`) et le suivre dans MLflow. Exploration jetable : analyse des courbes d'entraînement, inspection des trajectoires, prototypage de récompenses, visualisation des résultats. Aucune logique réutilisable ici : tout ce qui devient stable migre dans `packages/`. |
| `outputs/` | Tout ce que produisent les entraînements : checkpoints, logs (TensorBoard/W&B), vidéos, métriques d'évaluation, configs résolues de chaque run. **Non versionné** (contenu ignoré par git, seul le dossier est conservé) ; un run = un sous-dossier horodaté/nommé, reproductible grâce à la config sauvegardée. Exceptions : `outputs/reset_banks/<manœuvre>/`, les banques de départ de la politique A, générées une fois et partagées par plusieurs runs ; `outputs/mlflow/`, le magasin MLflow (base SQLite) qui regroupe toutes les runs. |
| `packages/` | Code réutilisable, découpé en packages Python installables séparément (voir ci-dessous). |
| `scripts/` | Points d'entrée exécutables, fins : lancer un entraînement, évaluer un checkpoint, rejouer une politique, exporter un modèle (ONNX/TorchScript). Aujourd'hui : entraîner avec l'arrêt anticipé (`train.py`, le point d'entrée RSL-RL d'Isaac Lab avec le runner de `dali`), enregistrer les banques de départ (`record_reset_banks.py`) et évaluer un checkpoint sur les banques de ses manœuvres ou sur une mission (`evaluate_policy.py`, contrat dans `CONTRACTS.md`). Ils parsent les arguments, chargent la config et appellent les packages ; aucune logique métier. |
| `tests/` | Tests d'intégration et de bout en bout transverses aux packages : smoke test d'entraînement (quelques itérations), cohérence des contrats de `CONTRACTS.md`, reproductibilité à graine fixée. Aujourd'hui : enregistrement des tâches, chargement des configs d'agent et place du one-hot de manœuvre lue par l'agent (`test_registration.py`). |
| `tools/` | Utilitaires de développement et d'exploitation, hors chemin d'entraînement : conversion d'assets, vérification de l'environnement (version Isaac Lab, driver, CUDA), nettoyage de `outputs/`, agrégation de résultats, lint/format. `mlflow_sync.py` : serveur MLflow local et copie des événements TensorBoard d'une run RSL-RL vers MLflow. |

## Packages

Chaque package a la même structure interne :

| Élément | Rôle |
|---|---|
| `cfg/` | Configurations déclaratives (YAML/Hydra ou dataclasses) : hyperparamètres, paramètres d'environnement, randomisation de domaine, presets d'expériences. Séparer la config du code permet de lancer des variantes sans toucher aux sources. |
| `src/` | Code source du package (importable une fois installé). |
| `tests/` | Tests unitaires propres au package, exécutables sans le reste du dépôt. |
| `pyproject.toml` | Métadonnées, dépendances et version du package ; permet une installation éditable (`pip install -e`) et des dépendances explicites entre packages. |

### `packages/isaacbrush`
Côté **tâches** : tout ce qui définit une mission sur le monde de `leo`. Enregistre les tâches `Leo-Brush-*` auprès de la commande `isaaclab` (point d'entrée `isaaclab.tasks`). Ne contient **aucun algorithme d'apprentissage**.

| Chemin (`src/isaacbrush/`) | Rôle |
|---|---|
| `tasks/so101/` | Enregistrement gym et configurations des tâches de la politique A : `maneuver_env_cfg.py` (`Leo-Brush-SO101`, toutes les manœuvres ; `Leo-Brush-{Grasp,Carry,Stow}-SO101`, une manœuvre chacune, les experts ; `Leo-Brush-Mission-SO101`, la mission de test : les manœuvres enchaînées sans reset, pour l'évaluation). |
| `mdp/` | Termes MDP : disposition de la table (`events.py`), cible du haut et de la pointe du pinceau, consigne de tenue et de lâcher, succès, étapes d'une mission (`maneuver.py`), observations, récompenses, action en position articulaire cumulée (`actions.py`), fin d'épisode sur lâcher prématuré (`terminations.py`), départs tirés des banques, manœuvre puis banque (`reset_banks.py`), curriculum sur l'ordre des banques d'une manœuvre (`curriculum.py` : niveau et pondération, sans simulateur), tirage des manœuvres par DRATS (`drats.py` : écarts de retour et montée miroir, sans simulateur). |
| `kinematics.py` | Cinématique du SO-101 sans simulateur : directe, inverse itérative (placement de la main des banques) et inverse analytique (test d'atteignabilité des cibles de *porter*). Sert à `mdp/` et à `banks/`. |
| `banks/` | Génération des banques de départ de la politique A : tirage des états candidats, enregistrement et relecture. |
| `evaluation.py` | Évaluation d'une politique : épisodes complets joués banque par banque, pour chaque manœuvre de la tâche, taux de succès et intervalle de confiance ; pour une mission, part des épisodes ayant terminé chaque étape et sa durée. Reçoit la politique en argument, ne charge aucun checkpoint. |

### `packages/dali`
Côté **apprentissage**. Aujourd'hui, les configurations du runner RSL-RL (`rsl_rl_ppo_cfg.py` : réseau, PPO, arrêt anticipé ; pour la politique de toutes les manœuvres, PPO aux avantages normalisés par manœuvre, le `TaskBalancedPPO` d'Isaac Lab nommé par chaîne) et le runner qui arrête l'entraînement quand chaque banque est maîtrisée (`early_stop.py`) ; l'algorithme lui-même est celui de RSL-RL, lancé par `scripts/train.py`. Le tirage des manœuvres par DRATS change la collecte des données, pas la perte : il vit côté tâche (`isaacbrush/mdp/drats.py`). Ne dépend de l'environnement que par l'interface décrite dans `CONTRACTS.md`, jamais par les détails internes d'`isaacbrush`.

### Sens des dépendances
`isaacbrush` → `leo` (monde simulé, `../isaaclab/`) → Isaac Lab ; dans `isaacbrush`, `banks/` → `mdp/` → `kinematics.py`. `dali` → `isaaclab_rl`. `dali` et `isaacbrush` ne s'importent pas : l'enregistrement d'une tâche nomme la config de l'agent par une chaîne (`dali.rsl_rl_ppo_cfg:<Classe>`), qu'Isaac Lab résout au lancement. `scripts/` → `isaacbrush` et `dali`, jamais l'inverse.

## Points à confirmer
- Les dossiers vides contiennent un fichier `.gitkeep` pour être conservés par git ; à supprimer dès qu'ils contiennent un vrai fichier.
