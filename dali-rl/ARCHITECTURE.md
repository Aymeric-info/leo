# ARCHITECTURE — dali-rl

Squelette du dépôt d'entraînement RL. Ce document décrit le **rôle** de chaque dossier et document ; rien n'est encore implémenté.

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
| `notebooks/` | Exploration jetable : analyse des courbes d'entraînement, inspection des trajectoires, prototypage de récompenses, visualisation des résultats. Aucune logique réutilisable ici : tout ce qui devient stable migre dans `packages/`. |
| `outputs/` | Tout ce que produisent les entraînements : checkpoints, logs (TensorBoard/W&B), vidéos, métriques d'évaluation, configs résolues de chaque run. **Non versionné** (contenu ignoré par git, seul le dossier est conservé) ; un run = un sous-dossier horodaté/nommé, reproductible grâce à la config sauvegardée. |
| `packages/` | Code réutilisable, découpé en packages Python installables séparément (voir ci-dessous). |
| `scripts/` | Points d'entrée exécutables, fins : lancer un entraînement, évaluer un checkpoint, rejouer une politique, exporter un modèle (ONNX/TorchScript). Ils parsent les arguments, chargent la config et appellent les packages ; aucune logique métier. |
| `tests/` | Tests d'intégration et de bout en bout transverses aux packages : smoke test d'entraînement (quelques itérations), cohérence des contrats de `CONTRACTS.md`, reproductibilité à graine fixée. |
| `tools/` | Utilitaires de développement et d'exploitation, hors chemin d'entraînement : conversion d'assets, vérification de l'environnement (version Isaac Lab, driver, CUDA), nettoyage de `outputs/`, agrégation de résultats, lint/format. |

## Packages

Chaque package a la même structure interne :

| Élément | Rôle |
|---|---|
| `cfg/` | Configurations déclaratives (YAML/Hydra ou dataclasses) : hyperparamètres, paramètres d'environnement, randomisation de domaine, presets d'expériences. Séparer la config du code permet de lancer des variantes sans toucher aux sources. |
| `src/` | Code source du package (importable une fois installé). |
| `tests/` | Tests unitaires propres au package, exécutables sans le reste du dépôt. |
| `pyproject.toml` | Métadonnées, dépendances et version du package ; permet une installation éditable (`pip install -e`) et des dépendances explicites entre packages. |

### `packages/isaacbrush`
Côté **simulation/environnement** (hypothèse d'après le nom : la tâche de peinture/pinceau). Fait le lien avec Isaac Lab : définition de la tâche, observations, actions, récompenses, terminaisons, randomisation, et wrappers qui exposent l'environnement selon les contrats. Ne contient **aucun algorithme d'apprentissage**.

### `packages/dali`
Côté **apprentissage** (hypothèse d'après le nom : l'agent). Algorithmes RL (PPO ou autre), réseaux de neurones, boucle d'entraînement, évaluation, logging et gestion des checkpoints. Ne dépend de l'environnement que par l'interface décrite dans `CONTRACTS.md`, jamais par les détails internes d'`isaacbrush`.

### Sens des dépendances
`scripts/` → `dali` et `isaacbrush` → (Isaac Lab, PyTorch). `dali` et `isaacbrush` ne s'importent pas mutuellement directement ; ils se rencontrent via le contrat d'environnement.

## Points à confirmer
- Les environnements Isaac Lab (scène, tâche, termes MDP) vivent dans `../isaaclab/` (package `leo`, tâche `Leo-Brush-Franka`) et l'entraînement passe par la commande `isaaclab train`. Le rôle de `isaacbrush` (et celui de `dali` tant qu'on utilise le PPO de RSL-RL) reste à définir.
- Le rôle exact de `isaacbrush` et `dali` est déduit de leur nom ; à corriger si leur découpage prévu est différent.
- Les dossiers vides contiennent un fichier `.gitkeep` pour être conservés par git ; à supprimer dès qu'ils contiennent un vrai fichier.
