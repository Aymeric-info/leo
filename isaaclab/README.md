# isaaclab (projet Leo)

Squelette du dépôt Isaac Lab de Leo : l'environnement de simulation du bras robot. Aucun code n'est écrit ; les fichiers sont des placeholders vides.
La forme reprend l'exemple `direct/quadcopter` d'Isaac Lab (un dossier de tâche + `agents/` + fichier d'environnement + asset du robot), adaptée au nommage d'Isaac Lab 2.x/3.x (`isaaclab_*` au lieu de `omni.isaac.lab_*`).

## Version cible
- Isaac Lab 3.0.0 (dernière release, 20 oct. 2026) avec Isaac Sim 6.2, Python 3.12, PyTorch 2.11 / CUDA 13.0.
- Windows 11 supporté. Driver NVIDIA recommandé par la doc Isaac Sim : 595.97 (Windows).
- RTX 5070 (Blackwell) : compatible côté CUDA/PyTorch (Blackwell supporté depuis Isaac Lab 2.2 / Isaac Sim 5.0), mais 12 Go de VRAM sont sous le minimum documenté (RTX 4080, 16 Go) et des crashs GUI ont été rapportés avec certains drivers récents. À valider par un test réel.

## Contenu
| Chemin | Rôle |
|---|---|
| `source/leo_assets/` | Extension « assets » : définit le robot (articulations, actionneurs, limites, pose initiale) dans `leo_assets/leo_arm.py` (équivalent de `quadcopter.py`) ; `data/` contient USD/URDF/meshes. |
| `source/leo_tasks/` | Extension « tâches » : environnements RL enregistrés auprès de gymnasium. |
| `source/leo_tasks/leo_tasks/direct/leo_arm/` | La tâche, en workflow *direct* : `leo_arm_env.py` contient la config et la classe d'environnement (scène, observations, actions, récompenses, resets) ; `__init__.py` enregistre l'ID gym. |
| `.../leo_arm/agents/` | Configs d'entraînement par bibliothèque RL : `rsl_rl_ppo_cfg.py`, `skrl_ppo_cfg.yaml`, `rl_games_ppo_cfg.yaml`. |
| `config/extension.toml`, `docs/CHANGELOG.rst`, `pyproject.toml` | Métadonnées, historique des versions et packaging de chaque extension. |
| `test/` | Tests de chaque extension (création de l'env, pas de simulation, déterminisme). |
| `scripts/` | `train.py` et `play.py` : lanceurs d'entraînement et de relecture. |
