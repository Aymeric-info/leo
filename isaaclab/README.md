# isaaclab (projet Leo)

Environnements de simulation du bras peintre, sous forme de projet externe Isaac Lab 3 (structure
produite par `isaaclab --new`). Les tâches sont découvertes par la commande `isaaclab` via le point
d'entrée `isaaclab.tasks` du `pyproject.toml` : pas de script `train.py`/`play.py` à maintenir.

## Version
- Isaac Lab 3.x (`isaaclab` 28.0.1) avec Isaac Sim 6.2, Python 3.12, PyTorch 2.11 / CUDA 13.0.
- Installation locale : clone dans `C:\il_test\IsaacLab`, venv `C:\il_test\env_isaaclab`.
- Moteur physique par défaut : Newton / MuJoCo-Warp (preset `newton_mjwarp`). La tâche Lift
  définit aussi des presets PhysX, non testés ici.
- RTX 5070, 12 Go : sous le minimum documenté (16 Go). Tester la mémoire avant d'augmenter `--num_envs`.

## Contenu
| Chemin | Rôle |
|---|---|
| `pyproject.toml` | Package `leo`, point d'entrée `isaaclab.tasks` qui enregistre les tâches. |
| `src/leo/tasks/` | Tâches, une famille par dossier. |
| `src/leo/tasks/brush/config/franka/env_cfg.py` | Tâche `Leo-Brush-Franka` : scène, objets, cibles. Hérite de la tâche Lift Franka d'Isaac Lab. |
| `src/leo/tasks/brush/config/franka/agents/` | Configuration PPO (RSL-RL). |
| `tests/` | Tests sans simulateur (enregistrement des tâches). |

## Tâche `Leo-Brush-Franka`
Un Franka Panda saisit un pinceau au-dessus d'une table de taille finie et l'amène à une position
cible tirée au-dessus de la palette. Le pinceau est un corps rigide (manche en capsule, sans poils
simulés) ; la palette est un obstacle statique. Un curriculum part de l'apesanteur (le pinceau
flotte) et réintroduit la gravité au fil des succès, jusqu'à ramasser le pinceau tombé sur la table.
Tout le reste (observations, actions, récompenses, resets, curriculum) vient de la tâche Lift Franka
d'Isaac Lab : voir `dali-rl/CONTRACTS.md` et `dali-rl/docs/brush_v0.md`.

## Commandes (PowerShell)
```powershell
# installation (une fois, dans le venv d'Isaac Lab)
C:\il_test\env_isaaclab\Scripts\python.exe -m pip install --no-deps -e isaaclab

# tests
cd isaaclab; C:\il_test\env_isaaclab\Scripts\python.exe -m pytest

# entraînement, lancé depuis le dossier du run (les logs vont dans ./logs/rsl_rl/brush_franka/)
$env:OMNI_KIT_ACCEPT_EULA = "yes"
C:\il_test\env_isaaclab\Scripts\isaaclab.exe train --rl_library rsl_rl --task Leo-Brush-Franka --num_envs 256 --max_iterations 10 --run_name smoke

# relecture d'un checkpoint avec visualisation
C:\il_test\env_isaaclab\Scripts\isaaclab.exe play --rl_library rsl_rl --task Leo-Brush-Franka --num_envs 16 --checkpoint <chemin>\model_<n>.pt --viz kit
```
