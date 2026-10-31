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
| `src/leo/tasks/brush/config/franka/env_cfg.py` | Tâche `Leo-Brush-Franka` : scène, objets, départs, cibles. Hérite de la tâche Lift Franka d'Isaac Lab. |
| `src/leo/tasks/brush/config/franka/agents/` | Configuration PPO (RSL-RL). |
| `src/leo/tasks/brush/mdp/` | Termes propres à la tâche : disposition de la table et départ couché (`events.py`), cible qui suit la palette (`commands.py`). |
| `src/leo/tasks/brush/compound.py` | Spawner d'objets faits de plusieurs formes sous un même corps rigide (palette, bocal creux). |
| `tests/` | Tests sans simulateur (enregistrement des tâches, disposition de la table). |

## Tâche `Leo-Brush-Franka`
Un Franka Panda prend un pinceau et l'amène à une position cible au-dessus de la palette. Sur la
table : une grande feuille blanche, une petite palette en bois à trois couleurs et un bocal, placés
au hasard à chaque état de départ (palette et bocal à gauche ou à droite de la feuille). Le pinceau
est un bout de bois rigide (sans poils simulés, 40 g) qui part appuyé contre le bord du bocal ou
couché sur la table ; la part de départs couchés monte avec le curriculum, comme la gravité. La
masse, le frottement de torsion des contacts et le cône de frottement du solveur sont réglés pour
que la prise et le contact avec la feuille se comportent physiquement. Le reste
(observations, actions, récompenses, curriculum) vient de la tâche Lift Franka d'Isaac Lab : voir
`dali-rl/CONTRACTS.md` et `dali-rl/docs/brush_v0.md`.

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
