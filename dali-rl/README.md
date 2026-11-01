# dali-rl

Entraînement par renforcement du bras peintre : les tâches (`packages/isaacbrush`), la configuration de
l'agent (`packages/dali`), les scripts et les runs (`outputs/`). Le monde simulé (scène, objets, physique)
est le package `leo` de `../isaaclab/`. Carte du dépôt : `ARCHITECTURE.md` ; interfaces : `CONTRACTS.md` ;
choix et chiffres : `docs/`.

Le bras est un SO-101 (TheRobotStudio), 5 articulations plus une mâchoire mobile. Le passage du Franka au
SO-101 est décrit dans `docs/so101.md`.

## Tâches
| Tâche | Rôle | Doc |
|---|---|---|
| `Leo-Brush-Grasp-SO101`, `Leo-Brush-Carry-SO101`, `Leo-Brush-Stow-SO101` | Politique A : saisir le pinceau dans son bocal, le porter à un point B, le ranger ; action en position articulaire (5 articulations) et pince binaire à 10 Hz, départs tirés de banques d'états. | `docs/so101.md`, `docs/policy_a_v0.md` |

## Commandes (PowerShell, depuis la racine du projet)
```powershell
$py = "C:\il_test\env_isaaclab\Scripts\python.exe"; $il = "C:\il_test\env_isaaclab\Scripts\isaaclab.exe"

# installation (une fois, dans le venv d'Isaac Lab)
& $py -m pip install --no-deps -e isaaclab -e dali-rl\packages\isaacbrush -e dali-rl\packages\dali
& $py -m pip install mlflow    # suivi des runs (notebooks/launch.ipynb)

# tests : ceux de chaque package, puis les tests transverses
cd dali-rl\packages\isaacbrush; & $py -m pytest; cd ..\..; & $py -m pytest tests; cd ..

# banques de départ d'une tâche de la politique A (une fois, avant l'entraînement), puis relecture à l'œil
& $py dali-rl\scripts\record_reset_banks.py --task Leo-Brush-Carry-SO101 --num_envs 512 --num_states 4000
& $py dali-rl\scripts\record_reset_banks.py --task Leo-Brush-Carry-SO101 --num_envs 16 --show --viz kit

# entraînement, lancé depuis le dossier du run (les logs vont dans ./logs/rsl_rl/<expérience>/)
$env:OMNI_KIT_ACCEPT_EULA = "yes"
cd dali-rl\outputs\<date>_<nom>
& $il train --rl_library rsl_rl --task Leo-Brush-Carry-SO101 --num_envs 4096 --max_iterations 3000 --run_name <nom>

# relecture d'un checkpoint avec visualisation
& $il play --rl_library rsl_rl --task Leo-Brush-Carry-SO101 --num_envs 16 --checkpoint <chemin>\model_<n>.pt --viz kit

# lancer et suivre une run depuis le notebook : notebooks/launch.ipynb (noyau = le venv d'Isaac Lab)
# l'UI MLflow est sur http://127.0.0.1:5000, le magasin dans outputs/mlflow/
```
