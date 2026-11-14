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
| `Leo-Brush-SO101` | Politique A : une politique pour saisir le pinceau dans son bocal, le porter (ou porter la main vide) à un point B, le tremper dans la peinture (une banque de *porter*), le ranger en douceur ; action en position articulaire (5 articulations) et pince binaire à 10 Hz, départs tirés de banques d'états, manœuvre de chaque épisode tirée par DRATS. | `docs/drats.md`, `docs/so101.md` |
| `Leo-Brush-Grasp-SO101`, `Leo-Brush-Carry-SO101`, `Leo-Brush-Stow-SO101` | La même tâche réduite à une manœuvre : un expert. | `docs/so101.md`, `docs/policy_a_v0.md` |
| `Leo-Brush-Mission-SO101` | Mission de test, pour évaluer la politique de `Leo-Brush-SO101` : les manœuvres enchaînées dans un même épisode, sans reset (saisir, porter au-dessus de la peinture, tremper, porter un peu au-dessus de la feuille, porter au-dessus du bocal, ranger), chaque étape lancée par le succès de la précédente. | `docs/missions.md` |

## Commandes (PowerShell, depuis la racine du projet)
```powershell
$py = "C:\il_test\env_isaaclab\Scripts\python.exe"; $il = "C:\il_test\env_isaaclab\Scripts\isaaclab.exe"

# installation (une fois, dans le venv d'Isaac Lab)
& $py -m pip install --no-deps -e isaaclab -e dali-rl\packages\isaacbrush -e dali-rl\packages\dali
& $py -m pip install mlflow    # suivi des runs (notebooks/launch.ipynb)

# tests : ceux de chaque package, puis les tests transverses
cd dali-rl\packages\isaacbrush; & $py -m pytest; cd ..\..; & $py -m pytest tests; cd ..

# banques de départ d'une tâche de la politique A (une fois, avant l'entraînement), puis relecture à l'œil
& $py dali-rl\scripts\record_reset_banks.py --task Leo-Brush-SO101 --num_envs 512 --num_states 4000
& $py dali-rl\scripts\record_reset_banks.py --task Leo-Brush-SO101 --banks carry/held_above_paint --num_envs 16 --show --viz kit

# entraînement, lancé depuis le dossier du run (les logs vont dans ./logs/rsl_rl/<expérience>/)
$env:OMNI_KIT_ACCEPT_EULA = "yes"
cd dali-rl\outputs\<date>_<nom>
& $py ..\..\scripts\train.py --task Leo-Brush-SO101 --num_envs 4096 --max_iterations 4000 --run_name <nom>

# évaluation déterministe d'un checkpoint sur chaque banque (écrit eval_model_<n>.json à côté)
& $py ..\..\scripts\evaluate_policy.py --task Leo-Brush-SO101 --checkpoint <chemin>\model_<n>.pt

# même checkpoint sur la mission enchaînée (écrit eval_mission_model_<n>.json à côté), puis à l'œil
& $py ..\..\scripts\evaluate_policy.py --task Leo-Brush-Mission-SO101 --checkpoint <chemin>\model_<n>.pt
& $il play --rl_library rsl_rl --task Leo-Brush-Mission-SO101 --num_envs 16 --checkpoint <chemin>\model_<n>.pt --viz kit

# relecture d'un checkpoint avec visualisation
& $il play --rl_library rsl_rl --task Leo-Brush-SO101 --num_envs 16 --checkpoint <chemin>\model_<n>.pt --viz kit

# lancer et suivre une run depuis le notebook : notebooks/launch.ipynb (noyau = le venv d'Isaac Lab)
# l'UI MLflow est sur http://127.0.0.1:5000, le magasin dans outputs/mlflow/
```
