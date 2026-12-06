# dali-rl

Entraînement par renforcement du bras peintre : les tâches (`packages/isaacbrush`), la configuration de
l'agent (`packages/dali`), les scripts et les runs (`outputs/`). Le monde simulé (scène, objets, physique)
est le package `leo` de `../isaaclab/`. Carte du dépôt : `docs/ARCHITECTURE.md` ; interfaces :
`docs/CONTRACTS.md` ; conception : `docs/RL/` ; modèles gardés : `docs/runs/`.

Le bras est un SO-101 (TheRobotStudio), 5 articulations plus une mâchoire mobile (`docs/RL/WORLD.md`).

## Tâches
| Tâche | Rôle | Doc |
|---|---|---|
| `Leo-Brush-SO101` | Politique A : une politique pour saisir le pinceau dans son bocal, le porter (ou porter la main vide) à un point B, le tremper dans la peinture (une banque de *porter*), le ranger en douceur ; action en position articulaire (5 articulations) et pince binaire à 10 Hz, départs tirés de banques d'états, manœuvre de chaque épisode tirée par DRATS. | `docs/RL/POLICY_A.md` |
| `Leo-Brush-Grasp-SO101`, `Leo-Brush-Carry-SO101`, `Leo-Brush-Stow-SO101` | La même tâche réduite à une manœuvre : un expert. | `docs/RL/POLICY_A.md` |
| `Leo-Brush-Mission-SO101` | Mission de test, pour évaluer la politique de `Leo-Brush-SO101` : les manœuvres enchaînées dans un même épisode, sans reset (saisir, porter au-dessus de la peinture, tremper, porter un peu au-dessus de la feuille, porter au-dessus du bocal, ranger), chaque étape lancée par le succès de la précédente. | `docs/RL/POLICY_A.md` |
| `Leo-Paint-SO101` | Politique B : peindre une cible de couverture (1 à 3 traits : segments, arcs, courbes de Bézier, cercles) dans une fenêtre de 96 mm de la feuille, pinceau en main ; même action que A, toile simulée, départs tirés d'une bibliothèque de peintures faites par un peintre scripté ; agent à modèle du monde et gradient analytique (`dali.imagination_runner`). | `docs/RL/POLICY_B.md` |
| `Leo-*-RMA-SO101` | Variante sim2real de chaque tâche de A et de B : randomisation de domaine entière (servos, retard et zéro des codeurs, capteurs, caméra, plant) et RMA ; phase 1 par l'agent par défaut, phase 2 (adaptation de φ) par `--agent rsl_rl_adapt_cfg_entry_point --checkpoint <phase 1>`. | `docs/RL/SIM2REAL.md` |
| `Leo-Paint-Mission-SO101` | A et B joués ensemble par l'orchestrateur (`packages/orchestrator`) pour peindre les toiles du haut niveau sur toute la feuille ; sans reset ni récompense (`scripts/paint_mission.py`). | `docs/RL/ORCHESTRATOR.md` |

## Commandes (PowerShell, depuis la racine du projet)
```powershell
$py = "C:\il_test\env_isaaclab\Scripts\python.exe"; $il = "C:\il_test\env_isaaclab\Scripts\isaaclab.exe"
$s = "$PWD\dali-rl\scripts"   # les scripts, quel que soit le dossier courant

# installation (une fois, dans le venv d'Isaac Lab)
& $py -m pip install --no-deps -e isaaclab -e dali-rl\packages\isaacbrush -e dali-rl\packages\dali -e dali-rl\packages\orchestrator

# tests : ceux de chaque package, puis les tests transverses
cd isaaclab; & $py -m pytest; cd ..
cd dali-rl\packages\isaacbrush; & $py -m pytest; cd ..\dali; & $py -m pytest; cd ..\orchestrator; & $py -m pytest; cd ..\..; & $py -m pytest tests; cd ..

# banques de départ d'une tâche de la politique A (une fois, avant l'entraînement), puis relecture à l'œil
& $py dali-rl\scripts\record_reset_banks.py --task Leo-Brush-SO101 --num_envs 512 --num_states 4000
& $py dali-rl\scripts\record_reset_banks.py --task Leo-Brush-SO101 --banks carry/held_above_paint --num_envs 16 --show --viz kit

# entraînement, lancé depuis le dossier du run (les logs vont dans ./logs/rsl_rl/<expérience>/)
$env:OMNI_KIT_ACCEPT_EULA = "yes"
cd dali-rl\outputs\politic_a\exp\<MM-JJ-AAAA-hh-mm>-<nom>
& $py $s\train.py --task Leo-Brush-SO101 --num_envs 4096 --max_iterations 4000 --run_name <nom>

# évaluation déterministe d'un checkpoint sur chaque banque (écrit eval_model_<n>.json à côté)
& $py $s\evaluate_policy.py --task Leo-Brush-SO101 --checkpoint <chemin>\model_<n>.pt

# même checkpoint sur la mission enchaînée (écrit eval_mission_model_<n>.json à côté), puis à l'œil
& $py $s\evaluate_policy.py --task Leo-Brush-Mission-SO101 --checkpoint <chemin>\model_<n>.pt
& $il play --rl_library rsl_rl --task Leo-Brush-Mission-SO101 --num_envs 16 --checkpoint <chemin>\model_<n>.pt --viz kit

# relecture d'un checkpoint avec visualisation
& $il play --rl_library rsl_rl --task Leo-Brush-SO101 --num_envs 16 --checkpoint <chemin>\model_<n>.pt --viz kit

# politique B : bibliothèque de peintures (une fois, écrit outputs/politic_b/paint_library/default.pt),
# entraînement depuis un dossier outputs/politic_b/exp/<MM-JJ-AAAA-hh-mm>-<nom>, relecture (play.py : isaaclab play ignore ce runner)
& $py dali-rl\scripts\record_paint_library.py --num_envs 256 --num_paintings 4000 --name default
& $py $s\train.py --task Leo-Paint-SO101 --num_envs 1024 --max_iterations 20000 --run_name <nom>
& $py dali-rl\scripts\play.py --task Leo-Paint-SO101 --num_envs 16 --checkpoint <chemin>\model_<n>.pt --viz kit
# vidéos RTX d'un checkpoint (vue large, gros plan, cible et toile ; écrit <dossier du checkpoint>\videos\)
& $py dali-rl\scripts\record_paint_video.py --task Leo-Paint-Straight-SO101 --checkpoint <chemin>\model_<n>.pt --episodes 3

# lancer et suivre une run depuis le notebook : notebooks/launch.ipynb (noyau = le venv d'Isaac Lab) ;
# la run va dans outputs/politic_<a|b>/exp/<MM-JJ-AAAA-hh-mm>-<nom>, son journal lisible dans metrics.log
```
