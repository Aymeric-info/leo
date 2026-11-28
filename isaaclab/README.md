# isaaclab (projet Leo)

Monde simulé du bras peintre, sous forme de projet externe Isaac Lab 3 (package `leo`) : la scène, les
objets et la physique, **rien d'autre**. Les tâches (observations, actions, récompenses, départs, cibles),
les banques de départ et la configuration de l'agent vivent dans `dali-rl/` (packages `isaacbrush` et
`dali`), qui importe ce package.

## Version
- Isaac Lab 3.x (`isaaclab` 28.0.1) avec Isaac Sim 6.2, Python 3.12, PyTorch 2.11 / CUDA 13.0.
- Installation locale : clone dans `C:\il_test\IsaacLab`, venv `C:\il_test\env_isaaclab`.
- Moteur physique par défaut : Newton / MuJoCo-Warp (preset `newton_mjwarp`). La tâche Lift
  définit aussi des presets PhysX, non testés ici.
- RTX 5070, 12 Go : sous le minimum documenté (16 Go). Tester la mémoire avant d'augmenter `--num_envs`.

## Contenu
| Chemin | Rôle |
|---|---|
| `pyproject.toml` | Package `leo`. |
| `src/leo/brush/scene.py` | Monde du pinceau : le SO-101 (asset `SO101_CFG` d'Isaac Lab) posé sur une table, avec le pinceau comme seul objet mobile, une feuille A4, une palette et un bocal ; dimensions, pinceau en trois parties (manche, virole, touffe à contact souple, 32 g), palette à une touche de peinture noire, frottement de torsion des contacts du pinceau, capteurs de contact des deux mâchoires, modèle de contact du solveur (cône elliptique). |
| `src/leo/brush/canvas.py` | Toile simulée, hors MuJoCo, en PyTorch pur et différentiable : fenêtre de 96 × 96 pixels de 1 mm sur la feuille, dépôt de la capsule balayée par la pointe pendant un pas (rayon fonction de l'enfoncement), opacité et charge du pinceau, peinture hors fenêtre. Testée sans simulateur (`tests/test_canvas.py`). |
| `src/leo/brush/compound.py`, `compound_cfg.py` | Spawner d'objets faits de plusieurs formes sous un même corps rigide (pinceau, palette, bocal creux). |
| `tests/` | Tests sans simulateur de la scène. |

Choix et chiffres du monde : `dali-rl/docs/brush_v0.md` ; contrat : `dali-rl/CONTRACTS.md`.

## Commandes (PowerShell)
```powershell
# installation (une fois, dans le venv d'Isaac Lab)
C:\il_test\env_isaaclab\Scripts\python.exe -m pip install --no-deps -e isaaclab

# tests
cd isaaclab; C:\il_test\env_isaaclab\Scripts\python.exe -m pytest
```
Entraînement et relecture : voir `dali-rl/README.md`.
