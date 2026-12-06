# Architecture

dali-rl entraîne la « main » du bras peintre, un SO-101 simulé dans Isaac Lab 3. La politique **A** manipule le
pinceau : saisir, porter, tremper, ranger. La politique **B** peint une cible dans une fenêtre de la feuille.
L'**orchestrateur**, non appris, les enchaîne pour peindre les toiles que lui donne le haut niveau.

```
     rembrandt-vision (photo → caricature)  →  planificateur (toiles C_1 … C_T)
                                │
                                ▼
   ┌──────────── orchestrateur (machine à états, pur Python) ─────────┐   docs/RL/ORCHESTRATOR.md
   │ toiles → états : saisir · porter · tremper · peindre · ranger    │   packages/orchestrator
   └───────────────┬──────────────────────────────┬───────────────────┘
                   │ manœuvre + cible             │ fenêtre de toile
                   ▼                              ▼
   ┌──── politique A (PPO, RSL-RL) ────┐  ┌──── politique B (modèle du monde, ─┐
   │ banques, curriculum, DRATS        │  │      gradient analytique)          │
   │ docs/RL/POLICY_A.md               │  │ docs/RL/POLICY_B.md                │
   └───────────────┬───────────────────┘  └───────────────┬────────────────────┘
                   │ position articulaire cumulée (5) + pince, 10 Hz
                   │ (variantes -RMA : z = μ(p) ou φ(historique) en entrée,     docs/RL/SIM2REAL.md
                   │  randomisation de domaine commune : retard, zéro, capteurs, caméra, plant)
                   ▼
   SO-101, pinceau, bocal, palette, feuille (package leo, ../isaaclab)   docs/RL/WORLD.md
```

## Code

```
packages/isaacbrush/   côté tâches : enregistrement des tâches Leo-* et de leurs variantes -RMA, configs (tasks/so101/),
                       termes MDP (mdp/), randomisation de domaine commune à A et B (dr/, profils dans cfg/dr/),
                       génération des départs (banks/), cinématique sans simulateur, évaluation
packages/dali/         côté apprentissage : configs RSL-RL (PPO, arrêt anticipé), runner de la politique B
                       (imagination, modèle du monde, réseaux, tampons), RMA commun à A et B (rma.py : extrinsèques
                       μ et φ, acteur RSL-RL de A, phase d'adaptation)
packages/orchestrator/ la machine à états qui joue A et B ; pur Python, n'importe aucun autre package
scripts/               points d'entrée fins : train, play, evaluate_policy, record_*, paint_mission
tools/                 utilitaires hors chemin d'entraînement (journal metrics.log, rechargement d'un checkpoint)
tests/                 tests transverses ; ceux d'un package vivent dans packages/*/tests
notebooks/             exploration jetable et lancement d'une run (launch.ipynb)
```

Sens des dépendances : `scripts/` → `isaacbrush`, `dali` ; `isaacbrush` → `leo` → Isaac Lab. `dali` et
`isaacbrush` ne s'importent pas : une tâche nomme sa config d'agent par chaîne (`dali.<module>:<Classe>`), et le
runner de B reçoit le modèle de la mission par l'environnement. Les interfaces figées sont dans `CONTRACTS.md`.

## Données

```
outputs/                    non versionné, temporaire : chaque lancement est une expérience
  politic_<a|b>/exp/<MM-DD-YYYY-hh-mm>-<nom>/   une run (ou une campagne : CARD.md + un sous-dossier par bras)
  politic_a/reset_banks/    banques de départ de A, enregistrées une fois
  politic_b/paint_library/  bibliothèques de peintures de B, enregistrées une fois
  orchestrator/exp/         missions qui jouent A et B ensemble
docs/runs/politic_<a|b>/    les modèles gardés, déplacés à la main sur accord
    DD-MM-YYYY_<Modèle>/      model_<n>.pt + run.json et params/ de sa run, NOTE.md (ce qu'il apporte et
                              retire par rapport au précédent), report.pdf (architecture et résultats)
docs/media/                 vidéos et images qui valent d'être gardées, même règle
```

`tests/test_kept_models.py` recharge chaque modèle de `docs/runs/` dans le réseau que construit le code actuel.

## Documents

| Document | Contenu |
|---|---|
| `README.md` | les tâches et les commandes |
| `docs/ARCHITECTURE.md` | ce fichier |
| `docs/CONTRACTS.md` | les interfaces figées, une ligne par interface, versionnées |
| `docs/RL/WORLD.md` | robot, repères, fréquences, pinceau, scène, physique, cinématique |
| `docs/RL/POLICY_A.md` · `POLICY_B.md` · `ORCHESTRATOR.md` | la conception actuelle de chaque brique, jamais l'historique |
| `docs/RL/SIM2REAL.md` | randomisation de domaine, vecteur privilégié, RMA et export, communs à A et B |

## Dépôts voisins

| Dépôt | Rôle ici |
|---|---|
| `../isaaclab` (package `leo`) | le monde simulé : scène, objets, physique, toile ; aucune tâche ni algorithme |
| `../rembrandt-vision` | photo → caricature stylisée, source des toiles du haut niveau |
| `C:\il_test\IsaacLab` | Isaac Lab 3 (source), ses tâches maintenues et ses skills |
