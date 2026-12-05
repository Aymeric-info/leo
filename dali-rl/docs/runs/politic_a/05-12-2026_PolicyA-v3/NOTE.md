# Politique A v3 — `model_550`

Tâche `Leo-Brush-SO101` (saisir, porter, tremper, ranger : une seule politique), contrat Politique A v3.
Entraînée depuis zéro, graine 42, 4 096 environnements, 550 itérations (58 min sur RTX 5070) :
`dali-rl/outputs/politic_a/exp/12-05-2026-14-40-v3-scratch/` (carte `CARD.md`, run `v3-s42/`).
Remplace `model_600` de `11-17-2026-16-46-unified-precision-v2` (affinage issu des experts).

## Ce qu'elle ajoute

- Récompense v3 : `target_precision` (le moins bon des deux points, haut et pointe, gradué dans sa
  région de succès) et `progress` (cibles atteintes et condition de succès courante) remplacent
  `paint_precision`. Un échec près du but ne rapporte plus autant qu'un succès.
- Recette reproductible depuis zéro : plus besoin d'experts ni d'affinage.
- Évaluation déterministe (512 épisodes par banque) : les 9 banques au-dessus de 0,9 en borne basse
  de Wilson (minimum 0,943) ; trempage 0,963 (contre 0,895), `held_in_jar` 0,969 (contre 0,938).
- Mission enchaînée : 0,820 et 0,785 de missions complètes (contre 0,645 et 0,578).
- Précision : haut et pointe à 4–5 mm de leur cible (médianes), axe juste.

## Ce qu'elle retire ou laisse ouvert

- Une seule graine ; stabilité au-delà de 550 itérations non vérifiée (arrêt manuel).
- Échecs restants : pinceau lâché ou tourné dans la pince en *porter* (1 à 3 %), pointe hors de la
  peinture au trempage (2,5 à 3,7 %) ; rupture de la mission au trempage enchaîné (85–86 % passent).
- Rien pour le transfert : observations exactes, sans bruit ni retard ; `brush_hold` lu des contacts.

## Reproduire

Code : commit de la v3 sur `feat/brush-env-v0` ; depuis un dossier de run :
`train.py --task Leo-Brush-SO101 --num_envs 4096 --seed 42 --max_iterations 2000 agent.save_interval=50`,
garder `model_550.pt`. Évaluation : `scripts/evaluate_policy.py --task Leo-Brush-SO101 --episodes 512`
(lit `outputs/politic_a/multi/`). Démo : `scripts/paint_mission.py --demo --num_envs 1 --video`.
