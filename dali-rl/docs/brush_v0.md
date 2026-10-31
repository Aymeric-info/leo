# Tâche `Leo-Brush-Franka` v0 — choix et chiffres

Première brique du contrôle moteur : apprendre à saisir le pinceau et à le déplacer, sans simuler
ses poils ni la peinture. Le contrat (dimensions, poids, termes) est dans `CONTRACTS.md` ; ce
document explique les choix.

## Pourquoi partir de la tâche Lift Franka d'Isaac Lab
- Elle contient déjà ce qu'il faut : table, Franka avec capteurs de contact sur les doigts, objet à
  saisir, cible, récompenses de prise et de suivi, banque de resets valides, curriculum.
- Ses réglages sont maintenus et validés par NVIDIA ; les réécrire nous coûterait des semaines de
  réglage sans rien apprendre de propre au pinceau.
- On ne surcharge que ce qui diffère (objet, palette, zone de cible). Le reste suit les mises à jour
  d'Isaac Lab.
- Workflow *manager-based* : chaque terme (récompense, observation...) se remplace isolément, ce qui
  servira quand on ajoutera le contact poils/toile.

## Robot : Franka Panda
Le robot le mieux supporté par Isaac Lab (configs, actionneurs, pinces réglées). À revoir quand le
bras réel sera choisi.

## Pinceau
- Capsule de 1 cm de rayon et 20 cm de long : l'ordre de grandeur d'un manche de pinceau. Cette forme
  fait déjà partie des objets de Lift, avec une pré-prise validée (ouverture 0,011 m, pinceau couché
  en travers des doigts).
- Masse, frottement et inertie : ceux de Lift (0,2 kg nominal, randomisés ×0,2 à ×2,5, soit
  40 g à 500 g). La plage couvre un pinceau réel (10 à 30 g) sans descendre dans les masses très
  faibles qui rendent le contact instable.
- Pas de poils : le pinceau est un corps rigide. La pointe sera ajoutée quand on travaillera le
  contact avec la toile.

## Table et palette
- Table de Lift : 0,8 × 1,5 m, dessus à 0,255 m, centrée à 0,55 m devant le robot.
- Palette : plaque statique de 25 × 18 × 1 cm posée sur la table, à 0,55 m devant et 0,35 m sur le
  côté du robot. Elle est dans la zone atteignable et hors de la zone où le pinceau apparaît
  (y ∈ [−0,1 ; 0,3] m dans le repère env).
- La palette est déclarée comme obstacle pour les resets, pour qu'aucun état de départ ne mette le
  bras ou le pinceau dedans.

## Cible
- Boîte de ±10 cm en x et y au-dessus du centre de la palette, entre 0,45 et 0,65 m de haut : le
  centre du pinceau reste 20 à 40 cm au-dessus de la palette, ce qui laisse passer un pinceau tenu
  dans n'importe quelle orientation.
- Position seule : l'orientation du pinceau n'est pas encore demandée. Ce sera la v1 (pinceau
  pointe vers le bas), via la variante *Reorient* de Lift qui suit la pose complète.

## Ce qu'on attend de cette version
- Un taux de succès qui monte et une difficulté ADR qui atteint 10 (gravité complète).
- Le budget d'entraînement par défaut de Lift est de 15 000 itérations ; à mesurer sur la RTX 5070.

## Mesures
- Test de 10 itérations, 256 environnements : environ 0,7 s par itération, environ 1 min de
  lancement (démarrage, construction de la scène, banque de resets) une fois les caches chauds. Le
  tout premier lancement d'Isaac Sim est bien plus long (compilation des shaders et des kernels).
