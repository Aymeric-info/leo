# Orchestrateur — choix et chiffres

Contrat : `CONTRACTS.md`, *Orchestrateur — v1*. Code : `packages/orchestrator`. La v1 ajoute la démo de la politique A
(voir *Démo de la politique A*, en fin de document) ; tout le reste est celui de la v0.

## Hypothèses de la v0
- **B généralise** (feuille entière au lieu de sa fenêtre de 96 mm) : chaque toile du haut niveau (ex. `data/visage_steps/step1..5.png`, cinq toiles cumulatives :
  contour, sourcils et nez, yeux, bouche, cheveux) est donnée telle quelle à B, sans découpage en fenêtres ni retouche
  du dessin. B lit la feuille entière.
- **Un trempage par toile**, dans la seule peinture noire : pas de changement de couleur, pas de retrempe en cours
  d'étape.
- **Boucle fermée sur la toile** : la toile k part de la toile réellement peinte, pas du C_{k-1} idéal ; ce que l'étape
  précédente a manqué est encore demandé.

## Pourquoi un critère souple
Le succès de la politique A (rayons de 1,5 cm tenus 10 pas) mesure l'apprentissage, il n'est pas fait pour passer la
main : un bras qui s'arrête à 2,5 cm de sa cible ne l'atteindra jamais et bloquerait la mission. La bascule accepte donc,
en plus du succès strict, un état arrêté dans une tolérance souple (rien ne progresse depuis `stall` pas) ou un budget
écoulé dans cette tolérance. Seules restent dures les conditions dont la violation abîme la suite : pinceau tenu, pointe
levée avant de quitter B, pinceau lâché pour finir de ranger.

## Chiffres
- **Tolérance souple des états de *porter* : 3 cm.** B part, à l'entraînement, d'une pointe tirée n'importe où au-dessus
  de sa fenêtre, 2 à 5 cm au-dessus de la feuille (`start_height`) : 3 cm d'écart à une cible à 4 cm restent dans ce
  qu'il connaît. Au-dessus de la peinture, 3 cm laissent `dip` partir d'un point que *tremper* connaît (banque
  `held_above_paint` : 1 à 6 cm au-dessus de la touche, ±1 cm).
- **Tolérance souple de `grasp` : 4 cm**, la `grasp_tolerance` du succès de A.
- **`dip` sans succès strict** : il se termine quand la pointe est restée 3 pas sans progrès dans la région « dans la
  peinture » (`dip_depths`, `paint_radius` : la définition de *Pointe dans la peinture* de la politique A). Un succès
  strict de 10 pas viendrait toujours après cet arrêt.
- **`paint` : stagnation 80 pas (8 s), progrès 0,005 de E, budget 600 pas (60 s).** Sur la feuille entière, un trajet en
  l'air entre deux traits (6 cm/s sur une vingtaine de cm) laisse E immobile 3 à 4 s : la stagnation doit être plus
  longue. Le contour du visage fait environ 44 cm, soit 11 à 44 s à 1–4 cm/s.
- **Budget des états de A : 160 pas (16 s)**, la durée d'un épisode de la politique A.
- **`lost_gap` : 4 cm**, la limite de `brush_lost` de B et la `grasp_tolerance` de A.
- **Retries : 1.**
- **Tolérance souple de `dip` : 4 mm.** La région « dans la peinture » commence 1 mm sous le dessus de la palette et la
  touche a 3 mm d'épaisseur au-dessus : à 4 mm de la région, la pointe est encore dans la touche. Missions
  `11-16-2026-21-33-work-target` (trempage refusé deux fois à 1,1 mm, tolérance 0) et `11-16-2026-21-36-recovery`
  (4 échecs sur 7 entre 2,4 et 2,8 mm, tolérance 2 mm).
- **Écart à la prise jugé en `to_sheet` et `paint` seulement.** Mission `11-16-2026-21-36-recovery` : 4 « pertes » 5 à 6
  pas après `grasp`, écart de 5 à 8 cm, le pinceau frottant la paroi du bocal en sortant. L'évaluation de A ne juge
  l'écart qu'à l'arrivée ; seule B termine son épisode au-delà de 4 cm.
- **Reprise d'un pinceau tourné dans la pince.** Même mission : 5 pertes sur 8 en `paint`, écart à la prise de 4,05 à
  4,3 cm (le seuil de B est 4 cm), et 2 juste après `grasp` (4,8 et 6,9 cm), pinceau toujours tenu. Ranger puis
  ressaisir remet la prise standard avec les seules manœuvres de A ; 3 reprises par mission bornent la boucle.
- **Toile de la feuille : 288 pixels de 1 mm, vue globale par blocs de 18.** 288 = 16 × 18 garde la vue globale de B
  à 16 × 16, la forme de son entraînement, et se divise par les blocs de l'erreur (4, 16) et du champ d'approche (3).
  Elle couvre les 210 mm de la feuille en x et 288 des 297 mm en y. Le dessin est mis à 250 mm de grand côté : le visage
  de `data/visage_steps` fait alors 250 × 152 mm (0,225 mm par pixel d'image, traits de 2 à 3,6 mm).
- **`to_sheet` au-dessus du point de travail, carré de 32 pixels.** Première mission
  (`outputs/orchestrator/exp/11-16-2026-21-29-first-mission`), pinceau amené au-dessus du centre de la feuille : B peint
  ce qui est près de son départ (sourcils, nez, yeux, bouche, un bord du contour) et rien du contour seul (C_1, à plus
  de 10 cm du centre) : 81 pas sans progrès. Sur sa fenêtre d'entraînement, aucun trait n'est à plus de 5 cm du départ.
  32 pixels, la taille de la fovéa de B : le pinceau arrive avec dans la fovéa le plus de travail possible.
- **Perte confirmée sur 3 pas, pince forcée fermée.** Même mission : 4 missions sur 4 arrêtées par une perte, en `paint`
  (3) et juste après `dip` (1). Ouvrir la pince termine l'épisode à l'entraînement de A (*porter*) et de B : aucune ne
  l'ouvre à dessein ; un pas sans contact franc des deux mâchoires (`brush_hold`, seuil 0,1 N) ne suffit pas à dire le
  pinceau perdu.

## Résultats
`outputs/orchestrator/exp/11-16-2026-21-38-gap-states`, 8 environnements, experts de A (`outputs/politic_a/solo/`) et
B (`outputs/politic_b/solo/paint/`, fenêtre de 96 mm à l'entraînement), toiles de `data/visage_steps` :
- 1 mission complète sur 8 (env 4 : 5 toiles, rangée, 2 384 pas soit 4 min simulées) ; fidélité finale 0,56 contre C_5
  (excès 0,05) : sourcils, yeux, nez, bouche, trois quarts du contour, pas les cheveux. Meilleure toile intermédiaire :
  0,68 contre C_2 (env 2).
- Les 7 autres s'arrêtent sur : pinceau tourné dans la pince pendant B (écart 4,1 à 4,4 cm), le plus fréquent, que la
  reprise rattrape jusqu'à épuiser ses 3 reprises ; pinceau tombé (pendant B, ou en portant un pinceau tourné), que
  *saisir* ne sait reprendre que dans le bocal ; trempage manqué deux fois de suite (erreur 4,5 à 14 mm).
- Les bascules sont presque toutes `strict` pour *porter* et `stalled` pour `dip` et `paint` ; B rend la main après
  12 à 47 s.

Ces chiffres sont des points de départ, à mesurer sur la tâche combinée (part des issues `stalled` et `budget`, durée des
états dans le journal).

## Démo de la politique A
`python scripts/paint_mission.py --demo --num_envs 1 --video` : toute l'expérience de A en un seul épisode, sans reset
et sans B, pour la montrer : la main va au bocal et saisit le pinceau, le trempe, le porte au-dessus d'un point de la
feuille, le range, puis le bras revient à sa pose de repos.
- **Même machine, autre plan.** La démo est un plan d'états (`demo_plan`) joué par l'orchestrateur et la boucle de la
  peinture : mêmes critères de bascule, mêmes reprises d'un état échoué, même tâche `Leo-Paint-Mission-SO101`.
- **Départ main n'importe où** (`grasp/jar_hand_anywhere` seule) : l'approche du bocal se voit ; `jar_hand_near_grasp`
  part la main déjà presque en prise.
- **Point au hasard, `to_point`.** Centre de la feuille ± 5 cm en x et ± 8 cm en y, pointe 4 à 10 cm au-dessus : dans
  la région des cibles de *porter* au-dessus de la feuille (pointe 3 à 15 cm au-dessus de la table), loin des bords
  pour que le point reste atteignable sans test de cinématique, que l'orchestrateur n'a pas.
- **`home` scripté.** A n'a pas de manœuvre de retour au repos. Les cibles articulaires vont en ligne droite vers
  `READY_JOINT_POS` de la scène (la pose de départ du robot), 0,04 rad par pas au plus pour l'articulation la plus
  éloignée, soit 0,4 rad/s à 10 Hz : toutes les articulations arrivent ensemble. La pince reste ouverte, comme
  *ranger* l'a laissée.
- **Bascule de `home` à 0,05 rad tenus 5 pas** : la cible articulaire est atteinte exactement, reste l'affaissement du
  bras sous son poids. Démo `outputs/orchestrator/exp/11-17-2026-20-36-demo-a` (4 environnements, seuil alors à
  0,03 rad) : écart final de 0,038 et 0,039 rad dans deux environnements, sortis en `stalled` ; 0,010 dans un troisième.

### Résultats de la démo
Même run : 3 démos complètes sur 4, en 166 à 412 pas (17 à 41 s simulées) ; la quatrième s'arrête sur deux trempages
manqués de suite (erreur 26 puis 13 mm), la faiblesse connue de *porter* dans la peinture. `to_point` atteint son point
en 15 à 19 pas, sortie `strict` partout ; `home` dure 31 à 63 pas.
