# Tâche `Leo-Brush-Franka` v0 — choix et chiffres

> **Version Franka.** Ce document décrit la tâche v0 (`Leo-Brush-Franka`, supprimée) et le monde du Franka. Le bras est maintenant un SO-101 : voir `so101.md` pour les dimensions, la prise et l'action actuelles. Les choix de physique du pinceau et du solveur restent valables.

Première brique du contrôle moteur : apprendre à saisir le pinceau et à le déplacer, sans simuler
ses poils ni la peinture. Le contrat (dimensions, poids, termes) est dans `CONTRACTS.md` ; ce
document explique les choix.

## Pourquoi partir de la tâche Lift Franka d'Isaac Lab
- Elle contient déjà ce qu'il faut : table, Franka avec capteurs de contact sur les doigts, objet à
  saisir, cible, récompenses de prise et de suivi, banque de resets valides, curriculum.
- Ses réglages sont maintenus et validés par NVIDIA ; les réécrire nous coûterait des semaines de
  réglage sans rien apprendre de propre au pinceau.
- On ne surcharge que ce qui diffère (objet, scène, départs, zone de cible). Le reste suit les mises
  à jour d'Isaac Lab.
- Workflow *manager-based* : chaque terme (récompense, observation...) se remplace isolément, ce qui
  servira quand on ajoutera le contact poils/toile.

## Robot : Franka Panda
Le robot le mieux supporté par Isaac Lab (configs, actionneurs, pinces réglées). À revoir quand le
bras réel sera choisi.

## Pinceau
- Bout de bois rigide : capsule de 1 cm de rayon et 22 cm de long (bouts arrondis compris), l'ordre
  de grandeur d'un manche de pinceau.
- Masse tirée de la matière : bois de 600 kg/m³ × volume de la capsule, soit 40 g. La
  randomisation de Lift (×0,2 à ×2,5) donne 8 à 100 g, ce qui couvre un pinceau réel (10 à 30 g).
  La masse de Lift (0,2 kg, soit 40 à 500 g) était celle d'un objet générique : à 500 g, le
  pinceau glissait hors de la pince.
- Frottement : celui de Lift (μ randomisé entre 0,5 et 1), plus un frottement de torsion
  (MuJoCo `condim` 4, coefficient par défaut de Newton). Sans lui, un contact est un point qui ne
  résiste pas à la rotation autour de sa normale : pincé entre deux patins, le manche tournait
  librement comme sur un axe. Avec lui, la surface de contact des patins freine cette rotation, en
  proportion de la force de pince.
- Pas de poils : la pointe sera ajoutée quand on travaillera le contact avec la feuille.

## Scène
- Table de Lift : 0,8 × 1,5 m, dessus à 0,255 m, centrée à 0,55 m devant le robot.
- **Feuille blanche** de 0,5 × 0,7 m : plus de la moitié de la profondeur de la table et environ la
  moitié de sa longueur. Son centre est tiré entre 0,48 et 0,62 m devant le robot, et décalé de 0 à
  12 cm vers le côté opposé à la palette, pour toujours laisser une bande libre au bord.
- **Palette en bois** de 16 × 12 cm avec trois touches de peinture (rouge, jaune, bleu, purement
  visuelles) : à gauche ou à droite de la feuille, 3 à 5 cm après son bord.
- **Bocal** ouvert à 8 pans (7,6 cm de diamètre, 10 cm de haut) : toujours présent, dans la même
  bande que la palette, devant ou derrière elle. La bande est limitée à x ∈ [−0,66 ; −0,24] m pour
  rester dans l'atteinte du Franka (le centre du bocal et celui de la palette restent à moins de
  0,8 m de sa base).
- Les coins de la feuille les plus éloignés du robot sont à plus de 0,8 m de sa base, hors de
  portée du Franka : sans conséquence tant qu'on ne peint pas, à revoir avec le choix du bras réel.
- Feuille, palette et bocal sont des corps cinématiques dont la base est exactement sur le dessus
  de la table : ils ne bougent pas pendant l'épisode et ne s'enfoncent pas.
- Palette et bocal sont faits de plusieurs formes simples sous un même corps rigide (spawner
  `compound` du package `leo`) : le bocal doit être creux pour que le pinceau tienne dedans.

## Départs du pinceau et curriculum
- **Dans le bocal** (facile) : le manche dépasse d'environ 13 cm et se saisit sans approcher la
  table. Le bas du manche est placé 2,5 cm au-dessus de la table, au-dessus du fond du bocal, car
  la banque de Lift refuse tout point du pinceau à moins de 2 cm de la table. Il est incliné de
  1 à 6° vers un cap aléatoire, sans toucher les parois : debout sur son bout arrondi, il est en
  équilibre instable et la simulation l'y laissait indéfiniment. Avec la gravité, il tombe au fond
  et bascule contre le bord ; l'angle de repos (13 à 15°) vient du contact, pas du code.
- **Couché sur la table** (difficile) : les doigts doivent descendre au niveau de la table autour
  d'un manche de 2 cm. Zone devant le robot (x ∈ [−0,6 ; −0,35], y ∈ [−0,12 ; 0,12] m), cap
  aléatoire, souvent sur la feuille ; elle reste à l'écart de la bande palette/bocal.
- La part de départs couchés suit la difficulté ADR de Lift : 0 au début, 50 % à la difficulté
  maximale. Elle monte en même temps que la gravité.
- Mise en œuvre : la banque d'états de Lift stocke le départ dans le bocal (disposition de la scène
  et pose du robot comprises) ; un terme de reset ajouté après elle couche ensuite le pinceau dans
  une part des environnements. Pour que ce départ soit valide sans repasser par la banque, les états
  de la banque gardent le robot à 2 cm au moins au-dessus de la zone couchée.
- Le taux de succès par état de la banque mélange donc les deux départs : l'échantillonnage de Lift
  (qui privilégie les états réussis environ une fois sur deux) les voit comme un seul état.
- Les pré-prises de Lift (pinceau déjà entre les doigts dans 75 % des départs) sont retirées : il
  n'y a que les deux départs ci-dessus. Si l'apprentissage de la prise bloque, ce sont elles qu'il
  faudra remettre en premier.
- Le seuil bas de `object_out_of_bound` part de 0,27 m au lieu de 0,3 m : le pinceau couché est à
  0,29 m. Le pousser contre la table reste un échec tant que la difficulté est basse.

## Cible
- Boîte de ±5 cm en x et y autour du centre de la palette, 20 à 40 cm au-dessus de la table : elle
  suit la palette d'un côté à l'autre. Le pinceau tenu, dans n'importe quelle orientation, passe
  au-dessus de la palette sans la toucher.
- Position seule : l'orientation du pinceau n'est pas encore demandée. Ce sera la v1 (pinceau
  pointe vers le bas), via la variante *Reorient* de Lift qui suit la pose complète.

## Physique vérifiée
Vérifiée par un script de diagnostic (run `2026-10-31_exp_brush_physics`, non versionné) : le bras
est piloté en cinématique inverse et seules ses consignes sont écrites après le reset ; tout
mouvement du pinceau vient des contacts, du frottement et de la gravité. Gravité complète,
16 environnements par cas.
- **Bocal** : posé incliné de 1 à 6°, le pinceau tombe au fond et s'appuie sur le bord, à 13–15°
  dans les 16 environnements ; la force de contact avec le bocal égale son poids.
- **Tenue** : saisi couché à 5 cm d'un bout avec la pince de Lift (environ 1,7 N par patin),
  soulevé de 25 cm puis transporté : tenu dans les 14 cas où la main était bien placée. Il pivote
  dans la pince sous son poids et s'arrête là où le frottement de torsion l'équilibre, comme un
  pinceau tenu du bout des doigts. Saisi dans l'axe dans le bocal et extrait le long de son axe, il
  est tenu aussi, mais le script n'atteint la pose de prise inclinée que dans 4 cas sur 16 : ce
  départ est moins bien couvert par la vérification.
- **Contact avec la feuille** : appuyé verticalement (jusqu'à 1 N), un manche tenu dans l'axe de la
  main y reste, rien ne crée de couple. Traîné de 12 cm, le frottement de la pointe le fait pencher
  dans la pince, de quelques degrés à 30°, puis il se stabilise quand le frottement de la prise
  équilibre celui de la pointe. Le pinceau reste dans la pince pendant l'appui et le tracé dans 8
  cas sur 15 ; les autres étaient tenus de travers (pivotés de 50 à 85° au levage) et l'appui les
  fait sortir de la pince.
- **Deux réglages de Lift ne tenaient pas.** Cône pyramidal et `impratio` 1 : le frottement de
  MuJoCo est mou et le pinceau glissait lentement hors de la pince, main immobile (écart des doigts
  de 18 à 14 mm en 2 s). Corrigé par le cône elliptique et `impratio` 10, le réglage que MuJoCo
  recommande pour la préhension. Contacts sans torsion : le manche tournait librement entre les
  patins et se repliait à plat dès qu'il touchait la feuille.
- **Pince** : celle de Lift (350 N/m) suffit une fois ces deux points corrigés. La raideur d'origine
  du Franka (2000 N/m, environ 10 N par patin) a été essayée : le pinceau devient presque rigide
  dans la main. Elle n'est pas retenue, pour rester au plus près de Lift.
- Un vrai pinceau se penche aussi parce que ses poils plient : pas encore simulé (voir *Pinceau*).

## Ce qu'on attend de cette version
- Un taux de succès qui monte et une difficulté ADR qui atteint 10 (gravité complète).
- Le budget d'entraînement par défaut de Lift est de 15 000 itérations ; à mesurer sur la RTX 5070.

## Mesures
- Test de 10 itérations, 256 environnements, scène complète (feuille, palette, bocal) : environ
  0,65 s par itération, inchangé avec le cône de frottement elliptique (0,64 à 0,71 s), environ 1 min de
  lancement (démarrage, construction de la scène, banque de resets) une fois les caches chauds. Le
  tout premier lancement d'Isaac Sim est bien plus long (compilation des shaders et des kernels).
