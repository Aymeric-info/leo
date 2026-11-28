# Curriculum des banques de départ

Décidé et codé le 03/11/2026. Un curriculum par manœuvre de la politique A (`Leo-Brush-SO101` et ses experts) :
les épisodes démarrent près du but au début de la run et s'en éloignent à mesure que la politique réussit. Le code est
`mdp/curriculum.py` (la logique) et `mdp/reset_banks.py` (le tirage) ; les chiffres sont dans `maneuver_env_cfg.py`
(`CURRICULUM`) ; le contrat est dans `CONTRACTS.md` (*Curriculum*).

## Méthode

Les banques d'une manœuvre sont **classées de la plus proche à la plus lointaine du but**. Le curriculum garde un
**niveau** entre 0 et `K − 1` (les `K` banques à parts égales).

- La banque `i` entre dans le tirage quand le niveau passe de `i − 1` à `i` : son poids monte de 0 à 1, puis reste à 1.
  Les banques déjà apprises restent donc dans le mélange, ce qui évite l'oubli des départs faciles.
- Le niveau monte de `step` banques chaque fois que le taux de succès d'une fenêtre de `window` épisodes terminés atteint
  `threshold`. La fenêtre est ensuite vidée : chaque décision repose sur des épisodes joués au niveau courant.
- Le niveau ne redescend jamais. Si une banque nouvelle fait chuter le succès, le niveau s'arrête là jusqu'à ce que la
  politique remonte au seuil : le rythme est celui de la politique, pas de l'horloge.
- **Part initiale** (ajoutée le 03/11/2026) : le tirage du niveau est mélangé au tirage à parts égales pour que la
  première banque démarre à `initial_share` des épisodes (0,8) et que les autres se partagent le reste dès le départ.
  Sans ce mélange, une banque lointaine a un poids nul tant que le niveau ne l'a pas atteinte : sur *saisir* v1, le succès
  plafonnait sous le seuil et `jar_hand_anywhere` n'a jamais été jouée en 1 644 itérations. Avec 0,8, chaque banque est
  jouée et mesurée dès la première itération, ce dont l'arrêt anticipé (`CONTRACTS.md`) a besoin. La part de la
  première banque baisse à mesure que le niveau monte, jusqu'aux parts égales.
- Au niveau maximal, le tirage est celui d'avant le curriculum (banques à parts égales) : l'évaluation et le critère de
  passage de `CONTRACTS.md` ne changent pas.

Le succès qui compte est le succès collant de la métrique *Succès* ; il est déjà crédité par banque dans
`MultiResetManager`, le niveau s'y ajoute sans nouveau capteur.

## Ordre des banques

| Manœuvre | Du plus proche au plus loin | Justification |
|---|---|---|
| Saisir | `jar_hand_near_grasp`, `jar_hand_anywhere` | main à quelques centimètres de la prise, puis main n'importe où |
| Porter | `held_near_target`, `jar_hand_anywhere`, `held_anywhere`, `held_in_jar` | cible à ±3 cm de la pointe ; main vide à amener à la cible, sans pinceau à perdre ; cible n'importe où ; pinceau à sortir du bocal |
| Ranger | `held_partly_in_jar`, `held_above_jar` | pointe déjà dans le bocal ; au-dessus (le placement au-dessus du bocal revient à *porter*) |

Pour *porter*, `held_in_jar` est placée en dernier parce qu'elle a été la plus difficile à l'entraînement de
`2026-11-01_exp_first_test` (53 % de succès contre 64 % pour `held_anywhere` et 63 % pour `held_near_target`) : le
pinceau doit être extrait du bocal sans toucher la paroi. C'est une mesure d'une seule run, à revoir si elle change.

## Réglages

`threshold` *saisir* 0,7 · *porter* 0,5 · *ranger* 0,7 · `step` 0,05 · `window` 512 épisodes · niveau initial 0 · `initial_share` 0,8. Ce sont des valeurs de départ, pas des
valeurs réglées. Ce qu'elles font :

- `threshold` : trop haut, le niveau ne quitte jamais la première banque si la politique plafonne en dessous (le succès de
  *porter* plafonnait à 63 % sur la banque `held_near_target`, donc 0,7 le bloquerait) ; trop bas, le niveau monte avant que
  la politique soit prête. Réglé par manœuvre : le succès d'entraînement compte le bruit d'exploration. Dans la run
  depuis zéro du 17/11/2026 (`11-17-2026-20-55-unified-v21`), celui de *porter* a oscillé entre 0,42 et 0,63 de
  l'itération 500 à 950 (même `held_near_target` vers 0,5, à plus de 85 % en évaluation déterministe) : à 0,7 son
  niveau est resté à 2,35 et le trempage, dernière banque, n'est presque jamais entré. *Porter* passe à 0,5.
- `step` × `window` : vitesse maximale. Avec 1 024 environnements (environ 200 épisodes terminés par itération), une
  fenêtre se remplit en 2 à 3 itérations : passer d'une banque à la suivante prend au moins 20 fenêtres.
- Le niveau n'est pas dans le checkpoint : une run reprise (`--resume`) repart du niveau `initial_level`. Pour reprendre
  une run avancée, passer `initial_level` à la valeur lue dans le log.
- En lecture (`play_mode`) le curriculum est coupé : tirage à parts égales. L'évaluation force une banque à la fois.

## Entraînement fusionné

Codé le 14/11/2026 (`Leo-Brush-SO101`, contrat v2). Le curriculum d'une manœuvre n'a pas besoin des autres : il ne
dépend que des épisodes de sa manœuvre et de ses banques.

1. le gestionnaire de départs tire d'abord la manœuvre (par DRATS, `docs/drats.md`), puis la banque avec le curriculum
   **de cette manœuvre** ;
2. il tient une `BankCurriculum` par manœuvre ; chacune ne reçoit que les succès des épisodes de sa manœuvre, et monte à
   son rythme (*ranger* peut être au niveau maximal pendant que *porter* est encore à son début) ;
3. les banques sont nommées `<manœuvre>/<banque>` (deux manœuvres ont une banque `jar_hand_anywhere`) ; les métriques
   sont `Curriculum/<manœuvre>/level` et `Curriculum/<manœuvre>/success`, y compris pour un expert.

`BankCurriculum` n'a pas changé.

## Ce qui n'est pas fait

- Pas de difficulté continue *à l'intérieur* d'une banque : la progression a la finesse du nombre de banques (2 ou 3 par
  tâche), adoucie par la montée progressive du poids. Pour un curriculum plus fin, il suffit d'enregistrer des banques
  intermédiaires (`scripts/record_reset_banks.py`) et de les insérer dans l'ordre ; le code ne change pas.
- Pas de retour en arrière du niveau. Le tirage des manœuvres selon leur retard est celui de DRATS (`docs/drats.md`).
