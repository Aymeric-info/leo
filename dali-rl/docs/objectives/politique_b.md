# Politique B — peindre : architecture, contrat proposé et plan

Écrit le 14/11/2026, sur la branche `feat/brush-env-v0`. Document de conception : il ne modifie aucun contrat.
Chaque ligne proposée ici passera par `CONTRACTS.md` au moment où elle sera codée ; la section 15 liste ce qui
change par rapport au brouillon `Leo-Paint-SO101 — v0` qui s'y trouve déjà.

Les chiffres sont des **valeurs de départ**, chacune avec sa raison. Ceux qui restent à mesurer sont marqués
« à mesurer » : aucun n'a été vérifié par une run.

## 1. En bref

- **Ce que B apprend d'abord.** Recopier de courtes peintures : 1 à 3 coups de pinceau dans une zone de
  quelques centimètres. Les cibles viennent d'une bibliothèque de peintures produites en simulation par un
  peintre scripté. Toute peinture exécutée est une cible atteignable par construction : c'est le comportement
  de clone demandé, et c'est déjà l'interface finale (toile courante, toile visée).
- **L'architecture.** SuperMimic transposé à la peinture. Un seul modèle du monde, appris et différentiable,
  résume la dynamique que toutes les peintures partagent : le bras, le pinceau tenu, le contact de la touffe.
  La politique s'améliore par rétropropagation à travers de courts déroulés imaginés dans ce modèle, avec un
  critique qui estime le retour au-delà de l'horizon.
- **L'adaptation qui compte.** Seule la mécanique est apprise. La toile, le dépôt de peinture, la récompense et
  les observations sont des fonctions analytiques, écrites en PyTorch, les mêmes dans l'environnement et dans
  l'imagination. Le gradient de l'erreur de toile, pixel par pixel, remonte ainsi jusqu'aux commandes
  articulaires.
- **Pourquoi ce choix.** La récompense de B est une fonction différentiable d'une image. Un gradient du
  premier ordre garde l'information de chaque pixel ; PPO la réduit à un scalaire par épisode. MuJoCo-Warp
  n'est pas différentiable : il faut un modèle appris pour obtenir ce gradient, et c'est exactement ce que fait
  SuperMimic.
- **Ce qui n'est pas acquis.** SuperMimic n'a été montré que sur le suivi de mouvements d'un humanoïde, sur sol
  plat ; ses auteurs listent l'interaction avec des objets comme travail en cours. Aucun code n'est publié. Dans ce que
  j'ai lu, aucun robot peintre n'apprend le geste moteur par RL : tous commandent des paramètres de trait
  qu'un contrôleur classique exécute. Le plan (§ 11) place donc une mesure d'arrêt avant chaque dépense : le
  modèle du monde est jugé seul avant d'entraîner une politique dessus, et un repli (§ 8.7) ne change qu'un
  réglage.
- **Ce qui reste de A.** La sortie (action de dimension 6), la scène, la physique. Rien d'autre : ni
  manœuvres, ni banques, ni curriculum, ni PPO.

## 2. Ce que B doit faire

### 2.1 Place dans la hiérarchie

Le planificateur haut niveau découpe l'image finale en une suite de toiles C_1 … C_T. L'orchestrateur appelle B
avec un couple (C_t, C_{t+1}) : une seule couleur, une zone locale, quelques coups de pinceau. B part pinceau
en main et chargé, pointe au-dessus de la feuille (l'état que laisse *porter* de la politique A), et amène la
toile de C_t à C_{t+1}. B ne trempe pas, ne change pas de couleur, ne saisit ni ne range le pinceau.

### 2.2 Phase 1 : recopier des peintures courtes

Avant qu'un planificateur existe, les couples (C_t, C_{t+1}) sont fabriqués : C_{t+1} est C_t plus 1 à 3 traits
tirés au hasard. La politique doit reproduire ces traits le plus fidèlement possible, à partir de la seule
image : ni trajectoire, ni paramètres de trait ne lui sont donnés.

Ce choix est celui de la littérature. LPaintB appelle cela l'auto-supervision : la peinture produite par un
déroulé remplace la cible, et chaque pas du déroulé devient un exemple réussi. Paint Transformer entraîne son
prédicteur de traits sur des toiles synthétisées à partir de traits aléatoires, sans aucune base d'images.
IMPASTO apprend son modèle de toile « uniquement par auto-jeu du robot », avec des traits tirés uniformément.

### 2.3 Ce qui est fixé, ce qui est libre

| Fixé | Source |
|---|---|
| Action : 5 incréments de cible articulaire (×0,05 rad) et la pince, dimension 6 | demande du 14/11, contrat de A |
| Bras, pinceau, feuille, table, physique du contact | `leo.brush.scene` |
| L'acteur ne lit que ce que la vision et les servos fournissent ; le reste va au critique | `CONTRACTS.md`, *Origine des observations* |
| `dali` et `isaacbrush` ne s'importent pas ; le monde vit dans `leo` | `CLAUDE.md` |

Tout le reste est libre : observations, récompenses, épisode, départs, algorithme, réseau. Aucune règle de A
n'est reprise par défaut. Quand une idée de A revient ici (deux points pour décrire le pinceau, fin d'épisode
sur pince ouverte), c'est parce qu'elle répond à un besoin de B, et la raison est donnée.

### 2.4 Vocabulaire

| Terme | Sens |
|---|---|
| Fenêtre | carré de la feuille où B travaille pendant un appel ; la toile de B est cette fenêtre |
| Cible T | couverture de peinture à ajouter dans la fenêtre, une valeur entre 0 et 1 par pixel |
| Dépôt D | couverture déjà ajoutée par B depuis le début de l'appel |
| Enfoncement δ | profondeur de la pointe sous la surface de la feuille ; joue le rôle de la compression des poils |
| Charge ℓ | peinture restant dans la touffe, entre 0 et 1 |
| État rigide x | état mécanique du bras et du pinceau, tout ce que le modèle appris prédit |
| Contexte ξ | paramètres tirés par épisode que le modèle doit connaître (masse, frottements, pose de la feuille) |
| Modèle du monde | le réseau qui prédit l'état rigide suivant, plus les fonctions analytiques de toile, d'observation, de récompense et de fin |
| Imagination | déroulé de la politique dans le modèle du monde, sans simulateur |
| Peintre scripté | contrôleur écrit à la main qui exécute des traits tirés au hasard, pour fabriquer la bibliothèque |

## 3. Ce que disent les papiers

Ce qui a été lu en entier et ce qui ne l'a été que par résumé est précisé en § 16.

### 3.1 SuperMimic

Liao, Shao, Long, Zakka, Horowitz, Abbeel, Sreenath (UC Berkeley), CoRL 2026. Lu en entier, annexes comprises.

**Problème.** Suivre de grandes bases de mouvements humains avec un humanoïde coûte cher en PPO : SONIC
s'entraîne 7 jours sur 128 GPU. Les mouvements diffèrent, la dynamique du corps est la même ; PPO ne
l'exploite pas.

**Méthode.** Une boucle à trois temps, répétée à chaque itération :

1. *Collecter.* La politique joue dans le simulateur (MuJoCo-Warp, 4 096 environnements) avec un bruit
   d'action ; les transitions vont dans un tampon de taille fixe (1 000 pas par environnement).
2. *Ajuster le modèle.* Un MLP déterministe (3 couches de 2 048) prédit l'état suivant à partir de l'état, de
   l'action et du contexte de simulation (frottement, décalages de calibration, centre de masse). Il est
   ajusté sur des fenêtres de k = 8 pas : parti de l'état enregistré, il se déroule sur ses propres
   prédictions avec les actions enregistrées. Les têtes de récompense, d'observation et de fin d'épisode sont
   « apprises ou calculées analytiquement ».
3. *Améliorer la politique.* Depuis des états du tampon, la politique (déterministe) joue H = 32 pas dans le
   modèle gelé. Le retour imaginé, complété par un critique au-delà de H, est dérivé par rapport aux poids de
   la politique à travers les jacobiennes du modèle. Le critique est ajusté sur des retours GAE calculés sur
   ces mêmes déroulés. C'est un acteur-critique à horizon court dans la lignée de SHAC, où la fin d'épisode
   dure est remplacée par un poids de survie différentiable.

**Résultats utiles ici.**

| Mesure | Valeur |
|---|---|
| Calcul | 3 h sur 1 GPU H100 pour dépasser SONIC, plus de 1 000 fois moins d'heures-GPU |
| Comparaison contrôlée (LAFAN1) | retour 0,82 en 1,2 h sur 1 GPU ; PPO dans le simulateur plafonne à 0,60 (1 GPU) et 0,72 (8 GPU) en 18 h |
| Gradient analytique | atteint le meilleur retour de PPO-sur-le-modèle avec environ 64 fois moins de pas imaginés |
| Vitesse du modèle | plus de 10 fois celle de MuJoCo-Warp entre 2 000 et 16 000 environnements |
| Erreur du modèle à 8 pas | stable (0,007 à 0,011, normalisée) de 1 à 264 h de mouvements |
| Critique | sans lui, l'entraînement échoue à H ≤ 16 ; avec lui, H = 16 vaut H = 32 sans lui ; H = 64 puis 128 ralentissent |

**Limites que les auteurs écrivent.** « Pas de terrain ni d'interaction avec des objets » : sol plat
seulement. Le modèle n'apprend que de la simulation. Les poussées aléatoires ont été retirées de la
randomisation, parce qu'un modèle déterministe ne peut pas représenter une discontinuité d'état. La page du
projet ne donne aucun lien vers du code.

**Trois détails qui serviront.** La politique reçoit une observation sans bruit prédite par le modèle, à
laquelle un bruit connu est ajouté hors du modèle. Les redémarrages du simulateur favorisent les passages où le
retour est bas (50 % uniformes, 40 % selon un softmax du retour, 10 % selon les poids passés). L'évaluation
porte sur les mouvements d'entraînement : elle mesure une couverture, pas une généralisation.

### 3.2 RL à gradient analytique

- **SHAC** (Xu et al., ICLR 2022) : acteur-critique à horizon court par rétropropagation dans un simulateur
  différentiable. C'est l'objectif que SuperMimic reprend.
- **PWM** (Georgiev et al., ICLR 2025) : gradient du premier ordre à travers un modèle du monde appris,
  H = 16, critique TD(λ). Son résultat principal : un modèle appris bien régularisé donne un paysage
  d'optimisation plus lisse que la vraie dynamique de contact, et la précision du modèle n'est pas ce qui
  prédit la performance de la politique. Expériences de contact en locomotion seulement.
- **DMO** (Amigo et al., CoRL 2025) : les trajectoires sont déroulées dans le simulateur, et seuls les
  gradients passent par le modèle appris. L'erreur de prédiction ne se cumule plus. Dans leurs essais, dérouler
  dans le modèle au lieu du simulateur divise par deux environ la performance finale. Moins de 4 millions de
  pas, plus de dix fois moins que PPO ; déployé sur un Go2 réel. Deux limites écrites : la récompense doit être
  différentiable (un bonus à seuil donne un gradient nul), et un MLP d'état ne convient pas aux images. Les
  variantes sans entropie explorent mal ; la variante à entropie maximale est celle qui apprend l'équilibre
  bipède.
- **SAPO** (Xing et al., 2024) : SHAC avec régularisation d'entropie, proposé pour stabiliser l'optimisation
  face aux optima locaux que créent les contacts.

SuperMimic et DMO font donc le pari inverse sur un point : dérouler dans le modèle (rapide, mais l'erreur se
cumule) ou dans le simulateur (exact, mais limité par sa vitesse). SuperMimic répond à l'erreur cumulée par
l'ajustement sur k pas. Ce désaccord fixe le repli de la § 8.7.

### 3.3 Peinture

- **Learning to Paint** (Huang et al., ICCV 2019) : DDPG « à modèle », où l'acteur reçoit son gradient à
  travers un moteur de rendu neuronal différentiable. C'est le précédent direct de l'idée centrale : quand le
  passage de l'action à l'image est différentiable, on dérive à travers.
- **PaintBot, LPaintB, Jia et Manocha 2023** : la politique voit des **vignettes centrées sur le pinceau**, de
  la toile et de la référence (41 × 41 pixels), LPaintB y ajoute une vue globale ; la position du pinceau n'est
  pas donnée en nombre. Récompense : la baisse de l'écart à la référence, divisée par l'écart initial.
  LPaintB : apprentissage auto-supervisé seul 31, RL seul 5, les deux 49 (récompense cumulée, leur premier
  banc). Action : paramètres de trait (angle, longueur, largeur, couleur), jamais des commandes de moteur. Sur
  le vrai bras (3 axes, sans capteur de force), la pression est trouvée par bissection sur l'image du trait.
- **FRIDA, Spline-FRIDA** : pas de physique. Un modèle de trait différentiable, appris sur des traits réels
  tirés au hasard, sert à planifier par descente de gradient. Spline-FRIDA rend des polylignes à épaisseur
  variable, et rapporte un écart au réel plus petit que le modèle d'origine sur les traits complexes.
- **IMPASTO** (Wang et al., mars 2026) : un U-Net prédit la toile suivante à partir d'une **vignette de
  100 × 100 pixels recadrée autour du trait** et de 6 paramètres de trait dont la force normale ; planification
  MPPI sur 5 traits ; 900 traits d'auto-jeu donnent déjà un modèle utilisable. La largeur du trait est une fonction monotone
  étalonnée de la force. Exécution par un Franka à capteur de force, en commande d'effort le long de la
  normale.
- **CoBrush** (Qin et al., octobre 2026) : hiérarchie pour peindre avec un humain. Le haut niveau (un VLM)
  choisit une région et une image d'exemple par tour ; un moteur de rendu la convertit en courbes de Bézier
  exécutées en vitesse cartésienne. Environ 3 min pour 10 traits. Pas de politique de pinceau apprise.
- **Stylized Neural Painting** (Zou et al., CVPR 2021) : une erreur pixel à pixel donne un gradient nul quand
  le trait ne recouvre pas sa cible ; ils ajoutent une perte de transport optimal.

### 3.4 Ce qu'on en retient

| Idée | Source | Décision pour B |
|---|---|---|
| Un modèle appris de la dynamique partagée, ajusté sur k pas, dans la même boucle que la politique | SuperMimic | repris |
| Têtes analytiques quand la fonction est connue | SuperMimic | repris et étendu : toile, récompense, observation, fin |
| Politique déterministe, critique qui prolonge l'horizon, poids de survie | SuperMimic, SHAC | repris |
| Observation sans bruit prédite, bruit connu ajouté hors du modèle | SuperMimic | repris, au durcissement |
| Redémarrages qui favorisent les cas à bas retour | SuperMimic | repris, sur les familles de peintures |
| Cible = futures poses de référence (suivi de mouvement) | SuperMimic | **écarté** : le planificateur fournira une toile, pas une trajectoire, et l'ordre des traits est ambigu |
| Dériver l'acteur à travers un rendu différentiable | Learning to Paint, FRIDA | repris : c'est le rôle de la toile analytique |
| Toutes les peintures exécutées sont des cibles valides | LPaintB, Paint Transformer, IMPASTO | repris : la bibliothèque |
| Vignette centrée sur le pinceau, plus une vue globale | PaintBot, LPaintB, IMPASTO | repris |
| Récompense = baisse d'erreur normalisée par l'erreur initiale | PaintBot, LPaintB | repris |
| Erreur tolérante au décalage | Stylized Neural Painting | repris sous une forme moins chère : erreur sur une pyramide |
| Largeur du trait, fonction monotone étalonnée de l'appui | IMPASTO, Jia et Manocha, calligraphie | repris, avec l'enfoncement à la place de la force |
| Action = paramètres de trait, exécutés par un contrôleur | tous les robots peintres lus | **écarté** : c'est le pari du projet, et ce bras n'a ni capteur de force ni rigidité pour un contrôleur classique |
| Trajectoires du simulateur, gradients du modèle | DMO | repli n° 1 |
| Entropie maximale | SAPO, DMO | repli n° 2 |
| Pas de bonus à seuil dans la récompense | DMO | repris : le succès est une métrique, pas une récompense |

## 4. Idée directrice : SuperMimic des peintures

### 4.1 La correspondance

| SuperMimic | Leo, politique B |
|---|---|
| Base de mouvements (129 514 clips) | bibliothèque de peintures courtes, produites par le peintre scripté |
| Un clip est faisable parce qu'un humain l'a fait | une peinture est faisable parce que le simulateur l'a faite |
| But : les 10 prochaines poses de référence | but : la cible T, comparée au dépôt D |
| Récompense de suivi, dense | baisse de l'erreur de toile, dense tant que le pinceau peint |
| Dynamique partagée : le corps de l'humanoïde | dynamique partagée : bras, pinceau tenu, contact de la touffe |
| Tête de récompense analytique | toile, dépôt, récompense, observation et fin analytiques |
| Contexte : frottement, calibration, centre de masse | contexte : masse et frottements du pinceau, pose et hauteur de la feuille |
| Redémarrage sur une image du clip | départ sur un instant d'une exécution de référence |
| Simulateur MuJoCo-Warp, non différentiable | le même |

### 4.2 Pourquoi cela convient

1. **La dynamique est partagée, et petite.** 5 articulations, une mâchoire, un corps tenu : une trentaine de
   nombres, contre un humanoïde à 29 articulations. Chaque peinture ajoute des données sur la même mécanique.
2. **La récompense est une image.** L'erreur de toile est une somme sur des milliers de pixels, chacun
   dérivable par rapport à la position et à l'enfoncement de la pointe. PPO ne voit que la somme. Sur un geste
   où 1 mm d'enfoncement change la largeur du trait, cette différence est celle qui compte.
3. **Le contact de la touffe est déjà mou.** Sa constante de temps est de 40 ms (`TUFT_CONTACT`) : à 10 Hz,
   l'état suivant varie continûment avec l'action. C'est le cas favorable pour un modèle déterministe.
4. **La toile n'a pas à être apprise.** C'est notre code. Elle est donc exacte dans l'imagination, et
   l'erreur du modèle ne porte que sur la mécanique.
5. **Un seul GPU.** La méthode a été conçue pour cela ; le problème est bien plus petit que le leur.
6. **Le transfert a deux boutons.** Le réseau de dynamique se ré-ajuste sur des journaux du vrai bras, les
   paramètres du dépôt sur des traits réels (§ 13). Les deux inconnues du réel ont chacune leur pièce.

### 4.3 Ce qui ne se transpose pas

- **Interaction avec un objet.** Le pinceau peut glisser dans la pince, et le frottement de la pointe le fait
  pencher. C'est hors de ce que le papier a montré. La mesure d'arrêt de l'étape 4 (§ 11) existe pour cela.
- **Pas de temps.** Leur modèle avance de 20 ms par appel, le nôtre de 100 ms (12 pas de physique). L'état
  suivant est une fonction plus courbe de l'état courant. À mesurer.
- **Récompense moins dense.** Un humanoïde est récompensé à chaque pas. B ne l'est par la toile que lorsqu'il
  peint. Deux réponses : un terme d'approche (§ 7.6) et des départs en plein trait (§ 7.3).
- **Mémoire.** Ils ont 80 Go, nous 12, dont environ 4 pour le simulateur. Le budget est en § 8.6.
- **Généralisation.** Leur politique est évaluée sur ses mouvements d'entraînement. B devra peindre des
  cibles jamais vues : l'évaluation se fait sur une part de la bibliothèque mise de côté (§ 10).

## 5. La toile simulée

La toile est un tenseur par environnement, tenu par notre code, hors de MuJoCo. Son modèle de dépôt est de la
physique du monde : il vit dans `leo` (§ 9), en PyTorch pur, sans simulateur.

### 5.1 Fenêtre et couverture

- **Fenêtre** : carré de 96 mm de côté, 96 × 96 pixels de 1 mm, axes parallèles à ceux du repère base, posé
  n'importe où sur la feuille. 1 mm par pixel parce que le trait le plus large fait 7 pixels et le plus fin
  environ 1 ; 96 mm parce que 3 traits de 7 cm y tiennent. À revoir sur la mémoire mesurée.
- **Repère fenêtre** : origine au centre de la fenêtre, sur la surface de la feuille, z vers le haut. Toutes
  les positions données à B y sont exprimées.
- **Couverture, pas couleur.** Un appel de B n'utilise qu'une couleur. La toile de B est donc un champ
  scalaire : D pour ce que B a déposé, T pour ce qu'il doit déposer. L'orchestrateur calcule T à partir de
  (C_t, C_{t+1}) et de la couleur de l'étape, et la vision calcule D par différence avec la toile au début de
  l'appel. B ne voit jamais de couleur : la même politique sert pour toutes.

### 5.2 Dépôt

À chaque pas de contrôle, la pointe va d'une position a à une position b (dans le plan de la feuille), avec les
enfoncements δ_a et δ_b.

```
rayon           r(δ)  = r_max · rampe(δ / δ_sat)          rampe : 0 sous 0, linéaire, 1 au-delà de 1, lissée
distance        d(p)  = ‖p − a − h·(b − a)‖ − (r_a + h·(r_b − r_a)),   h = proj. de p sur [a, b], bornée à [0, 1]
recouvrement    c(p)  = sigmoïde(−d(p) / τ)
opacité         α     = min(ℓ / ℓ_sec, 1)
dépôt           D'(p) = D(p) + (1 − D(p)) · α · c(p)
charge          ℓ'    = ℓ − aire déposée / A_charge
```

| Paramètre | Départ | Raison |
|---|---|---|
| `r_max` | 3,5 mm | rayon de la touffe (`TUFT_SIZE`) |
| `δ_sat` | 6 mm | haut de la plage d'enfoncement mesurée main appuyée (2,6 à 6,0 mm en médiane, `so101.md`, *v1.5*) |
| `τ` | 0,5 pixel | lissage du bord : anti-crénelage et gradient non nul |
| `ℓ_sec` | 0,2 | sous cette charge, le trait pâlit |
| `A_charge` | 15 cm² | aire couverte par une charge pleine ; 3 traits de 7 cm à pleine largeur. **À étalonner** |

Quatre propriétés, voulues :

- **Un segment par pas, pas une empreinte.** À 10 Hz et 5 cm/s, deux empreintes successives sont à 5 mm : un
  trait fin serait en pointillés. Le dépôt remplit la capsule balayée entre a et b, de rayon variable.
- **Irréversible.** D ne peut que croître.
- **Différentiable partout** par rapport à a, b, δ_a, δ_b et ℓ. Aucun seuil dur.
- **Hors fenêtre.** La part de la capsule qui tombe hors de la fenêtre est cumulée dans un scalaire `outside`,
  compté comme de la peinture en trop.

### 5.3 Ce qui n'est pas modélisé

L'inclinaison du pinceau, le retard de l'empreinte sur l'outil (Karimov et al.), la vitesse, l'étalement de la
peinture fraîche, le mélange avec la peinture déjà là. Chacun peut entrer plus tard comme un paramètre de plus
du dépôt, étalonné sur des traits réels, sans toucher au reste : c'est l'intérêt d'avoir isolé cette fonction.

### 5.4 Un écart connu

La toile ne lit la pointe qu'aux pas de contrôle. Entre deux pas, la vraie pointe suit une courbe et la toile
une corde. Comme la même règle vaut dans l'environnement et dans l'imagination, l'apprentissage est cohérent ;
l'écart est avec le réel. Il se mesure à l'étape 2 (trajectoire à 120 Hz contre polyligne à 10 Hz). S'il
dépasse un demi-pixel aux vitesses de peinture, la toile lira la pointe à 3 instants par pas, que le modèle
prédira aussi.

## 6. La bibliothèque de peintures

### 6.1 Le peintre scripté

Un contrôleur écrit à la main, qui a accès à tout l'état du simulateur :

1. Tirer une fenêtre sur la feuille, entièrement atteignable pointe posée (`kinematics.reachable`).
2. Tirer 1 à 3 traits : une ligne médiane (segment, arc, Bézier quadratique ou cubique), un profil
   d'enfoncement le long du trait (constant, effilé, renflé) et une vitesse.
3. En déduire les positions de la pointe à 10 Hz, levées et trajets en l'air compris, puis les cibles
   articulaires par la cinématique inverse analytique.
4. Jouer ces cibles **par l'action de B**, c'est-à-dire en incréments bornés, avec une correction
   proportionnelle sur l'enfoncement lu dans le simulateur.
5. Enregistrer à chaque pas l'état rigide, le dépôt, la charge et l'action.

La peinture obtenue à la fin est la cible T. Le peintre n'a pas besoin d'être précis : ce qu'il a réellement
peint, bavures et affaissement du bras compris, **est** la cible. Un trait raté reste une cible faisable.

### 6.2 Ce que la bibliothèque fournit

| Produit | Usage |
|---|---|
| Cibles T | les buts de la politique |
| États le long de l'exécution (pointe en l'air, au début d'un trait, en plein trait, entre deux traits), avec leur dépôt partiel | les départs d'épisode (§ 7.3) |
| Transitions riches en contact | les premières données du modèle du monde, qu'une politique initiale au hasard ne produirait pas |
| Une politique de comparaison | le peintre scripté rejouant ses propres spécifications donne le niveau de référence de l'évaluation (§ 10) |
| Actions | disponibles pour un clonage, non utilisées (§ 14) |

Un seul mécanisme, hors ligne : `scripts/record_paint_library.py` écrit
`outputs/politic_b/paint_library/<nom>.pt`. Avec 1 024 environnements, 20 000 peintures prennent quelques
minutes de simulation (à mesurer). Une part est mise de côté pour l'évaluation et n'est jamais vue à
l'entraînement.

### 6.3 Distribution de départ

| Grandeur | Tirage |
|---|---|
| Nombre de traits | 1 (50 %), 2 (30 %), 3 (20 %) |
| Famille | segment, arc, Bézier quadratique, Bézier cubique, à parts égales |
| Longueur | 1,5 à 7 cm, rayon de courbure d'au moins 1 cm |
| Enfoncement visé | 1 à 6 mm, profil constant, effilé ou renflé |
| Vitesse de la pointe | 1 à 4 cm/s |
| Position | à 8 mm au moins du bord de la fenêtre ; les traits peuvent se croiser |
| Charge initiale | 0,6 à 1 : la peinture manque parfois avant la fin |

### 6.4 Ce que cette distribution ne couvre pas

Les cibles du planificateur ne viendront pas du simulateur : certaines ne seront pas exactement faisables. La
phase 1 ne l'apprend pas. Le pont est prévu au durcissement : cibles légèrement floutées, déformées ou
seuillées, pour que B apprenne « le plus proche faisable ». Dans l'autre sens, le planificateur devra produire
ses étapes avec le même modèle de dépôt : c'est la « projection sur ce que B sait faire » du contrat.

## 7. La tâche `Leo-Paint-SO101` : contrat proposé

### 7.1 Manœuvre et commande

Une seule manœuvre, *peindre*. Pas de one-hot. La commande d'un épisode est la fenêtre (sa position sur la
feuille) et sa cible T, fixes pendant l'épisode. Approcher, poser, tirer le trait, lever, passer au trait
suivant : ces phases ne sont ni commandées ni observées, elles sortent de la récompense.

L'orchestrateur reprend la main sur un critère de vision (toile assez proche de C_{t+1}), sur une charge vide,
ou à l'expiration du temps. B ne décide pas de sa propre fin.

### 7.2 Fréquences

| Grandeur | Valeur |
|---|---|
| Pas physique | 1/120 s |
| Pas de contrôle | 1/10 s (décimation 12), celui de A : la sortie garde le même sens (0,5 rad/s au plus) |
| Durée d'épisode | 16 s (160 pas), troncature non terminale. À réduire sur la durée mesurée des peintures |

Le pas de 10 Hz est une hypothèse à vérifier, pas un acquis : voir § 5.4 et § 14.

### 7.3 Départs

Chaque épisode part d'un état d'une exécution de référence : sa cible est la peinture finale de cette
exécution, son dépôt initial est celui de l'instant choisi.

| Départ | Part initiale | Ce qu'il enseigne |
|---|---|---|
| Début de l'exécution : pointe en l'air au-dessus de la feuille, rien de peint | 40 % | l'appel tel que l'orchestrateur le fera |
| Instant quelconque | 60 % | continuer un trait, finir, lever, reprendre après un trempage |

Partir en plein mouvement de référence est ce que DeepMimic appelle l'initialisation sur l'état de référence,
et ce qu'OmniReset généralise ; SuperMimic redémarre de la même façon sur sa base de mouvements. Ici ces
départs donnent en plus un gradient de toile dès la première itération, puisque la pointe est déjà sur le
papier.

Le tirage des peintures suit la règle de SuperMimic, par famille (nombre de traits × forme × type de départ) :
50 % à parts égales, 40 % selon un softmax du retour moyen (les familles mal réussies reviennent plus souvent),
10 % selon les poids passés. Il n'y a pas d'autre curriculum.

L'état enregistré est rejoué dans un environnement dont la masse et les frottements du pinceau sont autres que
ceux de l'enregistrement. La même cible demande alors un autre appui : la politique doit régler sa pression sur
ce qu'elle voit.

### 7.4 Action (dim 6)

Celle de A, terme pour terme : 5 incréments de cible articulaire (×0,05 rad, cumulés, bornés aux butées
douces) et la pince (< 0 ferme).

- La politique sort ses 6 valeurs par une tangente hyperbolique : chaque incrément est borné à 0,05 rad par
  pas, la borne du seul transfert publié sur ce bras (`so101.md`, *v1.4*). C'est un réglage de l'agent, le
  terme d'action ne change pas.
- **Commander l'ouverture de la pince met fin à l'épisode** (`brush_lost`). La règle est analytique et se
  lisse dans l'imagination (§ 7.7) : la sixième sortie reçoit un gradient net, sans que le modèle ait à
  apprendre ce que fait une pince qui s'ouvre, événement qu'il ne verrait presque jamais.

### 7.5 Observations

Positions dans le repère fenêtre. Sans bruit en phase 1 ; bruit, retard et masquage au durcissement (§ 11,
étape 7).

**Acteur.** Trois groupes, parce qu'une image et un vecteur ne se concatènent pas.

| Groupe | Terme | Forme | Contenu | Source réelle |
|---|---|---|---|---|
| `fovea` | cible, dépôt | 2 × 32 × 32 | T et D recadrés autour de la pointe, à 1 mm par pixel | vision |
| `periphery` | cible, dépôt | 2 × 16 × 16 | T et D de toute la fenêtre, moyennés par blocs de 6 mm | vision |
| `policy` | `tip_pos` | 3 | pointe du pinceau ; z est sa hauteur au-dessus de la feuille | vision |
| | `brush_axis` | 3 | direction de la pointe vers le haut du pinceau | vision |
| | `pads_pos` | 3 | centre des pads | servos (cinématique directe) |
| | `joint_pos` | 6 | 5 articulations et la mâchoire | servos |
| | `target_gap` | 5 | cible articulaire cumulée − position | servos |
| | `last_action` | 6 | action précédente | — |
| | `load` | 1 | charge ℓ | vision |

Le groupe `policy` fait 27 nombres par pas ; l'acteur reçoit les 3 derniers pas (81).

Raisons :

- **Deux échelles.** La vignette donne la direction et la largeur du trait sous le pinceau ; la vue globale
  dit où est le travail restant. C'est le couple « égocentrique + global » de LPaintB.
- **T et D séparés**, et non leur différence : la différence confond « déjà peint comme il faut » et « rien
  à peindre ».
- **`target_gap`** est la seule lecture de l'effort sur un bras sans capteur de force : la cible s'éloigne de
  la position quand la pointe appuie. Le bilan de A l'avait identifié (§ 3.3 du bilan).
- **Historique court** pour lire les vitesses et, plus tard, le retard. Pas de vitesse simulée dans l'acteur.
- **`load`** est la grandeur la moins sûre côté vision (§ 14).

**Critique et modèle du monde.**

| Groupe | Dim | Contenu |
|---|---|---|
| `state` | 29 | état rigide x : `joint_pos` (6), `joint_vel` (6), cible articulaire du bras (5), haut du pinceau (3), pointe (3), leurs vitesses (6), repère base |
| `context` | 8 | contexte ξ : masse du pinceau (1), frottement du robot (1) et des trois parties du pinceau (3), centre de la feuille (2), hauteur de sa surface (1) |

Le pinceau est décrit par ses deux points, haut et pointe. Il est de révolution : sa rotation propre ne change
ni le contact ni le dépôt, et la pointe, dont dépend toute la toile, est ainsi une composante directe de
l'état. Le critique reçoit `state`, `context`, et les images sans bruit.

### 7.6 Récompenses

Toutes sont des fonctions lisses de l'état, de l'action et de la cible : la rétropropagation l'exige, et DMO
note qu'un bonus à seuil ne donne aucun gradient.

**Erreur de toile.** Pour chaque facteur s parmi (1, 4, 16), la différence T − D est moyennée par blocs de
s × s pixels ; dans chaque bloc, la partie positive est du manque, la partie négative de l'excès :

```
e_s(D) = Σ_blocs  aire · ( max(v, 0) + β · max(−v, 0) ),      v = moyenne de (T − D) sur le bloc
E(D)   = [ (e_1 + e_4 + e_16) / 3  +  β · outside ] / ΣT
```

E vaut 1 sur une toile vierge et 0 sur une copie parfaite. β = 2 : la peinture en trop ne s'efface pas, la
peinture manquante se rattrape à l'appel suivant.

La pyramide est ce qui rend l'erreur utilisable. Avec la seule échelle fine, un trait décalé de 2 mm ne
recouvre plus sa cible : il coûte autant qu'un trait absent, plus l'excès, et la politique apprend à ne rien
peindre. À l'échelle de 16 mm, ce même trait annule sa cible. L'échelle grossière attire, l'échelle fine
précise.

| Terme | Poids | Formule | Rôle |
|---|---|---|---|
| `canvas` | 10 | E(D_t) − E(D_{t+1}) | fidélité ; la somme sur l'épisode vaut 10 × (1 − E finale) quelle que soit la quantité de peinture |
| `reach` | 3 | A_{t+1} − A_t, avec A = Σ_p R(p) · k(‖pointe − p‖) / ΣT, R = max(T − D, 0), k(d) = 1 / (1 + d / 1 cm) | amener la pointe au travail restant quand elle ne peint pas |
| `rest` | 0,02 | (1 − w) · min(z / 3 cm, 1), avec w = min(ΣR / (0,05 · ΣT), 1) · min(ℓ / ℓ_sec, 1) | une fois le travail fini ou la charge vide, lever la pointe et attendre |
| `over_press` | −0,1 | max(δ − δ_sat, 0) / δ_sat | ne pas écraser la touffe |
| `action_rate` | −0,01 | ‖a_t − a_{t−1}‖² | régularité du geste |
| `brush_lost` | −10 | 1 au pas où l'épisode finit par `brush_lost` | perdre le pinceau coûte une peinture entière |

- **`reach` est un champ, pas une distance.** Une distance au trait le plus proche saute quand un trait se
  termine et que le suivant est loin : finir un trait serait puni. A varie continûment avec la pointe et avec
  D. Peindre fait baisser A (le travail proche disparaît) ; comme son poids est inférieur à celui de `canvas`,
  le bilan de chaque pixel peint reste positif. A vaut 0 quand tout est peint.
- **`canvas` et `reach` sont des différences** : leur somme sur l'épisode ne dépend que du début et de la
  fin. Toutes les peintures ont ainsi la même échelle de retour, sans normalisation par tâche.
- **`rest`** est le seul terme versé à chaque pas, volontairement petit : 20 pas de retouche coûtent 0,4,
  moins que les 5 derniers pour cent d'une peinture (0,5).
- Les anciens `canvas_progress` et `off_target_paint` du brouillon sont un seul terme : l'excès est dans E.

### 7.7 Terminaisons

| Terme | Type | Dans le simulateur | Dans l'imagination |
|---|---|---|---|
| `time_out` | troncature | 16 s | sans objet : le critique prolonge |
| `brush_lost` | échec | pince commandée ouverte, ou pinceau à plus de 4 cm de la prise standard | probabilité lisse : sigmoïde de la commande de pince et de l'écart à la prise |
| `abnormal_robot` | échec | vitesse articulaire au-delà de la limite du solveur | non modélisé |

Ni succès ni charge vide ne terminent l'épisode : la politique doit apprendre à tenir la pointe levée, et
moins de fins d'épisode font moins de discontinuités pour un modèle déterministe.

### 7.8 Succès (métrique, sans effet sur l'épisode)

Au dernier pas : fidélité 1 − E au-dessus d'un seuil, excès sous un seuil, pointe à plus de 2 cm de la feuille,
pinceau tenu. Les deux seuils ne sont pas choisis à la main : ils sont réglés sur le peintre scripté (§ 10).

### 7.9 Randomisation

Au démarrage : masse et frottements du pinceau, frottement du robot. Par épisode : prise (glissement le long
du manche, bascule), hauteur de la surface de la feuille (± 1 mm), `r_max` et `A_charge` (± 20 %).

La hauteur randomisée a un rôle précis : sans elle, la politique apprendrait à survoler la feuille à un
dixième de millimètre entre deux traits. Avec elle, elle doit garder une marge. La plage de masse est à
décider (§ 14) : la raideur du contact de la touffe suit la masse (`so101.md`, *v1.5*).

## 8. L'apprentissage

### 8.1 Vue d'ensemble

```
            ┌────────────────────────── simulateur (MuJoCo-Warp) ──────────────────────────┐
 collecter  │  politique + bruit d'action  →  état rigide x', toile D', charge ℓ'           │
            └───────────────┬──────────────────────────────────────────┬───────────────────┘
                            │ transitions (x, a, ξ, x')                │ états complets (x, ξ, D, T, ℓ)
                            ▼                                          ▼
 ajuster        modèle de dynamique f (MLP)                 départs de l'imagination
                fenêtres de k pas, pertes sur x
                            │ gelé
                            ▼
 améliorer      H pas imaginés :  observer (analytique) → politique → f → toile, récompense, fin (analytiques)
                gradient du retour imaginé + critique, rétropropagé jusqu'aux poids de la politique
```

### 8.2 Le modèle du monde

**Partie apprise.** Un MLP f prédit la variation normalisée de l'état rigide :
x' = x + σ · f(x, a, ξ). Entrée 29 + 6 + 8, sortie 29. Trois couches de 512 pour commencer : le MLP de
SuperMimic (3 × 2 048) sert un corps à 29 articulations, celui de DMO pour une main Allegro fait 2 × 1 792.
Après chaque pas, haut et pointe sont ramenés à 22 cm l'un de l'autre.

**Ajustement.** Sur des fenêtres de k = 8 pas du tampon, le modèle part de l'état enregistré et se déroule sur
ses propres sorties avec les actions enregistrées ; la perte est l'écart quadratique normalisé à chaque pas.
C'est cet ajustement sur plusieurs pas qui, d'après SuperMimic, rend le modèle stable au-delà de k.

**Parties analytiques.** Aucune n'a de perte.

| Tête | Fonction | Où elle est écrite |
|---|---|---|
| Toile et charge | § 5.2, à partir de la pointe avant et après le pas | `leo` |
| Observation sans bruit | § 7.5, à partir de x, D, T, ℓ ; `pads_pos` par cinématique directe | `isaacbrush` |
| Récompense | § 7.6 | `isaacbrush` |
| Fin d'épisode | § 7.7 | `isaacbrush` |

Les termes de récompense et d'observation de l'environnement appellent ces mêmes fonctions : une formule
n'existe qu'une fois.

### 8.3 Acteur et critique

- **Acteur.** Un petit réseau convolutif par groupe d'images (3 couches pour `fovea`, 2 pour `periphery`),
  dont les sorties sont concaténées aux 81 nombres de `policy`, puis un MLP 512-256-128 et une tangente
  hyperbolique. Déterministe.
- **Critique.** Même forme, poids séparés, entrées privilégiées (§ 7.5), sortie scalaire.
- **Pas de code latent.** SuperMimic sépare un encodeur de but et un décodeur pour partager le décodeur
  entre plusieurs types de but. B n'a qu'un type de but : cette séparation serait un mécanisme sans usage.

### 8.4 La boucle

À chaque itération :

1. **Collecter.** Les environnements avancent d'un pas avec la politique et un bruit d'action gaussien. Les
   transitions rigides vont dans le tampon de dynamique, les états complets dans le tampon de départs. Le bruit
   ne sert qu'à élargir ce que le modèle voit.
2. **Ajuster le modèle** sur des fenêtres tirées du tampon de dynamique.
3. **Améliorer la politique.** Tirer des états de départ ; dérouler H pas dans le modèle gelé ; maximiser

   ```
   Ĵ = E[ Σ_{t<H} γ^t · c_t · r_{t+1}  +  γ^H · c_H · V(s_H) ],      c_{t+1} = c_t · (1 − d_{t+1})
   ```

   où d est la probabilité de fin et c le poids de survie.
4. **Ajuster le critique** sur les retours GAE des mêmes déroulés, cibles figées :
   R_t = r_{t+1} + γ · (1 − d_{t+1}) · [(1 − λ) · V_{t+1} + λ · R_{t+1}], avec R_H = V_H.

Deux tampons parce que leurs contenus n'ont pas la même taille : une transition rigide pèse une centaine de
nombres, un état complet porte une toile de 9 216 pixels. Le modèle n'a pas besoin des toiles, l'imagination
n'a besoin que d'états de départ.

### 8.5 Réglages de départ

| Réglage | SuperMimic | B, départ | Raison de l'écart |
|---|---|---|---|
| Environnements | 4 096 | 1 024 | 12 Go ; 3,9 Go mesurés pour A à ce nombre (version Franka) |
| Tampon de dynamique | 1 000 pas par env. | 500 pas par env. | 50 s de données par environnement à 10 Hz |
| Tampon de départs | le même tampon | 32 pas par env. | une toile par état |
| Fenêtre k | 8 | 8 | — |
| Horizon H | 32 (0,64 s) | 16 (1,6 s) | pas de 100 ms ; mémoire. Balayer 8, 16, 32 comme leur figure 4 |
| Déroulés imaginés par mise à jour | 4 096 | 1 024 | mémoire |
| Lots du modèle par mise à jour | 10 × 2 048 fenêtres | 4 × 1 024 | modèle 16 fois plus petit |
| Bruit d'action | N(0 ; 0,1²) | N(0 ; 0,1²) | 0,005 rad, environ 1,5 mm à la pointe |
| γ, λ | 0,99 ; 0,95 | 0,99 ; 0,95 | horizon effectif de 10 s à 10 Hz |
| Optimiseur | Adam, 2e-4, décroissance cosinus | le même | — |
| Écrêtage du gradient de la politique | norme 1, puis 0,1 par composante | le même | — |
| Critique | 5 époques de 4 mini-lots | le même | — |
| Politique | déterministe | déterministe | — |

### 8.6 Budget (estimations, à mesurer à l'étape 5)

- **Simulateur** : environ 4 Go à 1 024 environnements (mesure de A, version Franka).
- **Imagination** : la mémoire suit le produit déroulés × horizon. Par déroulé et par pas, il faut garder la
  toile (9 216 nombres) et les activations des réseaux convolutifs (de l'ordre de 10 000 nombres). À 1 024
  déroulés de 16 pas : 2 à 3 Go. Deux choix d'écriture tiennent ce chiffre : le dépôt ne se calcule que sur un
  carré autour du segment, et la récompense de toile, étant une différence, ne se calcule que sur la zone
  touchée.
- **Tampons** : moins de 1 Go.
- **Total** : 7 à 9 Go sur 12. Le premier bouton est le nombre de déroulés imaginés, le second l'horizon.
- **Temps** : inconnu. Un pas de 1 024 environnements prend environ 60 ms (17 000 pas par seconde mesurés sur
  *porter*) ; un déroulé imaginé de même taille devrait prendre quelques millisecondes par pas. C'est ce
  rapport qui justifie de dérouler dans le modèle.

### 8.7 Le choix de l'algorithme, et les replis

SuperMimic vient avec son algorithme d'amélioration : il n'y a pas à lui en associer un autre. Les
alternatives, pour mémoire :

| Algorithme | Principe | Pour | Contre | Décision |
|---|---|---|---|---|
| PPO dans le simulateur | gradient par vraisemblance | infrastructure de A ; RSL-RL a un modèle convolutif (`RslRlCNNModelCfg`) | réduit l'erreur d'image à un scalaire ; 0,60 à 0,72 contre 0,82 dans la comparaison contrôlée de SuperMimic | **run de comparaison**, pas la voie principale |
| PPO dans le modèle (RWM) | idem, sur déroulés imaginés | simple | 64 fois plus de pas imaginés que le gradient analytique | écarté |
| **Gradient analytique dans le modèle, horizon court, critique** (SuperMimic) | § 8.4 | exploite la structure de l'image ; rapide | l'erreur du modèle se cumule sur H pas | **retenu** |
| Même objectif, trajectoires du simulateur, gradients du modèle (DMO) | une fonction d'échange de gradient | pas d'erreur cumulée ; deux fois la performance finale dans leurs essais | chaque mise à jour attend le simulateur | **repli n° 1** |
| Le même avec entropie (SAPO) | politique stochastique | exploration ; c'est la variante qui réussit la tâche d'exploration de DMO | des réglages en plus | **repli n° 2** |
| Planification en ligne (MPPI d'IMPASTO, TD-MPC2) | optimiser à chaque pas | pas de politique à entraîner | calcul embarqué à chaque pas de contrôle | écarté pour la v0 |
| DreamerV3 | dynamique latente apprise depuis les pixels | général | apprendrait une toile que nous savons écrire | écarté |

**Repli n° 1.** Il est gratuit par construction. La toile étant analytique, elle se recalcule à partir des
états du simulateur aussi bien qu'à partir des états prédits ; seule la source de l'état suivant change. Il se
déclenche si le modèle échoue à sa mesure d'arrêt (étape 4), ou si la politique réussit en imagination et
échoue en simulation.

**Repli n° 2.** Il se déclenche si la politique reste dans un optimum local alors que le modèle est bon : par
exemple, ne jamais poser la pointe.

## 9. Où va le code

| Où | Contenu | Raison |
|---|---|---|
| `isaaclab/src/leo/brush/canvas.py` | fenêtre, rayon, dépôt, charge ; PyTorch pur, testé sans simulateur | c'est de la physique du monde |
| `isaacbrush/tasks/so101/paint_env_cfg.py` | enregistrement de `Leo-Paint-SO101`, configurations | tâche |
| `isaacbrush/mdp/paint.py` | commande *peindre* : fenêtre, cible, dépôt, charge par environnement ; avance la toile à chaque pas | mission |
| `isaacbrush/mdp/paint_model.py` | observation, récompense et fin en fonctions pures ; l'objet remis à l'agent | mission, partagée avec l'imagination |
| `isaacbrush/banks/strokes.py` | tirage des traits, peintre scripté | génération des départs |
| `scripts/record_paint_library.py` | écrit la bibliothèque | point d'entrée fin |
| `dali/world_model.py` | MLP de dynamique, normalisation, perte sur k pas | apprentissage |
| `dali/imagination.py` | déroulé imaginé, objectif, cibles du critique | apprentissage |
| `dali/imagination_runner.py` | tampons, boucle, journaux, checkpoints | apprentissage |
| `dali/paint_cfg.py` | configuration de l'agent, nommée par chaîne dans l'enregistrement de la tâche | contrat |

Les noms sont des propositions, à figer à l'implémentation ; `ARCHITECTURE.md` est à mettre à jour avec eux.

**Le point délicat.** L'imagination a besoin des fonctions de la tâche, et `dali` n'importe pas `isaacbrush`.
La réponse est une ligne de plus au contrat d'environnement : l'environnement remet à l'agent, à l'exécution,
un objet qui porte ces fonctions.

```python
class PaintModel:                                   # implemented in isaacbrush, handed over by the environment
    def read(self) -> PaintState: ...               # full state of the simulated environments
    def observe(self, state) -> dict: ...           # noise-free actor and critic observations
    def advance(self, state, action, rigid_next):   # canvas and load after the step, reward, termination probability
        ...
```

`dali` ne connaît que cette interface. C'est le même principe que l'enregistrement d'une tâche qui nomme son
agent par une chaîne.

**Lancement.** `scripts/train.py` remplace déjà le constructeur de runner d'Isaac Lab par celui de `dali`. Il
suffit que ce constructeur reconnaisse le nouveau runner. Le point d'entrée d'Isaac Lab lui demande
`learn`, `load`, `add_git_repo_to_log`, et la lecture `get_inference_policy` : `isaaclab play` fonctionnera
tel quel.

## 10. Évaluation

Sur les peintures mises de côté, politique sans bruit d'action, chaque famille séparément.

| Mesure | Définition |
|---|---|
| Fidélité | 1 − E à la fin de l'épisode |
| Manque, excès | parts de ΣT, à l'échelle fine |
| Recouvrement | intersection sur union de T et D seuillés à 0,5 |
| Succès | § 7.8 |
| Durée | pas jusqu'à la dernière peinture déposée |
| Pinceaux perdus | part d'épisodes finis par `brush_lost` |

Trois références donnent leur sens aux chiffres :

| Référence | Ce qu'elle fait | Ce qu'elle borne |
|---|---|---|
| Ne rien faire | pointe levée | fidélité 0 |
| Rejeu aveugle | les actions enregistrées, rejouées dans un environnement à la masse et à la prise différentes | ce que vaut une trajectoire sans retour visuel |
| Peintre scripté | les spécifications des traits, avec accès à l'état du simulateur | le niveau d'un contrôleur classique privilégié |

**Seuils du succès** : le premier décile de la fidélité et le neuvième décile de l'excès du peintre scripté.
**Critère de passage** de la phase 1 : succès au-dessus de 80 % sur chaque famille, et fidélité moyenne
au-dessus de celle du rejeu aveugle. Atteindre le peintre scripté, qui voit ce que la politique ne voit pas,
serait un très bon résultat, pas un critère.

Le modèle du monde a ses propres mesures, journalisées en continu : erreur de la pointe à 8 et à 16 pas, en
millimètres, séparément en l'air et au contact ; et recouvrement entre la toile imaginée (modèle déroulé sur
des actions enregistrées) et la toile réelle.

Plus tard, une évaluation en suite, sur le modèle de `Leo-Brush-Mission-SO101` : plusieurs appels enchaînés
sans remise à zéro, fenêtre et cible changeant à chaque appel, la charge remise à 1 entre deux.

## 11. Plan par étapes

Chaque étape a un critère de passage. Les runs d'essai vont dans `outputs/politic_b/exp/<MM-JJ-AAAA-hh-mm>-<nom>`.

| Étape | Contenu | Critère de passage |
|---|---|---|
| 0 | Trancher les décisions de la § 14 ; écrire `Leo-Paint-SO101 — v0` dans `CONTRACTS.md` à la place du brouillon | contrat relu |
| 1 | `leo.brush.canvas` et ses tests | gradients vérifiés par différences finies sur la position, l'enfoncement et la charge ; un trait rendu à la main dans un notebook |
| 2 | Tâche minimale : scène, action, commande *peindre*, observations, récompenses, fins. Sonde : pointe à 120 Hz contre polyligne à 10 Hz, enfoncement atteint en fonction de la cible articulaire | test de fumée aux actions aléatoires sans NaN ; écart de polyligne sous un demi-pixel entre 1 et 4 cm/s, sinon § 5.4 |
| 3 | Peintre scripté et bibliothèque | chaque famille produit des traits de 1 à 7 mm de large ; rejeu aveugle et peintre scripté mesurés |
| 4 | **Modèle du monde seul**, ajusté sur les données du peintre scripté et d'actions aléatoires | **mesure d'arrêt** : à 8 pas au contact, pointe à moins de 1 mm dans le plan et 0,3 mm en enfoncement ; à 16 pas, toile imaginée recouvrant la réelle à plus de 0,9. Sinon : grossir le modèle, puis réduire le pas du modèle, puis repli n° 1 |
| 5 | Boucle complète, un trait droit de largeur constante | fidélité au-dessus du rejeu aveugle sur des cibles jamais vues ; mémoire et temps par itération mesurés |
| 6 | Toute la distribution. Runs de comparaison : PPO dans le simulateur, repli n° 1, balayage de H, sans `reach`, erreur à une seule échelle | critère de passage de la phase 1 (§ 10) |
| 7 | Durcissement : bruit sur les grandeurs de vision, retard d'un à deux pas, dépôt masqué sous la main, cibles perturbées, gains des servos | succès au-dessus de 70 % par famille, à confirmer |
| 8 | Évaluation en suite ; étalonnage du dépôt sur le vrai pinceau | — |

L'étape 4 est le pivot. Elle coûte peu (aucune politique n'est entraînée) et décide de la voie : dérouler
dans le modèle, ou dans le simulateur.

## 12. Risques

| Risque | Signe | Réponse |
|---|---|---|
| Le modèle prédit mal le contact | erreur d'enfoncement au-dessus de 0,3 mm à l'étape 4 | modèle plus gros, pas du modèle à 50 ms, puis repli n° 1 |
| La politique exploite les erreurs du modèle | retour imaginé qui monte, fidélité en simulation qui stagne | les deux sont journalisés côte à côte ; repli n° 1 |
| La politique ne pose jamais la pointe | excès nul, fidélité nulle | part des départs en plein trait, poids de `reach`, puis repli n° 2 |
| La politique peint large pour annuler l'échelle grossière | excès haut, fidélité fine basse | β, poids relatifs des échelles |
| Le pas de 10 Hz est trop lâche | écart de polyligne, traits anguleux | § 5.4, puis 20 Hz avec une échelle d'action de 0,025 rad |
| La mémoire ne tient pas | — | moins de déroulés imaginés, H plus court, fenêtre de 64 pixels |
| Le dépôt simulé est loin du vrai pinceau | étape 8 | ré-étalonner `r_max`, `δ_sat`, `A_charge`, puis ré-entraîner dans le modèle : c'est le cas pour lequel le dépôt est isolé |
| La vision ne voit pas sous la main | — | la toile observée garde la dernière valeur vue ; le système peut tenir une toile estimée avec le même modèle de dépôt |
| Aucune base de code de référence | — | l'algorithme tient en une page (algorithme A.1 du papier) ; les tests de l'étape 1 et la mesure de l'étape 4 isolent les erreurs d'implémentation |

## 13. Vers le vrai bras

Rien n'est à faire maintenant, mais l'architecture est choisie pour cela.

- **Deux pièces étalonnables.** Le réseau de dynamique se ré-ajuste sur des journaux du vrai bras (positions
  des servos, pointe vue par la caméra), sans capteur de force. Le dépôt s'étalonne sur des traits réels tirés
  au hasard, à la manière de FRIDA et d'IMPASTO : IMPASTO obtient un modèle utilisable avec 900 traits.
  La politique se ré-entraîne ensuite dans l'imagination, sans RL sur le vrai robot. Les auteurs de SuperMimic
  citent cet usage comme travail futur, pas comme résultat.
- **Le bruit se branche hors du modèle** : le modèle prédit l'observation exacte, le bruit, le retard et le
  masquage s'ajoutent ensuite. Le durcissement ne demande pas de ré-apprendre le modèle.
- **La caméra.** Une vue de dessus est masquée par la main à l'endroit exact de la vignette. Son placement est
  à décider avec `rembrandt-vision` avant l'étape 7.
- **Le critique comme mesure de faisabilité.** V(toile, cible) estime la fidélité que B atteindra. Le
  planificateur pourra s'en servir pour choisir des étapes que B sait peindre.

## 14. Décisions à prendre

| Question | Recommandation |
|---|---|
| Pas de contrôle de B : 10 Hz comme A, ou 20 Hz ? | 10 Hz, la sortie reste identique à celle de A ; trancher sur la sonde de l'étape 2 |
| La pince dans l'action de B ? | oui, dimension 6 identique, et l'ouverture met fin à l'épisode. L'alternative, verrouiller la mâchoire et sortir 5 valeurs, supprime un mode d'échec mais donne deux interfaces de commande |
| Fenêtre et résolution | 96 mm à 1 mm par pixel ; 64 pixels pour les premières runs si la mémoire manque |
| Donner la trajectoire de référence à la récompense, ou cloner les actions du peintre scripté ? | non. Le sens et l'ordre des traits ne se lisent pas dans l'image : une politique déterministe moyennerait. À garder en réserve, avec une convention d'ordre, si le démarrage à froid échoue |
| `load` dans l'acteur ? | oui en phase 1, avec un bruit fort au durcissement ; à retirer si la vision ne sait pas l'estimer |
| Plage de masse du pinceau pour B | plus étroite que celle de A (×0,5 à ×1,5) : un seul pinceau réel, et la raideur du contact suit la masse |
| B lève-t-il la pointe à la fin (`rest`), ou l'orchestrateur appelle-t-il *porter* ? | B lève : un pinceau qui reste posé bave, et l'état rendu est celui d'où A sait repartir |
| Run de comparaison PPO | oui, une fois l'étape 5 passée : c'est la seule façon de savoir ce que l'architecture rapporte |

## 15. Écarts avec le brouillon de `CONTRACTS.md`

| Point | Brouillon | Proposé |
|---|---|---|
| Action | déplacement relatif de la pointe par cinématique inverse différentielle, mâchoire verrouillée | action de A, dimension 6 |
| Toile | image RGB sur la feuille | couverture scalaire dans une fenêtre ; la couleur reste à l'orchestrateur |
| Dépôt | une empreinte par pas de contrôle | la capsule balayée entre deux pas |
| Observations | un patch et des scalaires | vignette, vue globale, vecteur avec historique ; `target_gap` ajouté ; contact pointe/toile retiré (pas de capteur) |
| Récompenses | `canvas_progress`, `off_target_paint`, `action_rate`, `joint_vel` | `canvas` (les deux premiers), `reach`, `rest`, `over_press`, `action_rate`, `brush_lost` |
| Terminaisons | `canvas_reached`, `paint_exhausted`, `brush_lost`, `time_out` | `brush_lost`, `abnormal_robot`, `time_out` ; succès et charge vide ne terminent plus |
| Départ | pointe au-dessus de la feuille | états des exécutions de référence, dont celui-là |
| Agent | non précisé | modèle du monde et gradient analytique (`dali`), hors RSL-RL |
| Contrat d'environnement | groupes d'observation | plus l'objet `PaintModel` et les groupes `state` et `context` |

## 16. Sources

Lu en entier (texte extrait du PDF) :

- Liao et al., *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model*, CoRL
  2026 — <https://arxiv.org/abs/2610.28480>, <https://supermimic.github.io>. Les équations sont passées par
  une extraction de texte : elles sont réécrites ici, pas recopiées.

Lu en partie (méthode, expériences, limites, annexe d'implémentation) :

- Amigo et al., *First Order Model-Based RL through Decoupled Backpropagation* (DMO), CoRL 2025 —
  <https://proceedings.mlr.press/v305/amigo25a.html>, <https://machines-in-motion.github.io/DMO/>.

Lu par résumé automatique de la page (début du texte mot à mot, fin résumée) :

- Georgiev et al., *PWM: Policy Learning with Multi-Task World Models*, ICLR 2025 —
  <https://arxiv.org/abs/2407.02466>.
- Wang et al., *IMPASTO: Integrating Model-Based Planning with Learned Dynamics Models for Robotic Oil
  Painting Reproduction*, 2026 — <https://arxiv.org/abs/2603.29315>.
- Qin et al., *CoBrush: A Hierarchical Planning Framework for Human–Robot Co-Painting*, 2026 —
  <https://arxiv.org/abs/2609.35476>.
- Jia et al., *PaintBot* — <https://arxiv.org/abs/1904.02201> ; *LPaintB: Learning to Paint from
  Self-Supervision* — <https://arxiv.org/abs/1906.06841> ; Jia et Manocha, *Sim-to-Real Brush Manipulation
  using Behavior Cloning and Reinforcement Learning* — <https://arxiv.org/abs/2309.08457>.

Connu par un extrait de résultat de recherche seulement :

- Huang, Heng et Zhou, *Learning to Paint With Model-based Deep Reinforcement Learning*, ICCV 2019 —
  <https://arxiv.org/abs/1903.04411>.
- Schaldenbrand et al., *FRIDA* — <https://arxiv.org/abs/2210.00664> ; Chen et al., *Spline-FRIDA* —
  <https://arxiv.org/abs/2412.00597>.
- Xing et al., *Stabilizing Reinforcement Learning in Differentiable Multiphysics Simulation* (SAPO) —
  <https://arxiv.org/abs/2412.12089>.

Cité de mémoire, non relu pour ce document :

- Xu et al., *Accelerated Policy Learning with Parallel Differentiable Simulation* (SHAC), ICLR 2022.
- Peng et al., *DeepMimic*, 2018 (initialisation sur l'état de référence).
- Zou et al., *Stylized Neural Painting*, CVPR 2021 ; Liu et al., *Paint Transformer*, ICCV 2021.
- Karimov et al., 2024, et Yin et al. (OmniReset), 2026 : références de `bilan_politique_a.md`.

Dépôt et checkout local :

- `CONTRACTS.md`, `docs/so101.md` (mesures de la touffe, de l'affaissement et de la portée),
  `docs/objectives/bilan_politique_a.md`, `leo/brush/scene.py`, `isaacbrush/mdp/actions.py`,
  `isaacbrush/kinematics.py`, `dali/early_stop.py`, `scripts/train.py`.
- Isaac Lab 3 (`C:\il_test\IsaacLab`) : `isaaclab_rl/entrypoints/backends/train_rsl_rl.py` et
  `play_rsl_rl.py` (ce que le point d'entrée demande au runner), `isaaclab_rl/rsl_rl/rl_cfg.py`
  (`RslRlCNNModelCfg`). RSL-RL 5.5.1.
