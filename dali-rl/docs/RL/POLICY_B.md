# Politique B — peindre

Ce document décrit la politique B telle qu'elle est : les tâches `Leo-Paint-SO101` et
`Leo-Paint-Straight-SO101`, la toile simulée, la bibliothèque de peintures et son peintre scripté,
l'agent à modèle du monde qui l'entraîne. Le monde (robot, repères, fréquences, pinceau, scène,
physique, cinématique) est dans [`WORLD.md`](WORLD.md), les interfaces figées dans
[`CONTRACTS.md`](../CONTRACTS.md), les modèles gardés et leurs résultats dans
`docs/runs/politic_b/`, les leçons d'échec dans
`.claude/skills/run-diagnosis/references/failure-modes.md` (cité « failure-modes X0 »). Code :
tâche dans `dali-rl/packages/isaacbrush/src/isaacbrush/` (abrégé `isaacbrush/`), agent dans
`dali-rl/packages/dali/src/dali/` (`dali/`), toile dans `isaaclab/src/leo/brush/canvas.py`.

## 1. Rôle et idée directrice

**Rôle.** B reçoit une fenêtre de la feuille et une cible de couverture T (une couleur, une zone
locale, 1 à 3 coups de pinceau, pas forcément droits) et amène la toile D jusqu'à T, pinceau tenu
et chargé. Elle ne saisit pas, ne trempe pas, ne choisit pas la couleur : l'orchestrateur
([`ORCHESTRATOR.md`](ORCHESTRATOR.md)) l'appelle quand la politique A ([`POLICY_A.md`](POLICY_A.md))
a produit la *prise standard*, seul point commun entre A et B.

**SuperMimic des peintures.** Une bibliothèque de peintures courtes, exécutées par un peintre
scripté dans le simulateur, joue le rôle de la base de mouvements : chaque peinture est faisable
puisque le simulateur l'a faite. L'agent apprend un seul modèle du monde, différentiable, de la
mécanique partagée (bras, pinceau tenu, contact de la touffe) ; toile, récompense, observation et
fin d'épisode sont du code PyTorch exact. L'acteur est amélioré par gradient analytique sur des
déroulés imaginés courts, à travers le modèle et la toile.

```
 simulateur ──collecte + bruit──► tampon dynamique (+ 25 % bibliothèque) ──► modèle du monde
     ▲                                                                            │
     └── acteur ◄── ∇Ĵ ◄── H = 16 pas imaginés depuis le tampon de départs : ◄────┘
                           observe → acteur → modèle → advance (toile, récompense, P(fin))
```

**Littérature qui explique la conception.** SuperMimic (Liao et al., CoRL 2026, arXiv 2610.28480) :
modèle ajusté sur des fenêtres de k = 8 pas déroulées sur ses propres sorties, acteur-critique à
horizon court par gradient analytique et poids de survie (objectif de SHAC, Xu et al., ICLR 2022),
redémarrages 50 / 40 / 10 % vers les bas retours. PWM (Georgiev et al., ICLR 2025, arXiv
2407.02466) : un modèle appris régularisé est plus lisse que la vraie dynamique de contact.
Learning to Paint (Huang et al., ICCV 2019, arXiv 1903.04411) : dériver à travers un rendu
différentiable. PaintBot, LPaintB (arXiv 1904.02201, 1906.06841) : vignette centrée sur le pinceau
plus vue globale, récompense = baisse d'erreur normalisée. Stylized Neural Painting (Zou et al.,
CVPR 2021) : l'erreur pixel à pixel n'a pas de gradient hors recouvrement, d'où la pyramide. Repli
si le modèle limite : DMO (Amigo et al., CoRL 2025), puis l'entropie de SAPO (arXiv 2412.12089).

## 2. Les deux tâches

| Tâche | Bibliothèque | Agent (`dali/paint_cfg.py`) | Expérience | Itérations |
|---|---|---|---|---|
| `Leo-Paint-SO101` | `default.pt` (`LIBRARY`) | `PaintRunnerCfg` | `paint_so101` | 20 000 |
| `Leo-Paint-Straight-SO101` | `straight.pt` (`STRAIGHT_LIBRARY`) | `PaintStraightRunnerCfg` | `paint_straight_so101` | 5 000 |

Enregistrement : `PAINT_TASKS` de `isaacbrush/tasks/so101/__init__.py` ; configuration :
`tasks/so101/paint_env_cfg.py`, où `PaintStraightEnvCfg` ne change que la bibliothèque (un trait
droit d'enfoncement constant). `PaintEnvCfg` reprend de la politique A la scène (`BrushSceneCfg`,
1 024 env., [`table.png`](../media/policy_b/table.png)), l'action, la physique et la randomisation
au démarrage. `PHYSICS_DT` = 1/120 s, contrôle à 0,1 s (`CONTROL_DECIMATION` = 12),
`EPISODE_LENGTH` = 20 s (200 pas), troncature non terminale.

## 3. La toile simulée (`leo.brush.canvas`)

**Fenêtre.** Carré de `WINDOW_PIXELS` = 96 pixels de `PIXEL_SIZE` = 1 mm, axes du repère base,
posé sur la feuille. **Repère fenêtre** : origine au centre de la fenêtre sur la surface de la
feuille, z vers le haut ; lignes de la toile le long de x, colonnes le long de y. Toutes les
positions données à B y sont exprimées ; une pointe enfoncée a un z négatif. **Couverture, pas
couleur** : D (déposé depuis le début de l'épisode) et T (cible), un scalaire dans [0 ; 1] par
pixel ; la même politique sert pour toutes les couleurs.

**Dépôt d'un pas de contrôle** (`deposit`). La pointe va de a à b (avant et après le pas),
enfoncement δ = −z :

```
rayon          r(δ) = r_max · rampe(δ / δ_sat)            rampe lissée sur contact_blur = 0,1 mm
recouvrement   c(p) = sigmoïde((r − d) / τ) · tanh(r / τ)   d : distance de p au segment [a, b],
                                                             r interpolé le long du segment
opacité        α    = min(ℓ / dry_load, 1)
dépôt          D'   = D + (1 − D) · α · c
charge         ℓ'   = max(ℓ − aire déposée / A_charge, 0)
hors fenêtre   outside += part du dépôt hors de la fenêtre [pixel]
```

Réglages : r_max = `RADIUS_MAX` = 3,5 mm (rayon de la touffe), δ_sat = `DEPTH_SAT` = 6 mm,
A_charge = `LOAD_AREA` = 15 cm² ; dans `CanvasCfg` : τ = `edge` = 0,5 pixel, `dry_load` = 0,2,
`patch` = 32 (carré de calcul centré sur le segment). D ne fait que croître ; tout est dérivable en
a, b, enfoncements et charge (différences finies, `isaaclab/tests/test_canvas.py`). Largeur d'un
trait à enfoncement constant : 7 mm à 6 mm, 3,5 mm à 3 mm, 1,2 mm à 1 mm. Repeindre coûte un peu,
le bord doux s'épaississant à chaque passage (failure-modes B9).

**Non modélisés** : inclinaison du pinceau, retard de l'empreinte, vitesse, étalement et mélange de
la peinture fraîche (chacun serait un paramètre de plus de `deposit`). La toile lit la pointe aux
seuls pas de contrôle, une corde par pas : la trajectoire à 120 Hz reste à moins d'un demi-pixel de
cette corde entre 1 et 4 cm/s, et la règle est la même dans l'environnement et l'imagination.

## 4. Erreur de toile et fidélité

Pour chaque taille de bloc s de `error_scales` = (1, 4, 16) pixels (`PaintModelCfg`), v = moyenne
de T − D sur le bloc et e_s = Σ_blocs s² · (max(v, 0) + β · max(−v, 0)), β = `excess_weight` = 2 :

```
E = [ (e_1 + e_4 + e_16) / 3 + β · outside ] / ΣT          fidélité = 1 − E
```

E vaut 1 sur une toile vierge, 0 sur une copie parfaite, plus de 1 avec trop de peinture.
L'échelle 1 est tenue incrémentalement sur le carré balayé (`error[:, 0:2]`, manque et excès par
pixel), les échelles 4 et 16 recalculées à chaque pas (`_block_error`). Les échelles grossières
tolèrent un décalage, l'excès reste compté aux fines. Trait de 4 mm d'enfoncement décalé :

| Décalage | 0 | 1 mm | 2 mm | 3 mm | 8 mm | 30 mm |
|---|---|---|---|---|---|---|
| E | 0 | 0,60 | 1,15 | 1,52 | 2,48 | 3,0 |

Au-delà d'environ 1,8 mm, ne rien peindre vaut mieux (failure-modes B8 : symptôme, une politique
qui ne pose jamais la pointe ; premier réglage, β ou les poids des échelles).

**Mesures** (`PaintModel.metrics`) : `fidelity` = 1 − E ; `lack` = manque par pixel / ΣT ;
`excess` = (excès par pixel + `outside`) / ΣT ; `overlap` = IoU de T > 0,5 et D > 0,5 ; `height`,
hauteur de la pointe au-dessus de la feuille ; `success` (§ 8.5).

## 5. Commande `paint` et modèle de mission

**Commande** (`PaintCommand`, `isaacbrush/mdp/paint.py` ; réglages `PaintCommandCfg` de
`mdp/paint_cfg.py`). Une seule manœuvre, pas de one-hot : centre de la fenêtre sur la surface de la
feuille (repère base) et cible T, fixes pendant l'épisode. L'état de peinture avance une fois par
pas de contrôle, après la physique, depuis l'état rigide lu dans le simulateur (`transition`, au
premier terme de fin ou de récompense du pas). Sans terme de bibliothèque, un épisode part d'une
cible vierge au centre de la feuille. En `play_mode`, `debug_vis` pose un marqueur par pixel au-delà
de `visualizer_threshold` = 0,3 : cible en orangé, peinture en bleu, bord de la fenêtre en gris
([`close_080.png`](../media/policy_b/close_080.png)).

**État rigide x** (29, repère base, tranches de `isaacbrush/mdp/paint_model.py`) : `JOINT_POS`
[0:6] (5 articulations du bras puis la mâchoire mobile), `JOINT_VEL` [6:12], `ARM_TARGET` [12:17]
(cible articulaire cumulée du bras), `TOP` [17:20] et `TIP` [20:23] (haut et pointe du pinceau),
`POINT_VEL` [23:29] (vitesse du haut puis de la pointe). **Contexte ξ** (8,
`PaintCommand.context`) : masse du pinceau, frottement moyen des deux mâchoires, frottements de la
touffe, de la virole et du manche (ordre des formes de collision), centre de la feuille (x, y),
hauteur de la surface de la fenêtre.

**Objet remis à l'agent** : l'attribut `model` du terme `paint` (`PaintModel`) ; `dali` ne connaît
que cette interface, que les termes de l'environnement appellent aussi. État d'un lot
(`TensorDict`) : `rigid`, `context`, `window`, `target`, `canvas`, `load`, `outside`, `brush`
(r_max, A_charge), `history` (3 × 27), `action`, `error` (4), `potential`, `target_sum`.

| Méthode | Rôle |
|---|---|
| `read()` | état de tous les environnements simulés, au dernier pas de contrôle |
| `observe(state)` | les 5 groupes d'observation, sans bruit |
| `project(rigid, action, rigid_next)` | met en place l'exact : cible articulaire cumulée bornée aux butées douces, haut à une longueur de pinceau de la pointe |
| `advance(state, action, rigid_next)` | état suivant, récompense pondérée du pas (× 0,1 s), probabilité de fin, termes avant poids et `lost` (règle dure) |
| `begin(rigid, context, window, target, canvas, load, outside, brush)` | début d'épisode : historique rempli du premier vecteur, action précédente nulle |
| `metrics(state)` | `fidelity`, `lack`, `excess`, `overlap`, `height`, `success` |
| `recorded()` | exécutions d'entraînement de la bibliothèque (`rigid`, `action`, `context`, `window`, `brush`, `load`), `None` sans bibliothèque |
| `cfg` | `PaintModelCfg` (dont `canvas.size`) |

## 6. Départs depuis la bibliothèque (`isaacbrush/mdp/paint_library.py`)

Chaque épisode part d'un instant enregistré d'une exécution de référence (`LibraryReset`, terme
`reset_from_library`) : état complet du simulateur (`set_reset_state`, relatif), T = peinture
finale de l'exécution, D = les pixels de T déjà touchés à cet instant (d'après `stamp`, à leur
valeur finale), charge, `outside` et cible articulaire du bras de l'instant ; surface de la feuille
± `SHEET_SHIFT` = 1 mm. Départs (`START_SHARES`) : `begin` 40 %, le premier pas (pointe en l'air,
rien de peint) ; `anywhere` 60 %, un des 7 instants tirés uniformément avant le repos du chemin.

**Familles** `<traits>_<forme>/<départ>` : 3 × 5 × 2 = 30 (`family_names`), seules celles qui ont
des peintures étant tirées (2 pour `straight`). Un tirage choisit une famille, une de ses
peintures, un instant du type. Probabilités (`FamilySampler`, réglages `FAMILY_SAMPLING`) :

```
p ← 0,5 · parts fixes + 0,4 · softmax(−F / 0,1) + 0,1 · p_précédent
```

Parts fixes : `START_SHARES` réparties à égalité entre familles présentes ; F, fidélité de fin
d'épisode de la famille en moyenne glissante d'inertie 0,9, la pire pour une famille sans score ;
mise à jour toutes les 1 024 fins d'épisode. Les peintures `holdout` ne sont jamais tirées à
l'entraînement ; `LibraryReset.force(split, start)` impose une partie et un départ, familles à
parts égales, pour l'évaluation et la vidéo.

## 7. Bibliothèque et peintre scripté

### 7.1 Tirage des traits (`StrokeCfg` de `mdp/paint_cfg.py`, `isaacbrush/banks/strokes.py`)

Tirages nommés dans `STROKE_PRESETS` (`paint_env_cfg.py`) : `default` (`STROKES`) et `straight`
(`STRAIGHT_STROKES` : un trait, `segment`, profil `constant`, le reste identique). `default` :

| Réglage | Valeur | Champ |
|---|---|---|
| traits par peinture 1, 2, 3 ; une forme pour toute la peinture | 20, 40, 40 % ; `SHAPES` à parts égales | `strokes`, `shapes` |
| longueur hors cercle ; rayon du cercle (un tour) | 1,5 à 7 cm ; 1 à 2 cm | `length`, `circle_radius` |
| rayon de courbure minimal ; marge au bord | 1 cm ; 8 mm | `min_curvature_radius`, `margin` |
| enfoncement visé ; profils | 1 à 6 mm ; constant, effilé, renflé | `depth`, `profiles` |
| vitesse sur le trait ; en l'air | 1 à 4 cm/s ; 6 cm/s à 1,5–3 cm de haut | `speed`, `air_speed`, `lift` |
| poser, lever ; repos final | 0,5 s chacun ; 4 cm au-dessus du dernier trait | `plunge_time`, `rest_height` |
| départ : hauteur de pointe, inclinaison, charge | 2 à 5 cm ; haut à ≤ 3 cm de la verticale ; 0,6 à 1 | `start_height`, `max_lean`, `load` |

Formes (`centerline_candidates`) : `arc` de courbure constante, rayon log-uniforme de 1 à 8 cm, au
plus trois quarts de tour ; `quadratic`, `cubic`, Bézier sur une corde, points de contrôle
intérieurs poussés de côté (±0,6, ±0,5 longueur) ; `circle`, un tour qui se referme. 32 candidats
par trait, le premier dans les bornes gardé, sinon un segment (la peinture devient une peinture de
segments). Profils (`depth_profiles`) : effilé, linéaire d'un bout à l'autre ; renflé, en sin².

**Chemin** (`tip_path`) : trajet en l'air au-dessus du début du trait, plongée, suivi de la ligne,
levée, et pour finir le repos. Il doit tenir en (200 − 10) pas = 19 s (l'épisode moins la mise en
place) ; sinon les vitesses des traits sont relevées, jusqu'à 4 cm/s, et le relèvement est répété
sur les traits restés sous ce plafond (failure-modes C12).

### 7.2 Peintre scripté (`Painter`, `isaacbrush/banks/painter.py`)

Par l'action de la tâche, il déplace la pointe du pas du chemin plus une part de l'écart à la
position du chemin `lead` = 1 pas plus loin (retard du bras, failure-modes A8) : `gain` 0,5,
`press_gain` 2,5 en hauteur pointe enfoncée, au plus `max_move` = 2 cm par pas ; il garde l'axe du
premier pas (`axis_gain` 0,3, `axis_weight` 0,05), par moindres carrés amortis (`damping` 0,002)
sur le jacobien du bras. Quand la pointe dérive de sa place dans la main (touffe collée, A7), la
hauteur visée monte de 1,5 × (dérive du pas − 0,5 mm), au plus 8 mm, × 0,8 à chaque pas
(`relief_*`). Ordre de grandeur : écart plan d'environ 3 mm au contact, traits de 3,5 à 6,5 mm.

### 7.3 Enregistrement (`LibraryRecorder`, `scripts/record_paint_library.py`)

Par tour, sur tous les environnements : table disposée ; fenêtre tirée sur la feuille parmi 16
candidates, atteignable si le bras tient le pinceau vertical, pointe au centre et aux 4 coins,
enfoncée de 2 cm et levée au repos ; pinceau placé en main au-dessus ; 10 pas de mise en place
pince fermée ; 200 pas de peinture, terminaisons coupées. Une exécution est gardée si elle passe
`window`, `placement`, `settle` (pas de perte à la mise en place), `held` (tenu de bout en bout),
`painted` (≥ 20 pixels), `inside` (`outside` ≤ 1 pixel), `lifted` (pointe à plus de 1 cm à la
fin). Environ 91 % des exécutions `default` passent ; les rejets, surtout des pertes sur les
cercles à 2 et 3 traits, sous-représentent ces familles (failure-modes C13). Chaque peinture est
mise de côté avec la probabilité 0,1 (`--holdout`). Fichier
`dali-rl/outputs/politic_b/paint_library/<nom>.pt` (`LIBRARY_DIR`, non versionné), N peintures,
S pas : `default`, 6 000 peintures, S = 200 ; le `straight` actuel, 2 000, S = 160, lu tel quel.

| Clé | Forme | Contenu |
|---|---|---|
| `target`, `stamp` | (N, 96, 96) uint8 | peinture finale × 255 ; pas (dès 1) où le pixel a reçu de la peinture, 255 jamais |
| `rigid`, `action`, `plan` | (N, S+1, 29), (N, S, 6), (N, S+1, 3) | état rigide, actions, chemin visé (repère fenêtre) |
| `load`, `outside` ; `length` | (N, S+1) ; (N,) | charge et dépôt hors fenêtre par pas ; pas où le chemin atteint le repos |
| `context`, `window`, `brush` | (N, 8), (N, 3), (N, 2) | ξ, centre de la fenêtre, r_max et A_charge |
| `start_step`, `start_state` | (N, 8), (N, 8, d) | instants de départ (le premier à 0), état du simulateur (`get_reset_state`) |
| `strokes`, `shape`, `holdout` | (N,) | nombre de traits, indice de forme, mise de côté |
| `assets`, `executions`, `failures` | — | assets de la scène, exécutions jouées, premier contrôle échoué |

## 8. Le problème de RL

### 8.1 Action (dim 6)

Celle de la politique A (`ManeuverActionsCfg`) : 5 incréments de cible articulaire du bras
(× `ARM_ACTION_SCALE` = 0,05 rad, cumulés, bornés aux butées douces) et la pince binaire (< 0
ferme). **Commander l'ouverture met fin à l'épisode** (`brush_lost`) ; l'acteur part avec un biais
de −2 sur la pince (`initial_action`).

### 8.2 Observations

Sans bruit (`enable_corruption = False`), groupes de `PaintObservationsCfg`, tous calculés par
`PaintModel.observe` :

| Groupe | Forme | Contenu | Lu par |
|---|---|---|---|
| `fovea` | 2 × 32 × 32 | T puis D recadrés autour de la pointe, 1 pixel par pixel (bilinéaire, 0 hors fenêtre) | acteur, critique |
| `periphery` | 2 × 16 × 16 | T puis D de toute la fenêtre, moyennés par blocs de 6 pixels | acteur, critique |
| `policy` | 81 | 3 derniers vecteurs de 27, le plus ancien d'abord | acteur, critique |
| `state`, `context` | 29, 8 | x, ξ | critique, modèle du monde |

Vecteur de 27 (`_vector`) : pointe − fenêtre (3), direction pointe → haut (3), centre des pads −
fenêtre (3, cinématique directe), `joint_pos` (6), cible du bras − position (5), action précédente
(6), charge (1). Tailles : `fovea`, `periphery_block` de `PaintModelCfg`. L'acteur ne lit que ce
que vision et servos fourniront ; vitesses, frottements et masse vont au critique et au modèle.
Les défauts de la vision (bruit, retard, pertes) ne sont pas encore modélisés.

### 8.3 Récompenses

Termes de `advance`, pondérés par `REWARD_WEIGHTS` (`paint_env_cfg.py`) puis multipliés par le pas
(0,1 s), comme le fait le gestionnaire de récompenses :

| Terme | Poids | Formule |
|---|---|---|
| `canvas` | 10 | E_t − E_{t+1} |
| `reach` | 3 | A_{t+1} − A_t ; A = Σ_b 9 · R_b / (1 + ‖pointe − c_b‖ / 1 cm) / ΣT, R_b = max(moyenne de T − D, 0) sur des blocs de 3 pixels de centre c_b (`reach_block`, `reach_scale`), pointe en 3D |
| `rest` | 0,02 | (1 − w) · min(max(z, 0) / 3 cm, 1), w = min(manque / (0,05 · ΣT), 1) · min(ℓ / 0,2, 1) (`rest_height`, `rest_lack`) |
| `over_press` | −0,1 | max(δ − δ_sat, 0) / δ_sat |
| `action_rate` | −0,01 | ‖a_t − a_{t−1}‖² |
| `brush_lost` | −10 | 1 au pas où l'épisode finit par `brush_lost` ; dans le modèle, sa probabilité lisse |

`reach` est une différence de potentiel : approcher le travail restant paie, le peindre retire du
potentiel (que `canvas` paie bien davantage), et sa somme sur l'épisode ne dépend que de A au début
et à la fin. `rest` ne paie la pointe levée qu'une fois le travail fait ou la charge vide. Aucun
bonus à seuil : le succès reste une métrique.

### 8.4 Terminaisons

| Terme | Type | Simulateur | Modèle (imagination) |
|---|---|---|---|
| `time_out` | troncature | 20 s | sans objet |
| `brush_lost` | échec | action pince ≥ 0, ou g > 4 cm, g écart moyen du haut et de la pointe à leur place en prise standard (cinématique directe) | 1 − (1 − σ(a_5 / 0,1)) · (1 − σ((g − 4 cm) / 2 mm)) |
| `abnormal_robot` | échec | vitesse d'une articulation du bras au-delà de la limite du solveur | non modélisé |

Réglages de `brush_lost` : `lost_gap`, `lost_gap_blur`, `lost_action_blur` de `PaintModelCfg`. En
mission, le pinceau qui tourne dans la prise juste au-delà de 4 cm est l'échec le plus fréquent
(failure-modes H5).

### 8.5 Succès (métrique, sans effet sur l'épisode)

Au dernier pas : fidélité ≥ `SUCCESS_FIDELITY` = 0,5, `excess` ≤ `SUCCESS_EXCESS` = 0,45, pointe à
plus de `success_height` = 2 cm de la feuille, g ≤ 4 cm. Seuils tirés du peintre scripté rejouant
les peintures mises de côté sous une autre randomisation : neuvième décile de son excès, et sa
fidélité moyenne (son premier décile ne distinguerait pas un succès de l'inaction, E8).

## 9. Randomisation

Par le randomiseur de domaine commun, profil `PAINT_DR` ([`SIM2REAL.md`](SIM2REAL.md)). Au
démarrage : frottements du robot et du pinceau dans [0,5 ; 1], puis celui de la touffe (forme
`TUFT_SHAPE` = 0) tiré à nouveau dans [0,2 ; 0,4] (`state.tuft` du profil), touffe chargée de
peinture humide, hypothèse à étalonner sur le vrai pinceau (failure-modes A7) ; masse du pinceau
× 0,5 à × 1,5 (`BRUSH_MASS_SCALE`) puis l'inertie ajoutée de A. Les variantes `-RMA` randomisent
aussi servos, retard et zéro des codeurs, capteurs articulaires, et terminent `context` par le
vecteur privilégié (`SIM2REAL.md`). Par épisode : surface de
la feuille ± 1 mm (`SHEET_SHIFT`), r_max et A_charge × 0,8 à × 1,2 (`PaintCommandCfg.brush_scale`) ;
prise, pose et charge initiale sont celles de l'instant enregistré.

## 10. L'agent : `dali.imagination_runner.ImaginationRunner`

Nommé par chaîne (`dali.paint_cfg:PaintRunnerCfg`, `class_name`
`dali.imagination_runner:ImaginationRunner`), construit par `dali.early_stop.create_runner`, lancé
par `scripts/train.py` et `scripts/play.py` (`isaaclab train` / `play` ne le connaissent pas) ; il
trouve le modèle par `model_term` = `"paint"`. Ni arrêt anticipé ni `model_best.pt`.

**Boucle.** Préchauffage (`_warm_up`) : 64 pas de collecte (`warmup_steps`), puis 20 000 lots du
modèle du monde (`warmup_updates`) avant toute mise à jour de la politique. Puis par itération :
`num_steps_per_env` = 1 pas de collecte (acteur + bruit N(0 ; 0,1²), `action_noise`, action bornée
à [−1 ; 1] ; transitions vers le tampon dynamique, états de tâche vers le tampon de départs) ;
4 lots du modèle (`batches`) ; un pas de l'acteur sur 1 024 déroulés de H = 16 pas
(`num_rollouts`, `horizon`) ; le critique sur leurs λ-retours (5 époques, 4 mini-lots). Pas d'Adam
de l'acteur et du critique : 2e-4, décroissance cosinus jusqu'à 0 en fin d'entraînement.

**Modèle du monde** (`world_model.py`, `WorldModelCfg`).
x' = `project`(x + σ_Δ · f(x̂, a, ξ̂) + μ_Δ) : MLP 3 × 512 ELU, x et ξ normalisés par
statistiques courantes (`RunningNorm`), sortie = changement d'un pas normalisé ; `project` impose
la cible articulaire cumulée et la longueur du pinceau.
Ajusté sur des fenêtres de 8 pas (`window`) déroulées sur ses propres sorties sous les actions
enregistrées ; perte = écart quadratique moyen divisé par l'écart-type du changement d'un pas.
Adam 1e-3 constant, lots de 1 024 fenêtres, norme du gradient bornée à 1. Chaque lot tire 25 %
de ses fenêtres (`recorded_share`) des exécutions de la bibliothèque (`recorded()`), le reste du
tampon dynamique, et tout de la bibliothèque tant que le tampon n'a pas de fenêtre ; la
normalisation est amorcée sur ces exécutions.

**Imagination** (`imagination.py`). Depuis 1 024 états du tampon de départs (`rebuild` recalcule
erreur et potentiel, garde historique et action), l'acteur joue H pas : `observe` → acteur →
`world.step` → `advance`. Tout est dérivable ; modèle et critique sont gelés, seulement traversés.

```
Ĵ   = E[ Σ_{t<H} γ^t c_t r_{t+1} + γ^H c_H V(s_H) ],   c_0 = 1,  c_{t+1} = c_t (1 − d_{t+1})
R_t = r_{t+1} + γ (1 − d_{t+1}) [ (1 − λ) V_{t+1} + λ R_{t+1} ],   R_H = V_H
```

d est la probabilité lisse de `brush_lost`, γ = 0,99, λ = 0,95. Le gradient de l'acteur est borné
en norme (1, `max_grad_norm`) puis par composante (0,1, `max_grad_value`).

**Réseaux** (`networks.py`, `NetworkCfg`). `ObservationNet` : convolutions par groupe d'image
(`fovea` 16-32-32, noyaux 5-3-3 ; `periphery` 16-32, noyaux 3-3 ; pas 2, ELU), groupes vecteurs
normalisés par statistiques courantes, MLP 512-256-128 ELU. Acteur : `fovea`, `periphery`,
`policy`, sortie tanh, déterministe, dernière couche initialisée × 0,01 avec le biais
`initial_action`. Critique : même forme, poids séparés, plus `state` et `context`.

**Tampons** (`replay.py`). `DynamicsBuffer` : x, a, ξ, fenêtre, `brush`, charge et numéro
d'épisode (une fenêtre ne chevauche pas deux épisodes), 500 pas par environnement
(`dynamics_capacity`) ; `RecordedWindows` : les exécutions de la bibliothèque ; `StartBuffer` :
32 états de tâche par environnement (`start_capacity`), T et D sur 8 bits, ≈ 0,6 Go à 1 024 env.

**Checkpoints** `./logs/rsl_rl/<expérience>/<horodatage>_<run_name>/model_<itération>.pt`, tous
les 1 000 (`save_interval`) et à la fin : `actor_state_dict`, `critic_state_dict`,
`world_model_state_dict`, leurs `*_optimizer_state_dict`, `iter`, `infos`. `get_inference_policy`
rend l'acteur déterministe sans état ; export TorchScript seulement, pas d'ONNX.

**Budget sur la RTX 5070** (1 024 env., 1 024 déroulés) : ≈ 7,5 Go de GPU pour l'entraînement, 9 à
10 Go avec l'affichage (failure-modes F2 ; boutons, dans l'ordre : `num_rollouts`, `horizon`, une
fenêtre de 64 pixels) ; 0,6 à 1,1 s par itération ; ≈ 5 min de préchauffage du modèle (F3).
**Précision attendue du modèle** (3 × 512, 20 000 à 60 000 lots, hors ligne sur des peintures
mises de côté), pointe à 8 pas : plan au contact 1,4 à 1,7 mm, enfoncement 0,2 à 0,3 mm, plan en
l'air 0,5 à 0,7 mm ; à 16 pas, plan au contact ≈ 2 mm, recouvrement des toiles 0,55 à 0,70. Le
contact collant-glissant de la touffe est le plus mal prédit (D5) ; le recouvrement est sévère pour
des traits fins (E9). `WorldModel/*` mesure, lui, sur les données de la politique.

## 11. Métriques TensorBoard

Écrites toutes les 10 itérations (`log_interval`), moyennes sur l'intervalle ; `train.log` porte
une ligne `[paint] iteration` par écriture.

| Clé | Ce que c'est | À lire |
|---|---|---|
| `Metrics/paint/{fidelity, lack, excess, overlap, success}` | mesures de fin d'épisode (§ 4), bruit d'action compris | `fidelity`, la courbe principale ; `lack` > `excess` : traits trop étroits ou courts (failure-modes C11) |
| `Metrics/paint/{load, duration}` | charge restante ; dernier pas où de la peinture a été posée | charge à 0 : la charge limite ; `duration` près de 200 : la politique finit tard |
| `Metrics/family/<traits>_<forme>/<départ>/fidelity` | fidélité glissante de chaque famille, celle du tirage | familles en retard, cercles à 3 traits en tête |
| `Library/<famille>/prob` | probabilité de tirage | une famille qui capte le tirage |
| `Train/{mean_reward, mean_episode_length}` | 100 derniers épisodes | longueur < 200 : pertes de pinceau |
| `Loss/{world_model, critic, actor_learning_rate}` | pertes, pas de l'acteur | `world_model` qui remonte : la politique sort des données connues |
| `Imagination/{objective, reward, survival, actor_grad_norm}` | Ĵ, récompense imaginée moyenne, c_H, norme du gradient avant borne | `survival` < 1 : l'acteur risque pince ou écart ; `objective` qui monte sans `fidelity` : il exploite le modèle |
| `WorldModel/tip_error_{8,16}_{contact,air}_mm` | erreur de pointe sur 512 fenêtres du tampon, toutes les 100 itérations (`model_eval_interval`) | contact ≈ 2 × air est normal (D5) ; comparer au § 10 |
| `WorldModel/canvas_overlap_16` | IoU des toiles peintes par la pointe prédite et réelle sur 16 pas | baisse : l'imagination peint ailleurs que le simulateur |
| `Perf/iteration_time` | secondes par itération | dérive : mémoire ou GPU partagé |

Le succès déterministe varie d'un checkpoint à l'autre à fidélité égale, par le relèvement final
(failure-modes D6) : choisir un checkpoint sur une évaluation, pas sur la courbe d'entraînement.

## 12. Commandes

```powershell
$py = "C:\il_test\env_isaaclab\Scripts\python.exe"; $dali = "<checkout>\dali-rl"
$env:OMNI_KIT_ACCEPT_EULA = "yes"
# bibliothèque : dali-rl\outputs\politic_b\paint_library\<preset>.pt (--name pour un autre nom)
& $py "$dali\scripts\record_paint_library.py" --preset default --num_envs 256 --num_paintings 6000
& $py "$dali\scripts\record_paint_library.py" --preset straight --num_envs 256 --num_paintings 2000
# entraînement, depuis le dossier de run outputs\politic_b\exp\<MM-DD-YYYY-hh-mm>-<nom>
& $py "$dali\scripts\train.py" --task Leo-Paint-SO101 --num_envs 1024 --seed 0 --run_name <nom>
# lecture (play_mode : 16 env., marqueurs de toile) ; vidéo : <dossier du checkpoint>\videos\
& $py "$dali\scripts\play.py" --task Leo-Paint-SO101 --num_envs 16 --checkpoint <ckpt> --viz kit
& $py "$dali\scripts\record_paint_video.py" --task Leo-Paint-SO101 --checkpoint <ckpt> `
      --episodes 3 --split holdout --start begin
```

`<ckpt>` : `<run>\logs\rsl_rl\paint_so101\<horodatage>_<nom>\model_<n>.pt`.

`record_paint_video.py` (tâche par défaut `Leo-Paint-Straight-SO101`, graine 7) joue l'acteur
déterministe jusqu'à 20 s (`time_out` coupé) et compose les vues `WIDE` et `CLOSE`
(`isaacbrush/paint_video.py`), la cible et la toile (cyan : cible, magenta : peinture, bleu : les
deux) et les mesures en direct. Vidéos de la politique entraînée :
[1 trait](../media/policy_b/paint_1_stroke.mp4), [2](../media/policy_b/paint_2_strokes.mp4),
[3](../media/policy_b/paint_3_strokes.mp4). Un épisode aux pas 0, 15, 30, 45, 60, 80, 159 :
vue large [`wide_000.png`](../media/policy_b/wide_000.png) … `wide_159.png`, gros plan
[`close_000.png`](../media/policy_b/close_000.png) … `close_159.png`.

Pas de script d'évaluation de B dans `scripts/` (`evaluate_policy.py` ne connaît que les banques de
A) : une évaluation force `holdout` et chaque départ (`LibraryReset.force`), coupe les terminaisons
et lit `PaintModel.metrics` au dernier pas ; son script vit dans le dossier de la run.
