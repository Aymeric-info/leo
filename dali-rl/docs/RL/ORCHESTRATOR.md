# L'orchestrateur

Ce document décrit l'orchestrateur, la machine à états non apprise qui enchaîne la politique A
(manipuler le pinceau, `POLICY_A.md`) et la politique B (peindre, `POLICY_B.md`) pour peindre les
toiles du haut niveau, et la tâche `Leo-Paint-Mission-SO101` sur laquelle il joue. Code, en Python
pur et sans import d'un autre package du dépôt : `dali-rl/packages/orchestrator/src/orchestrator/`
— `machine.py` (plans, états, cibles, pertes et reprises, journal), `guard.py` (critère de
bascule), `config.py` (réglages, `OrchestratorCfg`, `GUARDS`), `canvases.py` (images du haut niveau
↔ toile de la feuille), `sim.py` (boucle sur la tâche, `SimMission`). Tâche :
`dali-rl/packages/isaacbrush/src/isaacbrush/tasks/so101/paint_mission_env_cfg.py` ; lancement :
`dali-rl/scripts/paint_mission.py`. Scène, pinceau, palette, bocal et feuille : `WORLD.md` ;
interfaces figées : `CONTRACTS.md` ; leçons d'échec : section H de
`.claude/skills/run-diagnosis/references/failure-modes.md` (citées « H1 » … « H11 »).

```
 C_1 … C_T (images) ─► load_canvases ─► couverture (T, 288, 288) sur la toile de la feuille
 Observed ─► Orchestrator.step (un par env, 10 Hz ; Guard : l'état finit-il ?) ─► Command
 Command ─► "a"      : ManeuverCommand.set_maneuver(manœuvre, cibles haut, pointe) → expert A
         ─► "b"      : PaintCommand.set_episode(feuille, C_k, toile réelle, charge 1) → B
         ─► "script" : home, cibles articulaires menées vers la pose de repos
 action ─► env.step ─► Observed du pas suivant, lu dans le simulateur
```

## 1. Place dans la hiérarchie

- Le haut niveau fournit toutes les toiles C_1 … C_T au départ (un dossier de `step<k>.png`).
  L'orchestrateur les peint dans l'ordre, un cycle par toile ; chaque C_k est donnée telle quelle
  à B, sur la feuille entière, sans découpage en fenêtres. **Boucle fermée** : `paint(k)` part de
  la toile réellement peinte ; ce que la toile précédente a manqué est encore demandé.
- **Une couleur, un trempage par toile**, au début de chaque cycle, pas de retrempe en cours de
  toile. La charge de B est remise à 1 à l'entrée de `paint(k)` : le modèle de peinture ne mesure
  pas le trempage.
- A et B ne se connaissent pas : l'orchestrateur leur parle par les termes de commande `maneuver`
  (manœuvre et cibles de A) et `paint` (toile visée par B), et lit l'état vrai du simulateur (§5).
- Hors périmètre : changement de couleur, retrempe sur charge jugée insuffisante, contrôle visuel
  (`rembrandt-vision`), cinématique inverse (les cibles ne sont pas vérifiées atteignables).

## 2. États

- Peinture, `plan(T)` : `grasp → [to_paint → dip → lift → to_sheet → paint(k)] × T → to_jar → stow → release`.
- Démo de A, `demo_plan()` (§9) : `grasp → to_paint → dip → lift → to_point → to_jar → stow → release → home`.

Cibles fixées à l'entrée dans l'état, repère base ; le haut visé est à `brush_length` à la
verticale de la pointe visée. ē = moyenne des distances du haut et de la pointe à leur cible.

| état | joué par | pointe visée | erreur | condition dure |
|---|---|---|---|---|
| `grasp` | A `grasp` | aucune : prise standard | `grasp_gap` | pinceau tenu |
| `to_paint` | A `carry` | peinture + `paint_height` | ē | — |
| `dip` | A `carry` | peinture − `dip_depth` | distance à la région « dans la peinture » | — |
| `lift` | A `carry` | peinture + `paint_height` | ē | — |
| `to_sheet` | A `carry` | point de travail de C_k (§6) + `sheet_height` | ē | — |
| `paint(k)` | B | — (B reçoit C_k) | erreur de toile E vers C_k | pointe ≥ `raised_height` |
| `raise` | A `carry` | verticale de la pointe, feuille + `raise_height` | ē | — |
| `to_jar` | A `carry` | ouverture du bocal + `jar_height` | ē | — |
| `stow` | A `stow` | fond du bocal + `stow_height` | distance de la pointe à la région « fond du bocal » | — |
| `release` | script : bras immobile, pince ouverte | — | 1 tant que le pinceau est tenu, 0 sinon | pinceau lâché |
| `to_point` | A `carry` | point tiré au-dessus de la feuille (§9) | ē | — |
| `home` | script | — : pose de repos | plus grand écart articulaire | — |

Hauteurs comptées depuis le centre du dessus de la peinture, de la feuille, de l'ouverture et du
fond du bocal ; région « dans la peinture » : à `paint_radius` au plus du centre horizontalement,
enfoncée de `dip_depths` ; région « fond du bocal » : à `jar_inner_radius` au plus de l'axe du bocal,
à `stow_floor_height` au plus au-dessus du fond, le succès de *ranger* de la politique A (pinceau
tenu ou non) : A ne lâche pas un pinceau posé contre la paroi, `release` l'ouvre par script. Réglages (`OrchestratorCfg`, m) :
`brush_length` 0,22 ; `paint_height` 0,04 ; `dip_depth` 0,0035 ; `dip_depths` (0,001 ; 0,006) ;
`paint_radius` 0,012 ; `sheet_height` 0,04 ; `raised_height` 0,02 ; `raise_height` 0,05 ;
`jar_height` 0,04 ; `stow_height` 0,003 ; `jar_inner_radius` 0,03 ; `stow_floor_height` 0,01.

## 3. Critère de bascule (`guard.py`)

À chaque pas, l'état fournit son erreur e et sa condition dure. `Guard` garde la meilleure erreur
vue dans l'état ; un progrès est e < meilleure − `progress`. Issues testées dans cet ordre :

| issue | condition |
|---|---|
| `strict` | e ≤ `strict` et condition dure, tenues `hold` pas consécutifs (`strict` = `None` : jamais) |
| `stalled` | e ≤ `soft`, condition dure, aucun progrès depuis `stall` pas |
| `budget` | `budget` pas écoulés, e ≤ `soft` et condition dure |
| `failed` | `budget` pas écoulés, sinon |

Un état n'échoue qu'au bout de son budget ; une condition dure fausse bloque seulement les
sorties. Le succès strict mesure l'apprentissage de A ; la tolérance souple laisse passer la main
à un bras arrêté près de sa cible (failure-modes H1). `GUARDS` (`config.py`, états de *porter* :
`CARRY_GUARD`), en m pour A, en E pour `paint`, en rad pour `home` ; pas de contrôle de 0,1 s :

| état | `strict` | `soft` | `hold` | `stall` | `progress` | `budget` |
|---|---|---|---|---|---|---|
| `grasp` | 0,015 | 0,04 | 10 | 20 | 0,002 | 160 |
| `to_paint`, `lift`, `to_sheet`, `raise`, `to_jar`, `to_point` | 0,015 | 0,03 | 10 | 20 | 0,002 | 160 |
| `dip` | `None` | 0,004 | — | 3 | 0,001 | 160 |
| `paint` | `None` | ∞ | — | 80 | 0,005 | 600 |
| `stow` | 0 | 0,01 | 10 | 20 | 0,002 | 160 |
| `release` | 0 | 0 | 3 | 20 | 0 | 20 |
| `home` | 0,05 | 0,1 | 5 | 10 | 0,005 | 120 |

`dip` se termine `stalled` dès que la pointe stagne à 4 mm au plus de la région (H2). B rend la
main quand E ne baisse plus de 0,005 pendant 80 pas, pointe levée, sans prendre un trajet en l'air
entre deux traits pour un arrêt (H9) ; avec `soft` = ∞, `paint` n'échoue que si la pointe est
encore basse au bout des 600 pas. `home` tolère l'affaissement du bras sous son poids (H10).

## 4. Échecs

- **État autre que `paint` `failed`** (A ou `home`) : rejoué, cibles refixées (le point de
  `to_point` est retiré), au plus `retries` (1) fois pour cette occurrence, puis `aborted` (H11).
- **`paint(k)` `failed`** : `raise` est inséré, puis la mission continue avec la toile réelle.
- **Pinceau perdu.** Dans `HELD_STATES` (`to_paint`, `dip`, `lift`, `to_sheet`, `paint`, `raise`,
  `to_jar`, `to_point`) : pinceau non tenu (`brush_held` : les deux mâchoires au-dessus de
  `hold_force`, 0,1 N) ou, dans `GAP_STATES` (`to_sheet`, `paint`) hors reprise, tourné dans la
  pince (`grasp_gap` > `lost_gap`, 0,04 m). Perte confirmée après `lost_steps` (3) pas consécutifs
  (H3, H4) : transition `lost`, erreur = `grasp_gap`.
- **Reprise.** Hors des cycles (`grasp` initial, `to_jar` et `stow` finaux, toute la démo) ou les
  `recoveries` (3) de la mission épuisées : `aborted`. Sinon, les états en file du cycle k (reste
  du cycle, et d'une reprise en cours) sont retirés et `recovery(state, k, held)` est inséré :

  | perte | états joués, tous d'indice k |
  |---|---|
  | pinceau tenu, perdu en `paint` | `raise → to_jar → stow → grasp →` cycle k |
  | pinceau tenu, ailleurs | `to_jar → stow → grasp →` cycle k |
  | pinceau lâché | `grasp →` cycle k |

  Pendant les états de la reprise (`recovering`), seul un pinceau non tenu compte comme perdu ; le
  cycle rejoué, trempage compris, est ordinaire. Ranger puis ressaisir remet la prise standard
  d'un pinceau tourné (H5) ; `grasp` ne reprend un pinceau que dans le bocal (H6).
- **Pince forcée fermée** dans `HELD_STATES` (`sim.py`, action `GRIPPER` = 5 mise à −1), quelle
  que soit l'action de la politique. Fin d'épisode (`time_out`) : mission `aborted`.

## 5. Interface

Entrée par pas, `Observed`, lue après l'action du pas précédent par `SimMission._observe` dans les
termes de commande, repère base [m] :

| champ | lu par | contenu |
|---|---|---|
| `tip`, `top` | `maneuver.brush_points_b()` | pointe et haut du pinceau |
| `held` | `maneuver.brush_held()` | pinceau serré par les deux mâchoires |
| `grasp_gap` | `maneuver.grasp_gap()` | écart moyen du haut et de la pointe à la prise standard |
| `paint` | `maneuver.paint_pos_w()` | centre du dessus de la peinture |
| `sheet` | `paint.sheet_window()` | centre de la surface de la feuille |
| `jar_opening`, `jar_bottom` | `maneuver.jar_points_w()` | ouverture et fond du bocal |
| `canvas_error` | `paint.model.error(…)` | erreur de toile E du `paint` en cours (`POLICY_B.md`) |
| `work` | `SimMission._work_points()` | point de travail de chaque C_k (§6) |
| `joints`, `ready` | `robot.data` | 5 articulations du bras et `default_joint_pos` [rad] |

Sortie par pas, `Command` : `state`, `policy` (`a`, `b`, `script`), `maneuver` (`grasp`, `carry`,
`stow` ; `None` hors A), `tip` et `top` (`None` pour `grasp`, B et `script`), `canvas` (indice k du
cycle à partir de 0, reprise comprise ; `None` hors cycle), `entered` (premier pas de l'état : B
commence son épisode, A sa cible) ; `None` une fois la mission finie. Journal `Orchestrator.log` :
une `Transition(state, canvas, outcome, steps, error)` par état terminé, `outcome` ∈ `strict`,
`stalled`, `budget`, `failed`, `lost` ; `status` ∈ `running`, `done`, `aborted`.

## 6. Toiles du haut niveau et point de travail

- `load_canvases(paths, size, pixel, drawing_width)` : couverture = 1 − gris / 255. Le cadre de la
  peinture (> 0,5) de la **dernière** toile est mis à l'échelle pour que son grand côté fasse
  `drawing_width` (0,25 m), rééchantillonné par moyenne de surface, centré sur la toile de la
  feuille, rogné à ses bords et tourné d'un demi-tour : haut de l'image vers +x (loin du bras),
  gauche vers +y ; lignes de la toile selon x. Toutes les toiles sont placées de la même façon.
  `canvas_image` fait l'inverse pour les sorties : peinture noire sur blanc, cible en rouge dessous.
- **Point de travail** (`_work_points`, recalculé à chaque pas, fixé par `to_sheet` à son entrée) :
  la peinture manquante relu(C_k − toile) est moyennée sur des carrés de `work_block` (32) pixels
  au pas de `work_stride` (8) ; le point est le centre du carré le plus en manque, sur la surface
  de la feuille, ou le centre de la feuille si rien ne manque. 32 pixels font la fovéa de B : le
  pinceau arrive avec le plus de travail possible dans sa vue fine (H8).

## 7. Boucle de simulation (`sim.py`)

`SimMission(env, policies, canvases, cfg, states, seed)` crée un `Orchestrator` par environnement,
graine `seed + i`. `run(max_steps, on_step)`, à chaque pas de contrôle :

1. `_observe`, `step` de chaque orchestrateur ; à toute sortie de `paint`, un `Painting` est noté
   (`fidelity`, `lack`, `excess` du modèle de B contre C_k, `load`, image de la toile).
2. `_enter` des états entrés : A → `set_maneuver(env, manœuvre, [[haut, pointe]])`, sans cible
   pour `grasp` ; B → `set_episode(sheet_window, C_k, toile courante, charge 1, outside courant)` ;
   `script` → rien. Les observations sont alors recalculées : la politique lit sa commande dès
   ce pas.
3. `_act` : les experts de A lisent les observations de l'environnement, B `paint.observation()`,
   `home` `_home`. Pince forcée fermée dans `HELD_STATES`, gardée sinon ; mission finie : action
   de bras nulle (cible articulaire gardée), pince gardée. Puis `env.step`.

Arrêt quand toutes les missions sont finies ou à `max_steps` ; `MissionResult(status, steps,
transitions, paintings)`, `status` resté `running` si la limite arrive d'abord. `_home` mène les
cibles articulaires en ligne droite vers `ready`, `home_step` (0,04 rad) au plus par pas pour
l'articulation la plus éloignée : toutes arrivent ensemble. La toile avance à chaque pas quelle
que soit la politique (`PaintCommand._update_command`) : la peinture posée par A compte.

## 8. Tâche `Leo-Paint-Mission-SO101`

`PaintMissionEnvCfg(BrushManeuverEnvCfg)` sur `ManagerBasedRLEnv`, jouée, jamais entraînée :

- scène, action (dim 6), physique et randomisation au départ de A (`POLICY_A.md`, `WORLD.md`) ;
  départ des banques de `grasp` (`jar_hand_near_grasp`, `jar_hand_anywhere`), sans curriculum ni
  DRATS ; 4 environnements par défaut ;
- `maneuver` avec ses trois manœuvres, `paint` avec `SHEET_MODEL` ; aucune ne change seule : la
  première par `set_maneuver`, la seconde par `set_episode` (au reset : toile vide, charge 1) ;
- toile de la feuille : `SHEET_PIXELS` 288 × 288 pixels de 1 mm centrés sur la feuille ; périphérie
  par blocs de 288 // `PERIPHERY_BLOCKS` (16) = 18, soit 16 × 16 comme sur la fenêtre de B ;
- observations `policy` et `critic` de A ; B lit les groupes du modèle de peinture ;
- aucune récompense ; terminaison `time_out` seule, `MISSION_LENGTH` 3 600 s.

## 9. Démo de la politique A

`--demo` montre toute l'expérience de A en un épisode, sans reset ni B : `demo_plan()`, experts de
A seuls, aucune toile, départ de la seule banque `grasp/jar_hand_anywhere` (main n'importe où,
pinceau dans le bocal). Même machine, mêmes critères, mêmes `retries` ; pas de reprise (aucun
cycle : toute perte arrête la mission). `to_point` tire la pointe uniformément au centre de la
feuille ± `point_spread` (0,05 ; 0,08) m en x et y, `point_heights` (0,04 ; 0,10) m au-dessus
(`random.Random(seed)`) : dans les cibles de *porter*, loin des bords, faute de cinématique pour
vérifier qu'un point est atteignable. `home` est scripté, A n'ayant pas de manœuvre de retour au
repos ; la pince reste ouverte comme `release` l'a laissée.

## 10. Commande et sorties

Depuis `dali-rl/`, `$env:OMNI_KIT_ACCEPT_EULA = "yes"` posé, une mission = un dossier
`outputs/orchestrator/exp/<MM-DD-YYYY-hh-mm>-<nom>` :

```
& $py scripts\paint_mission.py --num_envs 4 --out outputs\orchestrator\exp\<date>-<nom>
& $py scripts\paint_mission.py --demo --num_envs 1 --video --out outputs\orchestrator\exp\<date>-<nom>
```

Défauts : `--canvases` `data/visage_steps` à la racine du dépôt (`step*.png` triés par numéro) ;
`--grasp`, `--carry`, `--stow` : l'unique `model_*.pt` de `outputs/politic_a/multi/` ; `--paint`
`outputs/politic_b/solo/paint/model_best.pt` (non chargé en démo) ; `--num_envs` 4 ;
`--max_steps` 6 000 ; `--seed` 0 (environnement ; orchestrateurs `seed + i`) ; `--out` dossier
courant ; `--speed` 2. Chaque politique est construite, déterministe, par le runner de sa tâche
d'entraînement (`Leo-Brush-{Grasp,Carry,Stow}-SO101`, `Leo-Paint-SO101`,
`dali.early_stop.create_runner`) ; B est chargée sans optimiseur. Sorties dans `--out` :

- `mission.json` : `{"task", "checkpoints", "envs": [{"status", "steps", "transitions",
  "paintings": [{"canvas", "fidelity", "lack", "excess", "load"}]}]}` (`paintings` vide en démo) ;
- `env<i>_canvas<k>.png` : la toile à la fin de chaque `paint(k)`, sur sa cible ;
- avec `--video`, `mission.mp4` : le premier environnement par le rendu RTX
  (`isaacbrush.paint_video.PaintFilm`, vues large et feuille, marqueurs de cible et de peinture),
  avec l'état, la politique, et hors démo la fidélité et la charge, à `--speed` × 10 images/s ;
- en console, les transitions et les mesures de chaque toile.
