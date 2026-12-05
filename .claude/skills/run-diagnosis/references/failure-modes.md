# Failure modes seen in this project

What went wrong before, how it showed in the numbers, and what it turned out to be. Read it before
concluding on a run: most "new" failures are one of these. Each entry says whether the cause is
**fixed in code** (the symbol named exists; a checkpoint trained before the fix still carries the
bug), **mitigated**, or **open** (it can happen today). Numbers come from the design notes that
`dali-rl/docs/` held up to commit `d04fdbe`, cited per entry by file and section (read one with
`git show d04fdbe:dali-rl/docs/<file>`); they describe the setting of that measurement and may not
transfer as is. The current design is in `dali-rl/docs/RL/`.

Contents: A. simulator and physics · B. reward economics · C. curriculum, banks, DRATS, sampling ·
D. optimisation and agents · E. measurement artefacts · F. machine · G. probes that worked ·
H. orchestrator and chained missions

## A. Simulator and physics: check first when the motion looks physically wrong

**A1. Soft friction lets a held brush creep out of the grip** (fixed: `scene.FRICTION_CONE =
"elliptic"`, `scene.FRICTION_IMPRATIO = 10.0`). Pyramidal cone and impratio 1 make MuJoCo friction
soft. Signature: finger opening shrinks with the hand still (18 → 14 mm in 2 s), brush lost with no
commanded motion. Source: `brush_v0.md`, "Physique vérifiée".

**A2. No torsional friction: the handle spins between the jaws** (fixed: `scene.BRUSH_CONTACT`,
`TUFT_CONTACT` with `condim=4`). Signature: handle turns like an axle in the grip, folds flat on
touching the sheet. Source: `brush_v0.md`, "Pinceau", "Physique vérifiée".

**A3. A gripper setpoint at the contact angle barely clamps** (fixed: `GRIPPER_CLOSED = -0.10`).
Target 0 rad vs contact at 0.001–0.003 rad gives ≤ 0.14 N·m, half eaten by joint friction;
two-jaw contact decided at 0.1 mm. Signature: hand within 1 mm of the grasp, success plateau near
50 %, one jaw pressing and the other not, curriculum stuck at level 0; clamp probe 32 % kept at
0 rad vs 80–83 % at −0.05…−0.15. Source: `so101.md`, "Serrage de la pince".

**A4. Tiny axial inertia: a held, shaken brush spins up to NaN** (fixed:
`BRUSH_ADDED_INERTIA = (3e-4, 3e-4, 3e-4)`). Axial-only additions give a non-physical tensor and
diverge more. Signature: NaN states in the first steps of random actions. Ambiguous: the policy A
review attributes the divergence to axial inertia, `so101.md` v1.5 says this does not hold for this
brush. Source: `objectives/policy_a_v0.md`, "Inertie du pinceau"; `so101.md` v1.5; `objectives/bilan_politique_a.md` §3.5.

**A5. Mass randomisation rescales an inertia added before it** (fixed: the inertia event is
declared after `object_scale_mass`). `randomize_rigid_body_mass` recomputes the tensor, so an
earlier addition was multiplied by 0.2–2.5. Signature: inertia thresholds of earlier probes do not
reproduce; 41 % held at +0.01 vs 75–77 % at 1e-4…1e-3. Source: `so101.md` v1.5, "Mesures de la sonde".

**A6. Soft-contact stiffness scales with brush mass** (open). MuJoCo soft contact is
acceleration-based: tuft stiffness ∝ mass, so a light brush sinks further when pressed. Signature:
median sink-in 9.8 mm under 32 g vs 5.2 mm above at the same 15 mm press. Policy B narrows the mass
range (`BRUSH_MASS_SCALE = (0.5, 1.5)`), policy A keeps ×0.2–2.5. Source: `so101.md` v1.5;
`objectives/politique_b.md` §14.

**A7. The tuft sticks to the sheet and pivots the brush in the grip** (mitigated:
`TUFT_FRICTION = (0.2, 0.4)`, height relief in `banks/painter.py`; friction uncalibrated). Signature:
tip drifting 5–7 mm per step, grasp gap growing to 4 cm; losses concentrate on long continuous
contacts (2–3-stroke circles). Source: `paint_v0.md`, "Peintre scripté"; `paint_v1.md`, "Bibliothèque default v1".

**A8. The arm lags its target by about one control step and sags under gravity** (open; the action
is a cumulative target, the painter compensates with `lead`). Signature: in-plane path error grows
with speed (1.4 mm at rest, 5.4 mm at 2–5 cm/s), mostly lag along the path; a tip posed 5 mm above
the palette ends 2.6 mm into it. Source: `paint_v0.md`, "Retard"; `so101.md`, "Action", v1.5.

**A9. Contact sensors are stale on the first step after a reset** (fixed: `brush_held` returns
`held_start` for `hold_grace_steps = 2`). Signature: `brush_hold` = 0 at step 0 on every held start.
Source: `so101.md` v1.4.

**A10. A running viewer shifts shape indices in the Newton model** (fixed: `mdp/events.py` keeps
`ShapeFlags.COLLIDE_SHAPES` only; `TUFT_SHAPE = 0`). Signature: the friction context has 9 numbers
instead of 8, only with a viewer on. Source: `paint_v0.md`, "Deux défauts trouvés en chemin".

**A11. The simulator holds an unstable equilibrium forever** (fixed: tilted in-jar starts,
`BRUSH_IN_JAR_TILT_RANGE`). An exactly upright brush never falls; tilted, it rests on the rim at
13–15°. Source: `brush_v0.md`, "Départs du pinceau et curriculum".

**A12. Clamping moves a brush posed at the grasp point** (open, accounted for). Closing seats it
about 3 mm off; air-placed banks exceed the 1 cm recording tolerance. Signature: keep rates of those
banks 12–16 points lower. Source: `so101.md`, "Serrage de la pince", "Mesures".

## B. Reward economics

**B1. Closing on the brush did not pay** (fixed: `REACH_STD = 0.04`, success `grasp_tolerance`).
Closing pushes the brush 1–2 cm off the grasp and loses `target_dist`/`reach`; staying open at 8 mm
earned more. Signature: hand 1–3 mm from the grasp, gripper never closes, held rate ≈ 0 on two seeds
while the plant probe holds 100 %. Source: `drats.md`, "Experts v2 et retrait de joint_overspeed".

**B2. A repeatable release bonus is farmed by gripper chatter** (fixed: `release` paid once per
episode through `let_go_event`; `gripper_switch` −0.2). Signature: ~150 switches per 160-step
episode, `Episode_Reward/release` ≈ 4.6. Source: `so101.md` v1.4, "La pince claque, et c'est payé".

**B3. Dropping the brush exploits a delayed or late-judged termination** (fixed: hold, release and
drop speed computed after physics in `ManeuverCommand._update_state`; `brush_dropped` from step 0).
Signature: successes with the gripper open at step 0–1; a random policy already at 45–51 % on in-jar
stow banks. Source: `so101.md` "Ranger, v1.2", v1.4; `objectives/policy_a_v0.md`, "Mesures".

**B4. The distance shaping has a local minimum outside the jar** (fixed by task definition:
`held_anywhere` removed from the stow banks). Signature: 0 % on stow from far starts, brush planted
against the outer jar wall. Source: `so101.md`, "Ranger, v1.2".

**B5. A coarse distance scale gives no incentive for the last millimetres** (fixed for dip:
`paint_precision`, `PAINT_PRECISION_STD = 0.01`; open for carry). `1 − tanh(d / 0.1)` is worth
0.005–0.01 per mm near the goal. Signature: dip tip resting on the dab without pressing; carry from
scratch settling at 9–11 mm with a return close to a precise policy's. Source: `so101.md` v1.5;
`objectives/bilan_politique_a.md` §0 bis, §0 ter.

**B6. A precision bonus paid only during a phase teaches never finishing it** (fixed:
`rewards.paint_precision` returns 1 once `command.dipped`). Signature: dip success collapsing while
tip precision rises. Source: `objectives/bilan_politique_a.md` §0 bis.

**B7. Asking for the release at the goal makes the policy stop just short** (reverted: stow success
is `tip_at_jar_bottom`, release asked at `release_radius = 0.02`). Signature: stow success 98 % → 0 %
within 70 iterations. Source: `objectives/bilan_politique_a.md` §0 bis.

**B8. The multi-scale canvas error prefers nothing to a slightly offset stroke** (open, watch). Beyond
≈ 1.8 mm of offset, excess at fine scales outweighs the miss. Expected symptom: a policy that never
puts the tip down. First knob: β at coarse scales or the scale weights. Source: `paint_v0.md`, "Erreur de toile".

**B9. Repainting a stroke is penalised** (open). The soft edge thickens on each pass: a repaint costs
0.17 of the first layer. Source: `paint_v0.md`, "Toile".

## C. Curriculum, banks, DRATS, sampling

**C1. Far banks get no weight until the level reaches them** (fixed: `CURRICULUM["initial_share"] =
0.8`). Signature: `Curriculum/<m>/level` stuck at 0, a bank absent from `Metrics/bank/...`, early stop
never possible. Still open: small banks stay rare at level 0. Source: `curriculum.md`, "Méthode"; `so101.md` v1.6.

**C2. A threshold above the noisy training success freezes the level** (fixed for carry:
`CURRICULUM["threshold"]` 0.7 / 0.5 / 0.7). The level rises on stochastic training success.
Signature: `Curriculum/carry/level` flat, `Curriculum/carry/success` oscillating under the threshold
while deterministic evaluation is far higher. Source: `curriculum.md`, "Réglages"; `objectives/bilan_politique_a.md` §0 bis, §0 ter.

**C3. A low threshold admits hard banks before precision is learned** (open). Signature: level at
its maximum while deterministic per-bank success sits at 40–58 % and dip falls. See B5. Source:
`objectives/bilan_politique_a.md` §0 ter.

**C4. Curriculum level and DRATS state are not saved in the checkpoint** (open). A resumed run
restarts at `initial_level` and uniform maneuver shares. Signature: after a resume, the level drops
back and `DRATS/<m>/prob` returns to uniform. Source: `curriculum.md`, "Réglages"; `drats.md`, "Limites connues".

**C5. A sharp DRATS temperature starves every maneuver but the lagging one** (fixed:
`DRATS["temperature"] = 0.2`). Signature: `DRATS/<m>/prob` at 76 / 11 / 13 % for modest gap
differences. Source: `drats.md`, "η règle l'écart à l'uniforme".

**C6. An unreachable DRATS reference keeps solved maneuvers' gaps above zero** (fixed:
`DRATS["references"] = EXPERT_RETURNS`). Signature: `DRATS/<m>/gap` never near 0; the fastest learner
starved. Source: `drats.md`, "Experts retenus", "Smoke".

**C7. DRATS bookkeeping biases** (open, documented limits): J_ref never decreases; J_rand is the
first window (a resumed policy narrows the range); the window counts episode ends, not iterations; an
expert's reference depends on its bank mix when saved. Source: `drats.md`, "Limites connues".

**C8. A distance-only reachability test samples impossible targets** (fixed:
`kinematics.reachable` through `grasp_reachable` in `sample_carry_targets`). Signature: carry success
plateau with ~5 mm final distance and 100 % held; failures concentrated on targets without IK
solution. Source: `so101.md` v1.4; `objectives/bilan_politique_a.md` §3.6.

**C9. First-reachable-of-N under-represents hard regions** (fixed: `sample_carry_targets` keeps the
first draw's region). Source: `so101.md` v1.4, "Région tirée d'abord".

**C10. A start bank leaves the jaw in a configuration never learned** (fixed:
`BankSampler.empty_jaws`, `closed_share = 0.5`). Signature: free-hand success 14–27 % with the top
1–3 mm from target; the same checkpoint with the jaw forced closed scores far higher. Ambiguous: a
later diagnosis points at the `brush_hold` bit instead (D4). Source: `so101.md` v1.5, "Main vide".

**C11. Policy B trained on one straight stroke does not go after the next strokes** (fixed by the
multi-stroke distribution; residual open). Signature: fidelity falls with the stroke count, miss grows,
excess does not; after training the miss stays above the excess (strokes narrower or shorter than the
target); 3-circle paintings weakest. Source: `paint_v1.md`, "Point de départ", "Ce qui reste".

**C12. The scripted painter's path does not fit in the episode** (fixed: `EPISODE_LENGTH = 20.0`,
stroke speeds in `banks/strokes.py`). Signature: 3-circle paths filling the whole episode. Source:
`paint_v1.md`, "Épisode de 20 s", "Le relèvement des vitesses".

**C13. The library quality check removes the hardest paintings** (open, selection bias). Signature:
fewer 2–3-stroke circle paintings than other families. Source: `paint_v1.md`, "Bibliothèque default v1".

## D. Optimisation and agents

**D1. Learning to grasp is bimodal** (open). The policy finds closing before exploration dies out,
or never. Signature: same config and seed go from 50 % held to 0 %; curves split while the action std
falls. One run per variant cannot settle a bisection. Ambiguous: `so101.md` v1.6 blames the removed
`joint_overspeed` penalty, `drats.md` finds the bisection inconclusive and the cause in B1. Source:
`drats.md`, "La bisection ne conclut pas"; `so101.md` v1.6.

**D2. Fine-tuning a converged multi-task PPO policy degrades it** (open). Signature: resumed at
maximum curriculum, carry banks decline in the first ~100 iterations, dip collapses in evaluation,
action std rises. Per-group advantage normalisation (`ADVANTAGE_GROUPS`, test
`test_a_carry_that_dips_is_in_its_own_group`) did not stop it. Next lead: the resume itself (PPO
restarted on a converged policy, its entropy term). Source: `objectives/bilan_politique_a.md` §0 bis, §0 ter.

**D3. Advantages unbalanced across maneuvers** (fixed: `TaskBalancedPPO`, per-group advantage
normalisation). Signature: per-maneuver advantage std (`Loss/<group>_advantage_std`) on different
scales. Source: `drats.md`, "Smoke"; `objectives/bilan_politique_a.md` §3.4, §4.2.

**D4. An observation bit switches the policy to a less-trained branch** (fixed:
`observations.brush_hold` is 1 for a carried empty hand). Signature: empty-hand axis 4.7° off, top
16–17 mm off a 15 mm radius; forcing the bit to 1 fixes it, forcing the jaw angle does not. Source:
`objectives/bilan_politique_a.md` §0 bis.

**D5. The world model predicts the sticky tuft contact worst** (open). Signature:
`WorldModel/tip_error_8_contact_mm` about twice the air error; in-plane and 16-step overlap criteria
missed; fit duration matters more than size. Next: fit longer, shorter model step, then simulator
trajectories with model gradients. Source: `paint_v0.md`, "Modèle du monde"; `objectives/politique_b.md` §8.7, §11.

**D6. Policy B's final lift is unstable across checkpoints** (open). Nearly all success failures come
from the final height (tip < 2 cm from the sheet). Signature: deterministic success swinging between
checkpoints at equal fidelity. Source: `paint_v1.md`, "Entraînement de zéro", "Ce qui reste".

## E. Measurement artefacts

**E1. The return does not separate success from failure** (partly fixed: DRATS references from
successful episodes, `EXPERT_RETURNS`; open for `model_best.pt`, still the best mean return in
`dali/early_stop.py`). Signature: small `DRATS/<m>/gap` with ≈ 0 success; the best-return checkpoint
failing a bank the retained one passes. Source: `drats.md`; `objectives/bilan_politique_a.md` §0 bis.

**E2. Stochastic training metrics understate the multi-task policy** (open). Signature: training
success far below the experts' while deterministic evaluation of the same policy is close to theirs.
Drives C2 too. Source: `drats.md`, "Run unifiée".

**E3. Sticky success counts a policy that succeeds then loses the state** (fixed in evaluation:
`final_success` in `isaacbrush/evaluation.py`). Signature: sticky above final success. Source:
`objectives/bilan_politique_a.md` §3.4; `so101.md` v1.4.

**E4. The early stop fired below the pass criterion** (fixed: `EARLY_STOP["threshold"] = 0.95` vs
`PASS_RATE = 0.9`). Source: `objectives/bilan_politique_a.md` §2; `so101.md` v1.4.

**E5. `abnormal_rate` counted every terminated episode** (fixed: separate `abnormal` and `dropped`
in `evaluation.OUTCOMES`). Source: `so101.md` v1.4.

**E6. The stow success region did not match the natural rest pose** (fixed: stow success is
`tip_at_jar_bottom`). A released brush leans on the wall at 13–15°. Signature: 0 % success with the tip
1–4 mm from the bottom. Source: `objectives/policy_a_v0.md`, "Ranger"; `so101.md` v1.4; `drats.md`.

**E7. The free-hand radius rejected a hand that arrived where it should** (changed:
`free_hand_tip_radius = 0.03`). Source: `drats.md`, "Experts v2", "Experts retenus".

**E8. A painter-derived success threshold could not tell success from doing nothing** (fixed:
`SUCCESS_FIDELITY = 0.5`, `SUCCESS_EXCESS = 0.45`). Source: `paint_v0.md`, "Seuils du succès".

**E9. The world-model overlap criterion is too strict for thin strokes** (open): at 1.5 mm in-plane
error a 3 mm stroke cannot exceed ≈ 0.6 overlap. Source: `paint_v0.md`, "Modèle du monde".

**E10. The arrival speed is estimated only at the moment of opening** (open): a brush knocked on the
jar floor while held is not seen. Source: `so101.md` v1.4, "Limites connues".

## F. Machine

**F1. Too many concurrent simulations crash the GPU** (open). Five at once crashed; three experts
(4.8 GB) ran fine. Source: `drats.md`, "Experts retenus".

**F2. 12 GB of VRAM** (constraint). Policy B at 1024 envs ≈ 7.5 GB for training on top of ≈ 2 GB for
the display. Knobs, in order: imagined rollouts, horizon, a 64-pixel window. Source:
`objectives/policy_a_v0.md`; `paint_v0.md`, "Boucle complète"; `paint_v1.md`; `objectives/politique_b.md` §8.6, §12.

**F3. Startup time** (constraint). First Isaac Sim launch compiles shaders and kernels; later ones
≈ 1 min; policy B adds ≈ 5 min of world-model warm-up before the first policy update. Source:
`brush_v0.md`, "Mesures"; `paint_v0.md`, "Ce que fait le runner".

## G. Probes that worked

- **G1. Forced-action reward accounting**: force the suspected missing action on half the envs and
  compare per-step reward terms (found B1). `drats.md`.
- **G2. IK-posed plant probe, no policy**: pose the hand by IK with small noise, close, lift, hold,
  count kept brushes, sweep a setpoint (found A3, ruled out physics in D1). `so101.md`; `drats.md`.
- **G3. Random-action stability probe on a held brush**: NaN count and held rate per setting (A4, A5).
- **G4. Counterfactual overrides on a fixed checkpoint**: force one input (jaw, `brush_hold` bit,
  jaw angle) and see which gates the behaviour (C10, D4).
- **G5. Offline reachability audit**: every sampled target through IK, failures split reachable /
  unreachable (C8). `so101.md` v1.4.
- **G6. Per-episode deterministic measures of existing checkpoints before changing anything**:
  switches per episode, release step, sticky vs final success, arrival speed (B2, B3, E6).
- **G7. Replicate with the same seed before trusting a one-run bisection** (D1). `drats.md`.
- **G8. Bank geometry vs chained-step geometry**: same quantities from the bank and at the mission
  step (H7). `objectives/bilan_politique_a.md` §0 ter.
- **G9. Physics-rate vs control-rate chord probe** on contact steps by speed band. `paint_v0.md`.
- **G10. Mechanics-only mission smoke**: arm still, every target counted as reached. `missions.md`.
- **G11. Equal-sample comparison against experts, then deterministic evaluation** (E2). `drats.md`.
- **G12. Fixed-seed held-out evaluation**: every checkpoint sees the same paintings (C11, D6). `paint_v1.md`.
- **G13. Watch the failure episodes on video** (dip without pressing, tip set against the jar wall).
- **G14. Controller-free physics check**: drive by IK, write only setpoints, all brush motion from
  contact, friction and gravity (A1, A2, A11). `brush_v0.md`.
- **G15. Probe hygiene**: a probe poses exact states; reusing bank noise and rejections moved its
  start. `so101.md` v1.5.

## H. Orchestrator and chained missions

**H1. A strict learning-success criterion blocks the hand-over** (fixed: `GuardCfg(strict, soft,
hold, stall, progress, budget)` per state). Signature: switches mostly `strict` for carry, `stalled`
for dip and paint. Source: `orchestrator.md`.

**H2. Dips refused for sub-millimetre misses** (fixed: dip guard `strict=None, soft=0.004, stall=3`).
Source: `orchestrator.md`, "Chiffres".

**H3. A transient grasp gap while leaving the jar read as a lost brush** (fixed: `GAP_STATES =
("to_sheet", "paint")`). Source: `orchestrator.md`.

**H4. One step without firm two-jaw contact is not a lost brush** (fixed: `lost_steps = 3`, gripper
kept closed in `orchestrator/sim.py`). Source: `orchestrator.md`, "Perte confirmée sur 3 pas".

**H5. The brush turns in the grip during B, just past the 4 cm loss threshold** (mitigated: recovery
by stowing and re-grasping, `recoveries = 3`; open). Signature: the most frequent mission failure,
grasp gap 4.05–4.4 cm during paint. Source: `orchestrator.md`.

**H6. A brush dropped outside the jar cannot be recovered** (open): grasp was only learned from the
jar. Source: `orchestrator.md`; `objectives/bilan_politique_a.md` §0 bis.

**H7. A chained step starts outside its trained start distribution** (fixed for dip:
`BankSettings.above_paint` aligned with `dip_lift`, test
`test_dip_bank_starts_as_high_as_a_mission_dip_does`). Signature: success lower in the chain than from
the bank, with a different start geometry. General remedy: record a bank from the previous step's real
final states. Source: `objectives/bilan_politique_a.md` §0 ter; `missions.md`.

**H8. Policy B, trained on a 96 mm window, does not travel to distant work** (fixed: `to_sheet` above
the work point, `work_block = 32`). Signature: steps without progress then exit by stall. Source:
`orchestrator.md`.

**H9. Travel in the air between strokes looks like a stall** (fixed: paint guard `stall=80,
progress=0.005, budget=600`). Source: `orchestrator.md`.

**H10. The scripted return home misses a tight joint tolerance because of sag** (fixed: `home` guard
`strict=0.05, hold=5`). Source: `orchestrator.md`.

**H11. Two missed dips in a row end the mission** (open; `retries = 1`). Carry's weakness in the paint
is where the chain breaks. Source: `orchestrator.md`, "Résultats".
