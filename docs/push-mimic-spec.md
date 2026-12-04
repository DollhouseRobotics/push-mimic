# push-mimic specification

push-mimic trains a SuperMimic motion tracker for the Dollhouse G1
(`g1_body25_head2`) with push-recovery episodes, and compares four training
recipes. It is the Stage 1 tracker and push-recovery code of
[gpc-mjlab](https://github.com/DollhouseRobotics/gpc-mjlab), with the network
architecture changed back to SuperMimic's.

This file is authoritative for push-mimic. Everything it does not change is
inherited from gpc-mjlab and documented in the copies under
[`docs/gpc-mjlab/`](gpc-mjlab/):

- [`gpc-mjlab-stage1-spec.md`](gpc-mjlab/gpc-mjlab-stage1-spec.md): the
  training specification (SuperMimic paper settings, public-code defaults and
  gpc-mjlab adaptations);
- [`stage1-implementation.md`](gpc-mjlab/stage1-implementation.md): the
  engineering choices;
- [`push-recovery-implementation.md`](gpc-mjlab/push-recovery-implementation.md):
  the push-recovery design, weight calibration and the gpc-mjlab experiments
  (FSQ tracker) that motivated the four recipes;
- [`contact-quality-evaluation.md`](gpc-mjlab/contact-quality-evaluation.md):
  the contact-aware tracking quality metric used as the success measure.

Read those copies with this file's changes applied. Shoe sections, FSQ
sections and the later stages there do not apply to push-mimic.

## Source

Imported from gpc-mjlab branch `push-recovery-envs` at `c481b35` (2026-11-23),
which is gpc-mjlab `origin/main` `83b459f` plus the push-recovery commits and
the replay-rotation fix for the Warp "Graph launch error" (a CUDA
out-of-memory at resume saves). That branch was not pushed when it was
imported.

## Changes from gpc-mjlab

### Tracker architecture (SuperMimic)

SuperMimic (arXiv 2610.28480) Table A.4:

| Part | SuperMimic | gpc-mjlab Stage 1 | push-mimic |
| --- | --- | --- | --- |
| Motion encoder | K=10 future reference frames → MLP (2048, 1024, 512, 256) → z | same widths | same |
| Latent | 32-dim continuous, tanh-bounded | 16-dim FSQ, 7 levels (Robo-GPC) | **32-dim tanh** |
| Decoder | z + last 10 observation frames → MLP (2048, 1024, 512, 256) → action | same | same |
| World model | MLP (2048, 2048, 2048) | same | same |
| Critic | MLP (256, 128) | same | same |

`rl/networks.py`: `Tracker.encode` returns `(z, e)` with `z = tanh(e)`; the
decoder reads `z` directly. There is no quantization, rounding or
straight-through estimator. Activations (ELU in the tracker, SiLU with
LayerNorm in the world model), initialization and normalizers are unchanged
gpc-mjlab choices; SuperMimic does not publish them.

Only the architecture changes. Optimizers, learning rates, the reward recipe
(the accepted gpc-mjlab "CQ recipe": pelvis-anchored tracking reward, reward
scale 0.02, contact bonus, policy EMA, actor learning-rate schedule, failure
probes, recent-failure sampling) and the push terms stay as in gpc-mjlab.

Consequences:

- Training logs `latent/*` (mean |z|, per-dimension batch standard deviation,
  active-dimension fraction with std > 0.05, tanh saturation |z| > 0.99)
  instead of `fsq/*`.
- The ONNX export's auxiliary output is `latent` (32 floats) instead of
  `fsq_codes`. Export parity reports the maximum absolute difference per
  output; there is no exact code-match count.

### No shoes

push-mimic has no shoe randomization, shoe context, shoe ankle lift or shoe
evaluation. The physics context is the 113-dim gpc-mjlab physics context.
gpc-mjlab's `init_from` fine-tune start was removed with it: it only existed
to widen the context for shoe fine-tuning.

### Scope

push-mimic keeps only what the four recipes need: motion preparation, the
Stage 1 trainer, its real environment and MDP terms, push episodes, Miniverse
telemetry and export, the standing check, the push evaluation and the
contact-quality metric. Stage 1.5, Stage 2, RLFT, heads and the other tasks
stay in gpc-mjlab.

## Recipes

`stage1_cfg.RECIPES`, selected with `push-mimic-train --recipe NAME`:

| Recipe | Overrides | Push episodes | Objective in push episodes |
| --- | --- | --- | --- |
| `baseline` | `push_share=0` | none | (no push episodes; no foot-slide or touchdown costs anywhere) |
| `push-only` | push schedule, `push_shaping=false` | yes | baseline tracking reward, contact bonus and termination; no event rewards or costs, no re-anchoring |
| `touchdown` | push schedule, `push_step_weight=0 push_capture_weight=0 push_tilt_weight=0 push_settle_weight=0 push_recovery_window=false` | yes | baseline tracking and termination, foot-slide and touchdown costs, held reference re-anchored to the robot during the window; no capture-point target |
| `capture-point` | push schedule | yes | full recipe: capture-point step reward at touchdown after air time, capture, tilt and settle terms, foot-slide and touchdown costs, recovery-window tracking fade and fall check, re-anchoring |

Push schedule (all three push recipes): `push_share=0.2
push_share_start=0.05 push_share_ramp=3000`: the push share ramps from 5 % to
20 % of resets over 3,000 updates. Each push episode holds a standing
reference frame and gets one horizontal push on `torso_link` in a uniform
direction, starting 0.3–1.0 s into the episode and lasting 0.1–0.3 s, with a
force drawn from 50 N up to a curriculum maximum that starts at 100 N and
rises in 25 N steps to 250 N. Evaluation pushes last 0.2 s. In the `touchdown`
and `capture-point` recipes normal tracking episodes also pay the small
tracking-episode slide and touchdown costs (`push_track_*`).

`touchdown` is gpc-mjlab ablation B ("slide + touchdown"), which matched the
full recipe there. `push-only` is the gpc-mjlab push-only ablation.

Re-anchoring (decided 2026-11-26): during the recovery window the held
reference root follows the robot's horizontal position only and keeps its
original heading (`push_follow_yaw=false`, the default). Following the
robot's yaw as well made yaw tracking free during the window, and the first
`capture-point` policy turned 80–120° away on backward pushes of 100 N and
more. `push_follow_yaw=true` restores the old anchor; `push-mimic-evaluate-push`
uses the value stored in each checkpoint's config (true for checkpoints
trained before the flag existed), because the policy observes the held
reference.

Heading cost (experiment, 2026-11-26): `push_heading_weight` adds
−w · relu(|Δψ| − 15°)² per step inside the recovery window, where Δψ is the
pelvis yaw against the held reference's yaw (the tilt term's shape and
deadband). The default 0 leaves every recipe unchanged; with 0, rollouts are
byte-identical to the code before the term. It is tried as
`--recipe capture-point --set push_heading_weight=20`. The weight comes from a
replay of the heading-fix `capture-point` policy, which was trained without
the term: the arms-down pose plus six standing poses, 50–250 N in four
directions, 140 rollouts. In the window that policy averages 10° off, 60% of
its rollouts never leave the deadband, and its cost at w = 1 is 0.011 per
step against a tracking shortfall of 2.08. The slide rule (cost equal to the
shortfall) would give w ≈ 190, so the touchdown rule is used instead: at 45°
off the cost equals one step of maximum tracking reward (5), which gives
w ≈ 18, rounded to 20. At w = 20 that policy would pay 0.22 per window step on
average and at most 2.9.

Survey ablations (experiments, 2026-11-26): the ablations from the
[push-recovery methods survey](https://ampcode.com/artifacts/push-recovery-methods-survey-31fcbac6-42a3-4f3f-b7a3-70be806320f1).
Each runs as `--recipe capture-point --set seed=1 ...` with one added term,
and with defaults every recipe is unchanged; the 250 N yaw replay of the
heading-fix policy was identical to the code before the terms. The actor gets
no heading-error input (the survey's first ablation), because the real robot
has no global heading.

- Dense capture-point margin, `push_cp_margin_weight=1.7`: after the push
  ends, on window steps with a stance foot, w · exp(−relu(0.02 − m)² / 0.05²),
  where m is the signed distance of ξ inside the stance support polygon.
- Angular momentum, `push_momentum_weight=0.1`: −w · |L_G|² per window step,
  with L_G the centroidal angular momentum from body masses and inertias
  (`MassModel.forward(momentum=True)`; it matches MuJoCo `subtree_angmom` to
  1e-6).
- Tilt deadband 5°, `push_tilt_deadband_deg=5` (default 15).
- Clean-recovery curriculum, `push_curriculum="clean" push_force_max=300`:
  success-guided sampling (arXiv 2610.12465) over 25 N force bins × 8
  heading-relative directions × 3 duration bins, graded on clean recovery (no
  fall, at most 2 touchdowns, slide under 5 cm, |yaw| under 15°), with target
  t = 0.66, κ = 5, temperature 2, history 25 and ε = 0.05.

Both weights come from a replay of the heading-fix `capture-point` policy,
which was trained without the terms. It used the arms-down pose plus six
standing poses, 50–250 N in four directions, 140 rollouts, none falling. Its
tracking shortfall is 2.08 per window step, its margin deficit (1 − reward at
w = 1) is 0.12 per window step, and its |L_G|² is 1.95. Each weight makes the
term about 0.2 per window step, a tenth of the shortfall: 0.2 / 0.12 ≈ 1.7
and 0.2 / 1.95 ≈ 0.1. At the 15° deadband that policy's tilt cost is under
1e-4, so the 5° arm is the one that changes the objective.

Outcome (seed 1, [results](results-2026-11-23.md#slide-only-and-survey-ablations-2026-11-26)):
the momentum cost and the 5° deadband are the candidates to keep; the margin
reward is not. The clean curriculum's thresholds are miscalibrated: the
training slide outcome sums every planted foot over the window, single
support included, and averages about 0.21 m, so the 5 cm limit never passes
and the 15° yaw limit fails often. That run sampled cells uniformly. Set the
`CLEAN_*` thresholds from the training outcome distributions before using it.

Slide-only (experiment, 2026-11-26): `--recipe touchdown --set
push_touchdown_weight=0 push_track_touchdown_weight=0` keeps the foot-slide
costs and drops the touchdown costs. At seed 1 it matched `touchdown` on
touchdowns, slide and landing distance, so the touchdown cost is not needed
for this tracker. A second seed (2026-12-04) reproduced its push and tracking
results, and its standing heading drift was 3° against seed 1's 20°, so the
drift belongs to seed 1. Slide-only is the recommended push recipe.

tilt5-nocp (experiment, 2026-12-03): `--recipe capture-point --set
push_tilt_deadband_deg=5 push_step_weight=0 push_capture_weight=0` keeps the
tilt, settle, recovery-window and re-anchoring terms of cp-tilt5 and drops the
capture-point rewards. At seed 1, 8,000 updates, it did not reach the
pre-registered stop rule (250 N touchdowns 2.53–2.72 against ≤ 2.5); slide and
tilt matched cp-tilt5, landing distance matched slide-only. The capture-point
reward is what lowers touchdowns and landing distance at 250 N.

### Comparison protocol (2026-11-23)

Results: [`results-2026-11-23.md`](results-2026-11-23.md).

- Dataset `dollhouserobotics/dollhouse-g1-bones-15hrs-basic` at revision
  `940f7173`, prepared with `push-mimic-prepare-motions --datasets
  bones-15h-basic`. Prepared manifest sha256 should start `ca44ceb6`, as in
  gpc-mjlab.
- Seed 1, 8,000 updates per recipe, one RTX 5090 per run, all four in
  parallel on Vast.
- Evaluation: `push-mimic-evaluate-push` at 50, 100, 150, 200 and 250 N, four
  directions, from the arms-down standing pose
  `walk_fast_forward_grab_normal_001__A006_M:88` with 8 heading repeats and
  from 8 standing poses: falls, touchdowns, landing distance to the
  capture-point target and foot slide. Clean tracking with
  `push-mimic-evaluate-contact-quality` over all windows.
