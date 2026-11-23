# Push-recovery episodes: implementation record

This records how `src/gpc_mjlab` implements the push-recovery decisions in
[the specification](gpc-mjlab-stage1-spec.md#push-recovery-episodes-experiment-2026-11-19),
the weight calibration, and the first test run. The design came from the
push-recovery experiments on the Dollhouse G1 in thread
T-19b4fcb0-747a-4ddc-bd1e-3d6a1fe785ab (artifact "Push-recovery environments
for a general motion tracker"). These are our adaptations, not SuperMimic,
Robo-GPC or RGMT settings.

## Code

| Module | Responsibility |
| --- | --- |
| `tasks/tracking/mdp/push.py` | Event state layout, schedule, held and re-anchored reference, centre of mass (`MassModel`), capture point, support hull, `advance` (targets, touchdowns, rewards), fall checks, critic features, standing-start selection |
| `tasks/tracking/mdp/rewards.py` | `tracking_reward(leg_weight=, window=)`: leg/pelvis bodies leave the error means, velocity and anchor-position terms ramp, 15° anchor-orientation deadband |
| `tasks/tracking/mdp/commands.py` | `MotionCommand.hold`: push episodes start at a standing frame and hold it |
| `tasks/tracking/rl/real_env.py` | Push sampling at reset, torso wrench before each step, event-state update and window-only fall check, push outcomes kept out of the return sampler |
| `rl/replay.py` | Extra replay fields (the 22-scalar event state) returned with imagination starts |
| `tasks/tracking/rl/stage1.py` | World-model force input, critic push features, held references and `advance` in imagination, curriculum, metrics, resumable curriculum state |
| `tasks/tracking/rl/push_eval.py`, `scripts/evaluate_push.py` | Native-MuJoCo push evaluation and overlay videos (`gpc-evaluate-push`) |

Engineering choices the design left open:

- Foot points: the bare sole centre in the ankle-roll frame is (0.039, 0,
  −0.035) m, the middle of the foot capsules; heel/centre/toe probes sit 9 cm
  apart. Feet positions for targets and landing distance are the ankle-roll
  link origins, the tracked bodies the trainer already has.
- Touchdown: the lowest probe crosses below 1 cm. Air time is the time the
  lowest probe spent above 1 cm before it.
- Support hull: the convex hull of the stance soles' rectangles (sole half
  length 0.103 m, half width 0.036 m), evaluated by its support function in
  16 directions.
- Step target: computed from the feet midpoint and the direction toward ξ; each
  foot keeps its offset perpendicular to that direction. Either foot can earn
  the step reward at its own target.
- Re-anchoring: during the window the held reference's root position and yaw
  are set to the robot's every step; after it they stay where the window
  ended.
- The world model's force input is the push force in the pelvis frame per
  100 N, zero outside the push; the decoder never sees it.

## Weight calibration

As for ReActor's slide term, weights were set by replaying a policy that
was not trained with the terms: the accepted CQ seed-1 tracker at update
20,000 (`policy_0020000.pt`, sha256 `2c189028…`, trained on the 10-hour
union), at nominal physics with clean observations, from six standing frames
of the 15-hour basic corpus, pushed at 50–250 N in four directions for 0.2 s.
The terms were evaluated at weight 1 against its unscaled tracking reward
(maximum 5 per step). Scratch script: `.amp/in/orb-backup/push/calibrate.py`
in the thread's orb, not committed.

| Force | Tracking reward in window | Slide cost at w = 1, window | Slide, quiet standing | Window touchdowns | First clean step to target | Foot slide | Falls |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 50 N | 4.85 | 0.054 | 0.012 | 0.3 | — | 0.11 m | 0/24 |
| 100 N | 4.66 | 0.361 | 0.012 | 1.8 | 0.15 m | 0.26 m | 0/24 |
| 150 N | 4.37 | 0.536 | 0.012 | 2.8 | 0.22 m | 0.33 m | 0/24 |
| 200 N | 3.98 | 0.811 | 0.012 | 3.6 | 0.28 m | 0.44 m | 0/24 |
| 250 N | 3.47 | 1.274 | 0.012 | 5.2 | 0.24 m | 0.58 m | 0/24 |

At weight 1 the policy's slide cost is about 0.85 of its tracking shortfall
(5 − reward) in the window. ReActor's weight-1 slide was about half its
tracking cost and weight 2 was chosen to make them equal; the same rule gives
1.2 here. Normal tracking episodes use 0.5: on quiet standing the slide cost is
then 0.006 per step, under 10% of the tracking shortfall, so only real slips
pay. The no-push policy collects almost no step reward (its first clean step
lands 0.15–0.28 m from the target, exp(−d²/0.08²) ≤ 0.03), so the step weight
20, four steps of maximum tracking reward, is a new incentive rather than a
rescaling. Extra-touchdown weight 5 is one step of maximum tracking reward per
extra touchdown; the CQ policy would pay 1–4 of them per window.

## Test run (2026-11-19)

A short matched pair: the same Stage 1 recipe for 8,000 updates with and
without push episodes. It is a test of the implementation, not an accepted
tracker.

| | Push run `runs/push-15h` | Baseline `runs/base-15h` |
| --- | --- | --- |
| Overrides | `push_share=0.2 push_share_start=0.05 push_share_ramp=3000` | none (`push_share` 0) |
| Checkpoint compared | `policy_0008000.pt`, sha256 `e1a21dc7…` | `policy_0008000.pt`, sha256 `2ec89e19…` |
| Wall time to 8,000 | 2.5 h (0.56 s/update, four crash resumes) | 1.4 h (0.38 s/update) |
| Hardware | Vast RTX 5090, driver 595.71.05, CUDA 13.2 | Vast RTX 5090 |

Shared: commit `f4e2fbc` (both runs' recorded `python_source_sha256`
`f57428f6…` and `uv_lock_sha256` `7181699a…` match it), seed 1, eval seed
12345, 4,096 environments, dataset `dollhouserobotics/dollhouse-g1-bones-15hrs-basic`
revision `940f7173` (4,040 clips, 15.62 h, all train), robot `g1_body25_head2`
(dollhouse-robots `3e5fc3bd`, MJCF sha256 `f90cf185…`), mjlab 1.6.0, MuJoCo and
MuJoCo Warp 3.16.0, Warp 1.19.0, torch 2.15.0, miniverse-sdk 0.9.2. Compute
cost was about $5 on Vast, including two discarded instances.

### Training

The force curriculum reached 100 → 250 N by update 2,100 (125 N at 340,
175 N at 1,000, 225 N at 1,720). At update 8,000 the push run reported a push
success rate of 1.00, 2.5 window touchdowns, a paid step in 87% of push
episodes, 0.10 m step distance, and a live push share of 15% (the target
share is 20%; push episodes end sooner). Tracking evaluation was unchanged:
`eval_train/success_rate` 1.00 in both runs, body position error 0.036 m in
both. Every side rollout left training state unchanged (19 of 19 records in
the push run, 18 of 18 in the baseline, `preservation.jsonl`).

The push run stopped four times with a Warp `Graph launch error` in the EMA
failure probe (`probe_tick`, the reset's `sim.forward` three times, its step
once), at updates about 1,500, 3,125, 5,125 and 7,125, and resumed from its
last resume state each time. The probe environment has no push setup; the
baseline never failed in 8,178 updates. The failures came about 2,000 updates
after each restart.

Cause (found and fixed after these runs): the error was `Warp CUDA error 2:
out of memory` in `wp_cuda_graph_launch`. `Replay.state_dict` rotated the
replay with `torch.cat` on the GPU, a 6.5 GB copy at 4,096 envs, at every
resume save. The caching allocator kept that block reserved and the driver
took the CUDA graph memory pool's pages back to fit it, so free memory fell
from 5.7 GB to 0.1-0.6 GB. A later graph launch that had to map its memory
again, usually the probe's reset at the next x,125 sweep, then failed. Push
episodes only made it more likely: push-only fell to 0.06 GB free after the
same save but happened to survive. The rotation now runs on the host. With
the fix, the same resume from update 1,000 passed 3,125 and free memory stayed
about 5 GB after each save (evidence: thread T-fe4857c3).

### Push evaluation

`gpc-evaluate-push`, native MuJoCo at nominal physics with clean observations,
8 standing frames chosen by seed 7, 0.2 s pushes on `torso_link` starting at
0.6 s, four directions relative to the heading, 32 rollouts per force per
checkpoint. "CQ" is the accepted CQ seed-1 tracker at update 20,000 on the
10-hour union (no push training). Touchdowns and slide are within the recovery
window and over rollouts without a fall; landing is the first paid step
(touchdown after at least 0.12 s of air) to its target, over rollouts that
paid one.

| Force | Falls push / base / CQ | Touchdowns | Landing to target | Foot slide | Peak tilt |
| --- | --- | --- | --- | --- | --- |
| 50 N | 0 / 0 / 0 of 32 | 0.78 / 0.47 / 0.56 | 0.04 / 0.09 / 0.06 m | 0.06 / 0.14 / 0.12 m | 4 / 4 / 5° |
| 100 N | 0 / 0 / 0 | 2.16 / 2.44 / 2.38 | 0.11 / 0.19 / 0.18 m | 0.08 / 0.28 / 0.30 m | 8 / 6 / 8° |
| 150 N | 0 / 0 / 0 | 2.06 / 3.22 / 3.25 | 0.06 / 0.23 / 0.23 m | 0.10 / 0.31 / 0.34 m | 11 / 11 / 11° |
| 200 N | 0 / 0 / 0 | 2.03 / 3.91 / 4.12 | 0.04 / 0.27 / 0.25 m | 0.10 / 0.42 / 0.44 m | 14 / 17 / 16° |
| 250 N | 0 / 5 / 1 | 2.25 / 4.81 / 5.42 | 0.08 / 0.25 / 0.23 m | 0.12 / 0.54 / 0.57 m | 17 / 27 / 24° |

Landing medians for the push run are 0.02–0.04 m up to 200 N and 0.10 m at
250 N. A step was needed (ξ outside the support 0.1 s after the push) in
44% of 50 N rollouts and 94–100% from 100 N; the push policy paid a step in
86% of the needed 50 N cases and all needed cases from 100 N, against 7% and
64% for the baseline at 50 and 100 N. All five baseline falls at 250 N are
backward or forward pushes. The push policy answers 100–250 N with about two
touchdowns, a step and a closing step, where the others shuffle: their
touchdowns and slide grow with force.

Per direction for the push run (falls, touchdowns, landing m, slide m):

| Force | backward | forward | left | right |
| --- | --- | --- | --- | --- |
| 50 N | 0/8, 1.8, 0.08, 0.07 | 0/8, 1.2, 0.02, 0.10 | 0/8, 0.1, —, 0.03 | 0/8, 0.0, —, 0.04 |
| 100 N | 0/8, 2.0, 0.03, 0.06 | 0/8, 2.0, 0.03, 0.10 | 0/8, 2.1, 0.08, 0.10 | 0/8, 2.5, 0.34, 0.08 |
| 150 N | 0/8, 2.0, 0.03, 0.09 | 0/8, 2.0, 0.03, 0.10 | 0/8, 2.0, 0.06, 0.10 | 0/8, 2.2, 0.11, 0.09 |
| 200 N | 0/8, 2.0, 0.05, 0.09 | 0/8, 2.0, 0.04, 0.13 | 0/8, 2.0, 0.03, 0.10 | 0/8, 2.1, 0.03, 0.08 |
| 250 N | 0/8, 2.2, 0.13, 0.11 | 0/8, 2.1, 0.13, 0.13 | 0/8, 2.0, 0.02, 0.10 | 0/8, 2.6, 0.05, 0.12 |

Videos (`--render-directions`, pose 0 `triumph_two_handed_003__A406:149`)
show push, baseline and CQ side by side at half speed: red arrow = push force
at the torso, yellow sphere = centre of mass, magenta disc = live capture
point, red disc = capture point fixed 0.1 s after the push, orange/green boxes
= foot targets before/after the paid step.

### Arms-down standing pose (single pose)

The videos above start from `triumph_two_handed_003__A406:149`, which holds
both arms up. The evaluation was repeated from one quiet stance with the arms
hanging, `walk_fast_forward_grab_normal_001__A006_M:88` (the stance before
that clip's walk starts): wrists 7.5–8 cm below the pelvis origin and
15–17 cm to each side, elbows 1.23–1.25 rad (on this robot 0 is a right
angle and a straight arm is about 1.57), shoulders within 0.23 rad of zero,
feet 0.21 m apart.

It was chosen from the 1,062,887 frames that pass the evaluation's standing
filter (both reference feet planted for ten frames, pelvis below 0.3 m/s,
pelvis above 0.70 m and level). The ranking used a penalty on wrist height
above −5 cm, wrist lateral offset outside 12–26 cm, wrist forward or back
offset over 8 cm, crossed wrists, shoulder angles, elbows away from
1.25–1.65 rad, waist roll/pitch and head tilt, and feet spacing outside
16–32 cm. The best frame per clip was kept, the top six were rendered, and
the top-ranked one was taken. Scratch script:
`.amp/in/orb-backup/push/pick_pose.py`, not committed.

Command, on the same checkpoints:

```
gpc-evaluate-push --motions data/motions --out runs/push-eval-armsdown \
  --checkpoint push=... --checkpoint base=... --checkpoint cq=... \
  --pose walk_fast_forward_grab_normal_001__A006_M:88 --repeats 8 --jitter-deg 15
```

There are 32 rollouts per force: four directions × eight headings. Repeat 0
is the exact direction and is the rendered one; repeats 1–7 are offset by a
seeded uniform ±15°.

| Force | Falls push / base / CQ | Touchdowns | Landing to target | Foot slide | Peak tilt |
| --- | --- | --- | --- | --- | --- |
| 50 N | 0 / 0 / 0 of 32 | 1.00 / 0.22 / 0.47 | 0.08 / — / — m | 0.07 / 0.13 / 0.16 m | 4 / 4 / 5° |
| 100 N | 0 / 0 / 0 | 2.19 / 2.47 / 2.22 | 0.12 / 0.16 / 0.18 m | 0.09 / 0.25 / 0.32 m | 8 / 6 / 7° |
| 150 N | 0 / 0 / 0 | 2.03 / 2.41 / 3.38 | 0.04 / 0.27 / 0.18 m | 0.09 / 0.31 / 0.41 m | 11 / 11 / 10° |
| 200 N | 0 / 0 / 0 | 2.00 / 3.69 / 4.41 | 0.06 / 0.26 / 0.21 m | 0.11 / 0.37 / 0.52 m | 14 / 18 / 16° |
| 250 N | 0 / 0 / 0 | 2.47 / 5.09 / 5.75 | 0.12 / 0.23 / 0.18 m | 0.12 / 0.57 / 0.59 m | 16 / 25 / 27° |

- **50 N:** the baseline and CQ never land a step after real air time (—),
  although ξ left the support in 41–50% of rollouts. The push policy lands
  every needed step.
- **No falls:** this pose is easier than the eight-pose set, and none of the
  three checkpoints falls. The baseline's 250 N falls above all start from
  other poses.
- **200 N right, push policy:** it steps within 0.1 s of the push. ξ, fixed
  at that moment, already lies inside the widened support, so no target is set
  and no landing distance is counted.

Per direction for the push run (falls, touchdowns, landing m, slide m):

| Force | backward | forward | left | right |
| --- | --- | --- | --- | --- |
| 50 N | 0/8, 2.0, 0.15, 0.04 | 0/8, 2.0, 0.01, 0.08 | 0/8, 0.0, —, 0.09 | 0/8, 0.0, —, 0.07 |
| 100 N | 0/8, 2.0, 0.02, 0.05 | 0/8, 2.0, 0.01, 0.10 | 0/8, 2.8, 0.11, 0.14 | 0/8, 2.0, 0.33, 0.08 |
| 150 N | 0/8, 2.0, 0.02, 0.07 | 0/8, 2.0, 0.01, 0.09 | 0/8, 2.1, 0.08, 0.12 | 0/8, 2.0, 0.02, 0.09 |
| 200 N | 0/8, 2.0, 0.06, 0.09 | 0/8, 2.0, 0.07, 0.11 | 0/8, 2.0, 0.06, 0.14 | 0/8, 2.0, —, 0.09 |
| 250 N | 0/8, 2.0, 0.12, 0.10 | 0/8, 2.0, 0.14, 0.12 | 0/8, 2.9, 0.16, 0.16 | 0/8, 3.0, 0.03, 0.09 |

The videos for this pose were rendered on a Vast RTX 3090 with EGL: four
processes, one per direction, about 1.5 s per video. Software rendering
(OSMesa) on a 2-core host took 2.5–6 minutes per video. Each render process
reran its direction's rollouts. They matched the metrics run, which was done
on the orb's CPU: counts were identical, and continuous values differed by
less than 0.2 mm.

At 200 N left, the push policy recovers with a crossover step, where the
baseline and CQ lunge sideways.

### Contact-quality tracking check

`gpc-evaluate-contact-quality` over all 7,180 ten-second windows of the
training corpus:

| Checkpoint | Type | Windows | Pass | Quality | Track | Contact | Missed flights |
| --- | --- | --- | --- | --- | --- | --- | --- |
| push | jog/run | 1634 | 0.990 | 0.794 | 0.802 | 0.989 | 36 |
| push | walk | 3330 | 1.000 | 0.841 | 0.841 | 1.000 | 0 |
| push | turn | 390 | 1.000 | 0.869 | 0.872 | 0.997 | 0 |
| push | idle/stand | 275 | 1.000 | 0.881 | 0.881 | 1.000 | 0 |
| push | other | 1551 | 0.987 | 0.848 | 0.859 | 0.986 | 82 |
| push | all | 7180 | 0.995 | 0.835 | 0.839 | 0.994 | 118 |
| base | jog/run | 1634 | 0.978 | 0.789 | 0.802 | 0.982 | 130 |
| base | walk | 3330 | 1.000 | 0.843 | 0.843 | 0.999 | 0 |
| base | turn | 390 | 1.000 | 0.875 | 0.877 | 0.997 | 0 |
| base | idle/stand | 275 | 1.000 | 0.887 | 0.887 | 1.000 | 0 |
| base | other | 1551 | 0.983 | 0.838 | 0.852 | 0.982 | 110 |
| base | all | 7180 | 0.991 | 0.833 | 0.839 | 0.992 | 240 |

Types come from clip names (first match of jog/run, walk, turn, idle/stand; the rest is "other"). The push run tracks as well as the baseline: overall pass 0.995 against 0.991, quality 0.835 against 0.833, and fewer missed visible flights in jogs (36 against 130 events). Training with pushes did not cost clean tracking at this length.

### Push-only ablation (2026-11-19)

A third run isolates the push episodes from the recovery objective:
`push_shaping=false` (commit `3b564bf`, see the spec) with the push run's
overrides, so the same standing starts, held reference, push sampling, share
ramp and force curriculum, but the baseline's rewards and termination.

| | Push-only run `runs/push-only-15h` |
| --- | --- |
| Overrides | `push_share=0.2 push_share_start=0.05 push_share_ramp=3000 push_shaping=false` |
| Checkpoint compared | `policy_0008000.pt`, sha256 `7659e04d…` |
| Code | commit `3b564bf` (recorded `python_source_sha256` `cd517757…` and `uv_lock_sha256` `7181699a…` match it) |
| Wall time to 8,000 | 2.1 h including a 19 min first compile (0.77 s/update), no crashes |
| Hardware | Vast RTX 5090 (California, driver 610.57) |

Dataset, robot, seeds and dependency versions are the push run's. The
curriculum's success signal is survival under the SuperMimic termination
here, and it still reached 250 N by update 2,170 (125 N at 430, 150 N at 730,
200 N at 1,430); push episode success was 0.99–1.00 from then on. The probe
`Graph launch error` did not occur in 8,000 updates. Side rollouts left
training state unchanged in 18 of 18 records. At update 8,000 tracking matched
the other runs (`eval_train/success_rate` 1.00, body position error 0.036 m
in eval and real rollouts), but the push episodes looked different: a step in
30% of them (push run 87%), 0.36 m step distance (0.10 m) and foot-slide speed²
0.41 (0.05).

The same evaluation as above on all four policies; each cell is
push / push-only / baseline / CQ seed 1 (update 20,000). Arms-down pose,
4 directions × 8 headings (±15° jitter) per force:

| Force | Falls /32 | Touchdowns | Landing to target (m) | Foot slide (m) | Peak tilt (°) |
| --- | --- | --- | --- | --- | --- |
| 50 N | 0 / 0 / 0 / 0 | 1.00 / 0.00 / 0.22 / 0.47 | 0.08 / — / — / — | 0.07 / 0.12 / 0.13 / 0.16 | 3.9 / 2.7 / 4.1 / 5.4 |
| 100 N | 0 / 0 / 0 / 0 | 2.19 / 0.88 / 2.47 / 2.22 | 0.12 / — / 0.16 / 0.18 | 0.09 / 0.34 / 0.25 / 0.32 | 8.2 / 5.7 / 6.2 / 7.4 |
| 150 N | 0 / 0 / 0 / 0 | 2.03 / 1.97 / 2.41 / 3.38 | 0.04 / 0.38 / 0.27 / 0.18 | 0.09 / 0.52 / 0.31 / 0.41 | 10.9 / 7.3 / 10.8 / 9.7 |
| 200 N | 0 / 0 / 0 / 0 | 2.00 / 2.28 / 3.69 / 4.41 | 0.06 / 0.31 / 0.26 / 0.21 | 0.11 / 0.47 / 0.37 / 0.52 | 13.6 / 8.1 / 17.9 / 15.7 |
| 250 N | 0 / 0 / 0 / 0 | 2.47 / 2.62 / 5.09 / 5.75 | 0.12 / 0.23 / 0.23 / 0.18 | 0.12 / 0.42 / 0.57 / 0.59 | 16.3 / 9.3 / 24.9 / 27.3 |

Eight standing poses (seed 7), 4 directions:

| Force | Falls /32 | Touchdowns | Landing to target (m) | Foot slide (m) | Peak tilt (°) |
| --- | --- | --- | --- | --- | --- |
| 50 N | 0 / 0 / 0 / 0 | 0.78 / 0.22 / 0.47 / 0.56 | 0.04 / 0.16 / 0.09 / 0.06 | 0.06 / 0.15 / 0.14 / 0.12 | 4.3 / 3.4 / 3.8 / 5.3 |
| 100 N | 0 / 0 / 0 / 0 | 2.16 / 1.16 / 2.44 / 2.38 | 0.11 / 0.20 / 0.19 / 0.18 | 0.08 / 0.34 / 0.28 / 0.30 | 8.2 / 5.6 / 6.1 / 7.7 |
| 150 N | 0 / 0 / 0 / 0 | 2.06 / 2.41 / 3.22 / 3.25 | 0.06 / 0.25 / 0.23 / 0.23 | 0.10 / 0.47 / 0.31 / 0.34 | 10.9 / 7.0 / 10.6 / 10.6 |
| 200 N | 0 / 0 / 0 / 0 | 2.03 / 2.44 / 3.91 / 4.12 | 0.04 / 0.30 / 0.27 / 0.25 | 0.10 / 0.51 / 0.42 / 0.44 | 13.7 / 7.8 / 16.7 / 15.7 |
| 250 N | 0 / 0 / 5 / 1 | 2.25 / 2.69 / 4.81 / 5.42 | 0.08 / 0.25 / 0.25 / 0.23 | 0.12 / 0.50 / 0.54 / 0.57 | 16.6 / 8.7 / 26.6 / 23.9 |

"—" means no rollout both needed a step and landed one. The push, baseline
and CQ cells reproduce the earlier tables exactly.

Push episodes alone remove the baseline's falls at 250 N and cut its
touchdowns at 200–250 N from 3.7–5.1 to 2.3–2.7, and push-only leans least (8.7–9.3° at 250 N). It
gets there by bracing and sliding rather than stepping: at 100–200 N it slides
its feet 0.34–0.52 m, more than the baseline, against 0.08–0.11 m for the
push run, and its steps land 0.16–0.38 m from the capture-point target against
0.04–0.12 m. Placing the step at the capture point and keeping the feet
planted comes from the recovery terms, not from the pushes.

Contact quality, all 7,180 windows:

| Checkpoint | Type | Windows | Pass | Quality | Track | Contact | Missed flights |
| --- | --- | --- | --- | --- | --- | --- | --- |
| push-only | jog/run | 1634 | 0.974 | 0.774 | 0.788 | 0.982 | 124 |
| push-only | walk | 3330 | 1.000 | 0.839 | 0.840 | 1.000 | 0 |
| push-only | turn | 390 | 1.000 | 0.873 | 0.875 | 0.997 | 0 |
| push-only | idle/stand | 275 | 1.000 | 0.883 | 0.883 | 1.000 | 0 |
| push-only | other | 1551 | 0.983 | 0.829 | 0.842 | 0.983 | 100 |
| push-only | all | 7180 | 0.990 | 0.826 | 0.832 | 0.992 | 224 |

Overall pass 0.990 and quality 0.826, against 0.995 / 0.835 for the push
run and 0.991 / 0.833 for the baseline; the drop is in jogs (pass 0.974,
quality 0.774) with as many missed flights as the baseline. One seed each, so
differences of this size may be seed noise.

### Capture-point ablations (2026-11-20)

Two more runs test whether the capture-point target is needed (spec,
"Capture-point ablations"). Both start from the push run's overrides
(`push_share=0.2 push_share_start=0.05 push_share_ramp=3000`):

| | A, no capture point `runs/cp-a-nocapture-15h` | B, slide + touchdown `runs/cp-b-slidetd-15h` |
| --- | --- | --- |
| Extra overrides | `push_step_weight=0 push_capture_weight=0` | as A plus `push_tilt_weight=0 push_settle_weight=0 push_recovery_window=false` |
| Objective | push recipe without step and capture rewards | baseline tracking and termination, foot-slide and touchdown costs, re-anchoring |
| Checkpoint | `policy_0008000.pt`, sha256 `a818565a…` | `policy_0008000.pt`, sha256 `91cc955f…` |
| Curriculum | 250 N at update 2,120 | 250 N at update 2,280 |
| Wall time | 2.3 h, four crash resumes | 2.2 h, four crash resumes |

Shared: commit `8a0fd97` (recorded `python_source_sha256` `4ff97217…` matches
it), dataset revision `940f7173` (prepared manifest `ca44ceb6…`, as before),
seed 1, Vast RTX 5090 (one host, two instances). Side rollouts preserved
training state in 19 of 19 records in each run.

Both runs hit the Warp `Graph launch error` four times, at the same points as
the push run: once in the training environment's `sim.step` before update
1,500, then three times in `probe_tick`'s reset `sim.forward` about 2,000
updates after each resume (resumes at 1,000, 3,125, 5,125). The push-only run,
which never re-anchors and pays no event terms, never hit it. The cause was
replay rotation memory at resume saves, not push shaping (see above).

Push evaluation, each cell push / push-only / A / B / baseline / CQ. The push,
push-only, baseline and CQ cells reproduce the earlier tables exactly.
Arms-down pose, 4 directions × 8 headings:

| Force | Falls /32 | Touchdowns | Landing to target (m) | Foot slide (m) | Peak tilt (°) |
| --- | --- | --- | --- | --- | --- |
| 50 N | 0 / 0 / 0 / 0 / 0 / 0 | 1.00 / 0.00 / 1.50 / 0.72 / 0.22 / 0.47 | 0.08 / — / 0.11 / 0.07 / — / — | 0.07 / 0.12 / 0.07 / 0.06 / 0.13 / 0.16 | 3.9 / 2.7 / 7.3 / 3.5 / 4.1 / 5.4 |
| 100 N | 0 / 0 / 0 / 0 / 0 / 0 | 2.19 / 0.88 / 2.41 / 2.19 / 2.47 / 2.22 | 0.12 / — / 0.08 / 0.14 / 0.16 / 0.18 | 0.09 / 0.34 / 0.10 / 0.07 / 0.25 / 0.32 | 8.2 / 5.7 / 14.5 / 8.2 / 6.2 / 7.4 |
| 150 N | 0 / 0 / 0 / 0 / 0 / 0 | 2.03 / 1.97 / 2.47 / 2.50 / 2.41 / 3.38 | 0.04 / 0.38 / 0.14 / 0.07 / 0.27 / 0.18 | 0.09 / 0.52 / 0.12 / 0.07 / 0.31 / 0.41 | 10.9 / 7.3 / 15.3 / 8.8 / 10.8 / 9.7 |
| 200 N | 0 / 0 / 0 / 0 / 0 / 0 | 2.00 / 2.28 / 3.16 / 2.28 / 3.69 / 4.41 | 0.06 / 0.31 / 0.24 / 0.09 / 0.26 / 0.21 | 0.11 / 0.47 / 0.15 / 0.07 / 0.37 / 0.52 | 13.6 / 8.1 / 14.4 / 9.6 / 17.9 / 15.7 |
| 250 N | 0 / 0 / 0 / 0 / 0 / 0 | 2.47 / 2.62 / 3.22 / 2.00 / 5.09 / 5.75 | 0.12 / 0.23 / 0.31 / 0.16 / 0.23 / 0.18 | 0.12 / 0.42 / 0.19 / 0.12 / 0.57 / 0.59 | 16.3 / 9.3 / 16.0 / 10.0 / 24.9 / 27.3 |

Eight standing poses, 4 directions:

| Force | Falls /32 | Touchdowns | Landing to target (m) | Foot slide (m) | Peak tilt (°) |
| --- | --- | --- | --- | --- | --- |
| 50 N | 0 / 0 / 0 / 0 / 0 / 0 | 0.78 / 0.22 / 1.19 / 0.84 / 0.47 / 0.56 | 0.04 / 0.16 / 0.07 / 0.06 / 0.09 / 0.06 | 0.06 / 0.15 / 0.08 / 0.08 / 0.14 / 0.12 | 4.3 / 3.4 / 6.9 / 4.3 / 3.8 / 5.3 |
| 100 N | 0 / 0 / 0 / 0 / 0 / 0 | 2.16 / 1.16 / 2.31 / 1.97 / 2.44 / 2.38 | 0.11 / 0.20 / 0.11 / 0.12 / 0.19 / 0.18 | 0.08 / 0.34 / 0.12 / 0.08 / 0.28 / 0.30 | 8.2 / 5.6 / 12.3 / 8.1 / 6.1 / 7.7 |
| 150 N | 0 / 0 / 0 / 0 / 0 / 0 | 2.06 / 2.41 / 2.53 / 2.34 / 3.22 / 3.25 | 0.06 / 0.25 / 0.15 / 0.17 / 0.23 / 0.23 | 0.10 / 0.47 / 0.12 / 0.09 / 0.31 / 0.34 | 10.9 / 7.0 / 14.4 / 9.8 / 10.6 / 10.6 |
| 200 N | 0 / 0 / 0 / 0 / 0 / 0 | 2.03 / 2.44 / 2.91 / 2.31 / 3.91 / 4.12 | 0.04 / 0.30 / 0.21 / 0.16 / 0.27 / 0.25 | 0.10 / 0.51 / 0.14 / 0.09 / 0.42 / 0.44 | 13.7 / 7.8 / 14.8 / 10.6 / 16.7 / 15.7 |
| 250 N | 0 / 0 / 0 / 0 / 0 / 0 | 2.25 / 2.69 / 3.19 / 2.53 / 4.81 / 5.42 | 0.08 / 0.25 / 0.26 / 0.21 / 0.25 / 0.23 | 0.12 / 0.50 / 0.17 / 0.12 / 0.54 / 0.57 | 16.6 / 8.7 / 16.5 / 11.1 / 26.6 / 23.9 |

Contact quality, all 7,180 windows (pass / quality / missed flights): A
0.994 / 0.832 / 110, B 0.993 / 0.836 / 124, against push 0.995 / 0.835 / 118,
push-only 0.990 / 0.826 / 224 and baseline 0.991 / 0.833 / 240.

B, which keeps only the foot-slide and touchdown costs (with re-anchoring),
matches the full push recipe on falls, foot slide (0.06–0.12 m) and
touchdowns (2.0–2.5 at 200–250 N), leans less, and tracks as well. Its steps
land 0.07–0.21 m from the capture-point target, between the push run
(0.04–0.12 m) and push-only, though it is never rewarded for the target. A,
which keeps the tilt and settle terms and the recovery-window fade but drops
the step and capture rewards, is worse than B: more touchdowns (2.9–3.2 at
200–250 N), more slide (0.12–0.19 m) and more lean at low force. Without the
step reward the recovery window seems to give A room to stumble; this is a
reading of one seed, not a tested cause. At this budget the capture-point
target is not needed: the two costs plus re-anchoring carry the behaviour.

### World-model accuracy on pushed transitions (2026-11-20)

SuperMimic (Appendix A) omits BeyondMimic's root-velocity pushes because they
"inject state discontinuities that the deterministic world model cannot
capture". Our pushes are a 0.1–0.3 s torso force given to the world model as
an input. A scratch probe (`.amp/in/orb-backup/push/wm_push_probe.py`, not
committed) measured it: for policies A and B, a training environment with
half the resets pushed (50–250 N, training push sampler) ran 2,048 envs for
400 steps in MJLab; every world model then rolled open loop over the recorded
actions for 1, 8 and 32 steps from 80,000 sampled windows per horizon,
balanced over tracking episodes, quiet push-episode steps, windows that
contain push steps and windows that start after the push (recovery). Models:
A's and B's world models (resume states at updates 8,001 and 8,008), each
also with its force input zeroed, and a control world model from a no-push
baseline run (`runs/base-wm-15h`, same seed and commit, 8,000 updates; its
dataset conversion differs from the others at the bit level, manifest
`cfc9648b…`).

Mean pelvis position error after 32 steps (0.64 s), each model on its own
policy's rollouts; the true pelvis travel over the window is in brackets:

| Window | A model | A model, force zeroed | B model | B model, force zeroed | No-push model |
| --- | --- | --- | --- | --- | --- |
| Tracking episodes | 0.015 m (0.24) | 0.015 m | 0.019 m (0.24) | 0.019 m | 0.019 m |
| Starts at push onset, 200–250 N | 0.058 m (0.67) | 0.93 m | 0.057 m (0.62) | 0.81 m | 0.94 / 0.80 m |
| Contains push steps, all forces | 0.030 m (0.31) | 0.32 m | 0.026 m (0.27) | 0.28 m | 0.32 / 0.28 m |
| Recovery after the push, 200–250 N | 0.034 m (0.24) | 0.034 m | 0.027 m (0.19) | 0.027 m | 0.066 / 0.043 m |

At 8 steps from push onset (200–250 N) the error is 3 mm against about
0.10 m of travel; without the force it is 9 cm, all of the push. With the
force input, the model predicts a push to within about 10% of the travel over
the 32-step imagination horizon, about four times its tracking-episode error
in metres; without it, the model misses the push entirely and its error exceeds
the motion. After the push ends, every model, including the no-push control,
predicts the recovery well (0.03–0.07 m over 32 steps), so state after a
push is not out of distribution; the hard part is the force itself, which the
input supplies. Pelvis velocity error at 32 steps from onset is 0.30–0.34 m/s at
200–250 N against 0.07–0.09 m/s in tracking. Full tables: `wm_probe.json` in the evidence.

### Limitations

- One seed, 8,000 updates, a single 20% share and one weight set; the weights
  are calibrated by replay, not tuned.
- Pushes are only tested from standing on flat ground at nominal physics.
  The training pushes randomize onset and duration; the evaluation fixes them.
- Pushes during motion tracking and external-force estimation are not
  addressed.
- Export parity was checked at update 1,000 (zero difference); the published
  Miniverse checkpoints were not opened in the served view and no RRD
  recording was saved for this test.
