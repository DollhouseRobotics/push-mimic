# Stage 1 implementation record

This file records how `src/gpc_mjlab` implements the Stage 1 contract in
[gpc-mjlab-stage1-spec.md](gpc-mjlab-stage1-spec.md), the engineering choices
made where the papers and the specification are silent, and the validation
evidence. Values the spec selects (paper settings and accepted decisions) are
not repeated here except where an implementation detail depends on them.
Engineering choices are ours: they are not SuperMimic, Robo-GPC or BeyondMimic
paper values.

## Accepted CQ cutover

The owner selected CQ on 2026-11-19. Stage 1 now trains this recipe directly;
there is no campaign registry or selector for the rejected recipes. The
[specification](gpc-mjlab-stage1-spec.md#optimizers-and-learning-rate-schedule)
owns its settings. The world model stays 3 x 2048, with ten model batches and
4096 imagined rollouts per update. CQ adds the spaced reference window,
pelvis-anchored scaled reward, imagination-only contact bonus, Muon/Adam
split, temporary actor LR multiplier, policy EMA and recent/probe reset focus.
It retains FSQ without a decoder reference skip and retains actuator randomization.

Native policy checkpoints keep live and EMA weights. Native resume keeps both,
Muon/Adam states, replay, sampler focus statistics, probe RNG and LR-decay state.
Exports, standalone evaluations and downstream frozen teachers select EMA when
present, with live-only compatibility for older inference checkpoints. Export
and contact-quality evaluation use the saved reference offsets, not an
assumed consecutive +1..+10-frame window. Old learned-pose/failure world
models and Adam-only training states cannot resume CQ.

The owner-disabled Miniverse path remains available with `--no-miniverse` and
persists in `offline.json`. It creates no SDK run, source bundle or published
checkpoint. Otherwise the newer SDK 0.9 local run-directory integration on
main is retained. No retired cloud-run API or metrics-source scaffold remains.

### CQ cutover validation, 2026-11-19

Executed on the CPU-only orb, two CPU threads, PyTorch 2.15.0+cpu,
MJLab `dcdf6ce519abfd2ea45e9503ae6fb650b75bb869`, miniverse-sdk 0.9.0,
and canonical robot asset `3e5fc3bd29858213626cdf7711803aab8a09611d`.
The code is the CQ cutover diff on main `971b5e4`; scratch commands and
reports are retained under `.amp/in/orb-backup/cq-cutover/`, not committed.
No GPU rental, full training run or Miniverse run/publication was started.

Commands executed from the repository root:

```sh
PYTHONPATH=src .venv/bin/python .amp/in/orb-backup/cq-cutover/validate.py native
PYTHONPATH=src .venv/bin/python .amp/in/orb-backup/cq-cutover/validate.py training
uvx ruff check src --output-format concise
uvx ruff format --check src
git diff HEAD --check
```

- Native control used final CQ seed-1 checkpoint at update 20,000,
  SHA256 `2c189028cd4a09ce6e68938a78169822f44478004bb815d84a941c4abb740466`.
  Recipe defaults matched the checkpoint. All 175 native MuJoCo transitions
  over `crawl_000` and `getup_022_supine` were bit-identical to the saved
  campaign rollout implementation with matched references and weights.
- Local export parity had maximum action error 2.81e-6, with exact FSQ codes,
  reference samples and observation history. Fifty closed-loop transitions
  had maximum native/exported action difference 2.27e-6.
- A bounded, seed-20261119 MJLab run used two environments and those two real
  reference clips. It retained CQ network widths, optimizers and reward,
  with 32 fill steps, one model batch of four, four imagined rollouts of
  horizon three, one critic minibatch/epoch and eight-step evaluations.
  One optimization update changed policy weights, advanced EMA once and
  emitted only finite metrics. Eight-step evaluation model position error
  decreased from 0.2877 m to 0.2544 m. This single update is a runtime check,
  not evidence of converged tracking quality.
- Evaluation preserved training fingerprints. A separate EMA probe also
  left continuing episodes at their nonzero progress of 37 steps unchanged.
  Native save/load preserved EMA, learned sampler statistics and probe RNG;
  reset sampling RNG intentionally advanced on resume's fresh episodes.
  Fine-tune initialization loaded Muon/Adam moments. Actor/base LR ratios
  at the start, trigger, midpoint and end were 4, 4, 2.5 and 1.
- The bounded run finished in 62.5 seconds with local JSONL metrics and
  native checkpoints, no Miniverse run or bundle. MuJoCo emitted expected
  20-iteration line-search-limit warnings. Lint, format and diff checks passed.

The completed campaign's broader quality evidence is in the
[contact/flight evaluation report](https://ampcode.com/artifacts/stage-1-contact-flight-evaluation-d878df13-5041-4abc-8a72-6b24c272417c).
This cutover has not repeated GPU compilation/CUDA-graph validation, full-batch
training, Miniverse publication or end-to-end Stage 1.5/Stage 2 training.

## Package map

| Module | Responsibility |
| --- | --- |
| `asset_zoo/robots/dollhouse_g1/dollhouse_g1_constants.py` | Pinned canonical asset, joint/action order, BeyondMimic actuation, default pose, tracked bodies, foot contact |
| `tasks/tracking/tracking_env_cfg.py`, `config/dollhouse_g1/` | MJLab environment composition and task registration |
| `tasks/tracking/mdp/kinematics.py` | Differentiable FK and link-origin velocities over the 67-scalar state |
| `tasks/tracking/mdp/{observations,rewards,commands,events,motion_library}.py` | Actor/encoder/critic features, reward and failure, motion clock and return sampler, physical randomization, reference library |
| `rl/{networks,replay,state_increments}.py` | FSQ tracker, world model, critic, replay and local increments |
| `tasks/tracking/rl/stage1*.py`, `real_env.py` | Trainer, real collection, evaluation, run lifecycle |
| `tasks/tracking/rl/export.py`, `miniverse_policy.py`, `telemetry.py` | ONNX inference graph, Miniverse bundle/controller, metrics and checkpoint publication |
| `scripts/{prepare_motions,train_stage1,evaluate_stage1}.py` | Thin CLIs |

MJLab owns the scene, MuJoCo Warp simulation, actuators, action application,
reset-mode randomization and the motion-command term. The environment declares
no MJLab reward, observation or termination terms and disables auto-reset: the
trainer evaluates the stateless `mdp` functions on the clean generalized state
after each step. Simulator collection and imagination therefore share one
implementation and one reward scale (MJLab's dt reward scaling is disabled).

As of 2026-11-17, friction and torso COM are sampled once per world at
construction and retained through resets. Calibration bias, added torso mass,
motor strength, PD gain and armature still resample per episode. This shared
environment behavior also applies to later stages; ranges and context width
are unchanged. New simulator instances on resume get fresh startup draws.

## Data

| Item | Value |
| --- | --- |
| Corpus | `dollhouserobotics/bones-seed-50hrs-dollhouse-g1` (private) |
| Pinned revision | `7dae6da0c589375dd9e5d8d1a1c4bdc132333d8c` (HEAD when resolved); not the older `60927454` |
| Content | 24,155 clips (12,155 locomotion, 7,381 upper body, 4,619 turns; includes `_M` mirrors), 46.12 h at 30 Hz, shards `chunk_00..03.pt`; every file verified against `SHA256SUMS` by `gpc-prepare-motions` |
| Joint layout | `dps` is in canonical MJCF tree order (head pan/tilt after the waist); converted to canonical action order (neck last) by name |
| Root | `gts[:, 0]` is the pelvis origin, `grs` is XYZW; stored as WXYZ. FK from root and joints reproduces the stored body positions to 2.4e-7 m |
| Velocities | Stored body velocities do not equal link-origin velocities (errors up to several m/s or rad/s), so all velocities are re-derived from the resampled generalized coordinates |
| Resampling | 30 Hz to the 50 Hz policy rate: lerp for position/joints, slerp for orientation; central differences for linear/joint velocities and body-frame quaternion-log differences for angular velocity |
| Filtering | None: every manifest clip is retained (`excludedClips` is empty) |
| Split | Source-motion-disjoint: a clip and its `_M` mirror share a group; `sha256(group)[:8] mod 100 < 5` is validation. The converter fails if a group appears in both splits |

The prepared manifest written next to the converted arrays records the
revision, per-file checksums, layout, split rule, clip/hour totals per split
and the checksums of the converted arrays. Its exact values for the validation
run are recorded in the validation section below and on the Miniverse run.

## Robot and actuation

The canonical `g1_body25_head2` MJCF (`DollhouseRobotics/robots@3e5fc3b`,
sha256 `f90cf185…a863`) is loaded from the pinned `dollhouse-robots` package
and verified by hash. Its 27 placeholder actuators are replaced by one MJLab
position actuator per joint in canonical action order, with the BeyondMimic
nominal stiffness/damping/effort/armature formulas and action scales; the neck
uses the specification's provisional values.

Passive dynamics reconciliation: canonical joint damping (0.05) and friction
loss (0.2) are retained in both training and deployment; joint armature is
replaced by the BeyondMimic motor-group value. Collision geoms keep their
canonical shapes and contact bits; non-foot collision geoms use condim 1 and
foot capsules condim 3 with priority 1 (MJLab G1 convention), nominal friction
0.6 (randomized during training).

Foot contact: the foot capsules use MuJoCo's default critically damped
`solref` (time constant 0.02 s, damping ratio 1), applied to the robot/ground
pair through their higher priority. Runs before 2026-11-05 17:xx UTC used a
restitution-0.5 mapping (damping ratio 0.2764), which the spec now rejects
because it made standing feet slide.

Solver: dt 0.005 s, decimation 4 (50 Hz policy), implicitfast integrator,
pyramidal cone, 10 solver and 20 line-search iterations (MJLab tracking
defaults); per-world contact and constraint budgets of 64 and 512. Iteration
limit warnings are expected at these budgets; constraint overflow is logged
(`sim/max_nefc`, `sim/nefc_overflow_fraction`).

## Engineering choices

### Representation and features

- State: pelvis position (env-local), WXYZ quaternion, world link-origin
  linear velocity, body-frame angular velocity (the MuJoCo free-joint qvel),
  27 joint positions and velocities in action order (67). Body states for
  rewards come from differentiable FK; verified against MuJoCo to 1e-8 m in
  pose, 6e-6 in linear and 2e-7 in angular velocity.
- MJLab position actuators have no internal dynamic state, so generalized
  coordinates plus realized context are treated as Markov.
- Encoder window: torso features from one alignment transform frozen across
  offsets 0, 5, ..., 45 frames, expressed relative to the actual torso in robot-yaw axes;
  orientation as the first two rotation-matrix columns. Yaw extraction uses
  the projected body x axis (no `atan2`), so the same function exports to ONNX.
- Jitter and standing diagnostics (`mdp/jitter.py`, `rl/standing.py`):
  - `eval_{val,train}/target_rate_*` come from the evaluation rollouts' executed
    actions times `action_scale`, so the rollout itself is unchanged.
  - The `standing_{clean,noisy}/*` check runs at every policy checkpoint on the
    exported embodiment. Its poses are fixed per run in `standing_poses.json`.
    Its noise comes from a local generator, so the training RNG is untouched.
  - `gpc-evaluate-stage1 --standing --checkpoint FILE` runs the same check on
    CPU for any saved tracker.
  - The bundle controller adds `target_rate_rms_rad_s` and
    `target_rate_fast_rms_rad_s` to its step metrics. It uses the same filter
    coefficients, injected as `HIGHPASS`.
  - `..._fast_max_joint_index` indexes `G1.ACTION_JOINT_NAMES`.
- Actor observation (87 scalars): sensed joint position (true + calibration
  bias) minus default pose, joint velocity, pelvis gyro, projected gravity,
  previous executed normalized action. There is no base linear velocity, so
  the policy needs no state estimation (spec, Observations, 2026-11-16).
  Uniform noise per spec is drawn outside the model. Runs from 2026-11-05
  until that change, including the full runs below, used a 90-scalar frame
  with pelvis-frame base linear velocity after joint velocity; their
  checkpoints do not load in the current code.
- Action: the decoder output is clipped to ±5 normalized units in collection,
  imagination and deployment alike, purely as a numerical guard
  (`real/action_clip_fraction` and `actor/action_clip_fraction` are logged).
- Critic input: local state (pelvis height, gravity in pelvis frame, linear
  velocity in pelvis frame, gyro, joints), normalized context, previous action,
  the 690 encoder features, original-global torso anchor errors (6) and the
  remaining clip frames saturated at 500 and scaled to [0, 1].

### Networks and normalization

- Hidden activations: ELU for encoder, decoder and critic; SiLU with LayerNorm
  for the 3x2048 dynamics MLP. PyTorch default initialization; decoder output
  layer scaled by 0.01 so the initial policy commands the default pose.
- FSQ: `round(3 tanh(e))`, straight-through, decoder input codes/3, as the spec
  selects. Rounding is half-to-even built from Floor/compare operations,
  bit-identical to `torch.round` (checked on 10^7 values), because the
  Miniverse ONNX runtime allowlist rejects `Round`.
- Fixed input normalizers (mean/std, std floor 1e-2) fitted once on the 64-step
  initial replay fill for encoder features, decoder history (previous-action
  channels left unscaled), dynamics inputs, velocity deltas and full-state
  errors (std floor 1e-4), and critic features (context and previous-action left
  unscaled). They are part of the checkpoint and the exported graph.
- Critic output is scaled by 100 times reward_scale, 2 for CQ.
- Adam epsilons 1e-8, no weight decay, world-model and critic betas
  (0.9, 0.999) (PyTorch defaults); actor betas (0.9, 0.95) per spec.
- Muon handles hidden linear matrices of the actor/world MLPs; Adam handles
  their first/last matrices, biases and normalization parameters. The critic
  remains Adam. The implementation is attributed to pinned BlinkMimic source
  in `rl/optim.py`, including its MIT notice.

### World model

- As of 2026-11-17, dynamics predicts 33 velocity deltas in the current pelvis
  frame: linear (3), angular (3), and joint (27). Root and joint poses integrate
  analytically with current velocity plus 0.625 times the delta at dt=0.02 s,
  matching official SuperMimic's four-substep coefficient. Angular velocity
  is transported into the next pelvis frame. There are no learned pose deltas.
- Loss: per-step mean squared 66-channel pose/velocity error between predicted
  and true next state, normalized by full-state temporal-change std from the
  initial fill, summed over the 8-step autoregressive window. Velocity-output
  normalization is separate. This preserves our loss scaling, not upstream's
  Bryson scaling. Rewards, observations and termination have no learned losses.
- Analytic termination follows BlinkMimic: height/tilt survival sigmoids with
  thresholds 0.25 m / 0.8 and widths 0.02 m / 0.04, multiplied together. The
  learned failure head and BCE loss are removed. Hard real-failure rules stay
  unchanged. Old world-model/optimizer checkpoints cannot resume this model;
  the tracker inference contract is unchanged. Stage 1.5 consumes this shared
  model and now requires a newly trained compatible Stage 1 checkpoint.

#### Baseline runtime validation (2026-11-17)

Executed on the CPU-only Linux orb, two CPU threads, PyTorch 2.15.0+cpu,
MuJoCo Warp 1.19.0 and locked MJLab/robot revisions. Base code is
`00856e975d86fb671887c82be9c0badb25d92ce2`; the source patch SHA256 is
`143596c29c5e11eb87adac39ba56c73b6c8b6f8a0381bfcf6ab003787e8abdbb`.
Command: `.venv/bin/python .amp/in/orb-backup/validate_stage1_baseline.py`.
The scratch probe is not committed as a unit test.

- Actual MJLab environments, four worlds, seed 173, dt=0.005 and decimation=4:
  reproduced friction/COM changes on the old reset implementation, then checked
  fixed per-world values across full, partial and empty resets after the change.
  Bias/mass/strength/gain/armature still resampled. Nominal and always-shod
  variants passed; simulator friction/COM/bias matched the context throughout.
- Analytic integration matched an independent SciPy world-frame rotation
  calculation on 128 asymmetric poses/twists to 2.7e-15 maximum absolute error.
  Velocity-delta round trips and gradients, including zero rotation, passed.
- Height/tilt sigmoid boundary probes gave approximately 0.269, 0.500 and
  0.731 across the height boundary, and 0.269/0.731 around the tilt boundary;
  all gradients were finite.
- Collected 32 real simulator transitions and passed them through the actual
  eight-step model rollout. Model loss and gradients were finite. The actual
  imagined actor step produced four 27-action vectors with finite actor
  gradients through analytic integration/termination. Native world-model
  state round-tripped bit-exactly. No optimizer updates were run.
- `uvx ruff check` and `uvx ruff format --check` passed for all six changed
  Python files. Stage 1 and Stage 1.5 import successfully.

These checks validate runtime paths, not learning quality. No motion corpus
was trained on, no paid hardware was provisioned and no training run was
created. GPU training, CUDA capture, full trainer resume, export and actual
published-checkpoint rollouts remain unverified for this new baseline. Earlier
GPU timings below predate these model changes and are estimates' inputs only.

### Imagination, critic and loop

- Imagined episodes stop at clip completion: the step that reaches the final
  clip frame has termination weight 1 and later steps are masked out of the
  critic loss. Artificial 10 s timeouts are not modeled; imagination continues
  while the clip lasts. Survival uses the analytic failure probability.
- The actor loss is the negative mean imagined return divided by the horizon.
  Gradient flows through the frozen world model, the analytic reward, the
  sensor-noise-corrupted observation history and the FSQ straight-through
  estimator into both encoder and decoder.
- Critic targets: SM Eq. 3 lambda returns from the critic before fitting,
  fixed during 5 epochs of 4 shuffled minibatches over the 32x4096 imagined
  states.
- UTD 0.4 is implemented as alternating 2 and 3 collected vector steps per
  iteration (exactly 2.5 on average), an operational interpretation as the
  spec notes. All batch sizes are per GPU; this implementation is single-GPU.
- Return sampler (unpublished details): estimate of a bin is the EMA (rate
  0.25) of normalized discounted returns of episodes that started in it,
  normalized by the maximum discounted return over that episode's available
  horizon (10 s or remaining clip); unvisited bins start at 0 (hardest);
  start frames uniform within a bin; historical component accumulates the
  current-difficulty probabilities each iteration.
- Replay: per-env segment ids change at every reset and at every collection
  gap, so model windows and reconstructed imagination histories never cross a
  boundary. Imagination starts sample any stored state whose segment has at
  least one step; earlier history is reconstructed from the same segment with
  reset padding.
- The imagined policy step (encoder features, FSQ tracker, dynamics, reward,
  failure head, observation and critic features) is fused with
  `torch.compile`. On the RTX 5090 at the specification batch (4096 x 32) it
  takes 0.44 s per actor update instead of 7.06 s eager; actor gradients
  match eager to 1.0e-7 relative error and rewards to 3e-6. Compilation costs
  about 9 minutes once per process.
- Learning rate: cosine from 2e-4 to 6e-6 over 250,000 iterations, then
  constant, applied to all three optimizers.

### Throughput (2026-11-07)

These changes follow the systems lessons of BlinkMimic (`d264658`),
InstantTrack v1.4 (`b9512a9`) and XMimic (`571715f`). They keep every
specification setting: network widths, batch sizes, model batches, UTD,
learning rates and losses are unchanged.

- Each model batch and each actor-plus-critic update is captured once as a
  CUDA graph (`GraphedUpdate`) and replayed, including replay sampling,
  forward, backward, clipping and the Adam step. Adam is fused and
  capturable, with the scheduled learning rate held in a device tensor.
  Three eager warm-up calls run first; they compile the kernels.
- Replay sampling reads only device-side bounds (`Replay.count_t`). Model
  windows come from `sample_windows_fixed`: it draws 2B + 64 uniform
  candidates and keeps the first B that stay inside one segment, using a
  stable sort. Windows that fail the check get zero loss weight; in practice
  `model/valid_window_fraction` is 1.
- The 8-step model rollout is compiled together with the imagined step.
- The two large MLPs, the decoder and the dynamics model, run under bf16
  autocast inside the training updates. Everything else stays FP32:
  - the encoder and FSQ, so training assigns the same codes as the FP32
    deployment graph;
  - the critic, whose x100 value scale bf16 would quantize, and the failure
    head;
  - kinematics, rewards, state composition, losses and optimizer state;
  - collection, evaluation, export and deployment.

  `bf16=false` restores FP32.
- Training and evaluation environments replay their encoder features,
  rewards and reset-time `set_const` from CUDA graphs, which give bitwise
  equal results (`RealEnv(cuda_graphs=True)`, introduced for Stage 2).
- Metrics stay on the device until the log interval; `pop_stats` reads them
  back in one transfer. Phase timings synchronize only on the first iteration
  of each log interval. `throughput/iterations_per_s` is measured over the
  whole interval.
- Policy-checkpoint export, ONNX parity, the native closed loop and the
  standing check run in `export_workers` background CPU processes, and
  training continues meanwhile. Their metrics are logged at the checkpoint's
  own step when the export finishes; publication is unchanged.
- An evaluation now costs 10.4 s and the resumable save 8.3 s for its 5.6 GB
  replay. Evaluation therefore runs every 500 iterations (was 250) and the
  resumable state is saved every 1000 (was 250).
- Creating `<run-dir>/STOP` ends a run gracefully. It finishes the current
  iteration, then runs the final evaluation, policy checkpoint and resumable
  save, waits for exports and publication, and exits. Remove the file before
  resuming.

Measured on Vast 59543420 (one RTX 5090, EPYC 7542, 16 vCPU) on the
four-dataset corpus with `Stage1Cfg` defaults. Each figure is the mean of 20
iterations after warm-up and graph capture; scratch probes, not committed:

| Phase | Before (a299be8) | After |
| --- | --- | --- |
| Iteration | 2.45 s | 0.336 s (7.3x) |
| Collection, 2.5 vector steps | 0.43 s | 0.11 s |
| World model, 10 batches | 1.47 s | 0.078 s |
| Actor and critic | 0.66 s | 0.15 s |
| Evaluation (512 clips, 500 steps) | 59.3 s | 10.4 s |
| Initial 64-step fill | 18.8 s | 4.0 s |
| Peak GPU memory | 20.9 GB | 16.2 GB |

The old code ran at 1.06 s per iteration on the full-run host and 2.05 s on
the validation host. That variation shows it was bound by host-side launches.
After the change the updates are compute-bound at the specification widths.
A collection step costs 43 ms: 9 ms of physics, 17 ms of reset (8.6 ms of
it MuJoCo Warp `set_const` over all worlds) and the rest bookkeeping.

The remaining speed of BlinkMimic, InstantTrack and XMimic comes from
algorithm and size changes, which this implementation does not adopt:
- a 3 x 1024 world model;
- 5 model batches and learning rate 4e-4;
- an imagined batch of 2048 with a 4x policy learning rate;
- Muon, a policy EMA, mirror augmentation, failure-focused and
  evaluation-guided resets, and a contact reward;
- collection and model updates overlapped on side streams, with
  one-iteration-stale policies.

All of these were tuned on 40 LAFAN1 clips (2.45 h), not on this corpus.

### Evaluation, preservation and resume

- Evaluation uses a separate MJLab environment (training physics
  randomization and sensor noise, no reset perturbation, no action noise),
  starting every selected clip at frame 0 for up to 10 s. It forks the global
  RNG. The training environment, its episodes, clocks, histories, counters,
  randomized model fields and the sampler are never touched; a digest of all of
  them is compared before and after every evaluation and logged as
  `eval/training_state_preserved`.
- Evaluation clips: a deterministic half/half selection of validation and
  training clips longer than 1 s. Held-out world-model errors (1, 8 and 32
  steps) are measured on the evaluation rollouts, which never enter replay.
- Native resumable state (`resume.pt`) holds networks, normalizers, optimizers,
  sampler, replay and RNG. On resume, live simulator episodes are restarted
  with fresh segment ids; the replay sequence is broken across the gap.

### Export and Miniverse

- The ONNX graph contains the training functions themselves: torso FK,
  encoder features over a padded reference bank of the switcher clips, FSQ,
  decoder, history update with reset padding and the action-to-target map.
  The controller (`miniverse_policy.py`) only reads native MuJoCo state, keeps
  the 9 past observations and executed previous action, and counts frames.
- Deployment differences: nominal physics, no sensor noise, no calibration
  bias, no episode timeout or failure reset; motion clips play once and hold
  the final pose.
- The embodiment is the canonical MJCF edited only where training differs
  (solver options, armature, actuator gains/limits with unclipped targets,
  foot contact, condim). The builder asserts that every compiled geometry,
  contact, inertia, joint and actuator array equals MJLab's training entity.
- Each policy checkpoint is checked for native/ONNX Runtime parity (32 random
  inputs) and in a native-MuJoCo closed loop that runs the bundle's own
  `policy.py` and ONNX model for every switcher clip while recomputing the
  action with the training code; both are recorded in
  `exports/iter_*.json` and as `export/*` metrics.

## Validation plan (recorded before launch)

This is a finite validation of the Stage 1 implementation, not the 320,000
iteration training run.

| Item | Value |
| --- | --- |
| Host | One new Vast.ai RTX 5090 instance 59173213 from offer 52827180 (Nevada), billed at $0.7407/h including 200 GB disk (offer listed at $0.6685/h before storage) |
| Initial budget | 40 rental hours or $30, whichever comes first; extended only with a recorded reason |
| Disposition | Destroy the instance when the gates pass or a blocker makes more spending unproductive; durable evidence is kept on Miniverse and in the orb |
| Configuration | `Stage1Cfg` defaults (4096 envs, 64-step fill, specification batch sizes), seed 1, eval seed 12345; only `--iterations` set |
| Corpus | Full pinned 50-hour corpus prepared on the host by `gpc-prepare-motions` |

Commands (on the host, repository at the launch commit):

```bash
uv sync --extra cu130
uv run gpc-prepare-motions --source data/bones-seed-50h --output data/motions
uv run gpc-train-stage1 --motions data/motions --run-dir runs/stage1-val-5090 --iterations 20000
uv run gpc-evaluate-stage1 --motions data/motions --run-dir runs/stage1-val-5090 \
  --report runs/stage1-val-5090/preservation_report.json
uv run gpc-check-miniverse BUNDLE@REVISION --motions 6 --report runs/stage1-val-5090/check.json
```

Acceptance gates, measured on the validation run unless stated:

1. Mechanics: exactly 64 collection-only vector steps before the first update;
   no non-finite loss; resume from `resume.pt` continues the same Miniverse
   run and iteration count.
2. Telemetry: metrics flushed during training with no gap above 30 s and no
   unrecovered flush failure.
3. Checkpoints: every saved policy checkpoint has a ready Miniverse revision;
   native/ONNX parity at most 1e-4 on joint targets with zero FSQ code
   mismatches; the closed-loop exported action differs from the training-code
   action by at most 1e-4.
4. Preservation: `eval/training_state_preserved = 1` at every evaluation and
   the standalone `gpc-evaluate-stage1` report shows equal fingerprints and
   per-env episode state with nonzero progress; episode-length metrics show
   no drop to zero around evaluations.
5. World model: final held-out pelvis position error at most 0.03 m at 1 step
   and 0.10 m at 8 steps, each at least 50% below the first evaluation after
   the initial fill.
6. Real tracking: held-out validation-clip normalized return at least 0.25
   above iteration 0 and validation success (no physical failure within the
   evaluation window) of at least 50%; mean training episode length at least
   twice its initial value.
7. FSQ and actuators: encoder gradient norm above zero throughout; at least 3
   of 7 levels used per scalar on average; tanh saturation below 50%; mean
   actuator saturation below 20%.
8. Published checkpoint: `gpc-check-miniverse` passes on the final checkpoint
   revision and its switcher references survive longer than the untrained
   baseline (about 1 s).

## Validation results

This run predates base linear velocity in the observation. Its checkpoints
use the 87-scalar frame and do not load in the current code.

The validation run stopped at iteration 2000, once every gate passed. That
is 5,189 vector steps, about 21 M real environment steps, at 2.05 s per
iteration and 26.6 k environment steps/s on one RTX 5090. It used 2.54
rental hours at $0.7407/h, about $1.88 of the $30 budget. Instance 59173213 was
then destroyed.

| Item | Value |
| --- | --- |
| Miniverse run | [trn_24fe8390c5494dad81b9cb2b60bbfe3c](https://miniverse.bot/training/trn_24fe8390c5494dad81b9cb2b60bbfe3c), private, organization `org_c31f7a5821b2428f9c242705f8962699`, status completed |
| Source bundle | `gpc-mjlab-stage1-stage1-val-5090@brv_d3c143183a5a498f9c1d307bcd4be566` |
| Checkpoint 1000 | `tck_f023ee30c599438f9aaf902479c6e576`, `training-trn_24fe8390c5494dad81b9cb2b60bbfe3c@brv_cb913ee17540464faac08a1ef62c448c`, ready |
| Checkpoint 2000 | `tck_c6118ebb4eef4182bb720dbe5f31217d`, `training-trn_24fe8390c5494dad81b9cb2b60bbfe3c@brv_d9ec4bc33ad8428384123206a1b67f44`, ready; ONNX sha256 `12ba6f06…a15088a4` |
| Code | Launched at 3e9d513 (recorded in run provenance). Resumed at iteration 1500 on host branch `val-5090` f78d80e = 3e9d513 + cherry-picks of 1cb90ed (closed-loop check floor) and af1e875 (CUDA resume RNG); see `restarts.log` |
| Dependencies | mjlab 1.6.0, mujoco/mujoco-warp 3.16.0, torch 2.14.1+cu130, miniverse-sdk 0.7.1, onnxruntime 1.31.1; `uv.lock` sha256 `7a4edee4…` |
| Data and robot | Corpus revision 7dae6da0 (22,965 train / 1,190 validation clips), `g1_body25_head2` at robots 3e5fc3bd, MJCF sha256 `f90cf185…` |
| Seeds | train 1, eval 12345 |

Measured gates. Initial values are from iteration 0, after the 64-step fill:

1. Mechanics: `progress/vector_steps = 64` at the first update and no
   non-finite metric anywhere. The first CUDA resume failed: `torch.load`
   moved the RNG ByteTensors to the GPU. After af1e875 the run resumed with
   `[resume] iteration 1500, replay 3814` and kept the same Miniverse run.
2. Telemetry: a background flush ran every 20 s (53 flushes in 24 min after
   resume) with zero flush failures. Metric lines are about 20 s apart. Gaps
   of 49–66 s occur only at evaluation and checkpoint iterations. Those gaps
   are between metric lines; the flush thread ran through them.
3. Checkpoints: both are ready. Checkpoint 2000 parity: largest target
   difference 1.4e-6, largest action difference 3.8e-6, zero FSQ code
   mismatches. Closed loop: all 6 switcher clips tracked to clip end, with
   the exported action within 2.6e-6 of the training code.
4. Preservation: `eval/training_state_preserved = 1` at all 9 evaluations
   (iterations 0–2000). The `gpc-evaluate-stage1` report at iteration 2000
   shows fingerprints equal and episodes equal, with 99.6% of envs at
   nonzero progress. Training episode length was 4.02/4.25/4.23 s at
   iterations 1240/1250/1260 and 4.29/4.24/3.99 s at 1990/2000/2010, with
   no drop around evaluations. The dip to 0.19 s at 1510 is the deliberate
   live-episode restart on resume.
5. World model, held-out pelvis position error: 1 step 0.0125 → 0.00073 m
   (−94%), 8 steps 0.093 → 0.0033 m (−96%), 32 steps 0.026 m. Reward
   absolute error at 8 steps: 0.033.
6. Real tracking:
   - Validation normalized return: 0.083 → 0.685 (+0.60).
   - Validation success: 0 → 100%; validation episode length 0.74 → 5.30 s.
   - Training-clip evaluation success: 99.6%.
   - Training episode length: 0.55 → 4.24 s (7.7×).
   - Failure share of finished episodes: 0.80 → 0.021.
7. FSQ and actuators:
   - Encoder gradient norm stayed between 1.5e-4 and 0.47, always nonzero.
   - Levels used: 7.0 of 7 at the end (minimum 2.4 early in training).
   - Unique code fraction 0.994; tanh saturation at most 0.487 (0.038 at
     the end).
   - Actuator saturation at most 0.0016; action clip fraction 7e-5.
8. Published checkpoint: `gpc-check-miniverse` on checkpoint 2000 passed in
   one attempt. All 6 references ran 3 s with no fall, minimum pelvis
   height 0.73–0.78 m, against an untrained-policy survival of about 1 s.

Observed limitation, not a gate: a scratch standing probe ran checkpoints
1000 and 2000 in native MuJoCo on the exported embodiment, with a ground
plane and no noise. Each run held one quiet pose from five validation clips
for 10 s, measured after a 1 s settle.

- Checkpoint 2000: none of the five poses fell. Joint error 0.09–0.11 rad
  (0.38 rad on one pose). Action RMS 0.88–1.10. Step-to-step action change
  RMS 0.027–0.069, compared with about 0.215 on training motions.
- Drift: the robot shuffles instead of standing still. The pelvis drifts
  0.43–0.60 m and the feet move up to 0.49–0.78 m. At checkpoint 1000 the
  feet moved 0.17–0.28 m.
- Jitter: on two poses the remaining action variation is small (temporal
  std about 0.03) but mostly above 5 Hz.

Static references are rare in the corpus, and Stage 1 tracking is anchor
relative, so position drift is penalized only through the anchor terms. The
full run and later stages should check standing in place explicitly.

Evidence (outside Git):
- In the orb at `runs/stage1-val-5090-evidence/`: metrics, checkpoint
  ledger, preservation files and report, Miniverse check, exports, native
  policy checkpoints, iteration-2000 `resume.pt`, standing probe outputs,
  GPU log and the training log with solver warnings filtered out.
- On Miniverse: the durable metric spool and both checkpoints.

## Base linear velocity observation: runtime checks

These checks exercise the mechanics of the 90-scalar frame. They do not
measure learning quality or standing drift. They ran in a CPU orb (2 vCPU,
torch 2.15.0+cpu, `compile=false`) on a scratch 117-clip subset. The subset
is every 40th shard-3 record of corpus revision 7dae6da0, prepared by
`gpc-prepare-motions` (115 train / 2 validation clips; qpos sha256
`a168407f…`).

| Check | Result |
| --- | --- |
| Observation values | Over 200 random native-MuJoCo states, frame channels 54:57 and 57:60 equal `mj_objectVelocity(mjOBJ_XBODY, pelvis, local)` linear and angular velocity within 1.6e-15 |
| Sensor noise | Channels 54:57 are uniform on [-0.5, 0.5] (empirical std 0.2890 vs 0.2887); previous-action channels 63:90 are uncorrupted |
| Training and resume | 16 envs, iterations 0→6, then a resume to 12 of the same run directory (`[resume] iteration 6, replay 79`); no non-finite metric; training state preserved at evaluations 0, 3, 6 and 9 |
| Export | ONNX `history` output is 900 wide and `past_obs` is 810; the bundle controller has `OBS_DIM = 90`. Native/ONNX parity at steps 6 and 12: targets ≤ 7.5e-8, zero FSQ code mismatches. Closed-loop exported vs training-code action ≤ 1.8e-7 |
| Miniverse | Run `trn_62f705552b4a444094590347362e0788` (private, organization-owned, completed). Checkpoints 6 (`tck_323dceab…`, `brv_98069aec…`) and 12 (`tck_cb77e348…`, `brv_e3c33e42…`) are both ready. `gpc-check-miniverse training-trn_62f705552b4a444094590347362e0788@brv_e3c33e424d7f4a4db87997c452937c3d --motions 4` passed: all 4 references ran 150 steps; the untrained policy falls at 0.56–1.08 s |

Command:

```bash
gpc-train-stage1 --motions MOTIONS --run-dir runs/stage1-obs90-smoke --iterations 6 \
  --device cpu --set num_envs=16 replay_capacity=200 model_batch_size=64 actor_batch=16 \
  critic_minibatches=2 eval_interval=3 eval_envs=8 eval_steps=50 checkpoint_interval=6 \
  resume_interval=3 compile=false example_clips=jog_ff_stop_225_R_002__A267,injured_torso_walk_ff_start_360_R_001__A338,chefs_kiss_R_004__A047_M,fixing_something_001__A405
# then the same command with --iterations 12 resumes it
```

Whether base velocity reduces standing drift is still unverified. That needs a
GPU training run compared with the iteration-2000 standing probe above.

## Jitter, standing and multi-dataset preparation: runtime checks

These checks ran on CPU in the orb. They validate mechanics, not learning quality.

| Check | Result |
| --- | --- |
| High-pass response | Gain at 0.5/1/2/5/10/20 Hz: 0.009/0.037/0.149/0.707/0.981/1.000 (Butterworth, −3 dB at 5 Hz) |
| Known signals | A 0.5 Hz, 0.2 rad sway on all joints plus a 12 Hz, 0.01 rad chatter on joint 3. Total rate 0.453 rad/s (analytic 0.456). Fast max joint is joint 3 at 0.480 rad/s (analytic 0.533 × finite-difference factor 0.906 = 0.483) |
| Controller metric | Bundle `policy.py` with ONNX in native MuJoCo, 150 closed-loop steps. Its reported total and fast rates equal an offline `jitter.py` computation on its targets within 3.5e-7, and are 0 on reset. Its filter state is bit-identical to `jitter.highpass` |
| Union preparation | `gpc-prepare-motions --datasets g1-getups g1-crawl --skip-download` (pinned files, checksums verified): 118 clips, 9 of them validation; each mirror shares its original's split |
| Source layout | For all five requested datasets, MuJoCo FK of tree-order `dps` with pelvis `gts`/`grs` reproduces the stored body positions within 1.1e-6 m (40 clips × 5 frames each) |
| Training smoke | getups+crawl union, 16 envs, 4 iterations. Miniverse run `trn_86131fcbc9184358b437268f5a1fbaee` (completed); checkpoint 4 ready (`brv_2d5c5f65…`), parity 6e-8. Training state preserved at evaluations 0, 2 and 4, each logging `eval_*/target_rate_*`. Checkpoint 4 logged `standing_clean/*` and `standing_noisy/*`; the untrained policy falls at 0.94 s on both poses |
| Standing CLI | `gpc-evaluate-stage1 --standing --checkpoint .../policy_0000004.pt` reproduces the checkpoint's standing metrics exactly |

## Full Stage 1 run on the five-dataset union (launched 2026-11-05)

This is a full training run, not a validation run. It was stopped at iteration
8000 and replaced by the foot-slip run below; it remains the no-penalty baseline.

| Item | Value |
| --- | --- |
| Host | Vast.ai instance 59197940, offer 56987333 (Washington, US): one RTX 5090 (32 GB), 20 vCPU, 62 GB RAM, 200 GB disk, $0.749/h including storage. GPU time is unrestricted per Carlos |
| Code | 4254803 (clean), `uv.lock` sha256 `7a4edee4…` |
| Command | `gpc-prepare-motions --source /root/data/src --output /root/data/motions --datasets bones-15h-basic bones-advanced bones-floor g1-getups g1-crawl`, then `gpc-train-stage1 --motions /root/data/motions --run-dir runs/stage1-full-union --iterations 320000` |
| Config | `Stage1Cfg` defaults (4096 envs, 64-step fill, seed 1, eval seed 12345, checkpoints every 1000 iterations); 320,000 iterations, the spec's full length |
| Corpus | 24,871 clips, 56.6 h (23,619 train / 1,252 validation clips; 17,467 / 907 source groups, disjoint). Hours (train/val): 15h basic 14.74/0.94, advanced 23.90/1.08, floor 14.75/0.90, getups 0.16/0.01, crawl 0.075/0.011. Prepared qpos sha256 `2b709396…`, qvel `637c6175…`, clips `370ce18e…` |
| Miniverse | Run [trn_8ef3895d2adb425e908d1dfd545a8f54](https://miniverse.bot/training/trn_8ef3895d2adb425e908d1dfd545a8f54) (private, organization-owned). Source bundle `gpc-mjlab-stage1-stage1-full-union@brv_4306c4626fdd440a840595d395a89aeb`, with 16 switcher references (no crawl clip fits the 4–12 s limit) |
| Standing poses | `salute_002__A039_M`, `don_t_know_2_001__A042_M`, `exercise_1_003__A042_M`, `don_t_know_2_001__A042`, `show_bicep_002__A042_M` |
| Launch notes | The first two launches failed before training. First, the 26-reference switcher exceeded the 64 KiB controller limit, fixed by 4254803. Second, a Miniverse deployment at about 03:00 UTC broke bundle preprocessing; the Miniverse thread fixed it and cleared the cached failure. Since that deployment, a new checkpoint ONNX can take up to 15 minutes to reach ready (TensorRT build budget) |

Standing evaluation of this run (10 s, 5 poses; pelvis XY drift in metres, clean/noisy):

| Checkpoint | 1000 | 2000 | 3000 | 4000 | 5000 | 6000 | 7000 | 8000 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Clean drift | 1.99 | 0.76 | 0.15 | 0.04 | 0.08 | 0.86 | 0.34 | 0.69 |
| Noisy drift | 2.27 | 0.33 | 0.18 | 0.07 | 0.13 | 0.54 | 0.17 | 0.45 |
| Clean target rate (rad/s) | 3.09 | 1.28 | 0.79 | 0.30 | 1.08 | 0.78 | 1.70 | 1.25 |

Drift returned after checkpoint 5000 and did not recover by 8000, the agreed
decision point. Checkpoints 1000–8000 are ready on Miniverse; native
`resume.pt` at iteration 8000 is kept on the host. The Miniverse run was set
to `stopped`. Validation at 8000: success 0.957, normalized return 0.755,
preservation 1 at every evaluation.

## Full Stage 1 run with the foot-slip penalty (launched 2026-11-05)

Replaces the run above with the spec's foot-slip decision (Extreme-RGMT weight
-0.1, MJLab `feet_slip` form, kinematic contact below 0.05 m). Same host,
corpus, config, seeds and command apart from the run directory.

| Item | Value |
| --- | --- |
| Code | 40fdaf7 (clean) |
| Command | `gpc-train-stage1 --motions /root/data/motions --run-dir runs/stage1-full-union-footslip --iterations 320000` |
| Miniverse | Run [trn_ee1c3c42f26b442a964e958b48943378](https://miniverse.bot/training/trn_ee1c3c42f26b442a964e958b48943378) (private, organization-owned). Source bundle `gpc-mjlab-stage1-stage1-full-union-footslip@brv_c918deb004a7451f8e2950008e1d066a` |

Pre-launch runtime checks (host CPU, real union corpus, 300 random clips,
116,664 reference frames):

| Check | Result |
| --- | --- |
| Faithful tracking | Robot equal to reference: mean foot-slip reward -0.0049 per step (1st percentile -0.096); 63% of foot-frames in contact; maximum total stays 5.0 |
| Rigid slide | Adding 0.3 m/s world-x velocity to quiet double-stance frames gives -0.01806 (expected -0.1 × 2 × 0.09 = -0.018) and slip speed 0.301 m/s |
| Gradient | d(foot slip)/d(base vx) = -0.1202 (expected -0.12), all finite |
| Lifted feet | Raising those frames by 0.1 m gives zero penalty and zero contact |
| Training smoke | 16 envs, 4 iterations on the union corpus. Miniverse run `trn_f9e6e16792ce48f8a75771425ba5d08a`; checkpoint 4 ready (`tck_c1483b05…`, `brv_fae347da…`), parity 3e-8. `real/reward_foot_slip` -0.011, `real/foot_slip_speed` 0.15 m/s, no non-finite metric, preservation 1 at evaluations 0, 2 and 4 |

## Throughput changes: runtime checks (2026-11-07)

All checks ran on Vast instance 59543420 (one RTX 5090, driver 595.84, EPYC
7542 with 15.4 CPUs of quota), at commit `871bb9b` on branch
`stage1-throughput`. The corpus is the four-dataset union with no split,
prepared qpos sha256 recorded in the run provenance. The probes were
scratch scripts and are not committed.

| Check | Result |
| --- | --- |
| bf16 versus FP32 gradients | 30 FP32 iterations, then the same batches with and without autocast, two seeds. Cosine similarity is at least 0.99994 for the world model, tracker and critic, and 0.996 and 0.99999 for the encoder. Model loss, imagined return and critic loss agree to 4 or 5 digits. An FP32 rerun is bitwise identical. With the encoder under bf16 too, the encoder cosine fell to 0.980 on one seed, which is why the encoder and FSQ stay FP32 |
| Graphed updates | Capture succeeds at the first iteration for model updates and at the fourth for actor and critic updates. Metrics at iteration 45 match the old code's within run-to-run noise (model loss 5.39 against 5.28, imagined return 75.1 against 75.9). `model/valid_window_fraction` is 1 |
| Smoke run | `gpc-train-stage1 --motions /root/data/motions --run-dir runs/smoke-speed --iterations 40 --set eval_interval=20 checkpoint_interval=20 resume_interval=20`, then the same command resumed with `--iterations 80` and `--iterations 400`. Miniverse run `trn_88c518a191e0448c8dcc58b73902f8d5`. Iterations take 0.365 s. `eval/training_state_preserved` is 1 at all eight evaluations |
| Background export | Exports finish 83 to 94 s after each native checkpoint while training continues. Parity is at most 3e-7 on targets, with zero code mismatches. The closed-loop exported action differs from the training code by at most 6e-7 |
| Resume | Restarting after an interrupt resumes the same Miniverse run (`[resume] iteration 40, replay 164`). Pending publications are retried. A native checkpoint whose export was cut off (iteration 80) is re-exported on the next start. With the inductor cache warm, compilation and capture take about 40 s instead of 11 minutes |
| Graceful stop | `touch runs/smoke-speed/STOP` at iteration 100 stops the run at 101. It then runs the final evaluation, exports and publishes checkpoint 101, and exits 0 once checkpoints 20, 40, 60, 100 and 101 are ready |

## Four-dataset fast run (2026-11-07 to 2026-11-08)

A full training run on the throughput code, stopped at Carlos's request at
iteration 183,061. The plateau rule had not fired: it needs two consecutive
flat hourly checks, and return kept gaining 0.003–0.008 per 20k iterations,
on both sides of the 0.005 threshold.

| Item | Value |
| --- | --- |
| Host | Vast instance 59543420 (South Korea): one RTX 5090, 15.4-CPU quota, $0.589/h. Rented 31.5 h, $18.55 including the copy-off. Destroyed on 2026-11-08 after the copy was verified |
| Run copy | Outside Git, in the orb workspace at `stage1-runs/stage1-4ds-fast/` (13 GB): all native checkpoints, `resume.pt` (sha256 `c3f196b4…`), bundle, final and step 46000 exports, every export record, ledger, metrics, preservation log, Miniverse spool, gzipped log, GPU log and corpus manifest. All 4,293 files in `host_sha256.txt` match the host |
| Code | Launched at `871bb9b`. Crashed at iteration 41,000 and resumed on the same code; restarted gracefully onto the fixes below at iterations 54,650, 67,176 and 77,501. Every resume used `resume.pt` and the same Miniverse run |
| Command | `gpc-train-stage1 --motions /root/data/motions --run-dir runs/stage1-4ds-fast --iterations 320000`, `Stage1Cfg` defaults, seed 1 |
| Corpus | 15h basic (`fe408321…`), floor (`7f05f58f…`), crawl and getups: 11,324 clips, 31.6 h, no validation split. These are the revisions from before the later corpus cleanup. Manifest and clip list are kept with the run copy |
| Miniverse | Run [trn_7e8883a99d8b404e9e244e031ac32daf](https://miniverse.bot/training/trn_7e8883a99d8b404e9e244e031ac32daf) (private, organization-owned), marked completed. Source bundle `gpc-mjlab-stage1-stage1-4ds-fast@brv_45d9a277cb0941f0b186e1ec909831e3`, 12 switcher references |
| Final checkpoint | Step 183061: `tck_0b322fa342a745bda7e8b072b093bf9a`, revision `brv_bfb4e885e88a47908cf667f75f61f790`. ONNX sha256 `830825c6…`, native `1cec30dc…`. Parity at most 6.4e-6, zero code mismatches; closed-loop success 1.0; no standing falls (clean pelvis drift 0.019 m) |
| Publication | 186 of 187 checkpoints ready. Step 46000 failed in Miniverse preprocessing ("preprocessing runtime failed", cached by bundle digest); its export is kept for a later republish |
| Throughput | 0.367 s per training iteration. Wall throughput was about 5,900 iterations/h before the export-thread fix and 7,100–7,700 after it |

Train-clip evaluation (normalized return, success rate, held-out 8-step model
body-position error in mm):

| Iteration | 0 | 10k | 25k | 50k | 75k | 100k | 125k | 150k | 175k | 183,061 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Return | 0.131 | 0.761 | 0.827 | 0.864 | 0.869 | 0.875 | 0.884 | 0.892 | 0.898 | 0.903 |
| Success | 0.156 | 0.988 | 0.994 | 1.000 | 0.998 | 0.998 | 1.000 | 1.000 | 1.000 | 1.000 |
| Model error | 88.5 | 5.7 | 4.6 | 3.9 | 3.5 | 3.2 | 3.1 | 2.8 | 2.7 | 2.6 |

The final checkpoint is also the best. Preservation was 1 at every
evaluation. There were no telemetry flush failures after the first fix.

Defects found during the run, all fixed in the run code:

| Commit | Defect |
| --- | --- |
| `f8b1bb1` | Every miniverse-sdk 0.7.1 metric flush left two rerun threads alive. They exhausted the 3840-task limit at iteration 41,000 and the run crashed. A sweep after each flush keeps the count flat (6 threads over 51 flushes, against 108 without it) |
| `2bf602b` | A checkpoint that Miniverse finished as failed blocked every later publication. Failed entries now move to the back of the queue |
| `6bc62c7` | Each closed-loop export check left an ONNX Runtime session and its one-thread-per-core pool alive (about 63 threads per export). Sessions now use the worker's 2-thread budget and each export ends with a collection. Exports stayed at 145 threads over three runs, against 208 after one export before |
| `7bb6ce7` | Miniverse ignores the checkpoint-list cursor and returns the newest 25 with the same `nextCursor`, so looking up an older checkpoint looped forever and stalled publishing. A repeated cursor now ends the lookup |

## Full CQ run on the four-dataset union (2026-11-19 to 2026-11-20)

A full training run of the CQ recipe, stopped by a plateau rule fixed before
launch. Its final policy is the teacher of the Stage 2 run that followed on
the same host.

| Item | Value |
| --- | --- |
| Training host | Vast 61516759 (California): one RTX 5090, EPYC 9655 with 48 vCPU, 110 GB RAM, 200 GB disk, $0.761/h |
| Evaluation host | Vast 61516763 (Quebec): Threadripper PRO 5995WX, 128 threads, 125 GB RAM, $0.575/h; contact-quality evaluation only |
| Code | `e5daaa4`, plus the uncommitted probe decision in the spec |
| Command | `gpc-prepare-motions --source /root/data/src --output /root/data/motions --datasets bones-15h-basic bones-advanced bones-floor g1-getups`, then `gpc-train-stage1 --motions /root/data/motions --run-dir runs/stage1-full-4ds-20261119 --iterations 320000 --set checkpoint_interval=1000 resume_interval=1000 probe_share=0` |
| Config | `Stage1Cfg` defaults (CQ, seed 1, eval seed 12345, eval every 500 on 512 environments) except `probe_share=0`; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| Corpus | 24,467 clips, 55.8 h, all training: 15h basic `940f7173`, advanced `230a5580`, floor `164c84a2`, getups `0079f8ca`. Prepared clips sha256 `ee8c1d78…`, qpos `fa6e6922…`, qvel `142df46d…` |
| Miniverse | Local run directory only, served through an orb portal; nothing pushed to miniverse.bot |

Launch history:

- Two launches failed with CUDA out of memory, at iteration 500 (evaluation)
  and, with `eval_envs=256`, at iteration 1000 (the first EMA probe sweep).
  The probe's 45,150 worlds did not fit; the owner disabled it (spec,
  sampler section).
- Vast stopped the instance at iteration 16,740 when the account ran low on
  credit. After a top-up the same instance restarted and the run resumed from
  `resume.pt` at 16,000 with its replay (`[resume] iteration 16000, replay
  40064`), losing 740 iterations.
- Steady throughput was 0.41–0.42 s per iteration, about 8,000 an hour, at
  about 28.5 GB of GPU memory.

### Contact-quality evaluation during training

Every 1000-iteration checkpoint was scored on the evaluation host with
`gpc-evaluate-contact-quality` (56 workers, 50–60 s each) on a frozen subset of
1,610 ten-second windows over nine motion types (clips chosen per type in
sha256(name) order up to a window budget). Native MuJoCo, nominal physics,
clean observations, bare feet, EMA weights, in-corpus windows.

| Iteration | Pass | Quality | Track | Contact | Pelvis check | Missed flights | Crawls | Getups | Other floor | Jumps | Dance | Sports/stunts | Locomotion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1,000 | 67.0% | 0.533 | 0.650 | 0.769 | 93.7% | 169/171 | 15.5% | 24.1% | 43.0% | 69.0% | 74.2% | 85.3% | 95.2% |
| 16,000 | 90.5% | 0.731 | 0.795 | 0.911 | 99.9% | 86/171 | 86.0% | 75.0% | 77.5% | 90.7% | 93.4% | 91.3% | 99.2% |
| 44,000 | 92.1% | 0.753 | 0.808 | 0.925 | 100% | 70/171 | 86.5% | 85.2% | 80.0% | 92.3% | 94.7% | 92.7% | 99.2% |
| 73,000 | 93.0% | 0.763 | 0.813 | 0.934 | 100% | 48/171 | 88.5% | 88.0% | 81.5% | 93.0% | 95.4% | 94.0% | 99.2% |
| 104,334 (final) | 92.7% | 0.764 | 0.816 | 0.931 | 100% | 62/171 | 87.5% | 90.7% | 79.0% | 93.0% | 95.4% | 93.3% | 99.2% |

Upper-body/gestures and other advanced clips passed 100% from iteration 1,000.
The best evaluation was 93.5% at 98,000. Final in-training EMA evaluation:
normalized return 0.876, success 100%, body position error 3.4 cm, held-out
8-step model error 2.7 mm. `eval/training_state_preserved` was 1 at all 211
evaluations.

### Plateau rule and stop

Fixed before launch: from iteration 60,000, a check is flat when the mean
`eval_train_ema/normalized_return` over the last 20k iterations gains less
than 0.005 on the 20k before, and the best contact-quality pass rate in the
last 20k gains less than 0.5 points on the best before. Two consecutive flat
checks at least 15k iterations apart are a plateau. Checks ran every 2 hours.

| Check | Return gain | Pass-rate gain | Result |
| --- | --- | --- | --- |
| 73,500 | 0.0054 | 0.68 points | improving |
| 89,000 | 0.0036 | 0.25 points | flat |
| 104,000 | 0.0039 | 0.31 points | flat: plateau |

`touch STOP` ended the run at iteration 104,334 with exit 0, a final
evaluation, published local checkpoint `step-104334` and `resume.pt`.

| Artifact | Identity |
| --- | --- |
| Final policy | `policy_0104334.pt`, sha256 `48c8e12db2160a3ba00bf9311d04b0aebc381199744403bd6bc37c2d3362aa52` |
| Final `resume.pt` | sha256 `e00f96408c7083f05d87cb7a0deed20bbbe6e89ec4a11de4f021b99aadf1ef00` (6.2 GB) |
| Run directory | Private dataset `dollhouserobotics/gpc-mjlab-stage1-20261117-backups`, `runs/stage1-full-4ds-20261119/run/`: every native checkpoint, exports, metrics, preservation log, config, corpus manifest and clip list, gzipped log, GPU log |
| Contact-quality evidence | Same dataset, `runs/stage1-full-4ds-20261119/contact-quality/cq-results.tar.gz`: per-window `windows.jsonl` for every evaluation, the selection, summaries and the newest rollout states |
| Orb copy | `.amp/in/orb-backup/stage1-full/final/`: final policy (sha256 checked), config, metrics, contact-quality summaries and selection |

Limitations: no overlay renders were made for this run; the metric constants
are the prototype values; the evaluation is in-corpus with nominal physics.
The published checkpoints were not opened in the served training view, and no
RRD recording was saved. Rental at the stop was about 15.6 h per host,
roughly $12 for training and $9 for evaluation.
