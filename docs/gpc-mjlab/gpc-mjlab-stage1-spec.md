# gpc-mjlab training specification

Status: accepted Stage 1 formulation and Stage 1.5 adaptation; implementation
details and validation gates remain as explicitly listed below. Stage 2 uses
Robo-GPC's prior design with explicit decisions and pinned original-GPC code
defaults; run budgets and the remaining porting details are still open.
Last updated: 2026-11-04.

This file is the implementation reference for the fresh `gpc-mjlab` repository,
downstream of MJLab, targeting the Dollhouse G1. It specifies Stage 1 tracker
training and Stage 1.5 challenging-skill acquisition with consolidation. The
resulting tracker will later supply a frozen encoder and decoder for a student
prior. The Stage 2 section records accepted architecture, token grouping,
training and sampling choices and the remaining implementation gaps.

No implementation or training run is authorized or started by this document.
Existing ProtoMotions/Newton recipes are reference material, not implicit
defaults for the new implementation.

## Sources and precedence

- **SM**: [SuperMimic, arXiv:2610.28480v1](https://arxiv.org/pdf/2610.28480v1),
  especially Sections 3.1 through 3.3, Appendix A, Tables A.1 and A.4,
  Algorithm A.1, Appendix D.1 and Table A.5.
- **RG**: [Robo-GPC, Compliant Robotic Control with Generative Pretrained
  Controllers, supplied ICLR 2027 manuscript](https://ampcode.com/user-content/attachments/9a3d32bc22a41600bbddfbe2b8e4597df680c6435112ac00d640953b4b6d6071-GPC_ROBO_-1.pdf),
  especially Sections 3.1 and 3.2, Equation 1 and Appendix A.3.
- **BM-code**: [BeyondMimic's original tracking configuration](https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py),
  pinned at `9db915838b17785c6fec90c91fe80b95b147e1bd`, for restitution,
  the training timeout and
  [body-pose reference alignment](https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py#L284-L294).
- **BM-actuation**: [BeyondMimic's G1 actuator configuration and action scales](https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/source/whole_body_tracking/whole_body_tracking/robots/g1.py),
  at the same pinned revision, for nominal body-joint PD gains and the
  action-scale rule.
- **MJLab-code**: [G1 tracking setup](https://github.com/mujocolab/mjlab/blob/dcdf6ce519abfd2ea45e9503ae6fb650b75bb869/src/mjlab/tasks/tracking/config/g1/env_cfgs.py)
  and [base tracking task](https://github.com/mujocolab/mjlab/blob/dcdf6ce519abfd2ea45e9503ae6fb650b75bb869/src/mjlab/tasks/tracking/tracking_env_cfg.py),
  pinned at `dcdf6ce519abfd2ea45e9503ae6fb650b75bb869`, for implementation
  defaults explicitly adopted here, not unpublished SuperMimic settings.
- **Robot asset**: [Dollhouse Robotics robots](https://github.com/DollhouseRobotics/robots),
  pinned at `62aebbf1bb3f8b2518aceef45ed39e8b475744cb`, for the canonical
  `g1_body25_head2` definition and colocated resources.
- **Miniverse SDK**: `miniverse-sdk` 0.9.2 from PyPI (the `miniverse` Python
  package and executable), pinned in `pyproject.toml`; follow its installed
  `miniverse agent-help` topics and the
  [miniverse skill](https://github.com/DollhouseRobotics/miniverse/tree/main/skills/miniverse).
  Versions 0.8 and earlier targeted a cloud training API that is retired.
- **ER**: [Extreme-RGMT, arXiv:2607.20110v1](https://arxiv.org/pdf/2607.20110v1),
  Table II, for the selected additional dynamics-randomization ranges, and
  Sections IV-C and V for Stage 1.5 stratification, PACE and STAR.
- **GPC-code**: [ProtoMotions original-GPC prior experiment](https://github.com/NVlabs/ProtoMotions/blob/b43fc6fcfebb4996eb651dda8ea8ce981c5433a6/examples/experiments/gpc/prior.py),
  pinned at `b43fc6fcfebb4996eb651dda8ea8ce981c5433a6`, together with its
  inherited [optimizer defaults](https://github.com/NVlabs/ProtoMotions/blob/b43fc6fcfebb4996eb651dda8ea8ce981c5433a6/protomotions/agents/base_agent/config.py),
  [supervised trainer](https://github.com/NVlabs/ProtoMotions/blob/b43fc6fcfebb4996eb651dda8ea8ce981c5433a6/protomotions/agents/supervised/agent.py),
  [shared training loop](https://github.com/NVlabs/ProtoMotions/blob/b43fc6fcfebb4996eb651dda8ea8ce981c5433a6/protomotions/agents/base_agent/agent.py)
  and [packaged SOMA runtime configuration](https://github.com/NVlabs/ProtoMotions/blob/b43fc6fcfebb4996eb651dda8ea8ce981c5433a6/data/pretrained_models/gpc_prior/soma_bones/resolved_configs.json).
  This is implementation evidence, not proof of historical paper-run settings;
  the packaged configuration was regenerated.
- **Decision**: an explicit choice made while building this specification.

For Stage 1, use published SuperMimic values wherever available. Override its policy
representation with Robo-GPC's FSQ encoder/decoder contract so the tracker
can serve as the teacher for a later generative controller. Explicit decisions
in this file take precedence over either paper. If neither paper specifies a
detail, record it as unresolved rather than silently importing an old recipe
or framework default.

For Stage 2, explicit decisions take precedence, followed by Robo-GPC's
published prior settings, then GPC-code for missing settings. This fallback
does not change the selected robot, sensor history, alignment, randomization
or other task contracts, and does not apply to Stage 1 or Stage 1.5 optimizers.
Record adaptations needed for MJLab rather than copying the SOMA task wholesale.

This is a hybrid method, not an exact reproduction of either paper. In
particular, SuperMimic uses a continuous latent and Robo-GPC trains its tracker
with PPO. We choose SuperMimic's model-based policy optimization and
Robo-GPC's discrete representation.

## Confirmed method and teacher contract

| Item | Selected contract | Source |
| --- | --- | --- |
| Training method | Deterministic actor improved by backpropagation through time through a learned dynamics model; not PPO | SM, Decision |
| Collection policy | Current tracker with additive action noise; store the executed noisy action in replay | SM Section 3.1 |
| World-model training | Autoregressive prediction on logged replay windows and executed actions | SM Section 3.2 |
| Policy update | Critic-bootstrapped imagined return with differentiable survival weights | SM Section 3.3 |
| Critic training | Squared error to fixed, detached lambda-return targets from imagined transitions | SM Equation 3 |
| Model during actor update | Freeze model weights while retaining derivatives through model inputs and imagined state transitions | SM |
| Encoder and decoder | Train jointly through the imagined tracking objective and the FSQ straight-through estimator | Decision combining SM and RG |
| Reference encoder | Compress the future reference window into 16 latent scalars; apply FSQ before decoding | RG |
| Decoder | Consume quantized latent and local proprioceptive history; no direct reference-motion, global trajectory or privileged-state bypass | RG, with SM history |
| Actor privilege restriction | Do not expose anchor or root position as decoder sensor inputs. Base linear velocity is exposed as a noisy state-estimate input (see Observations) | RG Section 3.2, amended by Decision |
| Privileged training inputs | World model and critic may use physical state and realized simulator context; these are not decoder inputs | SM, RG |
| Eventual teacher separation | Encoder produces discrete codes; decoder must operate from local observations and those codes without needing the reference encoder at inference | RG |

Use the BeyondMimic body-pose alignment specified below for the motion
reference. This explicit decision supersedes Robo-GPC Section 3.2's ambiguous
reanchoring description, including its reference-heading wording. Reference
features and actor observation conventions are specified below. The existing
repository is not an implicit authority for any other unselected setting.

## FSQ and network sizes

| Component | Selected value | Source |
| --- | --- | --- |
| FSQ scalar dimensions | 16 | RG Appendix A.3, Decision |
| Quantization levels per scalar | 7 | RG Appendix A.3, Decision |
| FSQ forward operation | Tanh-bound each encoder scalar, multiply by 3, then round to an integer in -3 through 3 | RG Equation 1 with 7 levels |
| Decoder latent scaling | Divide integer codes by 3, giving seven values in [-1, 1]; retain integer codes for storage/export | Decision |
| Rounding gradient | Straight-through estimator | RG Section 3.1 |
| Learned codebook | None; FSQ supplies an implicit codebook | RG |
| Motion encoder hidden widths | 2048, 1024, 512, 256 | SM Table A.4 |
| Motion encoder output width | 16, replacing SM's continuous 32D latent | RG, Decision |
| Future-reference window | 10 policy samples at offsets 0, 5, ..., 45; at 50 Hz, 0 through 900 ms | CQ acceptance; SM public-code spacing |
| Decoder hidden widths | 2048, 1024, 512, 256 | SM Table A.4 |
| Decoder observation history | Last 10 observations, oldest to newest, with channels, noise and reset padding specified below | SM frame count; Decision for layout |
| Decoder output width | 27 normalized joint-setpoint actions; mapping specified below | Target robot, Decision |
| Dynamics hidden widths | 2048, 2048, 2048 | SM Table A.4 |
| Critic hidden widths | 256, 128 | SM Table A.4 |
| Goal interfaces in this scope | Motion tracking only; no velocity interface or additional goal encoders | Decision, Stage 1 scope |

Robo-GPC does not publish encoder/decoder hidden widths. Therefore it does not
override SuperMimic's published widths. Do not substitute the current
repository's 1024, 1024, 1024, 512, 256 actor architecture and label it a
Robo-GPC paper setting.

The selected quantizer follows the written paper equation, whose bound is the
floor of half the level count. Some public implementations instead use a bound
of approximately 3.49965 for seven levels. That changes quantization boundaries
and must not be substituted silently. Dividing the rounded codes by 3 changes
only decoder input scale, not quantization boundaries or code cardinality.
Use the same scaling during collection, imagination and deployment. This
normalization is our choice, not a confirmed Robo-GPC paper setting.

## Nominal body-joint actuation

Use BeyondMimic's nominal G1 PD gains and action scales for the 25 retained
body joints, mapped by joint name onto the Dollhouse asset. These values are
authoritative over incidental defaults in the current tracker. MJLab supplies
the actuator implementation; its unmodified 29-DoF robot configuration is not
the Dollhouse robot.

The joint target is the default pose plus the per-joint action scale times the
normalized action, not a residual added to the reference joint pose.
BeyondMimic defines the scale as 0.25 times nominal effort limit divided by
nominal proportional gain. Its gains use natural frequency 10 Hz and damping
ratio 2, with the motor-group armatures in BM-actuation. Preserve the source
constants and formulas rather than treating rounded table values as exact.

| Retained body-joint group | Nominal Kp | Nominal Kd | Nominal effort limit, N m | Action scale, rad per action unit |
| --- | --- | --- | --- | --- |
| Hip pitch/yaw and waist yaw | 40.179238 | 2.557890 | 88 | 0.547546 |
| Hip roll and knees | 99.098428 | 6.308802 | 139 | 0.350661 |
| Ankle pitch/roll and waist pitch/roll | 28.501246 | 1.814446 | 50 | 0.438577 |
| Shoulder axes, elbows and wrist roll | 14.250623 | 0.907223 | 25 | 0.438577 |

The selected PD-gain and motor-strength randomizers act around these nominal
parameters. Keep action scales fixed at their nominal values; do not
recalculate them from randomized gains or effort limits and thereby change
the action interface or cancel part of the intended randomization.

BeyondMimic's wrist pitch/yaw joints do not exist on Dollhouse and are omitted.
The two Dollhouse neck joints have no BeyondMimic counterpart. Use provisional
Dollhouse values Kp = 20, Kd = 1.068142, effort limit = 8 N m and nominal
angle = 0 for both joints, giving action scale = 0.1 rad. These follow the
current asset/robot configuration and require hardware identification; they
are not BeyondMimic parameters or validated deployment gains.

Use the canonical Dollhouse 27-actuator `g1_body25_head2` definition from
[`DollhouseRobotics/robots`, revision 62aebbf1bb3f8b2518aceef45ed39e8b475744cb](https://github.com/DollhouseRobotics/robots/blob/62aebbf1bb3f8b2518aceef45ed39e8b475744cb/src/dollhouse_robots/unitree_g1/g1_body25_head2.xml).
Its MJCF SHA-256 is
`f90cf1855b75c26f3a68f8384e9b809e30b5a7161b8239b9708d055b2600a863`.
This source supersedes the earlier `g1-gpc` asset copy. Resolve the pinned
definition and resources through the robot package, and keep project-specific
actuation/configuration in the robot-owned directory described in `AGENTS.md`.
Verify joint order, passive dynamics, meshes and runtime actuator semantics
against the selected training contract. Do not silently select the fixed-camera
variant, which has only 25 actuators despite its historical 27-DoF name.
Use BeyondMimic's knees-bent default joint pose on retained joints, zero for
otherwise unspecified joints and both neck axes. Materialize the joint-name
mapping explicitly rather than relying on source-library joint order.

Policy control is 50 Hz; physics is 200 Hz with four steps per action. Retain
effort saturation and physical joint constraints. Do not directly clamp PD
targets to joint-position limits: low-gain targets also request torque. Any
additional action bound must be broad, shared by real and imagined execution,
and validated with saturation metrics before selection; no numerical bound
has yet been chosen. Ported actuator and deployment parity must be checked.

## Observations, history and sensor noise

Use SuperMimic's proprioceptive observation and last-10-observation history,
adapted from the paper's 29 actuators to Dollhouse's 27. The motion encoder
receives 10 future reference frames. These are separate temporal inputs: the
decoder receives past/current robot observations and the FSQ latent, not the
future reference frames directly.

| Per-frame observation | Dollhouse dimensions | Additive sensor-noise distribution | Source |
| --- | --- | --- | --- |
| Joint positions relative to the default pose | 27 | Uniform [-0.01, 0.01] rad per dimension | SM Table A.1, Decision |
| Joint velocities | 27 | Uniform [-0.5, 0.5] rad/s per dimension | SM Table A.1, Decision |
| Base angular velocity from the IMU | 3 | Uniform [-0.2, 0.2] rad/s per dimension | SM Table A.1, Decision |
| Gravity projected into the base frame | 3 | Uniform [-0.05, 0.05] per dimension | SM Table A.1, Decision |
| Previous normalized action | 27 | No additional sensor corruption | SM Table A.1, Decision |

Each observation has 87 scalars, in the table's order. The last 10
observations include the current observation and nine preceding observations,
each paired with its previous action. This gives 870 history scalars and, with
the selected 16D latent, 886 decoder inputs. These dimensions are derived; the
corresponding stock-G1 paper observation has 93 scalars per frame.

The frame has no base linear velocity and needs no state estimation, as in
Robo-GPC Section 3.2. This is our decision of 2026-11-16 and supersedes the
2026-11-05 decision that added the pelvis-frame base linear velocity (an
odometry estimate on the robot, BeyondMimic's `base_lin_vel` with ±0.5 m/s
noise) to make a 90-scalar frame. That term was added after the Stage 1
validation run without it drifted 0.4–0.6 m in 10 s while holding a single
standing pose; watch standing drift in the next run. The rewards are
unchanged. Checkpoints with the 90-scalar frame are not compatible with the
current code, including every Stage 1, 1.5 and 2 checkpoint and every
downstream policy trained from 2026-11-05 until this change.

The decoder does not receive absolute root or anchor position, privileged
simulator context or a direct reference-motion input. Position has no stable
origin in open-ended token generation, and odometry position drifts. Joint
positions are offsets from the default pose, not the absolute positions used
by the existing SuperMimic-style tracker.

Sensor noise is sampled outside the deterministic world model. Use the same
sensor-noise distributions for the actor in real collection and imagined
rollouts; the model supplies noise-free observations before actor corruption
as in SM Sections 3.1 through 3.3. Do not make the model learn the sensor-noise
realization. Sensor noise is separate from the Gaussian action noise used
during collection and from persistent joint-calibration randomization.

Use the asset's pelvis IMU frame for gyro and projected gravity, with an
explicit transform if the deployment IMU mounting differs. Joint observations
use the canonical 27-joint action order. Sample fresh, independent uniform
sensor noise per dimension and timestep; retain that sampled frame unchanged
when it moves into history. During imagination, carry the real seed history
and append newly predicted, corrupted observations rather than redrawing old
noise.

Flatten history oldest to newest. At reset, repeat the first sampled sensor
observation ten times with zero previous-action entries. Thereafter previous
action is the executed normalized command, including collection noise and any
selected action clipping, before joint scaling. Use that same action
convention for smoothness. Joint-calibration bias is specified separately in
the physical-randomization section.

### Fixed joints removed from the policy interface (owner, 2026-11-21)

Owner decision of 2026-11-21: future runs that hold joints fixed (in practice
`head_pan_joint` and `head_tilt_joint`) remove them from the learned models
entirely rather than masking them. This is our adaptation; neither paper has
fixed joints. Set `Stage1Cfg.fixed_joints`, with a corpus prepared with the
same `--zero-joints` (`gpc-prepare-motions` records them as `zeroedJoints`, and
Stage 1 refuses a mismatch).
`observations.PolicyJoints` defines the controlled joints once, in canonical
order without the fixed joints, and every policy-facing width follows from it.
With two fixed joints:

- The action, decoder output and previous action are 25-wide. The actor
  frame has 25 joint offsets, 25 joint velocities, gyro, gravity and the
  previous action: 81 scalars, 810 in the ten-frame history. Sensor-noise
  scales and slices cover only these channels.
- Encoder frames keep only the controlled joints' reference positions and
  velocities: 65 scalars per frame, 650 in all.
- The world model receives a 60-scalar local state and the 25-wide action and
  predicts 31 velocity deltas: pelvis 6 plus 25 joints. State-error
  supervision has 62 channels. Analytic integration holds fixed joints at the
  default pose with zero velocity, because their PD targets stay at the
  default.
- Critic features, replay `obs`/`action` and the Stage 2 prior observation use
  the same widths. Physical context stays 113 (or wider with shoes).
- The robot, MJCF, corpus (qpos 34, qvel 33), the 67-scalar physical state,
  kinematics, tracked bodies, rewards and terminations stay 27-joint. At the
  environment boundary, in real collection and in the imagined step, a
  25-wide action expands to 27 normalized targets with zero at fixed joints,
  so their PD targets are the default pose. The action-rate term sums over
  controlled joints only, which equals the 27-wide sum with zeros.
- Stage 2 reads the teacher's interface from its stored Stage 1 or 1.5 cfg and
  records it as `controlled_joints` in the teacher record. CoLA tasks and
  every export read it from that record. A Stage 1.5 cfg must match its
  initializing Stage 1 interface.
- Exported graphs keep the 67-scalar `robot_state` input and the 27-wide
  `position_targets` output, with fixed joints at the default. `prev_action`,
  `action`, `past_obs` and `history` have the controlled widths, and
  controllers receive them as the `ACTION_DIM` and `OBS_DIM` constants.

The 25-DoF run of 2026-11-21 to 2026-11-22 predates this decision: it kept the
27-wide networks and zeroed the fixed joints' decoder outputs. That code was not
merged; its checkpoints load only with the branch bundle stored beside them
(`dollhouserobotics/G1-25-DOF-GPC`, `code/`). Without fixed joints every
width, state dict and ONNX contract is the full 27-joint one, unchanged.

## Motion-reference and reward alignment

Use BeyondMimic's body-pose reward alignment for the motion reference,
including the future window supplied to the encoder. Applying that alignment
to a future encoder window is our adaptation, not a published SuperMimic or
Robo-GPC implementation detail.

| Component | Selected contract | Source |
| --- | --- | --- |
| Anchor body | Dollhouse `torso_link`, distinct from the failure-check pelvis | BM-code, Decision |
| Horizontal anchor | Actual robot torso X and Y | BM-code, Decision |
| Vertical anchor | Current reference torso Z, not actual robot torso Z | BM-code, Decision |
| Heading alignment | Rotate reference body poses toward actual robot torso heading using the yaw-only component of robot-anchor orientation times inverse reference-anchor orientation | BM-code, Decision |
| Body positions and orientations | Apply the same rigid transform to both, preserving the reference body's configuration | BM-code, Decision |
| Global anchor rewards | Compare actual anchor position and orientation against the original, unaligned global reference | BM-code, Decision |
| Body velocity rewards | Retain world-frame reference linear and angular velocities, as in BeyondMimic | BM-code, Decision |

For the encoder window, compute one transform from the current robot and
current reference torso poses and apply it to all future reference poses.
Subtract the current reference torso position, rotate by the selected yaw-only
alignment, and translate to robot torso XY and current reference torso Z.
Do not independently recenter every future frame: that would erase the
reference's intended root displacement through the window. This extension to
future frames is an explicit implementation choice.

This alignment removes current horizontal displacement and heading mismatch
from the body-pose target while retaining reference height and roll/pitch
structure. Separate global anchor rewards retain the global tracking objective.
It does not authorize a direct reference or global-state input to the decoder.
After the selected alignment, express encoder torso positions relative to
the current actual torso position, with axes rotated by current robot yaw.
Express orientations and velocity vectors in those same yaw-local axes.
Rotate reference encoder velocities by the alignment rotation before this
coordinate conversion; reward velocities remain the original world-frame
targets, as already selected. The alignment is frozen across each future
window, not differentiated as a time-varying coordinate frame within it.

| Per-future-frame encoder feature | Scalars |
| --- | --- |
| Aligned torso position | 3 |
| Aligned torso orientation, first two rotation-matrix columns | 6 |
| Aligned torso linear velocity | 3 |
| Aligned torso angular velocity | 3 |
| Reference joint positions in canonical action order | 27 |
| Reference joint velocities in canonical action order | 27 |

Each frame has 69 scalars. Concatenate frames chronologically, +1 through
+10 policy steps, for 690 encoder inputs at 50 Hz. Joint reference positions
are absolute joint angles; the decoder's measured joint-position offsets
remain relative to its default pose. This complete feature/offset convention
is our explicit adaptation, not fully specified by either paper. Clip-end
padding is defined in the episode-boundary section below.

## Rewards

Use SuperMimic Table A.2's motion-tracking reward terms, weights, exponential
scales and reductions, with the previously selected BeyondMimic alignment.
Use the same objective for simulator collection and imagined policy returns;
compute rewards analytically from physical or predicted state as specified in
the world-model section below.

| Term | Weight | Kernel scale | Error or penalty |
| --- | --- | --- | --- |
| Body position | 1.0 | 0.3 m | Mean squared Euclidean position error across tracked bodies after the selected body-pose alignment |
| Body orientation | 1.0 | 0.4 rad | Mean squared rotation-angle error across tracked bodies after the selected body-pose alignment |
| Body linear velocity | 1.0 | 1.0 m/s | Mean squared Euclidean world-frame linear-velocity error across tracked bodies |
| Body angular velocity | 1.0 | 3.14 rad/s | Mean squared Euclidean world-frame angular-velocity error across tracked bodies |
| Global anchor position | 0.5 | 0.3 m | Squared Euclidean position error against the original global reference |
| Global anchor orientation | 0.5 | 0.4 rad | Squared rotation-angle error against the original global reference |
| Action smoothness | -0.1 | Not applicable | Squared Euclidean norm of current minus previous normalized action |
| Joint limits | -2.0 | Not applicable | Sum over joints of max(0, q - upper bound) + max(0, lower bound - q) |

For each tracking term, apply the exponential after reducing the squared
error: reward = weight times exp(-error / scale squared). Do not average
per-body exponentials instead. Orientation error is the magnitude of the
relative rotation's logarithm, not a difference between quaternion components.
The two regularizers are weighted penalties, not exponential rewards.

Decision (owner, 2026-11-19): CQ uses the pelvis for reward body-pose
alignment and the two global anchor terms. Encoder alignment stays torso-based.
Real collection receives 0.02 times the base tracking reward. Imagination
receives 0.02 times the sum of that base reward and the contact bonus below.
The return sampler and actor-LR trigger use the unscaled torso diagnostic
reward, without the contact bonus, so their units remain unchanged.

The imagination-only contact bonus has weight 0.25. Each reference foot's
contact flag is calibrated separately on each complete clip: ankle height
below its fifth percentile plus 0.015 m and planar speed below 0.5 m/s. Predicted
contact is sigmoid((0.045 - ankle height) / 0.005). The bonus is the mean over
feet of `0.25 * (1 - (predicted_contact - reference_contact)^2 +
reference_contact * exp(-planar_speed^2 / 0.3^2))`. This is a BlinkMimic-derived
training term, not the contact/flight success scorer. Keep that scorer's
torso alignment and prototype constants unchanged.
Track the following 15 link origins, adapting BeyondMimic's 14 semantic bodies
to Dollhouse and adding its head. Use link-origin velocities, not COM
velocities, consistently in references, simulator and differentiable kinematics:

- `pelvis`, `torso_link`, `head_tilt_link`.
- Left and right `hip_roll_link`, `knee_link`, `ankle_roll_link`.
- Left and right `shoulder_roll_link`, `elbow_link`, `wrist_hand_link`.

Use a soft-limit interval centered on each physical joint range with 0.9
times its width, following MJLab's G1 default, and apply the selected -2
penalty outside that interval. Physical hard limits remain unchanged. The
0.9 factor is an explicit implementation choice, not stated in SuperMimic.

Remove contact/self-collision reward penalties. Apart from the accepted CQ
imagination contact bonus, do not add energy, torque or alive terms. Physical
contact and joint constraints remain enabled.

Decision (2026-11-05): an Extreme-RGMT foot-slip penalty (weight -0.1) was
added after the full union run drifted in the standing evaluation, then
removed once the drift was traced to underdamped foot contact (see
Restitution below). Do not add a foot-slip term.
SuperMimic explains the collision-penalty removal as eliminating a stochastic
action-noise exploit that has no payoff in deterministic imagined rollouts; it
does not explain the reduction of joint-limit weight from -10 to -2.

Use the weighted Table A.2 sum per policy step, without an additional control
dt multiplier. SuperMimic does not state that overall scaling; this is our
explicit choice at the selected 50 Hz rate. Use the executed normalized action
for smoothness, with a zero previous action at reset. Keep reward units
consistent between simulator, replay targets, imagination, critic and motion
sampling. The maximum unpenalized tracking reward is 5 per step; do not use a
different reward scale when normalizing sampler returns.

## Terminations and training timeout

Use SuperMimic's hard failure conditions during real simulator collection,
with BeyondMimic's 10-second training time limit. The failure-check body is the
pelvis, distinct from the torso used for motion alignment. Map it explicitly
to the Dollhouse asset rather than inheriting MJLab's torso termination anchor.

| Condition | Selected contract | Source |
| --- | --- | --- |
| Height failure | Absolute difference between actual and original reference pelvis world Z exceeds 0.25 m | SM Appendix A, Decision |
| Tilt failure | Absolute difference between the Z components of unit world gravity expressed in reference and actual pelvis frames exceeds 0.8 | SM Appendix A, Decision |
| Combined failure | Terminate if either height or tilt failure is true | SM Appendix A |
| End-effector deviation | No termination check | SM Appendix A, Decision |
| Horizontal drift or yaw error | No additional hard termination check | SM Appendix A, Decision |
| Training timeout | Truncate an episode after 10 seconds of elapsed episode time, measured from its reset rather than from reference-clip time | BM-code, Decision |

Compute failure checks from clean simulator state and the matching reference,
not noisy actor observations. The tilt threshold is dimensionless, not 0.8
radians; for an upright reference it corresponds to about 78 degrees. It
compares against reference tilt rather than requiring an upright robot.

Keep physical failure and time-limit truncation distinct in replay and reset
bookkeeping. A healthy 10-second timeout must not be labeled as a physical
failure. Break replay windows at every reset; no model-fitting sequence may
cross into a new episode.

Decision (owner, 2026-11-17): use BlinkMimic's analytic soft failure probability
before the experiments, replacing the learned failure head and its BCE loss.
For absolute pelvis height error dz and gravity-Z error dg, survival is
`(1 - sigmoid((dz - 0.25) / 0.02)) * (1 - sigmoid((dg - 0.8) / 0.04))`.
Failure probability is one minus survival. Keep cumulative differentiable
survival weights in imagined actor/critic rollouts; real collection keeps the
hard conditions above. Timeouts and clip completion remain separate boundaries.

Decision (owner, 2026-11-17): the success of motions produced by a Stage 1
tracker is measured with the contact-aware quality metric
(`rl/contact_quality.py`, [report](contact-quality-evaluation.md)): torso-aligned
body and pelvis-height tracking times agreement of key-body floor contacts and
visible ballistic flights, passing at quality ≥ 0.5. The SuperMimic check above
remains the training termination and is no longer a success measure by itself.
Stage 1.5 stratification still uses the SuperMimic success rule; switching it
is a separate decision.

## Initialization and episode boundaries

Reset to the selected motion/start time with the reference joint pose, base
pose and matching velocities. Then apply independent uniform BeyondMimic-style
reset perturbations using the following ranges; these are not mid-episode
pushes. Do not add an RGMT fall-recovery reset or assistance curriculum.

| Reset perturbation | Range |
| --- | --- |
| Base position X/Y | [-0.05, 0.05] m each |
| Base position Z | [-0.01, 0.01] m |
| Base roll/pitch | [-0.1, 0.1] rad each |
| Base yaw | [-0.2, 0.2] rad |
| Joint position | [-0.1, 0.1] rad per joint, limited to physical joint bounds |
| Base linear velocity X/Y | [-0.5, 0.5] m/s each |
| Base linear velocity Z | [-0.2, 0.2] m/s |
| Base angular velocity roll/pitch | [-0.52, 0.52] rad/s each |
| Base angular velocity yaw | [-0.78, 0.78] rad/s |

Treat the 10-second cap as artificial truncation. Bootstrap from the final
pre-reset state and its continuing reference, never from the next episode's
reset observation. Stop real and imagined trajectories at actual motion-clip
completion, treat that boundary as finite-task terminal with zero value tail,
and keep it distinct from physical-failure labels. If failure and timeout
coincide, physical failure takes precedence. Do not wrap or replace the robot
state at a motion boundary without ending the replay sequence.

For encoder lookups past clip end, hold the final pose and use zero reference
velocities in padded frames. This stationary extension is only for fixed-size
encoder lookups; it does not extend the actual task beyond clip completion.
Mask return targets at that completion boundary. Seeded imagined trajectories
can continue across an artificial timeout only while the same clip remains
available; they must not imagine a reset discontinuity.

## World model and privileged critic

Use pelvis position, orientation, linear/angular velocity and all 27 joint
positions/velocities as physical state. This is 67 stored scalars with a
quaternion orientation. Use an explicit WXYZ quaternion storage convention
and joint-name order, independent of the previous XYZW implementation.
Normalize rotations and integrate orientation with an exponential-map rotation,
not componentwise quaternion additions.

Decision (owner, 2026-11-17): match official SuperMimic's generalized-coordinate
prediction before experiments. Predict only 33 velocity deltas: pelvis linear
and angular velocity changes in the current pelvis frame, followed by 27 joint
velocity changes. Integrate root position, quaternion and joint position
analytically with the current velocity plus 0.625 of the delta at dt=0.02 s.
The coefficient is (decimation+1)/(2*decimation) for our four physics substeps.
Transport angular velocity into the next pelvis frame when storing it. Do not
learn pose corrections. This replaces the previous 66-output predictor.

| Component | Selected contract |
| --- | --- |
| Dynamics | Deterministic 33-output local-frame velocity-delta predictor with analytic pose integration, conditioned on executed action and realized physical context |
| Kinematics | Differentiable forward kinematics from generalized state; derive tracked link poses and link-origin velocities rather than predicting each link independently |
| Observation head | Analytic clean observations from state, previous action and calibration context; add sensor noise outside the model |
| Reward head | Analytic selected reward from state/reference/action, using the same reductions and scale as the simulator |
| Termination | Analytic BlinkMimic soft failure probability from predicted pelvis height/tilt errors; no failure network or BCE loss |
| Critic | Privileged state, realized context, previous action, future reference window, explicit original-global anchor tracking errors, and clip-boundary information |

Keep absolute pelvis pose available for global rewards, but encode dynamics
features/increments in a local frame to avoid making flat-ground physics
depend on arbitrary global XY or yaw. Apply deterministic coordinate and
normalization transforms consistently in real and imagined paths. Carry
actor observation history and calibration context through imagination; do not
replace them with privileged observations. If the chosen MJLab actuator has
internal dynamical state, include that state in replay/model inputs rather
than assuming generalized coordinates alone are Markov.

Fit dynamics on the selected 8-step autoregressive windows, supervising all
66 pose/velocity error channels after analytic integration. Fit separate fixed
standard deviations for the 33 velocity-delta outputs and the 66 full-state
errors from the initial replay fill, with the existing 1e-4 floor. This retains
our existing state-loss units rather than importing SuperMimic's Bryson scales.
Analytic observation/reward/termination heads have no learned head losses.
Older world-model and optimizer checkpoints are incompatible; start these
experiments from scratch. Tracker inference dimensions remain unchanged.
Retain SM's frozen-model-weight BPTT, 32-step imagination and
imagined lambda-return critic fitting. Exact feature/target normalization and
relative state-loss scaling remain implementation details to specify and
validate, not silently inherited paper values.

## Optimizers and learning-rate schedule

| Hyperparameter | Selected value | Source |
| --- | --- | --- |
| World-model optimizer | Muon on hidden linear weights, Adam on all other parameters | CQ; BlinkMimic-derived |
| Actor optimizer | Muon on hidden linear weights of encoder and decoder, Adam on all other parameters | CQ; BlinkMimic-derived |
| Actor Adam betas | 0.9, 0.95 | SM Table A.5 |
| Critic optimizer | Adam | SM Table A.5 |
| Initial LR, one GPU | 4e-4 base; actor starts at 4 times base, 1.6e-3 | CQ acceptance |
| Actor multiplier decay | Linear 4 to 1 over 300 updates, triggered at diagnostic episode normalized return ≥ 0.75 or update 1400, whichever comes first | CQ acceptance |
| LR schedule | Cosine decay to 0.03 times initial LR over 250,000 iterations, then constant | SM Table A.5 |
| Base LR floor, one GPU | 1.2e-5 | Derived from CQ |
| World-model gradient clipping | Global norm 1.0 | SM Table A.5 |
| Actor gradient clipping | Global norm 1.0, then elementwise clipping to [-0.1, 0.1] | SM Table A.5 |
| Critic gradient clipping | Global norm 1.0 | SM Table A.5 |
| Discount | 0.99 | SM Table A.5 |
| Lambda-return parameter | 0.95 | SM Table A.5 |
| Critic target-network EMA | None | SM Section 3.3 |
| Policy EMA | Decay 0.995, every policy update; use for inference, exports and downstream teachers | CQ acceptance |

PPO ratio clipping, PPO epochs, policy-distribution entropy regularization,
adaptive-KL learning rates are not part of this selected actor update.
Collection action noise is not a learned PPO policy standard deviation.

Muon excludes each MLP's first and last linear weight, uses no weight decay
and PyTorch's `match_rms_adamw` LR scaling. Its momentum is 0.95 with Nesterov
and five Newton-Schulz steps. Adam uses epsilon 1e-8, no weight decay, actor
betas 0.9/0.95 and world/critic betas 0.9/0.999. These are CQ implementation
choices, not claims about SuperMimic's paper. The accepted recipe was measured
on one GPU; multi-GPU LR/batch scaling remains unvalidated. The older
paper-only recipe used Adam and a 2e-4 base LR and is superseded for Stage 1.

## Replay, batch sizes and training loop

| Hyperparameter | Selected value | Source |
| --- | --- | --- |
| Real simulator environments | 4096 per GPU by default | SM Table A.5, Decision |
| Replay capacity | 1000 steps per environment, FIFO replacement | SM Sections 3.1 and D.2 |
| Initial replay fill | 64 vector steps | Decision; not specified in SM |
| Model-only warm-up | None; 0 iterations | Decision; SM does not document a separate warm-up phase |
| Model training window | 8 control steps | SM Table A.5 |
| Model batches per update | 10 batches | SM Table A.5 |
| Model batch size | 2048 replay windows | SM Table A.5 |
| Policy updates per world-model update | 1 | SM Table A.5 |
| Actor batch size | 4096 imagined rollouts per update | SM Table A.5 |
| Imagination horizon | 32 control steps | SM Table A.5 |
| Critic fitting | 5 epochs, each over 4 shuffled minibatches | SM Table A.5 |
| Collection action noise | Independent zero-mean Gaussian, standard deviation 0.1 per action dimension | SM Table A.5 |
| Update-to-data ratio | 0.4 | SM Table A.5 |
| Training length | 320,000 iterations | SM Table A.5 |
| Multi-GPU training | Data parallel, gradients averaged across GPUs | SM Table A.5 |

A vector step advances every active simulator environment once. At the default
4096 environments per GPU, the initial fill therefore collects 262,144
transitions per GPU. The 64-step initial fill is not the 1000-step replay
capacity, an imagination horizon, or a policy history length. After this
collection-only fill, begin the normal collect/model-fit/actor/critic loop
immediately. There is no intervening model-only training phase.

The paper explicitly gives environments per GPU, but does not fully resolve
whether every model/actor batch is global or per GPU. Do not treat 4096 real
environments and 4096 imagined rollouts as the same setting. Multi-GPU effective
batch scope and the operational definition of UTD 0.4 must be settled before
implementation. In particular, alternating two and three collection steps is
an existing-code interpretation, not a confirmed paper-exact requirement.

### Stage 1 throughput decisions (2026-11-07)

Carlos asked to bring the Stage 1 trainer to the speed of the SuperMimic
derivatives BlinkMimic, InstantTrack and XMimic. These are our engineering
adaptations, not SuperMimic settings:

- Training updates replay from CUDA graphs. The calculation does not change.
- The decoder and dynamics MLPs train under bf16 autocast. The encoder, FSQ,
  critic, analytic termination, kinematics, rewards and all inference stay FP32.
- Policy-checkpoint export and its checks run in background processes.
- Evaluation runs every 500 iterations and the resumable save every 1000.

Decision (owner, 2026-11-19): hard-cut Stage 1 over to the winning CQ recipe.
The tables above include its accepted LR, optimizer, EMA and reward changes.
Keep the 3 x 2048 world model, ten model batches and 4096 imagined rollouts.
Do not retain the experiment registry, alternative combined recipes, reduced
world widths, optimizer selector or actuator-randomization ablation switch.
Mirror augmentation and stale-policy stream overlap are not adopted.

CQ's three final EMA policies averaged 97.95% contact-aware quality passes
across 456 fixed starts on 152 in-corpus clips per seed. The 216 crawl starts
all passed. Only five unique visible-flight windows existed, four clips per
seed; CQ passed nine of their 15 seed-window cases. This supports the owner's
choice, not a held-out generalization or significance claim. Four reconstructed
reference clips have hashes differing from training; their numerical
differences remain unmeasured. See the
[complete contact/flight evaluation](https://ampcode.com/artifacts/stage-1-contact-flight-evaluation-d878df13-5041-4abc-8a72-6b24c272417c).

## Motion and reset-start sampling

Use SuperMimic's return-based reset sampler as CQ's base. This selects reference
motions and start points for real simulator episodes; it does not specify replay-window
sampling for model fitting or replay-state sampling for imagination.

| Setting | Selected contract | Source |
| --- | --- | --- |
| Sampling unit | 1-second bins along the motion timelines | SM Appendix D.1, Decision |
| Difficulty statistic | Running estimate of discounted return from each bin, updated from the training policy's own rollouts | SM Appendix D.1 |
| Return normalization | Divide by the largest attainable discounted return | SM Appendix D.1 |
| Current-difficulty distribution | Softmax across bins of negative normalized return multiplied by 25 | SM Appendix D.1 |
| Uniform component | 50% probability, uniform over bins | SM Appendix D.1 |
| Current-difficulty component | 40% probability, drawn from the current-difficulty distribution | SM Appendix D.1 |
| Historical-difficulty component | 10% probability, proportional to each bin's past difficulty-softmax weight | SM Appendix D.1 |

Low return raises sampling priority even without a binary fall. The uniform
component is uniform over bins, not over motion clips. Longer clips have more
bins and therefore receive more of that component's probability mass.

CQ then mixes 30% recent-failure focus into that base, followed by 15%
EMA-probe focus into the result. With nonempty focus this yields 59.5% base,
25.5% recent and 15% probe. Empty focus falls back to its input distribution.
Recent failure rates fade by 0.999 per nonempty ending batch, update observed
bins with 0.9 old + 0.1 mean(failed), and shift sampling one bin earlier
without crossing clips. Record successful endings too; average duplicate bins.
Probe counts fade by 0.7 per completed sweep and spread failure weight over
the failure bin and ten preceding bins of that clip.

Start probe sweeps at update 1000 and every 125 updates thereafter. Use one
tile per 300 reference frames, a random lead of 200 through 450 frames, a
frozen EMA snapshot, clean nominal physics and a separate environment. Advance
20 side steps per training update and apply statistics only after the sweep
finishes. Complete pending sweeps before resumable saves. Preserve training
episodes and RNG. Keep focus RNG and counts in resumable state.

Owner decision, 2026-11-19: the full run on the 15h basic, advanced, floor
and getups union (24,467 clips, 55.8 h) disables the probe
(`probe_share=0`). One tile per 300 frames gives 45,150 probe worlds, 11
times the training environment. That exhausted a 32 GB RTX 5090 at the
first sweep and would slow training about two to three times. The 10-hour
campaign corpus needed about 10k worlds. Recent-failure focus is kept, so
the mix is 70% base and 30% recent. In the 5,000-update confirmation arms,
probe-only focus scored 74.6% contact-quality pass against 74.6% for the
baseline.

## Physical domain randomization

Use the selected combination below, rather than inheriting any source's entire
randomization configuration. Sensor noise and collection action noise remain
the separate choices specified earlier. These ranges change physical contact
or robot dynamics; they are not reset-pose perturbations or reference-command
corruption.

| Parameter | Selected distribution or range | Source |
| --- | --- | --- |
| Friction coefficient | Uniform [0.3, 1.2] | SM Table A.3, Decision |
| Joint calibration / motor-zero offset | Uniform [-0.01, 0.01] rad | SM Table A.3, Decision |
| Torso/base COM offset, x | Uniform [-0.025, 0.025] m | SM Table A.3, Decision |
| Torso/base COM offset, y | Uniform [-0.05, 0.05] m | SM Table A.3, Decision |
| Torso/base COM offset, z | Uniform [-0.05, 0.05] m | SM Table A.3, Decision |
| Restitution | Not targeted; MuJoCo's default critically damped foot contact (solref time constant 0.02 s, damping ratio 1) | Decision 2026-11-05, replacing the earlier fixed target 0.5 |
| Added base mass | Additive offset in [-3, 6] kg; not a total mass or a multiplier | ER Table II, Decision |
| Motor-strength scale | [0.8, 1.2] | ER Table II, Decision |
| PD-gain scale | [0.8, 1.2] | ER Table II, Decision |
| Joint-armature scale | [1.0, 1.05] | ER Table II, Decision |
| Mid-episode velocity pushes | Disabled throughout Stage 1 training | SM Appendix A, Decision |

Joint calibration and motor-zero offset name the same selected randomizer,
not two independently sampled offsets. Draw one persistent bias per joint;
positive bias means sensed position is physical position plus bias. Use it
once in position sensing and in the PD position error, not again as a separate
target offset. Rewards, physical-failure checks and physical-state replay use
true simulator coordinates. Do not bias velocity with a constant position
offset. Do not import Extreme-RGMT's broader
friction range, pushes or command perturbations along with its four selected
additional dynamics ranges.

Decision (owner, 2026-11-17): match BlinkMimic's randomization lifetimes before
the Stage 1 experiments. Draw friction and torso COM independently and
uniformly once per world at environment construction and retain them across
episode resets. Draw calibration bias, added torso mass, motor strength,
PD gain and armature independently and uniformly at each episode reset,
keeping them fixed throughout that episode. Friction and torso mass/COM use
per-env draws; calibration, motor strength, PD gain and armature use
per-actuator draws. Use one common scale for an actuator's Kp and Kd. A new
simulator on native resume gets new startup draws, consistent with restarting
live episodes rather than restoring them. This supersedes the previous
all-per-episode lifetime; ranges and context layout are unchanged.

Keep motor strength, PD gain and armature randomization in the default.
The rejected switch disabling them is not part of CQ.

Keep nominal action scales fixed. Apply the randomized PD gain to the PD
calculation, clip its torque to nominal effort limits, then multiply by the
motor-strength scale. Available effort therefore scales by the same strength
factor. Strength, gain and action scale must not cancel one another.

Apply added mass and COM offsets to `torso_link`, with COM offsets in its
local body axes. Scale its nominal central inertia by new mass divided by
nominal mass, retaining the nominal inertia orientation. Validate positive
mass and physically valid inertia throughout the selected ranges. These
rules are our porting choices, not a complete published ER inertia recipe.

Extend SuperMimic's simulator context to describe all selected realized
physical parameters, including the added dynamics and contact parameters.
The world model and privileged critic receive this context; the decoder does
not. Replay must retain the context associated with each physical transition,
and imagination must use the matching context. Do not introduce hidden
parameter changes within a modeled trajectory. Adding these randomizers is
an adaptation beyond SuperMimic's published three-parameter-group recipe.

BeyondMimic's original restitution is a PhysX material coefficient with no
MuJoCo equivalent. The earlier decision mapped a fixed target of 0.5 onto the
foot contacts' `solref` damping ratio (0.2764, calibrated by a single-foot
drop). MuJoCo soft contacts only rebound when underdamped, and this one made
standing feet chatter: with a checkpoint-12000 policy holding five quiet poses
for 10 s, the foot normal force varied 318 ± 144 N, about 10% of contact
samples sat on the friction cone and the pelvis slid 0.60–0.72 m. The same
policy with damping ratio 1 varied 318 ± 30 N and drifted 0.004–0.039 m;
more solver iterations, an elliptic cone or a no-slip pass did not help.
Decision (2026-11-05): drop the restitution target and use MuJoCo's default
critically damped foot contact (0.02 s, 1.0); its 1 m/s drop restitution is
about 0.12.

### Shoe randomization (experiment, 2026-11-11)

Our adaptation, not part of SuperMimic or Robo-GPC; the zero-shot evaluation
and the fine-tune results are in `docs/shoe-zero-shot-evaluation.md`. It is
off by default (`shoe_probability` 0, `shoe_context` false) and the defaults
leave training unchanged.

- With probability `shoe_probability` per reset both feet wear one parametric
  shoe pair (`asset_zoo/robots/dollhouse_g1/shoes.py`): sole, drop, toe and
  heel extension, width and added mass drawn uniformly from `shoes.RANGES`,
  which are placeholders until real sneakers are measured. The seven foot
  capsules per foot keep their count and move per world (`geom_pos`,
  `geom_quat`, `geom_size`, bounds); the foot inertials add a uniform-box shoe.
  Friction keeps the selected friction draw above and the contact time
  constant stays 0.02 s; softer contact is evaluated, not trained.
- `shoe_context` appends the six realized shoe parameters to the world-model
  and critic context (bare is all zeros), normalized over [0, range maximum].
  The decoder does not receive it, as for the other context.
- Rewards, the SuperMimic failure check, analytic soft termination and reset
  starts use the reference with its root raised by the shoe's flat-standing
  ankle raise, in real collection and imagination alike. The encoder keeps
  the unchanged reference, as on hardware.
- Fine-tune start (`init_from`): a resumable state without replay. Tracker,
  world model, critic, normalizers, Adam moments, sampler and iteration
  counter are loaded; new context inputs get zero weights, zero Adam moments
  and identity normalization, so the loaded networks compute exactly what the
  source computed. Replay refills from the 64-step collection-only start (a
  deviation from resuming with replay, forced by the 6 GB replay); the RNG
  restarts from `seed`. The learning-rate schedule continues from the loaded
  iteration.
- Checkpoints in Git (owner, 2026-11-13): the 183,061 baseline tracker and the
  shoe-adapted 203,061 tracker are committed with Git LFS under
  `models/stage1/`; other run outputs stay out of Git.

### Push-recovery episodes (experiment, 2026-11-19)

Our adaptation, not part of SuperMimic or Robo-GPC. It follows the design
"Push-recovery environments for a general motion tracker" (thread
T-19b4fcb0-747a-4ddc-bd1e-3d6a1fe785ab) and is off by default
(`push_share` 0): the defaults leave the CQ recipe, network widths and replay
unchanged. Code: `tasks/tracking/mdp/push.py`, evaluation
`tasks/tracking/rl/push_eval.py` (`gpc-evaluate-push`). Results are in
`docs/push-recovery-implementation.md`.

- Share and start state: a share of training resets, rising from
  `push_share_start` 5% to `push_share` (20% in the first run) over
  `push_share_ramp` updates, start from a standing frame of the training
  motions (both calibrated reference feet planted for ten frames, pelvis
  planar speed below 0.3 m/s). The reference holds that frame with zero
  velocity for the whole episode. Push episodes are excluded from the return
  sampler and focus statistics.
- Push: horizontal force on `torso_link` at its centre of mass, direction
  uniform in 360°, onset 0.3–1.0 s, duration 0.1–0.3 s, magnitude uniform
  from 50 N to a curriculum maximum that starts at 100 N and rises by 25 N up
  to 250 N whenever at least 80% of the last 200 or more push episodes within
  25 N of the maximum end without a fall. The actor never sees the push.
  The episode ends 1 s after the recovery window.
- Event state: each environment carries a 22-scalar push state (schedule,
  reference anchor, capture point and targets, air times, stance, window
  touchdowns, step paid). Replay stores it, so imagination advances the same
  pure function (`push.advance`) on imagined states. The world model receives
  the acting force in the pelvis frame (3 inputs, per 100 N); the critic gets
  23 privileged push features (force, phase, capture point, targets, stance).
- Capture point: ξ = c + ċ/ω₀, ω₀ = sqrt(g/z_c), from the whole-body centre of
  mass of the simulated (or imagined) state, with the randomized torso mass and
  COM offset, fixed 0.1 s after the push ends. When ξ lies at least 2 cm inside
  the convex hull of the stance soles there is no step target. Otherwise each
  foot's target is ξ plus that foot's current offset from the feet midpoint
  perpendicular to the ξ direction (hip width, not the midline).
- Recovery window, push start to push end + 1.5 s: pelvis and leg bodies
  leave the body-error means with a weight ramping 1 → 0 at the push and back
  to 1 by the window's end; whole-body pose terms keep at least half weight,
  velocity and anchor-position terms scale with the ramp (the held reference
  has zero velocity), and anchor orientation has a 15° deadband. The held
  reference's root follows the robot in position and yaw through the window,
  then stays: tracking re-anchors where the robot ended up. Inside the window
  only a fall ends the episode (pelvis below 0.4 m or torso tilt above 60°);
  imagination uses sigmoids of the same thresholds.
- Step reward, paid once per window at touchdown of a foot that was airborne
  at least 0.12 s: exp(-‖foot − target‖²/0.08²), foot = ankle-roll origin.
  There is no dense pull toward the target. A capture bonus at that
  touchdown is sigmoid(margin/1 cm) of ξ inside the new support.
- Anti-stutter: foot slide w·Σ_feet gate·|v_xy|², gate 1 when the lowest of
  heel/centre/toe sole probes is within 1 cm of the floor, fading to 0 at 3 cm.
  Touchdowns (lowest probe below 1 cm after being above) beyond two per window,
  or after under 0.12 s of air, cost a fixed amount. In normal tracking
  episodes the slide term uses a lower weight and only touchdowns of feet the
  reference has planted for five frames are charged. Tilt cost outside 15° and
  a CoM-speed settling reward in the window's last 0.5 s complete the terms.
- Imagination keeps the CQ contact bonus outside the window only.
- Weights (before `reward_scale`; tracking is at most 5 per step) were set by
  replaying the CQ seed-1 policy, trained without these terms, under pushes;
  see the implementation record. Values: step 20, capture 10, tilt 10,
  settle 1, extra touchdown 5, slide 1.2 in push episodes, slide 0.5 and
  unplanned touchdown 0.5 in tracking episodes.
- Push-only ablation (`push_shaping` false, 2026-11-19): the same push
  episodes, standing starts, held reference, push sampling, share ramp and
  force curriculum, the same world-model force input and privileged critic
  features, but the baseline objective. There are no event rewards or costs
  (step, capture, tilt, settle, touchdown, foot slide), no recovery-window fade
  or anchor-orientation deadband, no window-only fall check (the SuperMimic
  termination applies throughout) and no re-anchoring: the held reference stays
  at its original root pose. The curriculum still gates on push episodes ending
  without a failure, which is then survival under the baseline termination.
- Capture-point ablations (owner, 2026-11-19), both from the push run's
  overrides. A, no capture point: `push_step_weight=0 push_capture_weight=0`,
  everything else as the push run. B, slide and touchdown costs only:
  additionally `push_tilt_weight=0 push_settle_weight=0` and
  `push_recovery_window=false`, which keeps the baseline tracking reward,
  contact bonus and SuperMimic termination throughout (no fade, deadband or
  window-only fall check) but still re-anchors the held reference during the
  window, so the anchor-position term does not pull the robot back to its
  pre-push spot. B keeps the foot-slide and touchdown costs in push and
  tracking episodes at the push run's weights.

## Training-state preservation

Evaluation, recording and other side rollouts must preserve in-progress
training episodes. Snapshot physics and motion IDs/times, restore them in a
`finally` block, disable training-sampler side effects during the side rollout,
and leave episode counters and sampler slots unchanged. Break replay sequences
across the gap; do not reset training environments or zero episode counters.
Carry this invariant into the new trainer and demonstrate it with runtime
validation, not committed unit-test code. Seed nonzero episode progress,
motion clocks and counters, invoke the side rollout, and record before/after
state showing preservation. Follow the evidence policy in `AGENTS.md`.

## Training data and quick-run validation

Use the private Dollhouse Robotics 50-hour basic motion corpus,
[`dollhouserobotics/bones-seed-50hrs-dollhouse-g1`](https://huggingface.co/datasets/dollhouserobotics/bones-seed-50hrs-dollhouse-g1),
for Stage 1 validation training. Resolve and pin its revision before download;
verify the manifest, checksums, retarget joint mapping, rate and usable duration.
Do not substitute a smaller corpus or add advanced/floor/get-up datasets without
recording an explicit change of scope.

Recorded change of scope, 2026-11-05: the first full Stage 1 training run uses
the union of five private datasets, as Carlos requested, instead of the
50-hour corpus. `gpc-prepare-motions --datasets` pins them:
- `dollhouse-g1-bones-15hrs-basic` at `fe408321`
- `dollhouse-g1-bones-advanced` at `831bfecf`
- `dollhouse-g1-bones-floor` at `7f05f58f`
- `dollhouse-g1-getups` at `0079f8ca`
- `dollhouse-g1-crawl` at `f13d344d`

Decision (owner, 2026-11-07): remove erratic motion and retargeting snaps
from the corpus for every stage from here on. The
[motion-quality audit](motion-quality-audit.md) identified 380 clips, all of
which are removed: involuntary convulsing, acted shaking and one-frame joint
snaps of at least 1.5 rad. Its 1.0-1.5 rad review tier is kept. The new
revisions pinned by `gpc-prepare-motions` are:
- basic at `940f7173`, with 29 clips removed
- advanced at `230a5580`, with 313 clips removed
- floor at `164c84a2`, with 38 clips removed

Getups and crawl are unchanged. Runs before this decision used the
revisions listed above.

The 15-hour basic set is a byte-identical subset of the 50-hour corpus. The
advanced set excludes the 50-hour and floor clips, and floor excludes the four
clips it shared with the basic set. Clip names must be unique across the
union. All five store the same packed 30 Hz, 27-joint, tree-order layout as
the 50-hour corpus.

Decision (owner, 2026-11-17): the completed Stage 1 comparison used one
fixed 10-hour sample from the basic, advanced, floor, getups and crawl datasets
above, at the current quality-cleaned pinned revisions. Use the same selected
clips for every arm and seed. Record the exact clip/duration manifest before
launch. This changes the campaign corpus, not the default preparation CLI.
Reference-relative orientation and reference-action skip are excluded so all
decoder reference information still passes through FSQ.

CQ was selected from completed comparisons at seeds 1, 2 and 3 and 20,000
combined-recipe updates per seed. The campaign scripts and alternative recipe
definitions are not included in the accepted implementation. The 10-hour
selection remains reproducible with `gpc-prepare-motions --subset-10h`; its
conversion caches the per-clip reference contact flags used by CQ. Other
prepared datasets calibrate missing contacts once at trainer construction.

Decision (owner, 2026-11-06): from here on, every stage trains on all of the
data, with no held-out split. Evaluation clips and starting states come from
the training corpus. Runs before this decision (Stage 1, Stage 1.5
`stage15-contact-8000-con1` and the Stage 2 width-512 and width-1024 runs) used
a 5% source-group validation split. Since 2026-11-07, `prepare_motions.py`
sets `VAL_PERCENT = 0`, so newly prepared corpora mark every clip `train`.
Evaluation clips and Miniverse switcher references then come from the
training clips.

The code applies that decision from 2026-11-07: `VAL_PERCENT` is 0. Without
validation clips, evaluation, switcher references and standing poses come from
the training clips, and the world-model error is measured on all evaluation
rollouts, which never enter replay.

Recorded change of scope, 2026-11-07: the next Stage 1 run trains on the union
of four datasets, as Carlos requested: `bones-15h-basic`, `bones-floor`,
`g1-getups` and `g1-crawl`, at the revisions pinned then (15h basic `fe408321…`,
floor `7f05f58f…`, before the later corpus cleanup). The advanced set is
not included. Training uses all 11,324 clips (31.6 h) with no held-out split.

Record source IDs, retargeting, filtering and retained clips in a versioned
manifest. The dataset revision and filtering thresholds remain to be recorded.

Before a full run, check model prediction error on real transitions from
fresh rollouts, including multi-step windows, then check that policy updates
improve tracking in the real simulator rather than only in imagination. Measure FSQ code usage,
saturation and gradients through the encoder/decoder, alongside actuator
saturation and failure rates. Verify coordinate transforms and real/imagined
reward parity on matched states. Exercise timeout, clip-end and physical-failure
boundaries separately. The evaluation-state preservation regression above is
mandatory runtime validation; do not implement it as a committed unit test.
Numeric acceptance gates and the quick-run budget remain open.

## Miniverse metrics and checkpoint telemetry

**Owner exception, 2026-11-18:** Disable all Miniverse integration for the
remaining Stage 1 ablation campaign, including run creation, metric uploads,
source bundles and checkpoint publication. Use `--no-miniverse`, persist that
mode in `offline.json`, and retain local metrics, provenance, preservation
records and native policy/resume checkpoints. Preserve existing remote-run
bindings and undelivered spools without retrying them. Miniverse availability
or metric acknowledgements must not gate this campaign's completion or the
combined recipes. Training configurations, seeds and evaluation stay frozen.

These requirements apply to every stage and every training run, including
smoke, quick-validation and comparison runs. Implement them with the
`miniverse` package (`miniverse.init`, `run.log`, `run.checkpoint`,
`run.finish`). Each run's directory is its Miniverse run directory, based on
the run's source bundle; resume continues the same run from the same
directory and base. Serve runs with `miniverse serve` while training so the
user can watch them, and push a run to a private Dollhouse Robotics run on
miniverse.bot (`miniverse push`) only on request.

Log scalar metrics with explicit training steps and units throughout training.
Metrics stream to the run's Rerun metric files as they are logged, so
monitoring can distinguish a live run from stalled telemetry. Keep local logs
too. Record the resolved configuration, seeds, hardware, code/dependency
revisions, dataset manifest and robot asset identity in the run directory.

| Stage | Required metric coverage | Checkpoint Miniverse |
| --- | --- | --- |
| Stage 1 | Real tracking errors/returns, failure and episode-length statistics, one-step/multi-step model error on fresh real rollouts, actor/critic/model losses, FSQ usage/saturation, actuator saturation, joint-target jitter and standing-in-place drift, and throughput | Exact tracker encoder/FSQ/decoder inference path, selected robot and a working switcher over several named example references |
| Stage 1.5 | Stage 1 diagnostics plus challenging-skill acquisition, mastered-skill retention, role sample counts and consolidation loss | Exact refined tracker with selectable mastered and challenging references |
| Stage 2 | Training token loss, code statistics, closed-loop tracking/generation/failure metrics and throughput | Exact prior with frozen decoder and required sensor history, plus controls for its implemented conditioning |
| Future joystick-conditioned training | Task returns, command-following errors, failures and throughput, alongside relevant optimizer metrics | Exact policy with working joystick controls |

For every saved policy checkpoint, publish a corresponding Miniverse training
checkpoint at the same step, replacing the run's declared inference models
with that checkpoint's ONNX exports. Pin the robot/controller, sensor history,
FSQ scaling, actuation and small representative reference bank in the source
bundle. Export all models needed to run the policy, including frozen companion
models when applicable. Do not upload the full private training corpus or
unneeded world-model/optimizer data into an inference demonstration.

Native resumable checkpoints remain required. Keep optimizer, replay, sampler,
RNG, normalization and other training state in native storage; Miniverse
inference models are not a replacement. Associate native checkpoint/export
identities, step and the published `checkpoints/step-<N>/` directory in the
publication ledger. Make failed publications visible, retain them for retry on
resume and do not declare a checkpoint published until its `checkpoint.json`
is written.

Joint-target jitter is measured on physical position targets in rad/s, not on
normalized actions. Report the total target rate and the rate after a 5 Hz
second-order Butterworth high-pass, which isolates rapid command oscillation
from intended motion. Also report the fast-power fraction and the worst joint.
Measure them in the deterministic evaluation rollouts with sensor noise and
without exploration noise, excluding 0.5 s after each reset. At every policy
checkpoint, also hold five quiet upright validation poses for 10 s in native
MuJoCo, clean and with sensor noise. Report falls, pelvis and foot drift,
joint error and the same target rates. These are diagnostics, not rewards or
acceptance thresholds. The Miniverse controller reports the same total and
fast target rates live.

Validate native/export inference parity, then exercise the exact published
checkpoint in the served training view, including its task controls and
representative rollouts. Videos and static previews may supplement this but do
not replace the interactive checkpoint. Do not demonstrate different, stale or
placeholder weights. Any recording attached as evidence must match the
checkpoint.
Preserve in-progress training episodes during all export/evaluation/recording
side rollouts under the invariant above. Keep bundles and checkpoints private
unless public sharing is separately authorized, and never commit credentials.

## Stage 1 remaining implementation details

- Dataset revision/filter manifest and the unpublished sampler-estimator,
  historical-weight, within-bin and distributed-statistic details listed above.
- World-model feature normalization, state-loss scaling, simulator-context
  encoding and actuator-state requirements.
- Unpublished optimizer/network details, effective multi-GPU batch scope and
  the operational UTD accounting noted above.
- Any additional broad action clipping, actuator/deployment parity and hardware
  validation of the provisional neck parameters.
- Checkpoint/resume/export contracts, numeric validation gates and quick-run
  budget.

Do not resolve these gaps by copying the existing tracker wholesale. Record
implementation choices separately from paper values.

The Stage 1 implementation's resolution of these details (dataset revision
and manifest, sampler estimator, normalization, losses, UTD accounting,
foot contact parameters, action clipping, checkpoint/export contracts, validation
gates and budget) is recorded as engineering choices, not paper values, in
[stage1-implementation.md](stage1-implementation.md).

## Stage 1.5 acquisition and consolidation

Use Extreme-RGMT Stage II's acquisition/consolidation organization, adapted to
the SuperMimic model-based update selected above. This is not a reproduction
of its PPO algorithm. Keep the Stage 1 robot, observation/history, FSQ,
reward, physical-failure and randomization contracts unless a later explicit
decision changes them. Stage 1.5 does not train a generative prior.

### Stratification

Freeze the Stage 1 tracker for stratification. Partition source motions longer
than 10 seconds into 10-second clips and retain shorter motions as individual
clips, following ER Section IV-C. Handling of a trailing partial clip remains
to be specified; do not silently drop motion data.

Evaluate each clip with five randomized rollouts from its start, using the
selected Stage 1 reset perturbations, physical randomization and sensor noise.
Use deterministic policy outputs without collection action noise. A success
completes the clip without either selected SuperMimic physical failure. At
least four successes out of five assigns the clip to the mastered set; all
others enter the challenging set. These disjoint sets cover the evaluated
clips. Our failure criteria differ from ER's reported evaluation rule and are
an explicit adaptation. Completion at the 10-second clip endpoint is success,
not failure due to the coincident training timeout.

Record per-clip seeds, outcomes and the frozen checkpoint in a stratification
manifest. Evaluate without changing in-progress training episodes, counters,
motion clocks or sampler statistics, following the preservation contract
above. This initial partition is fixed for the first Stage 1.5 experiment;
periodic re-stratification is not part of the accepted baseline.

### Training roles and losses

| Component | Selected Stage 1.5 contract | Provenance |
| --- | --- | --- |
| Real environment allocation | 80% acquisition on challenging clips, 20% consolidation on mastered clips; integer rounding remains to be specified | ER allocation |
| Acquisition reset sampling | Stage 1 SuperMimic return-based sampler restricted and renormalized to challenging bins | Adaptation replacing ER's failure-bin sampler |
| Consolidation reset sampling | Uniform over mastered clips | ER uniform mastered-set sampling, explicit clip-level interpretation |
| Trainable tracker | Initialize from Stage 1; continue training the complete encoder, FSQ path and decoder | ER initialization with our representation |
| Consolidation reference | Separate frozen copy of the complete Stage 1 encoder/FSQ/decoder | ER frozen reference |
| Acquisition actor loss | SuperMimic negative imagined return, seeded only from challenging-motion experience | Adaptation replacing PPO |
| Consolidation actor loss | Squared action difference on real mastered-state histories against the frozen reference | ER action matching, adapted to our actor inputs |
| World-model fitting | Continue fitting on real transitions from both acquisition and consolidation roles | Model-based adaptation |
| Critic fitting | Initially fit imagined return targets from acquisition rollouts | Model-based adaptation |

Minimize \(L_{\mathrm{actor}} = L_{\mathrm{acq}} +
\lambda_{\mathrm{con}} L_{\mathrm{con}}\). Consolidation is the batch mean
of the squared Euclidean difference between current and frozen normalized
action vectors. Compare both policies on identical sampled noisy histories
and reference windows, including the same previous-action entries, with no
exploration noise added to either compared output. The reference computes
its own latent using its frozen encoder. Do not force the trainable encoder
to retain the same codes or add latent KL/code-matching losses.

Acquisition samples contribute the imagined-return actor loss; consolidation
samples contribute action matching, not an additional acquisition actor loss.
Retain motion/clip/role labels, sensor history, executed actions and realized
physical context in replay. The world model learns from both roles, rather
than discarding mastered-motion transitions. Carry the Stage 1 model and
critic into refinement; learning-rate, optimizer-state and replay-transition
policies at the stage boundary remain to be specified.

### Consolidation strength and STAR

Start with a fixed consolidation coefficient and calibrate it against the
BPTT objective's loss and gradient scales. No numeric coefficient is selected
yet. ER's PPO coefficient 0.3 is not automatically portable to this loss.
Do not enable its adaptive PACE coefficient in the initial baseline: with
fixed-step collection and immediate resets, the realized acquisition sample
ratio may remain near 80% regardless of progress, making the published
controller saturate rather than measure improvement.

Validate acquisition plus consolidation before testing STAR as a separate
experiment. The proposed STAR adaptation selects imagination starting states
from real acquisition trajectory fragments. It does not resample real
transitions directly into a PPO actor objective, and PPO-specific separate
advantage normalization is not part of the BPTT update. ER's top-5% fragment
selection and 25% resampling fraction are starting points for that experiment,
not enabled baseline settings. Fragment scoring, freshness and seed weighting
need a separate decision before STAR is implemented.

### Stage 1.5 validation and remaining decisions

Compare the frozen Stage 1 tracker with the refined tracker on both mastered
and challenging sets, using matched evaluation seeds. Report challenging-skill
completion gains and mastered-skill retention separately, alongside real
tracking rewards and model error. Apply the training-state preservation test
as a runtime validation scenario for stratification and all later evaluations,
without committing test code. Numeric acceptance gates remain open.

Still to specify: partial-clip handling; empty mastered/challenging-set
handling; environment rounding and optimization batch allocation; numeric
consolidation weight; stage-specific learning rates, budget, replay and
optimizer-state transition; and any later adaptive PACE or STAR experiment.

The Stage 1.5 implementation's engineering resolution of partial clips, empty
sets, role rounding and batch allocation, the replay/optimizer/learning-rate
transition and checkpoint identity is recorded, not as paper values, in
[stage15-implementation.md](stage15-implementation.md). The consolidation
weight, budget and acceptance gates remain uncalibrated and must be set
explicitly for each run.

## Stage 2 prior: accepted decisions

### Representation and source precedence

Freeze the final accepted Stage 1.5 tracker encoder and decoder for prior
training. Train only the observation encoder and causal token transformer.
Use Robo-GPC's 16 FSQ scalars with 7 levels, packed into groups of 4, giving
4 categorical tokens per control step and a vocabulary of 2401 per token.
Retain the selected integer-code export and decoder division by 3. Do not
substitute original GPC's 40 scalars, 9 levels, groups of 5, 6 layers or 4 heads.

### Width

The prior uses model width 1024 and feed-forward width 4096 (128 dimensions
per head with 8 heads), the original-GPC pair from GPC Table 10. Robo-GPC
Appendix A.3 specifies 3 layers and 8 heads but does not specify model or
feed-forward width.

Accepted (owner, 2026-11-06): continue Stage 2 at width 1024 and cancel the
width-512 run. Both full runs used the same teacher and corpus.

Accepted (owner, 2026-11-18): drop width 512 (feed-forward 2048), our smaller
candidate, which was judged not useful, and remove it from the code. The
matched-budget, generation-quality and deployment-latency width comparison
this section used to require is withdrawn. Width-512 checkpoints no longer load.

### Prior observations

Condition the prior on one current proprioceptive observation frame, not the
decoder's ten-frame sensor history. Use the selected 87-scalar per-frame
observation channels and order: 27 joint-position offsets, 27 joint velocities,
3 gyro values, 3 projected-gravity values and 27 previous-action values.
Previous action remains part of that single frame; do not add a separate
sequence of past FSQ outputs. Encode the frame into the transformer's
observation context using GPC-code's normalized-input MLP structure: linear
to model width, GELU, then linear to model width. Its hidden and output widths
are both 1024, preserving the source experiment's tie to model width.

This is our explicit single-frame decision following Robo-GPC's current-
observation conditioning, not a claim that the paper specifies our Dollhouse
87-dimensional layout. Keep the frozen action decoder's ten-frame history
unchanged. At each control step, generate the grouped codes autoregressively
conditioned on this observation and earlier grouped codes within that same
step, as in Robo-GPC Equation 2. Do not carry prior-step code tokens as an
additional transformer context.

### Generation sampling

Generate grouped codes autoregressively within each control step using nucleus
sampling with top-p = 0.9 and sampling temperature = 1.0. Apply temperature to
the categorical logits before computing the nucleus, renormalize the retained
probability mass, and draw a discrete token. Do not use greedy decoding or
untruncated categorical sampling as an equivalent substitute.

This selects the base-generation method described in Robo-GPC Sections 3.1
and 3.3. The numeric settings follow original GPC and the explicit decision
here; Robo-GPC does not publish those numbers. Its Section 3.4 Gumbel-Max
replacement is not the selected sampler. Do not substitute Gumbel-Softmax.

### Code-derived architecture and optimization

Adopt the following GPC-code values where Robo-GPC leaves details unspecified.
The experiment's explicit overrides win over generic class defaults. In
particular, label smoothing is 0.01, not the generic prior class's 0.001.

| Setting | Accepted Stage 2 value | Source or qualification |
| --- | --- | --- |
| Transformer depth / attention heads | 3 / 8 | RG Appendix A.3; overrides GPC-code |
| Activation | GELU | GPC-code |
| Positional encoding | Learned | GPC-code |
| Transformer normalization | Post-LayerNorm, matching the source PyTorch TransformerEncoderLayer | GPC-code |
| Transformer dropout | 0.1 during training; disabled for evaluation/generation | GPC-code |
| Observation normalization | Running mean/variance with statistics EMA decay 0.999; clamp normalized values to [-5, 5] | GPC-code; not weight EMA |
| Optimizer | AdamW | GPC-code |
| Learning rate | 1e-4 | GPC-code |
| Adam betas | 0.9, 0.999 | Inherited GPC-code optimizer defaults |
| Adam epsilon | 1e-8 | Inherited GPC-code optimizer default |
| Weight decay | 0.01 | GPC-code |
| Learning-rate schedule | Constant; no scheduler and no LR warm-up | Inspected GPC-code prior path |
| Training loss | Teacher-forced categorical cross-entropy, mean over examples and grouped-token positions | GPC-code |
| Label smoothing | 0.01 | GPC-code experiment override |
| Gradient clipping | Global norm 100 | GPC-code |
| Model-weight EMA | Disabled | Follow inspected GPC-code path, not original paper's reported 0.9 |

Observation-statistics EMA 0.999 must not be implemented as model-weight EMA.
Normalize the selected single-frame sensor input, not original GPC's SOMA
max-coordinate observation. Keep normalization state fixed during inference.
Preserve gradients through the observation encoder; no gradients enter the
frozen teacher or action decoder. No PPO critic, reward optimization, adaptive
KL scheduler or model-based imagination is part of this prior-training loss.

### Collection, minibatches and training limits

| Setting | Accepted Stage 2 value | Source or qualification |
| --- | --- | --- |
| Parallel simulator environments | 1024 per GPU by default | Adopt packaged GPC-code example; source recipe itself takes a CLI argument |
| Optimizer minibatch size | 1024 examples per GPU | Adopt packaged GPC-code example; source recipe itself takes a CLI argument |
| Collection horizon | 64 vector steps per iteration | GPC-code |
| Passes over each collected rollout | 1 shuffled pass | GPC-code, num_mini_epochs = 1 |
| Collection policy | Frozen final Stage 1.5 expert tracker | GPC-code expert-rollout method applied to our teacher |
| Collection action noise | Independent zero-mean Gaussian, standard deviation 0.0001 per normalized action dimension | GPC-code; replaces Stage 1's 0.1 only for Stage 2 collection |
| Data storage | Fresh rollout buffer per iteration; no persistent replay | GPC-code |
| Evaluation interval | Every 200 rollout-and-optimization iterations | GPC-code |
| Latest checkpoint interval | Every 1000 rollout-and-optimization iterations; also export inference checkpoint | Owner decision 2026-11-20; GPC-code uses 10 |
| Numbered checkpoint interval | Every 1000 rollout-and-optimization iterations | Inherited GPC-code default |
| Launcher maximum steps | 10000000000000 aggregate environment transitions | GPC-code CLI ceiling, not a selected full-training duration |

Collect observation/code pairs in the real simulator, not from the Stage 1
learned world model. The frozen encoder labels the reference window at the
same state/time as the prior observation, and its frozen decoder drives the
robot with those codes plus the selected tiny collection action noise. Retain
our Stage 1 sensor noise, physical randomization and task contracts; do not
replace them with SOMA's clean max-coordinate observations or task settings.
Retain episode progress between collection chunks and preserve state during
evaluation under the repository-wide invariant above.

At 1024 environments per GPU, a 64-step collection produces 65536 state/code
examples per GPU and one pass gives 64 minibatch updates. These are full
single-step training examples, not 64-frame transformer contexts. Distributed
training averages gradients across ranks; minibatch size is per rank and the
learning rate stays 1e-4 rather than inheriting Stage 1's GPU scaling rule.
Stage 1's default of 4096 real environments per GPU remains unchanged.

The source launcher describes its 10-trillion-transition default as "loads of
steps". Retain it only as an explicit launcher ceiling, not evidence of a paper
budget or an instruction to run that long. Specify finite quick-validation
and full-training budgets before launching runs. No separate model-only or
prior-only warm-up phase is added; the normal first 64-step collection precedes
the first supervised optimization pass.

### Accepted throughput decisions (2026-11-06)

These were accepted by the owner for the first full Stage 2 run. They are our
adaptations, not Robo-GPC or GPC-code settings.

- Environment groups: each GPU simulates 4 x 1024 environments, and each
  iteration trains on one 1024-environment block of the same 64-step
  collection. An iteration is still 64 consecutive steps of 1024 continuing
  episodes with one shuffled pass, but consecutive iterations come from
  different episode groups.
- Prior optimization uses TF32 matmuls; the frozen teacher, simulator-side
  calculations, evaluation and export stay FP32. Collection runs
  asynchronously, one rollout ahead of optimization.
- Decision (owner, 2026-11-19): prior optimization also runs the transformer
  feed-forward Linears, the output head and the observation-encoder Linears
  in BF16 (`bf16_linears`, on by default). Attention (see the attention
  decision below), LayerNorm, the residual
  stream, the token embedding and the loss stay FP32/TF32. Weights, optimizer
  state, checkpoints, evaluation, generation and export stay FP32. BF16
  autocast over the whole prior diverged and is not used. Run configurations
  written before this decision resume without BF16. Evidence is in
  [stage2-implementation.md](stage2-implementation.md) ("Speed experiments").
- Decision (owner, 2026-11-19): asynchronous collection on CUDA runs in the
  trainer process on its own CUDA stream (`stream_collect`, on by default)
  instead of a collector process. Collection stays FP32, one rollout ahead
  and unchanged in distribution; the collector shares the trainer's random
  generators. `stream_collect=false` restores the collector process, and run
  configurations written before this decision resume with it. Evidence is in
  [stage2-implementation.md](stage2-implementation.md) ("Stream collection").
- Decision (owner, 2026-11-19, revised the same day): prior optimization
  computes the 4-position attention directly in exact FP32
  (`attention_math`, on by default) instead of PyTorch's fused attention
  kernel. Evaluation, generation and export keep the plain FP32 layer. It
  trains to the same loss and held-out cross-entropy about 20–27 % faster per
  iteration. At 1000 iterations it had more falls than the fused kernel, so
  the first decision kept the fused kernel; over paired 4000-iteration runs
  the quality difference changed sign from checkpoint to checkpoint and
  averaged about zero, and no numerical difference between the two paths was
  found. Run configurations written before this decision resume with the
  fused kernel. BF16 attention projections (`bf16_attention`) stay off: they
  had worse closed-loop quality and were not rechecked over longer runs.
  Evidence is in [stage2-implementation.md](stage2-implementation.md) ("Attention options").
- The first full run used width 512 and no finite iteration budget; only the
  GPC launcher transition ceiling would have stopped it. Width 1024 replaced it
  (see Width).
- The latest-checkpoint interval is 200 iterations for that run instead of
  GPC-code's 10, because each exported checkpoint takes about four CPU
  minutes and a 70 MB upload. Numbered checkpoints stay at 1000.
- Owner decision, 2026-11-20: the default latest-checkpoint interval is 1000,
  the numbered interval. At 200 on one RTX 5090 each save and export cost
  about 1.5 s per 200 iterations (about 0.5% of wall time) and about 400 MB of
  disk, so disk filled at about 3.5% of 200 GB an hour. A crash now loses up
  to 1000 iterations. Stored run configurations keep their own interval.

### Prior quality evaluation

Judge a prior by closed-loop unconditional sampling, as Robo-GPC (Table 1,
Appendix A.5) and GPC (Table 9, Appendix C.3) do. Do not judge it by token loss.
Neither paper reports held-out token loss or a checkpoint-selection rule.
`gpc-evaluate-stage2-quality` reports:
- APD pose and root.
- The fallen-and-stuck rate, free and after 2.4 and 9.8 m/s pushes.
- Survival.
- Normalized jerk and mean acceleration.

The protocol and the first results are recorded in
[stage2-implementation.md](stage2-implementation.md). These measurements
are not acceptance gates. Numeric gates remain open.

### Checkpoint in Git

Decision (owner, 2026-11-13): the prior every CoLA task trains on, step 23000
of the run without bones-advanced (`stage2-w1024-noadv`), is committed with
Git LFS at `models/stage2/stage2_w1024_noadv_policy_0023000.pt`. Other Stage 2
run outputs stay out of Git.

### Remaining Stage 2 decisions

- Actual motion corpus, filtering and dataset coverage for expert
  collection, consistent with the earlier data-manifest contract.
- Finite quick-run and full-training budgets, numeric acceptance gates and
  selection of the winning width after the matched comparison.
- MJLab implementation and export/resume contracts, including frozen teacher,
  decoder history and observation-normalizer state.

Do not infer a missing historical paper setting from a regenerated example.
Future source updates must not silently change this pinned recipe.

The Stage 2 implementation's MJLab, teacher-checkpoint, export and resume
contracts (prior input frame, token packing, sampler formulation, observation
statistics state, expert reset sampling, checkpoint cadence and Miniverse
bundle) are recorded as engineering choices, not paper values, in
[stage2-implementation.md](stage2-implementation.md). The budgets, acceptance
gates, width selection and corpus coverage listed above remain open.

## Joystick RLFT (CoLA) on the Stage 2 prior

Decision (owner, 2026-11-06): implement joystick RLFT on the frozen Stage 2
prior, taking the commands and reward formulation from the G1 gpc steering
task (DollhouseRobotics/g1-gpc `src/dollhouse_g1/steering.py` and
`steering_training.py`, documented in its `docs/steering-rlft.md`). Use that
implementation's single-GPU settings unless listed below. These are G1 gpc
implementation choices, not paper-reported steering settings; the supplied
CoLA paper gives the tracking-reward forms and regularizer weights only.

| Component | Selected contract | Source |
| --- | --- | --- |
| Policy | Frozen Stage 2 prior and frozen Stage 1.5 decoder; trainable rank-32, alpha-64 DoRA adapters on every prior transformer layer, FiLM-conditioned on the 4-D local command; adapter scale `m` starts at zero | G1 gpc |
| Command | Commanded velocity (x forward, y left, m/s) in the commanded facing frame, plus the facing direction; both expressed in robot-yaw axes for the policy | G1 gpc |
| Command sampling | Speed uniform [0.2, 1.5] m/s, stop probability 0.1, uniform direction; facing changes with probability 0.5 to a uniform angle and anchors at the current yaw; resample every 100–250 control steps | G1 gpc |
| Reward | `exp(cos(facing error) - 1)` + `exp(cos(velocity direction error) - 1)` (zero below 0.1 m/s commanded or measured) + `exp(-0.5 ((speed - commanded) / 0.5)^2)` - 0.1 L2 physical joint-target change - 10 sum of soft-limit violation - 0.1 count of non-foot bodies above 1 N contact; no dt scaling | G1 gpc |
| KL regularization | Rollout reward minus 0.1 times the prefix-summed KL(adapted || base) at sampled prefixes; PPO adds its direct derivative | G1 gpc |
| Sampling | Full-support temperature-1 categorical over each token, not the Stage 2 top-p 0.9 nucleus, so PPO ratios are exact | G1 gpc |
| Episodes | 20 s timeout (bootstrapped); termination after 150 consecutive fallen steps (pelvis below 0.45 m or uprightness below 0.6) or a joint 1 rad beyond its physical range | G1 gpc |
| PPO | 4096 envs, 32-step rollouts, 4096 minibatches, 2 epochs, gamma 0.99, lambda 0.95, clip 0.2, AdamW 1e-4 for adapters and critic, clip-norm 25, centered (unscaled) advantages, stop actor updates after a minibatch's update KL exceeds 0.03, no entropy bonus. Superseded for new runs by the fast CoLA recipe below: 16-step rollouts, 2048 minibatches, actor LR 1e-3 | G1 gpc; fast recipe is ours |
| Critic | Four 1024-wide ReLU layers on the clean frame (prior-normalized), command and privileged base velocity, height, fallen-step and command-clock features | G1 gpc, adapted to our frame |
| Budget | 500 M transitions, about 3800 iterations | G1 gpc target |

Our adaptations: the robot, sensing, physical randomization, actuation and
50 Hz control are the Stage 1 contract the prior and decoder were trained on
(87-scalar noisy frame, calibration bias, ten-frame decoder history),
not the G1 gpc ProtoMotions observation. Resets are the default standing
pose with uniform yaw and ±0.02 rad joint noise on flat ground. The
action-rate term uses the physical target change of the executed normalized
action times the nominal action scale. No motion corpus or reference teacher
is used. Engineering choices are recorded in
[rlft-implementation.md](rlft-implementation.md).

### Fast CoLA recipe

Decision (owner, 2026-11-20): new joystick runs use a faster recipe by
default. The owner asked the same day to apply it to the crouch, Safe-Fall
and get-down tasks, which take the joystick PPO settings; it is the shared
`RlftCfg` default for all four. These are our adaptations, not G1 gpc,
Robo-GPC or paper settings. Commands, rewards, KL regularization, episodes,
critics, discriminators and the other PPO settings are unchanged.

- Actor (adapter) LR 1e-3; the critic stays at 1e-4. The source recipe's
  update KL was about 0.002 against the 0.03 early stop; at 1e-3 it is about
  0.005.
- 16-step rollouts over the same 4096 envs, with 2048-sample minibatches, so
  each epoch still makes 32 updates.
- `bf16_prior`: the frozen transformer and head Linears run from BF16 weight
  copies with FP32 accumulation, in rollout and PPO alike. Adapters, LayerNorm,
  attention, residuals, critic, decoder, checkpoints and export stay FP32.
- `fused_base`: the rollout evaluates the frozen base in the same cached pass
  as the adapted policy, and PPO reuses the shared first block.
- `compile`: `torch.compile` of PPO's teacher-forced logits and the token
  statistics. The CUDA policy step and the task's batched kinematics are
  replayed from CUDA graphs.
- Stored run configurations resume with their own values; those written
  before the throughput options resume with them off.
- Settings counted in iterations keep their values, so they cover half the
  transitions: Safe-Fall's and get-down's 500-iteration impact ramp, and
  checkpoint and evaluation intervals. Get-down's discriminator replay is
  still the latest 1,048,576 policy transitions (16 rollouts instead of 8),
  with the same discriminator updates per transition.
- The transition budgets are unchanged as caps; `--iterations` and the
  plateau rules set the practical budget.

Evidence on the `stage2-full-4ds-20261120` 17000 checkpoint, against the
source recipe on the same prior and code (one seed per task unless noted):

| Task | s/iteration, source → fast | Result |
| --- | --- | --- |
| Joystick | 5.11 → 1.6 (RTX 5090) | Eval reward 2.75 at 5 min and 3.5 at 24 min; the source recipe took 53 min to reach 2.75 |
| Crouch | 5.09 → 1.71 (shared 4 × 5090) | Success ≥ 0.95 at 9–15 min (two seeds) against 26 min, same final heights |
| Safe-Fall | 6.63 → 2.48 | Settled lying rate 1.0 at 4 min; task reward 2.61 at 25 min against 2.40 for the source recipe at 56 min. The two recipes settle in different poses: fast lies lower (torso 0.068 m against 0.122 m) with a higher peak floor force (about 2.0 kN against 1.23 kN) and lower peak wrist force (0.14 kN against 0.55 kN), close to the earlier accepted Safe-Fall run (1.82 kN, 0.053 m) |
| Get-down | 8.01 → 3.11 | Settled on-back rate 0.99 at 5 min against 0.81 at 13 min. Both recipes oscillate between on-back and standing evaluations, as run B did |

See [rlft-implementation.md](rlft-implementation.md) and the task
implementation documents ("Speed experiments").

### Idle gaze extension

Decision (owner, 2026-11-10): at zero commanded speed the joystick policy
should stand still and look around naturally. Extend the task with a gaze
command and idle-only rewards. These are our choices, not G1 gpc or paper
settings; the rest of the joystick contract above is unchanged.

| Component | Selected contract |
| --- | --- |
| Command | 7-D local command: the 4-D velocity and facing, plus the gaze direction's horizontal (cos, sin) in robot-yaw axes and its pitch (rad, positive up). The gaze is a yaw offset from the commanded facing and a pitch |
| Command sampling | Stop probability 0.3 (G1 gpc 0.1); a zero-speed command lasts 150–500 control steps, a moving one 100–250. Every new command looks straight ahead. While stopped, a new look target is drawn every 75–200 steps: centred with probability 0.25, else yaw uniform in ±1.0 rad and pitch uniform in [−0.3, 0.2] rad. Moving commands always look straight ahead |
| Gaze reward | `exp((cos(gaze error) − 1) / 0.25)` between the head link's forward (x) axis and the world target direction, at every step. The first run used width 0.1 |
| Neck | The two neck joints follow the gaze command analytically: pan and tilt that point the head's x axis along the commanded direction, solved through the pelvis orientation and the waist yaw, roll and pitch joints (pan clamped to ±1.5 rad, tilt to ±0.6 rad). The executed neck targets replace the decoder's neck outputs in training and in the exported model. The CoLA's observation shows the neck at the pose its own previous neck action commanded, at rest, so the prior and decoder never see neck poses absent from their corpus |
| Gaze slew | The gaze command moves toward each new look target at 1.5 rad/s instead of jumping, in training and in the controller |
| Arm posture | −0.05 per rad² of summed squared shoulder, elbow and wrist offsets from the default pose, at every step (added for the second run) |
| Idle rewards | Once a zero-speed command is faced within 0.35 rad: `exp(−(pelvis speed / 0.1 m/s)^2)` and −1 per m/s of summed planar ankle-roll link speed. Turning in place is not penalized for stepping |
| Controller | While standing, a look stick aims the gaze; when it is centred and auto look is on (default), the controller draws look targets from the training distribution |
| Checkpoint in Git (owner, 2026-11-13) | The second gaze run's final policy checkpoint (iteration 2100, on the no-advanced Stage 2 prior step 23000) is committed with Git LFS at `models/joystick/joystick_gaze_s2noadv_23000_policy_0002100.pt`. Other run outputs stay out of Git |

The head-pan action reaches only ±0.5 rad (action scale 0.1, clip 5), so
larger look angles need waist yaw. The prior and decoder are frozen; whether
they can express head and waist turns while standing is measured, not
assumed.

Revision (owner, 2026-11-11, after the first run): the first policy stood
still but did not look. Its waist yaw plus head pan moved over 0.07 rad while
targets moved over 0.56 rad, and it raised both arms forward to shoulder
height while idle. The owner asked to fix this and iterate until the idle gaze
works. The reward now measures gaze in the pelvis frame, so turning the pelvis
toward a target no longer helps. It has a wider kernel that still gives a
gradient at 1 rad errors, twice the weight, and an arm-posture penalty.
Evaluations report `idle/offcenter_look_error_rad`: the head-from-pelvis yaw
error on look targets more than 0.3 rad off centre, the targets the mean gaze
error hid.

Second revision (same day): both reward-only runs (KL weights 0.1 and 0.03)
kept the off-centre look error at the prior's 0.63 rad through iteration 400.
A probe of the frozen decoder over idle standing histories explained it.
Whatever codes it is given, the decoder's head-pan target stays between
−0.08 and +0.15 rad. Waist yaw can reach about ±0.75 rad, but the prior
samples only −0.09 to −0.02 rad while standing. Fine-tuning the token policy
therefore cannot turn the head from standing. The neck
therefore follows the gaze command analytically and is hidden from the CoLA's
observation (table above). The gaze reward is back in the world frame,
because the body no longer gains anything by turning toward a target. With the
neck aiming at the world target, `idle/offcenter_look_error_rad` is the
world gaze error on targets more than 0.3 rad off centre.

Correction (2026-11-11): an earlier version of this revision said the motion
corpus has no neck motion. A check of the `head_pan_joint` and
`head_tilt_joint` channels (`dps`) at the pinned revisions shows that is false
for every dataset except g1-crawl, whose neck is exactly zero:

| Dataset | Hours | Clips with head-pan range > 0.1 rad | Head-pan \|p99\| / max | Standing frames: \|pan\| p90, share > 0.2 rad |
| --- | --- | --- | --- | --- |
| bones-15h-basic | 15.66 | 64% | 0.18 / 0.64 rad | 0.08 rad, 0.9% |
| bones-floor | 15.67 | 82% | 0.57 / 1.05 rad | 0.08 rad, 1.7% |
| bones-advanced | 24.54 | 65% | 0.43 / 1.25 rad | 0.11 rad, 4.7% |
| g1-getups | 0.17 | 98% | 0.70 / 1.54 rad | — |
| g1-crawl | 0.09 | 0% (all zero) | 0 / 0 rad | — |

Standing frames have pelvis planar speed below 0.1 m/s and pelvis height
above 0.6 m. Head tilt sits around +0.29 rad (looking down) in every bones
set. The decoder limit measured above stands. Its likely causes are small
head turns in standing reference motion and the tracking reward's weak head
signal: there is no joint-position term, and the head is one of 15 bodies in
the orientation mean. This is a hypothesis; no tracker run has tested it.

### Floor starts and upright reward (proposed)

Owner request (2026-11-21): train the joystick CoLA more explicitly to be
upright when idle, so it gets up from the floor, including with no movement
command. Implemented as off-by-default `ColaCfg` options (our adaptation, not
G1 gpc); not yet the default:

| Component | Selected contract |
| --- | --- |
| Floor starts | `floor_start_fraction` of resets (0.25 in the validation run) start from motion-archive frames the task counts as fallen (pelvis below 0.45 m or uprightness below 0.6), 200,000 frames drawn with a fixed seed from the prepared archive (`gpc-train-rlft --motions`), turned to a uniform heading, lifted 0–2 cm, ±0.05 rad joint offsets, archive velocities |
| Floor commands | `floor_idle_probability` 0.75 of floor starts begin with a stop held for a sampled idle duration; the rest keep the sampled command |
| Floor grace | Fallen termination after `floor_grace_steps` 400 (8 s) until the episode is first upright, then the usual 150 |
| Upright reward | With `upright_weight` > 0, the facing, direction, speed, gaze and stillness terms are multiplied by u = clamp(pelvis height / 0.65 m, 0, 1) × clamp(pelvis uprightness, 0, 1), and `upright_weight` × u is added (1.0 in the validation run). u is 1.0 standing |
| Evaluation | With floor starts, each evaluation adds 128 seeded fallen starts under a held stop: get-up rate (pelvis above 0.6 m and uprightness above 0.85, alive, at 8 s), time to first upright. The standard evaluation keeps standing starts |

Results are in [rlft-implementation.md](rlft-implementation.md), "Floor
starts and upright reward".

## Crouch CoLA on the Stage 2 prior

Decision (owner, 2026-11-09): train a new CoLA adapter on the latest frozen
Stage 2 prior with a simple reward for holding the pelvis and torso at the
heights they have when crouching. These are our settings; no paper or G1
gpc source defines this task.

| Component | Selected contract |
| --- | --- |
| Policy | The joystick task's adapters, PPO, KL regularization, sampling, critic and Stage 1 sensing; the FiLM task input is a constant 1 (no user command) |
| Targets | Pelvis free-joint height 0.52 m and `torso_link` nominal centre-of-mass height 0.71 m: forward kinematics of a balanced crouch with flat feet, knee 1.8 rad, ankle pitch -0.75 rad and the whole-body CoM over mid-foot (standing is 0.75 m and 0.98 m) |
| Reward | `exp(-0.5 ((z_pelvis - 0.52) / 0.15)^2) + exp(-0.5 ((z_torso - 0.71) / 0.15)^2)` with the joystick regularizers (-0.1 L2 physical joint-target change, -10 soft-limit violation, -0.1 count of non-foot bodies above 1 N); no dt scaling |
| Episodes | Joystick resets and 20 s timeout; fallen is pelvis below 0.30 m or uprightness below 0.6, terminated after 150 consecutive fallen steps or a joint 1 rad beyond its range |
| Evaluation | Success after 8 s: alive, not fallen and both heights within 0.05 m of target |
| Budget | At most 2000 iterations (262 M transitions); stop earlier at plateau |
| Stay in place (owner, 2026-11-10) | Added to the reward: `-1.0 * yaw_rate^2 - 2.0 * ‖v_xy‖^2`, world yaw rate (rad/s) and pelvis world planar velocity (m/s). The first run's checkpoint turned 25–48° while crouching from standing; evaluation reports heading change and drift from the reset pose |
| Telemetry (owner, 2026-11-10) | The stay-in-place run trains without Miniverse while Miniverse is failing (`--no-miniverse`): local metrics, native checkpoints and checked exports only, no published checkpoints. Superseded 2026-11-18: every run writes a local Miniverse run directory with `miniverse-sdk` 0.9, and `--no-miniverse`/`--offline` are removed |
| Checkpoint in Git (owner, 2026-11-13) | The stay-in-place run's final policy checkpoint (iteration 1700) is committed with Git LFS at `models/crouch/crouch_stay_s2noadv_23000_policy_0001700.pt`; `.gitattributes` tracks `models/**/*.pt` with LFS. Other run outputs stay out of Git |

Decision (owner, 2026-11-09, after run A learned a deep squat): relaunch
with the chest-up factor on the pelvis term, the larger reference set,
gradient penalty 10 and the policy replay buffer (run B).

Engineering choices and runs are recorded in
[crouch-implementation.md](crouch-implementation.md).

## Safe-Fall CoLA RLFT on the Stage 2 prior

Decision (owner, 2026-11-08): implement the Robo-GPC Safe-Fall task on the
frozen Stage 2 prior, with the joystick-rollout start states recorded from
the latest trained joystick CoLA (run `rlft-cola-s2noadv-23000`, checkpoint
2500, on Stage 2 `stage2-w1024-noadv` checkpoint 23000), trained on a single
Vast RTX 4090 or 5090, whichever is cheaper with decent network.

| Component | Selected contract | Source |
| --- | --- | --- |
| Policy | Frozen Stage 2 prior and decoder; CoLA adapters (joystick RLFT rank, alpha and initialization) FiLM-conditioned on the task input | RG §3.1, A.4; joystick RLFT |
| Adapter task input | Five newest frames of torso orientation (gravity in the torso frame) and torso angular velocity, from the pelvis IMU and joint encoders through forward kinematics; the prior keeps its proprioceptive input. Superseded paper setting: RG A.4 also gives torso/pelvis/head heights and pelvis linear velocity, removed by the owner on 2026-11-22 (below) | RG A.4, reduced |
| Starts | Random archive time with root pose, velocity and joint perturbations; 50% replaced by joystick-rollout states (standing, moving, disturbed); archive supplies starts only | RG A.4 |
| Corpus | The prior's corpus: bones-15h-basic, bones-floor, g1-getups, g1-crawl at the filtered revisions | RG A.4 ("full motion dataset"), Decision |
| Reward | Table 4 terms, weights and thresholds; impact weights ramp up from 0.0002, 0.0004, 0.0004 | RG Table 4 |
| KL | 0.05 times KL(adapted ‖ unconditioned prior) | RG A.4, Eq. 5 |
| Envs and PPO | 4096 envs; otherwise the joystick RLFT PPO settings | RG A.4; joystick RLFT |
| Evaluation | Pre-fall state, push 0.6 or 1.0 m/s in four directions or none, then the controller; peak floor contact force against damping mode | RG §4.4 |

The paper gives no reward kernels, lying gate, frames, impact-ramp length,
episode length, termination, perturbation magnitudes or training budget.
Our choices are recorded in
[safe-fall-implementation.md](safe-fall-implementation.md): 5 s bootstrapped
episodes without fall termination with episode clocks staggered at start
(owner decision 2026-11-08, after synchronized resets in the first run), the Stage 1 reset perturbations, a
500-iteration linear impact ramp, clean task observations, and a budget of
at most 2000 iterations (262 M transitions) with a plateau stop.

Checkpoint in Git (owner, 2026-11-15): run B's final checkpoint 2000 is
committed with Git LFS at `models/safe-fall/safe_fall_policy_0002000.pt`.
Other run outputs stay out of Git.

### No state estimation in CoLA inputs

Decision (owner, 2026-11-22): no CoLA policy input may depend on state
estimation (base position, height or linear velocity, odometry). The
joystick, crouch and Stage 1 proprioceptive frames already satisfy this. The
Safe-Fall and get-down task frame drops the torso, pelvis and head heights
and the pelvis linear velocity (12 to 6 scalars per frame, 60 to 30 over
five frames); the critic receives them as privileged training-only features
instead. Earlier Safe-Fall and get-down checkpoints are not compatible and
are refused when loaded. Validation: every CoLA export graph returns
bitwise-identical outputs when base position, height and linear velocity in
its `robot_state` input change (`rlft-implementation.md`, "No state
estimation").

## Get-down CoLA RLFT with AMP on the Stage 2 prior

Decision (owner, 2026-11-09): train a new CoLA task on the latest frozen
Stage 2 prior (`stage2-w1024-noadv` checkpoint 23000) that gets the robot
onto the floor on its back slowly and naturally from wherever it is, with an
adversarial motion prior (AMP) reward against a smooth get-down-on-back
motion from the Dollhouse floor dataset, a pelvis-height reward and the
Safe-Fall force (impact) rewards; trained on a single Vast RTX 4090 or 5090,
whichever is cheaper with decent network. These are our settings; AMP
follows Peng et al. 2021.

| Component | Selected contract |
| --- | --- |
| Policy, starts, task input, episodes, KL, PPO | Safe-Fall CoLA (joystick-rollout and archive starts, five-frame task input, staggered bootstrapped episodes, 0.05 KL), with 8 s episodes |
| AMP reference | Five bones-floor `spread_out_R_001` takes (`A428_M`, `A429`, `A429_M`, `A430`, `A430_M`; standing, squat, roll onto the back, lie still), each cropped 1.5 s before it leaves the back. Run A used `A429` and its mirror only |
| AMP | Discriminator on consecutive-frame transitions of an 85-scalar frame; LSGAN with gradient penalty 10 (run A: 5); policy samples drawn from a replay buffer of the latest 1,048,576 policy transitions (run A: latest rollout only); style reward `max(0, 1 - 0.25 (D - 1)^2)`, weight 1.0 |
| Pelvis height | Linear from 0 at 0.78 m to 0.5 at the reference's lying height 0.10 m and below, times the chest's upward component clamped to [0, 1] (run A: no chest factor) |
| Forces and regularizers | Safe-Fall whole-body, torso and wrist impact terms with their ramp; action rate 0.1; joint limits 10.0. Safe-Fall posture terms off |
| Evaluation | Safe-Fall push evaluation; adds settled on-back rate, settled pelvis height and peak downward pelvis speed |
| Budget | At most 2000 iterations (262 M transitions); stop earlier at plateau |
| Checkpoint in Git (owner, 2026-11-13) | Run B's checkpoint 1000 is committed with Git LFS at `models/get-down/get_down_b_policy_0001000.pt`. Other run outputs stay out of Git |

Decision (owner, 2026-11-09, after run A learned a deep squat): relaunch
with the chest-up factor on the pelvis term, the larger reference set,
gradient penalty 10 and the policy replay buffer (run B).

Engineering choices and runs are recorded in
[get-down-implementation.md](get-down-implementation.md).

## Head model for the 25-DoF GPC

Request (owner, 2026-11-21): the 25-DoF run holds both neck joints at zero. A
separate small model learns from the reference corpus what the head does
given the body and drives the neck on the real robot next to the Stage 2
prior. These are our settings; no paper defines this model.

| Component | Selected contract |
| --- | --- |
| Inputs | Onboard only: 25 body joint positions minus the default pose, their velocities, pelvis gyro and projected gravity, 10 frames 0.1 s apart; optionally the step's 16 FSQ codes / 3. Never the head itself |
| Interface | The body policy's interface has no neck joints; it receives the robot state with the neck at zero and at rest, as in training. The head model's targets go straight to the neck actuators |
| Model and loss | MLP 2 x 256, L2 on pan/tilt angles, SM Table A.1 sensor noise on inputs |
| Filter | Two cascaded one-pole 4 Hz low-passes, 3 rad/s rate limit and MJCF joint limits (the plan's single stage left tilt jerk above the reference head's) |
| Data | Head-intact four-dataset corpus with a 10 % `sha256(group)` held-out split; half of each batch comes from native-MuJoCo rollouts of the 25-DoF Stage 1 tracker with the neck fixed, labelled with the reference head |
| Selected (2026-11-21) | Body history with the rollout mix, without codes (`head-body-mix`). The code variants did not beat it in closed loop |

Engineering choices, runs and evidence are recorded in
[head-model-implementation.md](head-model-implementation.md).
