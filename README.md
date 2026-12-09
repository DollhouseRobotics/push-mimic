# push-mimic

[![Two G1 trackers pushed backward at 50 to 250 N: the baseline in grey and the push-trained policy in orange, with each robot's step count and foot slide](docs/assets/push-mimic-preview.webp)](https://www.dollhouserobots.com/posts/push-mimic)

Article: [Push events in SuperMimic-based trackers](https://www.dollhouserobots.com/posts/push-mimic)

push-mimic adds push-recovery training to a
[SuperMimic](https://supermimic.github.io/) motion tracker for the Dollhouse G1
(`g1_body25_head2`, 25 actuated joints plus a two-joint head held at zero), on
[MJLab](https://github.com/mujocolab/mjlab).

SuperMimic trains the tracker through a learned, deterministic world model and
drops BeyondMimic's root-velocity pushes, because a velocity override is a
state discontinuity the world model cannot predict. push-mimic models a push
as what it is: a horizontal force on the torso for 0.1–0.3 s. The simulator
applies the force, and the world model receives it as an input (in the pelvis
frame, per 100 N), so imagined rollouts reproduce the push. The actor never
observes the force.

Trackers trained without pushes do not fall when a standing robot is pushed,
but they stutter-step and slide their feet a long way before they settle. With
pushes and a foot-slide cost, the robot takes a few clean steps instead, and
clean motion tracking is unchanged.

## How push training works

- A share of training resets (ramping from 5% to 20% over the first 3,000
  updates) start from a standing frame of the motion corpus. The reference
  holds that frame.
- Each of those episodes gets one horizontal push on `torso_link`, in a
  uniform direction, 0.3–1.0 s into the episode, lasting 0.1–0.3 s. Its force
  is drawn from 50 N up to a curriculum maximum that starts at 100 N and rises
  in 25 N steps to 250 N.
- During recovery, the held reference re-anchors to the robot's position, so
  the robot can step away from its original spot instead of being pulled back.
- A foot-slide cost penalizes horizontal travel of planted feet.

[docs/push-mimic-spec.md](docs/push-mimic-spec.md) is the specification. It
covers the architecture, the recipes, the comparison protocol and what changed
from gpc-mjlab.

## Recipes

`push-mimic-train --recipe` takes the four base recipes. The ablations set
fields on top of them with `--set`.

| Run | How to train it | What it adds to tracking |
| --- | --- | --- |
| `baseline` | `--recipe baseline` | nothing; no push episodes |
| `push-only` | `--recipe push-only` | push episodes with the baseline rewards and termination |
| `touchdown` | `--recipe touchdown` | pushes, foot-slide and touchdown costs, re-anchoring |
| **`slide-only`** (recommended) | `--recipe touchdown --set push_touchdown_weight=0 push_track_touchdown_weight=0 push_follow_yaw=true` | pushes, foot-slide cost, re-anchoring |
| `capture-point` | `--recipe capture-point` | full recipe: a reward for stepping near the capture point at touchdown, capture, tilt and settle terms, a recovery window, foot-slide and touchdown costs |
| `cp-tilt5` | `--recipe capture-point --set push_tilt_deadband_deg=5` | the full recipe with a 5° torso-tilt deadband |

`slide-only` is the recipe merged into gpc-mjlab's Stage 1 training. A second
seed reproduced it within about 0.25 touchdowns and 0.03 m of slide.

## Results

Arms-down standing pose, 250 N pushes in 4 directions × 8 headings
(32 rollouts), 0.2 s each, in native MuJoCo at update 8,000, one seed per
policy. Clean tracking is the contact-quality pass rate over the 7,180
ten-second windows of the 15-hour corpus.

| Policy | Falls | Touchdowns | Planted-foot slide (m) | Landing to capture point (m) | Peak torso tilt | Clean tracking |
| --- | --- | --- | --- | --- | --- | --- |
| `baseline` | 0% | 5.53 | 0.59 | 0.20 | 19.1° | 99.2% |
| `slide-only` | 0% | 2.62 | 0.10 | 0.18 | 11.4° | 99.5% |
| `cp-tilt5` | 0% | 2.09 | 0.10 | 0.10 | 10.5° | 99.6% |

Over 8 other standing poses, the baseline falls in 6% of 250 N pushes and the
push-trained policies never fall. Every run, every force from 50 to 250 N, the
heading probes and the push-share sweep are in
[docs/results-2026-11-23.md](docs/results-2026-11-23.md). The world model's
accuracy on pushed transitions is in
[docs/gpc-mjlab/push-recovery-implementation.md](docs/gpc-mjlab/push-recovery-implementation.md#world-model-accuracy-on-pushed-transitions-2026-11-20).

## Checkpoints

Every run's update-8000 checkpoint is on Hugging Face at
[dollhouserobotics/push-mimic](https://huggingface.co/dollhouserobotics/push-mimic),
one branch `run/<run>` per run: the native `policy_0008000.pt`, a Miniverse ONNX
export, the resolved `config.json`, metrics and evaluation outputs. The
backward-push rollouts behind the article's videos are under `rollouts/` on its
`main` branch.

## Setup

```bash
uv sync --extra cu130   # CUDA 13 (Warp 1.19 needs a CUDA 13 driver)
uv sync --extra cpu     # CPU-only tools
```

## Data

```bash
uv run push-mimic-prepare-motions --datasets bones-15h-basic \
  --source data/src --output data/motions
```

This downloads `dollhouserobotics/dollhouse-g1-bones-15hrs-basic` from
Hugging Face (`HF_TOKEN`), retargets it into the prepared motion library and
writes `data/motions/manifest.json`. The runs above used revision `940f7173`.
The dataset is private.

## Train

```bash
uv run push-mimic-train --motions data/motions --run-dir runs/slide-only \
  --iterations 8000 --recipe touchdown \
  --set push_touchdown_weight=0 push_track_touchdown_weight=0 push_follow_yaw=true
```

Each run directory is a local Miniverse run. It holds the metrics, the
published checkpoints and the resumable state. Running the same command
again resumes the run. Watch a run with `uv run miniverse serve runs`, which
binds to loopback only. An 8,000-update run takes about 2 hours on one
RTX 5090.

## Evaluate

```bash
# Push recovery: falls, touchdowns, landing to the capture point, foot slide, tilt
uv run push-mimic-evaluate-push --motions data/motions --out runs/push-eval \
  --checkpoint slide-only=runs/slide-only/checkpoints/policy_0008000.pt \
  --pose walk_fast_forward_grab_normal_001__A006_M:88 --repeats 8 --jitter-deg 15

# Clean tracking quality (the tracker success metric)
OMP_NUM_THREADS=1 uv run push-mimic-evaluate-contact-quality --motions data/motions \
  --checkpoint runs/slide-only/checkpoints/policy_0008000.pt --out runs/cq-slide-only --workers 8
```

## Working on this project

Read [AGENTS.md](AGENTS.md) for training hosts, checkpoint storage and
validation policy.

## License

Apache License 2.0. See [LICENSE](LICENSE). The code and any trained models are
provided as is, without warranty of any kind. Nothing here has been validated
as safe on a physical robot; take every precaution when deploying a policy on
hardware.
