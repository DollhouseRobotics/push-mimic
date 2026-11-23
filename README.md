# push-mimic

push-mimic is a SuperMimic motion tracker for the Dollhouse G1
(`g1_body25_head2`) on [MJLab](https://github.com/mujocolab/mjlab), trained
with push-recovery episodes. Training is model-based: SuperMimic's world-model
imagination plus real-simulator collection. The repository compares four
recipes:

| Recipe | What it adds to tracking |
| --- | --- |
| `baseline` | nothing; no push episodes |
| `push-only` | push episodes with the baseline rewards and termination |
| `touchdown` | push episodes plus foot-slide and touchdown costs, with no capture-point target |
| `capture-point` | the full recipe, with a capture-point step target, a recovery window and the costs |

[docs/push-mimic-spec.md](docs/push-mimic-spec.md) is the specification.
It covers the architecture, the recipes, the comparison protocol and what
changed from gpc-mjlab.

## Setup

```bash
uv sync --extra cu130   # CUDA 13 (Warp 1.19 needs a CUDA 13 driver)
uv sync --extra cpu     # CPU-only tools
```

The dependencies include the private `DollhouseRobotics/robots` repository,
so Git needs GitHub access.

## Data

```bash
uv run push-mimic-prepare-motions --datasets bones-15h-basic \
  --source data/src --output data/motions
```

This downloads `dollhouserobotics/dollhouse-g1-bones-15hrs-basic` from
Hugging Face (`HF_TOKEN`), retargets it into the prepared motion library and
writes `data/motions/manifest.json`.

## Train

```bash
uv run push-mimic-train --motions data/motions --run-dir runs/touchdown \
  --iterations 8000 --recipe touchdown
```

Each run directory is a local Miniverse run. It holds the metrics, the
published checkpoints and the resumable state. Running the same command
again resumes the run. Watch a run with `uv run miniverse serve runs`, which
binds to loopback only.

## Evaluate

```bash
# Push recovery: falls, touchdowns, landing to the capture-point target, foot slide
uv run push-mimic-evaluate-push --motions data/motions --out runs/push-eval \
  --checkpoint touchdown=runs/touchdown/checkpoints/policy_0008000.pt \
  --pose walk_fast_forward_grab_normal_001__A006_M:88 --repeats 8 --jitter-deg 15

# Clean tracking quality (the tracker success metric)
OMP_NUM_THREADS=1 uv run push-mimic-evaluate-contact-quality --motions data/motions \
  --checkpoint runs/touchdown/checkpoints/policy_0008000.pt --out runs/cq-touchdown --workers 8
```
