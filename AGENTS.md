# Agent guidance

## Specification and scope

Read [the push-mimic specification](docs/push-mimic-spec.md) before changing
training behavior. It lists what push-mimic changes from gpc-mjlab; the
gpc-mjlab documents under `docs/gpc-mjlab/` describe everything else. Preserve
accepted decisions and distinguish SuperMimic paper settings, public-code
defaults and our adaptations. Record new agreed decisions in the spec.

Implement only the work requested in the current task. Do not launch full
training, provision paid compute or modify shared infrastructure without the
required authorization and budget.

## Training hosts

Training speed depends on the host CPU as well as the GPU. Real collection is
an eager Python loop that launches many small GPU operations per environment
step, so a slow CPU leaves the GPU waiting.

- For training, prefer single-GPU hosts with a fast desktop CPU, such as an
  AMD Ryzen 7000 or 9000 series part (for example Ryzen 7 7800X3D or
  Ryzen 9 7950X), when the offer costs no more than about 15% above the
  cheapest suitable offer. Vast offers report `cpu_name`. Server and
  workstation CPUs (EPYC, Xeon, Threadripper PRO) and Zen 2 Ryzen 3000 parts
  are slower per thread.
- Measured on RTX 5090 hosts with seed 1, as median seconds per update (Ryzen:
  300-update timing runs, updates 60–300; EPYC: the 8,000-update training
  runs, their latest 400 updates). Capture-point recipe: collection 0.127 on a
  Ryzen 7 7800X3D against 0.222 on an EPYC 7R32, a whole update 0.473 against
  0.578. Push-only recipe: collection 0.128 against 0.169 on an EPYC 9B14, a
  whole update 0.463 against 0.507. World-model and critic phases cost the
  same on all three hosts.
- Contact-quality and push evaluations run in CPU worker processes and
  benefit from many cores. A desktop Ryzen has 8 to 16 cores, so run long
  evaluations on a many-core host or accept the longer wall time.
- Record the host CPU with the GPU in every validation and run report.

## Vast.ai compute efficiency and spot training

Treat GPU hours, disk hours and network bandwidth as explicit budget items.
Every training run on Vast must assume the `saving-training-artifacts` skill
(`DollhouseRobotics/skills/saving-training-artifacts`) is active alongside
Miniverse: private Hugging Face storage under `dollhouserobotics` is the
durable home for resumable checkpoints and run logs; Vast local disks are
ephemeral working copies, not backups. (Imported from gpc-mjlab `main`
`c26df3f`, adapted to this repository.)

In push-mimic, `push-mimic-train --hub-run-id RUN_ID` implements the
checkpoint protocol below (`tasks/tracking/rl/hub.py`): each resumable state
(every `resume_interval` updates, about 8 minutes on a desktop-Ryzen RTX 5090)
is uploaded without its replay buffer to `run/RUN_ID` of
`dollhouserobotics/dollhouse-g1-25dof-push-mimic`, verified, and pointed to by
`latest.json`. Rerunning the same command in a run directory without
`resume.pt`, including on a new machine, resumes from that checkpoint and
refills replay by collection.

### Pricing tier and offer filters

- Default to **interruptible (spot/bid)** instances (`vastai search offers -b`
  and `vastai create instance --bid_price`) for experimental runs, ablations,
  sweeps, multi-seed runs and short validations (< 12 h). Bid
  `1.15 × min_bid`, capped at `≤ 0.70 ×` the offer's on-demand `dph_base`.
- Reserve **on-demand** instances for long (> 12 h) canonical full-corpus runs
  or deadline-critical runs where preemption recovery outweighs the ~30%
  discount. Do not use Vast reserved (`prepay`) contracts for ephemeral
  experiments.
- Apply the CPU preference in [Training hosts](#training-hosts) within these
  filters and ceilings.
- Filter every Vast offer on total hourly cost, storage rate and bandwidth
  rate, not GPU base price alone:
  - Verified hosts with `reliability > 0.98`, `inet_down > 500`, `inet_up > 200`.
  - Storage cap: `storage_cost <= 0.25` ($/GB-month). Right-size `--disk` to
    workload need (**60–80 GB** for single-GPU runs; **100–120 GB** only for
    multi-run hosts or Stage 1 → Stage 2 reuse; never default to 200 GB).
  - Bandwidth cap: `inet_down_cost <= 0.005` and `inet_up_cost <= 0.005` ($/GB)
    to avoid $0.012–$0.04/GB ingress/egress surcharges.
  - `dph_total` ceilings (with right-sized disk):
    - `1× RTX 4090`: `≤ $0.35/h` spot, `≤ $0.45/h` on-demand.
    - `1× RTX 5090`: `≤ $0.55/h` spot, `≤ $0.68/h` on-demand.
  - For sweeps (> 4 concurrent runs), stagger launches or pack 2–4 independent
    1-GPU runs onto a `2×`/`4×` host rather than bidding into `$0.75–$1.00/h`
    scarcity tiers.

### Hardware right-sizing and host reuse

- Stage 1 tracker training at 4096 environments (peaks ~28.5 GB VRAM): `1× RTX 5090`.
- Contact-quality CPU evaluation: run on spare training-host CPUs or spin up
    a CPU host briefly to batch-score saved checkpoints, then destroy it; do
    not keep a dedicated eval host idle between checkpoints.
- Reuse an already-provisioned host across sequential stages (e.g. Stage 1 →
  Stage 2) or sequential seeds to avoid repeating 20–50 GB image/dataset pulls.

### Continuous Hugging Face resume uploads

Follow `saving-training-artifacts` from the start of every training run so any
preempted spot can resume cleanly on a different machine:

- Before launching expensive work, create or reuse the private
  `dollhouserobotics/<model-family>` model repository (`private=True`, verified
  via `repo_info(...).private is True`) and create a dedicated `run/<run-id>`
  branch from a lightweight initialization revision. Upload `run.json` (code
  commit, resolved config, seeds, pinned dataset SHAs, resume command) and
  never push run checkpoints to `main`.
- Upload every completed resumable checkpoint from the training process or a
  supervised uploader on the training machine — never rely on an end-of-run
  shell command or an agent check. Target **at most 10 minutes** between
  durable remote checkpoints (save + upload time), and record any larger
  recovery window and its reason.
- Keep remote resumable checkpoints lean: exclude the multi-GB reconstructible
  replay buffer from Hugging Face uploads and refill replay on resume through
  the trainer's collection path; only include replay state when demonstrably
  required or explicitly requested, and document the reason and upload size.
- Follow the `saving-training-artifacts` commit protocol: upload an immutable
  snapshot with SHA-256 manifest to `checkpoints/step-<zero-padded-step>/` on
  `revision="run/<run-id>"`, verify remote metadata at the payload commit SHA,
  publish `complete.json`, and only then advance `latest.json`. Sync closed
  logs, Miniverse metric segments and rollout renders to the project's private
  Storage Bucket under `runs/<run-id>/` during training.
- Exercise save → upload → download → resume (verifying restored step and
  optimizer state) on a short run before launching a long spot campaign.

### Spot preemption, failover heuristics and strict destruction

Preempted Vast spot instances transition to `stopped`: **disk billing continues
every hour**, and if the bid later re-wins, the host restarts and bills GPU
again. Use these heuristics to decide automatically between waiting, bumping a
bid, and migrating to a new spot:

1. **Check account balance first (`vastai show user`):** if credit is near
   `balance_threshold`, stop and report to the user rather than churning hosts.
2. **Switch to a new spot immediately (0 min wait)** if any of the following
   hold:
   - The host is `offline`, errored, or fails to reach SSH/running within
     **10 minutes** of creation.
   - The machine was taken by an **on-demand renter** (a bid bump cannot
     preempt on-demand) or its current `min_bid` exceeds your bid ceiling
     (`min(0.70 × on-demand dph_base, stage dph_total ceiling)`).
   - The instance has already been preempted **≥ 2 times in the past 2 hours**
     (unstable or high-contention host).
   - The instance has been stopped for **≥ 5 minutes** and a verified
     replacement spot offer matching our disk/bandwidth caps is available now
     at `≤ current_bid + $0.03/h` (migration + HF resume costs ~$0.10–$0.15
     and beats waiting on a stalled host).
3. **Allow at most one bid bump** only when outbid by another spot renter on an
   otherwise healthy machine and `new_bid` stays within both `≤ 1.25 ×` your
   initial bid and the bid ceiling. Use `vastai change bid` and wait at most
   **5 minutes** for `actual_status == "running"`; otherwise switch.
4. **Hard wait ceiling — switch unconditionally after 10–15 minutes stopped:**
   never let a preempted spot sit stopped waiting more than **10 minutes** for
   short runs (< 4 h) or **15 minutes** for longer runs.
5. **No cheap spot supply fallback:** if two consecutive offer checks (~5 min
   apart) find no verified spot under the spot ceiling, stagger non-urgent
   sweeps or fall back to a capped on-demand offer rather than overbidding.

**Mandatory destroy-before-switch protocol (prevents double billing and branch races):**

1. Confirm the latest verified checkpoint on `revision="run/<run-id>"` by
   reading `latest.json` and its `complete.json` marker on Hugging Face. Only
   pull from the stopped instance via `vastai copy` if > 10 minutes of unpushed
   progress exists and the host is reachable; otherwise resume from Hugging
   Face.
2. **Destroy the old instance BEFORE creating the replacement:** run
   `vastai destroy instance <old_id>` and verify via `vastai show instances --raw`
   that `<old_id>` is completely gone before calling `vastai create instance`.
   Never leave an old spot `stopped` (it will keep billing disk and can revive
   later to burn GPU and race on `run/<run-id>`, violating the
   one-coordinator-per-branch rule).
3. Launch the replacement with `--cancel-unavail`, an explicit `--label`
   (`pm-stage1-<run-id>`; never reuse other projects' `gpc-*` prefixes), and an idempotent `--onstart-cmd` that pulls the
   exact commit SHA from `latest.json` on `revision="run/<run-id>"`, verifies
   checksums and resumes training on the same branch. Verify the replacement
   reaches `running` and advances past the restored step.

### General instance hygiene

- **Destroy, never leave stopped:** copy any remaining artifacts to Hugging
  Face / local storage and run `vastai destroy instance` immediately when a run
  finishes, plateaus or fails.
- Audit `vastai show instances` at the start and end of every Vast session to
  catch orphaned or stopped hosts.
- Set explicit iteration, wall-clock or plateau stop rules before launching,
  and never run unmonitored multi-day jobs without a hard stop cap.

## Architecture

Depend on MJLab as an external, pinned dependency. Do not vendor or fork its
simulation stack, shadow its `mjlab` namespace, or edit installed dependencies.

| Location | Responsibility |
| --- | --- |
| `pyproject.toml` and `uv.lock` | Package/dependency configuration, pinned MJLab version, CLI and task-plugin entry points |
| `src/push_mimic/asset_zoo/robots/dollhouse_g1/` | Dollhouse robot configuration, joint/body mapping, nominal actuation and asset provenance |
| `src/push_mimic/tasks/tracking/tracking_env_cfg.py` | Tracking environment construction from MJLab dataclass configs and manager terms |
| `src/push_mimic/tasks/tracking/config/dollhouse_g1/` | Dollhouse train/play environment variants and task registration |
| `src/push_mimic/tasks/tracking/mdp/` | Observations, motion commands/sampling, rewards, push episodes, reset/randomization events and metrics |
| `src/push_mimic/tasks/tracking/rl/` | Trainer, real environment, run lifecycle, Miniverse export and telemetry, push and contact-quality evaluation |
| `src/push_mimic/rl/` | Networks (SuperMimic tracker, world model, critic), replay, optimizer and state increments |
| `src/push_mimic/scripts/` | Thin prepare, train and evaluate entry points calling package code |
| `docs/` | Authoritative spec, inherited gpc-mjlab design documents and small validation reports |
| `runs/`, `checkpoints/`, `data/` | Untracked run outputs, checkpoints and local datasets; use durable artifact storage for evidence |

- MJLab owns simulation, scenes, entities, actuators, sensors and manager
  lifecycles. Compose its `ManagerBasedRlEnvCfg` rather than duplicating the
  environment loop.
- Put stateless MDP calculations in functions. Use manager-term classes only
  for state or cached setup, with explicit reset and lifetime behavior.
- Keep robot configuration separate from task configuration. Resolve joint
  and body names once.
- Keep environment terms independent of optimizer and network internals.
- Keep CLI files thin and configuration explicit. Compared recipes live in
  `stage1_cfg.RECIPES`; do not build a general framework.
- Verify port semantics. MJLab's reward manager applies timestep scaling by
  default, while our tracking reward does not.

## Validation, not unit-test code

Do not implement, add or commit unit tests in this repository. Do not create
a `tests/` tree, pytest fixtures, mock-based suites, test-only dependencies or
CI that runs a unit-test suite. Do not disguise a unit-test suite as validation
scripts. This policy applies to all stages and to future bug fixes.

Agents must instead provide irrefutable evidence for implementation claims.
That means reproducible execution and measured outcomes, not confidence,
static inspection, a clean import or an attractive recording alone.

- Prefer short, bounded training-validation runs on the actual MJLab simulator
  whenever practical and possible. Show that optimization advances and that
  real rollout behavior improves, not just imagined return or training loss.
- Exercise the affected runtime paths and failure/boundary cases. For a bug
  fix, reproduce the failure before the change and run the same scenario
  afterward where possible. Use matched seeds and controls when comparing
  algorithms, widths, checkpoints or performance.
- For each validation, record the code/dependency revisions, exact command,
  resolved config, dataset manifest, seed, hardware, run budget, expected
  result and measured result. Preserve logs and relevant curves, clips,
  checkpoint identifiers or state snapshots as reviewable evidence.
- Validate stage-specific behavior. Check real/model prediction agreement,
  encoder gradients and latent usage, and real push-recovery outcomes. Validate checkpoint resume and
  export when those paths change.
- Use scratch probes or assertions to investigate invariants, then remove
  temporary code before committing. Reusable training, evaluation and export
  commands belong in the normal runtime package, not a parallel test system.
  Commit concise reports or manifests when useful, not generated test code,
  large checkpoints, raw motion data or secrets.
- Run relevant formatting, linting, typing and configuration checks too.
  They support runtime evidence; they do not replace it. Do not add a unit
  test framework just to validate a change.
- If hardware, data or budget prevents a required run, state exactly what
  remains unverified. Do not claim correctness or full validation, fabricate
  results, or spend unapproved compute to hide the limitation.

## Tracker success metric

Always measure the success of motions produced by a tracker with the
contact-aware quality metric in `src/push_mimic/tasks/tracking/rl/contact_quality.py`
(`push-mimic-evaluate-contact-quality`), described in
[docs/gpc-mjlab/contact-quality-evaluation.md](docs/gpc-mjlab/contact-quality-evaluation.md). A
rollout succeeds when `quality_pass` is true (track × contact ≥ 0.5).

- The SuperMimic pelvis height/tilt check stays the training termination, but
  it is not a success measure on its own: it passes flat-footed jumps and
  crawls with the wrong limbs on the floor. Report it next to the new metric
  when useful, never instead of it.
- Report pass rate, quality, track, contact and missed visible flights per
  motion type (for example jumps, crawls, locomotion). Contact is a product
  over floor-contact groups, so compare scores within a motion type.
- Back claims about a motion with an overlay render (`--render`) of the
  windows involved, and keep the per-window `windows.jsonl` as evidence.
- The metric's constants are prototype values. Change them only with renders
  showing why, and record the change in the report and the spec.

## Required Miniverse integration

Log metrics and publish checkpoints with `miniverse-sdk` 0.9, pinned in
`pyproject.toml`. It installs the `miniverse` Python package and the
`miniverse` executable. Versions 0.8 and earlier were an uploader for
miniverse.bot's retired cloud training API (`miniverse_sdk`, `TrainingRun`,
`/api/v1/training-runs`, `bundle upload`, hosted test sessions,
`MINIVERSE_API_TOKEN`). Those endpoints are gone; do not use or restore them.
Before changing the integration, run `uv run miniverse agent-help` and read its
`run-directory`, `metrics`, `bundles` and `hosting` topics, and the
[miniverse skill](https://github.com/DollhouseRobotics/miniverse/tree/main/skills/miniverse).

Every training run, including smoke and validation runs, is a local Miniverse
run. Its `--run-dir` is the Miniverse run directory
(`src/push_mimic/tasks/tracking/rl/telemetry.py`). `miniverse.init` keeps
`run.json`, `base.mini` (the run's source bundle) and one metric file per
process start under `metrics/`. Each published checkpoint is
`checkpoints/step-<N>/`. Resume reuses the same directory and base. Record
the resolved configuration, seeds, dependency/code revisions, dataset manifest
and robot asset identity in the run directory (`config.json`, `miniverse.json`).

- While training, serve the runs and give the user a URL they can open.
  `miniverse serve` binds to loopback and has no access control; never expose
  it publicly. In an orb, run it as a supervised service and share the portal
  URL it prints:
  `amp orb service start miniverse --command 'uv run miniverse serve runs --port $PORT' --portal`.
  `serve` lists the run directories directly under the directory it is given.
  When training runs on a remote GPU host, run `miniverse serve` there, forward
  its port with `ssh -N -L`, and expose the forwarded port with
  `amp orb portal <port>`.
- Log optimization, real rollout, evaluation and throughput metrics throughout
  training. Training must expose world-model prediction error, actor/critic
  losses, real tracking errors and returns, failure/episode-length statistics,
  latent usage/saturation, push curriculum and outcome metrics and actuator
  saturation. `run.log` streams metrics to
  disk as they are logged; they are also appended to `metrics.jsonl`.
- Publish a Miniverse checkpoint (`run.checkpoint`) for every saved policy
  checkpoint, using the exact exported inference models at the same training
  step. A checkpoint replaces only the base bundle's named ONNX models. The base
  fixes the robot, controller, reference examples, commands and model interface
  for the whole run; changing any of them needs a new run directory. Keep native
  resumable checkpoints separately; inference exports do not replace
  optimizer/replay/RNG state.
- Build task-appropriate interactive controls. Trackers need a working motion
  switcher over several named references. Videos, static previews and stale or placeholder weights do not satisfy this.
- Verify export parity against native inference. Then open the published
  checkpoint in the served training view, exercise its controls and rollouts,
  and save the view's RRD recording into the run's `recordings/` as evidence.
  Record checkpoint steps, export identities and validation results, and show
  evidence from the actual published checkpoint rather than a different local
  model.
- Pushing a run to miniverse.bot is optional and only on request:
  `miniverse push RUN_DIR [--watch]` with a personal access token in
  `MINIVERSE_TOKEN`, under the Dollhouse Robotics organization
  (`--organization`) on first push. Source bundles, checkpoints and reference
  examples must remain private unless public sharing is explicitly authorized.
  Package only a small representative reference set, not the private full
  corpus, in the interactive demonstration.
- Keep credentials out of Git, logs and committed files. A pushed run's
  `.miniverse/push.json` holds a write token for that hosted run.

Keep telemetry in the training lifecycle and Miniverse export/controller code
in the export path. Do not couple stateless MDP terms to network I/O. Observe
the training-state preservation rules below during checkpoint demonstrations.

## Preserve training episodes during side rollouts

Evaluation, stratification, recording and diagnostics must never discard
in-progress training episodes. Use a separate evaluation environment or
snapshot the complete training environment and motion IDs/times, restore
them in a `finally` block, disable training-sampler side effects, and leave
episode counters and sampler slots unchanged. Preserve relevant observation
history and per-environment randomization state too.

Break replay sequences across an interrupted collection gap. Do not reset all
training environments, finish sampling or zero counters afterward. Demonstrate
preservation with a runtime validation scenario that seeds nonzero episode
progress, motion clocks, rewards and length counters, invokes the side rollout
and compares before/after state. Inspect episode-length metrics around the
first evaluation. Do not commit that scenario as unit-test code.

## Delivery

Before reporting completion, provide the executed validation commands and
decisive results, link the evidence and disclose limitations. State whether
work is local, committed or pushed. Keep generated run output out of Git and
never claim a successful training run from documentation-only changes. When
Vast compute was used, report total cost, confirm that finished or replaced
instances are destroyed (`vastai show instances`), and list the Hugging Face
model repository, `run/<run-id>` branch, bucket prefix and last verified
checkpoint commit SHA.
