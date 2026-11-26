"""Stage 1 tracker-training configuration.

Values marked SM are SuperMimic Table A.5 / spec settings; values marked
Choice are engineering choices recorded in docs/gpc-mjlab/stage1-implementation.md.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

# The four compared training recipes (docs/push-mimic-spec.md, "Recipes"):
# Stage1Cfg overrides applied before any --set overrides.
_PUSH = dict(push_share=0.2, push_share_start=0.05, push_share_ramp=3000)
RECIPES: dict[str, dict] = {
  "baseline": dict(push_share=0.0),  # no push episodes
  "push-only": _PUSH | dict(push_shaping=False),  # pushes, baseline rewards and termination
  "touchdown": _PUSH  # foot-slide and touchdown costs with re-anchoring, no capture point
  | dict(
    push_step_weight=0.0,
    push_capture_weight=0.0,
    push_tilt_weight=0.0,
    push_settle_weight=0.0,
    push_recovery_window=False,
  ),
  "capture-point": _PUSH,  # full recipe: capture-point step target and recovery window
}


@dataclass
class Stage1Cfg:
  # --- Specification (SM Table A.5 and accepted decisions) ---
  num_envs: int = 4096  # per GPU
  replay_capacity: int = 1000  # steps per env, FIFO
  initial_fill_steps: int = 64  # collection-only vector steps, no model-only warm-up
  model_window: int = 8
  model_batches: int = 10
  model_batch_size: int = 2048
  actor_batch: int = 4096
  horizon: int = 32
  critic_epochs: int = 5
  critic_minibatches: int = 4
  action_noise_std: float = 0.1
  utd: float = 0.4  # iterations per vector step -> 2 and 3 steps alternately
  lr: float = 4e-4  # CQ base rate; actor initially uses 4x this rate
  lr_floor_ratio: float = 0.03
  lr_decay_iterations: int = 250_000
  actor_betas: tuple[float, float] = (0.9, 0.95)
  grad_clip_norm: float = 1.0
  actor_grad_clip_value: float = 0.1
  gamma: float = 0.99
  lam: float = 0.95
  max_iterations: int = 320_000
  episode_seconds: float = 10.0
  # --- Engineering choices ---
  action_clip: float = 5.0  # normalized units, collection and imagination alike
  value_horizon_frames: int = 500  # critic clip-remaining feature saturation
  sampler_alpha: float = 0.25
  eval_interval: int = 500  # iterations (250 before the 2026-11-07 throughput work)
  eval_envs: int = 512  # half held-out validation clips, half training clips
  eval_steps: int = 500
  eval_manifest: str = ""  # optional locked list of {name, start_frame}
  eval_nominal: bool = False  # paired clean/nominal suite, in addition to randomized
  checkpoint_interval: int = 1000  # policy checkpoints, each published to Miniverse
  resume_interval: int = 1000  # native resumable state, overwritten in place (was 250)
  log_interval: int = 10
  flush_seconds: float = 20.0  # unused since miniverse-sdk 0.9; stored configs still name it
  compile: bool = True  # torch.compile the imagined step (CPU smoke runs may disable)
  # Replay each model update and each actor+critic update from one CUDA graph
  # (needs compile and CUDA; same calculation without per-kernel host launches).
  cuda_graphs: bool = True
  bf16: bool = True  # bf16 autocast for the decoder and dynamics MLPs inside training updates
  export_workers: int = 2  # background checkpoint export/check processes; 0 exports inline
  seed: int = 1
  eval_seed: int = 12345
  example_clips: tuple[str, ...] = field(default_factory=tuple)  # Miniverse switcher
  # Joints removed from the learned models (owner, 2026-11-21: the 25-DoF
  # policy leaves out head_pan_joint and head_tilt_joint; O.PolicyJoints). The
  # policy interface has only the controlled joints; its actions expand to 27
  # PD targets with fixed joints at the default pose. The corpus must be
  # prepared with the same joints zeroed (--zero-joints).
  fixed_joints: tuple[str, ...] = ()
  # --- Accepted CQ recipe (owner, 2026-11-18) ---
  reference_offsets: tuple[int, ...] = tuple(range(0, 46, 5))
  reward_scale: float = 0.02
  reward_anchor: int = 0  # pelvis; encoder alignment stays torso
  contact_weight: float = 0.25  # imagination only, before reward_scale
  policy_ema_decay: float = 0.995
  actor_lr_multiplier: float = 4.0
  actor_lr_trigger: float = 0.75
  actor_lr_decay_steps: int = 300
  actor_lr_decay_by: int = 1400
  recent_failure_share: float = 0.30
  probe_share: float = 0.15
  probe_start: int = 1000
  probe_every: int = 125
  # --- Push recovery (our adaptation; spec "Push recovery", mdp/push.py) ---
  # 0 disables push episodes; the model, critic and replay then keep CQ widths.
  push_share: float = 0.0  # final share of training resets that are push episodes
  push_share_start: float = 0.05
  push_start: int = 0  # iteration at which push episodes begin
  push_share_ramp: int = 2000  # iterations from push_share_start to push_share
  push_force_min: float = 50.0
  push_force_start: float = 100.0  # initial curriculum maximum, N
  push_force_max: float = 250.0
  push_force_step: float = 25.0
  push_success_gate: float = 0.8
  push_curriculum_episodes: int = 200  # push endings near the top force per decision
  push_window_steps: int = 75  # recovery window after the push ends, 1.5 s
  push_step_weight: float = 20.0  # event rewards, before reward_scale (tracking max 5/step)
  push_capture_weight: float = 10.0
  push_tilt_weight: float = 10.0
  push_heading_weight: float = 0.0  # recovery-window heading cost; 0 = off
  push_cp_margin_weight: float = 0.0  # dense capture-point margin reward after the push; 0 = off
  push_momentum_weight: float = 0.0  # window centroidal angular momentum cost; 0 = off
  push_tilt_deadband_deg: float = 15.0  # tilt cost deadband (anchor_ori keeps 15)
  # "survival": raise the force cap while pushes near it survive (push_success_gate).
  # "clean": success-guided sampling of force x direction x duration cells up to
  # push_force_max, graded on clean recovery (Stage1.CLEAN_*, Stage1.SGS_*).
  push_curriculum: str = "survival"
  push_settle_weight: float = 1.0
  push_touchdown_weight: float = 5.0
  push_slide_weight: float = 1.2  # push episodes (replay calibration, push-recovery doc)
  push_track_slide_weight: float = 0.5  # normal tracking episodes
  push_track_touchdown_weight: float = 0.5
  push_shaping: bool = True  # False: push-only ablation, baseline rewards and termination
  push_recovery_window: bool = True  # False: baseline tracking and termination in the window
  push_follow_yaw: bool = False  # True: the re-anchored reference also takes the robot's yaw

  def steps_for_iteration(self, iteration: int) -> int:
    return int((iteration + 1) / self.utd + 1e-9) - int(iteration / self.utd + 1e-9)

  def lr_at(self, iteration: int, base: float | None = None) -> float:
    import math

    base = self.lr if base is None else base
    floor = self.lr_floor_ratio * base
    x = min(iteration, self.lr_decay_iterations) / self.lr_decay_iterations
    return floor + (base - floor) * 0.5 * (1 + math.cos(math.pi * x))

  def push_weights(self):
    from push_mimic.tasks.tracking.mdp.push import PushWeights

    return PushWeights(
      window_steps=self.push_window_steps,
      step=self.push_step_weight,
      capture=self.push_capture_weight,
      tilt=self.push_tilt_weight,
      heading=self.push_heading_weight,
      cp_margin=self.push_cp_margin_weight,
      momentum=self.push_momentum_weight,
      tilt_deadband_deg=self.push_tilt_deadband_deg,
      settle=self.push_settle_weight,
      touchdown=self.push_touchdown_weight,
      slide_push=self.push_slide_weight,
      slide_track=self.push_track_slide_weight,
      touchdown_track=self.push_track_touchdown_weight,
      shaping=self.push_shaping,
      recovery_window=self.push_recovery_window,
      follow_yaw=self.push_follow_yaw,
    )

  def to_dict(self) -> dict:
    return asdict(self)
