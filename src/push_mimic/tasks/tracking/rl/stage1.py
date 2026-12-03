"""Stage 1: model-based differentiable imagined-return tracker training.

SuperMimic Algorithm A.1 with its 32-dim tanh-latent tracker. Each iteration:

1. Collect 2 or 3 vector steps (UTD 0.4) with the current tracker plus
   Gaussian action noise (sigma 0.1); store executed actions in replay.
2. Fit the world model on 10 batches of 2048 eight-step autoregressive
   replay windows (pose and velocity loss after analytic integration).
3. Imagine 4096 rollouts of 32 steps from replay states through the frozen
   model and maximize the survival-weighted, critic-bootstrapped return
   (Eq. 2) through the encoder, bounded latent and decoder.
4. Fit the critic to fixed lambda-return targets of those rollouts (Eq. 3),
   5 epochs of 4 shuffled minibatches.

The first 64 vector steps only collect; there is no model-only warm-up.

Throughput (engineering, after BlinkMimic/InstantTrack/XMimic): on CUDA each
model update and each actor+critic update replays one CUDA graph, sampling
included, so an update costs one host launch instead of thousands. Replay
sampling reads only device-side bounds and metrics stay on the device until
they are logged, so nothing in an iteration waits for the host.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import mujoco
import torch

from push_mimic.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
from push_mimic.rl import state_increments as SI
from push_mimic.rl.networks import Critic, Tracker, WorldModel
from push_mimic.rl.optim import MuonAdam
from push_mimic.rl.replay import Replay
from push_mimic.tasks.tracking.mdp import jitter as J
from push_mimic.tasks.tracking.mdp import kinematics as K
from push_mimic.tasks.tracking.mdp import observations as O
from push_mimic.tasks.tracking.mdp import push as P
from push_mimic.tasks.tracking.mdp import rewards as R
from push_mimic.tasks.tracking.mdp.commands import ReturnSampler
from push_mimic.tasks.tracking.mdp.events import CONTEXT_DIM, normalize_context
from push_mimic.tasks.tracking.mdp.kinematics import Kinematics
from push_mimic.tasks.tracking.mdp.motion_library import POLICY_HZ, MotionLibrary
from push_mimic.tasks.tracking.rl.real_env import RealEnv, reference_window
from push_mimic.tasks.tracking.rl.stage1_cfg import Stage1Cfg

NA = G1.NUM_ACTIONS  # full 27-joint policy widths; a run's own are ``PolicyJoints``
CRITIC_DIM = O.LOCAL_STATE_DIM + CONTEXT_DIM + NA + O.ENCODER_DIM + 6 + 1
HISTORY_DIM = O.HISTORY * O.OBS_DIM


def critic_dim(joints: O.PolicyJoints) -> int:
  return joints.local_dim + CONTEXT_DIM + joints.num + joints.encoder_dim + 6 + 1


def build_kinematics(device: str) -> tuple[Kinematics, Kinematics]:
  mj = mujoco.MjModel.from_xml_path(str(G1.mjcf_path()))
  kin = Kinematics(mj, G1.ACTION_JOINT_NAMES, G1.TRACKED_BODIES).to(device)
  torso = Kinematics(mj, G1.ACTION_JOINT_NAMES, (G1.ANCHOR_BODY,)).to(device)
  return kin, torso


def evaluation_clips(lib_dir: Path, count: int) -> list[str]:
  """Deterministic clip selection by name: half validation and half training
  clips for a corpus with a validation split, else all from the training clips."""
  clips = json.loads((Path(lib_dir) / "clips.json").read_text())
  out = []
  has_val = any(c["split"] == "val" for c in clips)
  groups = (("val", count - count // 2), ("train", count // 2)) if has_val else (("train", count),)
  for split, n in groups:
    names = sorted(c["name"] for c in clips if c["split"] == split and c["frames"] > POLICY_HZ)
    stride = max(1, len(names) // max(n, 1))
    out += names[::stride][:n]
  return out


class GraphedUpdate:
  """Run a zero-argument training update ``fn`` (sampling, forward, backward,
  clipping and optimizer step) from one CUDA graph.

  The first ``warmup`` calls run eagerly on a side stream (they compile the
  kernels and allocate optimizer state); the next call captures ``fn`` and
  every call replays it. Random draws advance per replay. Outputs are cloned
  out of the graph's static buffers."""

  def __init__(self, fn, warmup: int = 3):
    self.fn, self.warmup, self.calls = fn, warmup, 0
    self.graph: torch.cuda.CUDAGraph | None = None
    self.out = None

  def __call__(self):
    self.calls += 1
    if self.calls <= self.warmup:
      side = torch.cuda.Stream()
      side.wait_stream(torch.cuda.current_stream())
      with torch.cuda.stream(side):
        out = self.fn()
      torch.cuda.current_stream().wait_stream(side)
      return out
    if self.graph is None:
      torch.cuda.synchronize()
      torch.cuda.empty_cache()  # return warm-up blocks before the graph takes its pool
      self.graph = torch.cuda.CUDAGraph()
      with torch.cuda.graph(self.graph):
        self.out = self.fn()
    self.graph.replay()
    return torch.utils._pytree.tree_map(torch.clone, self.out)


class Stage1Trainer:
  ctx_dim = CONTEXT_DIM  # world-model/critic context width
  push: P.PushSetup | None = None  # push-recovery episodes (mdp/push.py), cfg.push_share > 0
  graphed = False  # CUDA-graph updates (set by __init__; subclasses with own setup stay eager)
  amp_dtype: torch.dtype | None = None

  def __init__(self, cfg: Stage1Cfg, motions: Path, device: str):
    self.cfg, self.device = cfg, device
    zeroed = json.loads((Path(motions) / "manifest.json").read_text()).get("zeroedJoints", [])
    if sorted(zeroed) != sorted(cfg.fixed_joints):
      raise ValueError(f"fixed_joints {list(cfg.fixed_joints)} != corpus zeroedJoints {zeroed}")
    torch.manual_seed(cfg.seed)
    cuda = device.startswith("cuda")
    self.joints = j = O.PolicyJoints.from_stage1(cfg, device)
    self.graphed = bool(cfg.cuda_graphs and cfg.compile and cuda)
    self.amp_dtype = torch.bfloat16 if (cfg.bf16 and cuda) else None
    self.kin, self.kin_torso = build_kinematics(device)
    for k in (self.kin, self.kin_torso):
      k.requires_grad_(False)
    self.lib = MotionLibrary(motions, device, split="train")
    self.sampler = ReturnSampler(
      self.lib.num_bins,
      device,
      alpha=cfg.sampler_alpha,
      recent_share=cfg.recent_failure_share,
      probe_share=cfg.probe_share,
      bin_clip=self.lib.bin_clip,
      focus_seed=cfg.seed + 10000,
    )
    steps = round(cfg.episode_seconds * POLICY_HZ)
    self.episode_steps = steps
    common = dict(reference_offsets=cfg.reference_offsets, joints=j)
    self.init_reference_contacts()
    self.push = None
    if cfg.push_share > 0:
      contacts = self.ref_contact
      if contacts is None:
        contacts = self._calibrated_contacts()
      self.push = P.PushSetup(
        weights=cfg.push_weights(),
        mass=P.MassModel(mujoco.MjModel.from_xml_path(str(G1.mjcf_path())), G1.ACTION_JOINT_NAMES)
        .to(device)
        .requires_grad_(False),
        ref_contact=contacts,
        standing=P.standing_frames(self.lib, contacts),
        force_min=cfg.push_force_min,
        force_max=cfg.push_force_start,
      )
      if len(self.push.standing) == 0:
        raise ValueError("no standing reference frames for push episodes")
      if cfg.push_curriculum == "clean":
        self.cell_hist = [[] for _ in range(self.push.enable_cells(cfg.push_force_max))]
      elif cfg.push_curriculum != "survival":
        raise ValueError(f"unknown push_curriculum {cfg.push_curriculum!r}")
    # cuda_graphs: encoder features, rewards and reset-time set_const replay
    # from CUDA graphs, bitwise equal to eager.
    self.train_env = RealEnv(
      cfg.num_envs,
      device,
      self.lib,
      self.sampler,
      self.kin,
      self.kin_torso,
      cfg.gamma,
      steps,
      cuda_graphs=cfg.cuda_graphs,
      reward_scale=cfg.reward_scale,
      reward_anchor=cfg.reward_anchor,
      push=self.push,
      **common,
    )
    self.push_stats = {"success": [], "force": []}  # recent push outcomes for the curriculum
    self.eval_starts = None
    if cfg.eval_manifest:
      suite = json.loads(Path(cfg.eval_manifest).read_text())["starts"]
      self.eval_names = [row["name"] for row in suite]
      self.eval_starts = torch.tensor([row["start_frame"] for row in suite], device=device)
    else:
      self.eval_names = evaluation_clips(motions, cfg.eval_envs)
    self.eval_lib = MotionLibrary(motions, device, clip_names=self.eval_names)
    self.eval_split = [c["split"] for c in self.eval_lib.clips]
    self.eval_env = RealEnv(
      len(self.eval_names),
      device,
      self.eval_lib,
      None,
      self.kin,
      self.kin_torso,
      cfg.gamma,
      steps,
      reset_perturbation=False,
      cuda_graphs=cfg.cuda_graphs,
      **common,
    )
    self.eval_envs = {"": self.eval_env}
    if cfg.eval_nominal:
      with torch.random.fork_rng(devices=[torch.device(device)] if cuda else []):
        self.eval_envs["_nominal"] = RealEnv(
          len(self.eval_names),
          device,
          self.eval_lib,
          None,
          self.kin,
          self.kin_torso,
          cfg.gamma,
          steps,
          reset_perturbation=False,
          nominal_physics=True,
          sensor_noise=False,
          cuda_graphs=cfg.cuda_graphs,
          **common,
        )
    # Module-specific initialization keeps unchanged networks identical across
    # widths/configurations without advancing collection's random stream.
    devices = [torch.device(device)] if cuda else []
    with torch.random.fork_rng(devices=devices):
      torch.manual_seed(cfg.seed + 100)
      self.tracker = Tracker(j.encoder_dim, j.history_dim, j.num, joints=j).to(device)
      torch.manual_seed(cfg.seed + 200)
      force_in = 3 if self.push is not None else 0  # acting push force, pelvis frame
      self.world = WorldModel(
        j.local_dim, j.num, self.ctx_dim + force_in, SI.increment_dim(j), SI.state_error_dim(j)
      ).to(device)
      torch.manual_seed(cfg.seed + 300)
      push_in = P.CRITIC_DIM if self.push is not None else 0
      self.critic = Critic(critic_dim(j) - CONTEXT_DIM + self.ctx_dim + push_in).to(device)
    self.critic.VALUE_SCALE = 100.0 * cfg.reward_scale
    self.ema = (
      copy.deepcopy(self.tracker).eval().requires_grad_(False) if cfg.policy_ema_decay else None
    )
    self.ema_updates = 0
    self.lr_decay_at: int | None = None
    # Graphed updates need fused, capturable Adam with the learning rate held
    # in a device tensor that the schedule fills (same Adam arithmetic).
    self.init_optimizers()
    self.replay = Replay(
      cfg.replay_capacity,
      cfg.num_envs,
      device,
      self.ctx_dim,
      j.num,
      j.obs_dim,
      extra={"push": P.P_DIM} if self.push is not None else None,
    )
    self.default_q = self.train_env.default_q
    self.action_scale = torch.tensor(
      [G1.ACTION_SCALE[n] for n in G1.ACTION_JOINT_NAMES], device=device
    )
    self.soft_lo, self.soft_hi = self.train_env.soft_lo, self.train_env.soft_hi
    self.noise = O.noise_scale(device, j)
    self.iteration = 0
    self.vector_steps = 0
    self.normalizers_fitted = False
    self.stats: dict[str, list] = {}
    self.optim_rng: dict[str, dict] = {}
    self.probe_env = None
    self.probe_state = None
    self.probe_rng = torch.Generator(device=device).manual_seed(cfg.seed + 20000)
    if cfg.probe_share:
      if self.ema is None:
        raise ValueError("EMA failure probes require policy_ema_decay")
      self.probe_tiles = torch.cat(
        [
          torch.stack((torch.full_like(f, c), f), -1)
          for c, length in enumerate(self.lib.lengths.tolist())
          for f in [torch.arange(0, length - 1, 300, device=device)]
        ]
      )
      self.probe_policy = copy.deepcopy(self.ema)
      with torch.random.fork_rng(devices=devices):
        self.probe_env = RealEnv(
          len(self.probe_tiles),
          device,
          self.lib,
          None,
          self.kin,
          self.kin_torso,
          cfg.gamma,
          751,
          reset_perturbation=False,
          nominal_physics=True,
          cuda_graphs=cfg.cuda_graphs,
          sensor_noise=False,
          **common,
        )
    # Fusing the imagined step removes the launch overhead of the unrolled FK
    # (about 6 FK evaluations per step); numerics are checked against eager.
    compile_fn = torch.compile if cfg.compile else (lambda f, **_: f)
    self._step_fn = compile_fn(self._imagine_step, dynamic=False)
    self._terminal_fn = compile_fn(self._terminal_features, dynamic=False)
    self._rollout_fn = compile_fn(self.model_rollout, dynamic=False)
    if self.graphed:
      self._world_step = GraphedUpdate(self._world_update)
      self._policy_step = GraphedUpdate(self._policy_update)
    else:
      self._world_step, self._policy_step = self._world_update, self._policy_update
    self._log_clock, self._log_iteration = time.perf_counter(), 0

  # --- precision and learning-rate plumbing --------------------------------
  def init_reference_contacts(self) -> None:
    self.ref_contact = self.lib.contacts
    if self.cfg.contact_weight and self.ref_contact is None:
      self.ref_contact = self._calibrated_contacts()

  def _calibrated_contacts(self) -> torch.Tensor:
    contacts = []
    for c, length in enumerate(self.lib.lengths.tolist()):
      frame = torch.arange(length, device=self.device)
      clip = torch.full_like(frame, c)
      contacts.append(R.calibrated_reference_contact(self.kin(self.lib.state(clip, frame))))
    return torch.cat(contacts)

  def world_context(self, ctx_n: torch.Tensor, p: torch.Tensor | None, state: torch.Tensor):
    """World-model context input: with push episodes, the acting push force too."""
    if self.push is None:
      return ctx_n
    if p is None:  # evaluation transitions: no push
      return torch.cat((ctx_n, torch.zeros_like(ctx_n[..., :3])), -1)
    return torch.cat((ctx_n, P.force_input(p, state)), -1)

  def push_features(self, p: torch.Tensor, state: torch.Tensor, ctx: torch.Tensor):
    bodies = self.kin(state)
    com, com_vel = self.push.mass(state, ctx)
    return P.critic_features(p, state, bodies, com, com_vel, self.push.weights.window_steps)

  def init_optimizers(self) -> None:
    """CQ optimizers, shared with refinement so checkpoint moments stay compatible."""
    cfg = self.cfg
    kw = dict(fused=self.device.startswith("cuda"), capturable=self.graphed)
    self.opt_world = MuonAdam(self.world, [self.world.dynamics], cfg.lr, betas=(0.9, 0.999), **kw)
    self.opt_actor = MuonAdam(
      self.tracker,
      [self.tracker.encoder, self.tracker.decoder],
      cfg.lr,
      betas=cfg.actor_betas,
      **kw,
    )
    self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=self._lr_value(cfg.lr), **kw)

  def _lr_value(self, lr: float):
    return torch.tensor(lr, device=self.device) if self.graphed else lr

  def _amp(self):
    """bf16 autocast around the decoder and dynamics MLPs inside training
    updates only; everything else, collection, evaluation and export stay FP32."""
    if self.amp_dtype is None:
      return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=self.amp_dtype)

  def _device_lr(self) -> None:
    """Keep graphed optimizers' learning rates as device tensors (after a load)."""
    if not self.graphed:
      return
    for opt in (self.opt_world, self.opt_actor, self.opt_critic):
      for g in opt.param_groups:
        if not torch.is_tensor(g["lr"]) or g["lr"].device != torch.device(self.device):
          g["lr"] = torch.tensor(float(g["lr"]), device=self.device)

  # --- shared calculations ------------------------------------------------
  def reward_terms(self, s_next, ref_next, action, prev_action, leg_weight=None, window=None):
    return R.tracking_reward(
      self.kin(s_next),
      self.kin(ref_next),
      action,
      prev_action,
      s_next[..., 13:40],
      self.soft_lo,
      self.soft_hi,
      anchor=self.cfg.reward_anchor,
      leg_weight=leg_weight,
      window=window,
    )

  def remaining(self, lib, clip, frame) -> torch.Tensor:
    """Clip frames left, saturated and scaled to [0, 1] (critic boundary input)."""
    left = (lib.lengths[clip] - 1 - frame).clamp(0, self.cfg.value_horizon_frames)
    return (left.float() / self.cfg.value_horizon_frames)[..., None]

  def critic_features(self, state, prev_action, ctx_n, remaining, ref_now, encoder, push=None):
    parts = (
      O.local_state(state, self.joints),
      ctx_n,
      prev_action,
      encoder,
      O.anchor_errors(self.kin_torso, state, ref_now),
      remaining,
    )
    return torch.cat(parts if push is None else (*parts, push), -1)

  def _imagine_step(
    self,
    s,
    hist,
    prev,
    ctx_n,
    bias,
    ref_now,
    fut,
    ref_next,
    contact,
    remaining,
    noise,
    p=None,
    ctx=None,
    planted=None,
  ):
    """One differentiable imagined policy step (compiled as a unit). With push
    episodes ``p`` is the event state (``mdp/push.py``) before the step, ``ctx``
    the raw context and ``planted`` the reference stance at the next frame."""
    cfg, j = self.cfg, self.joints
    push_feat = None
    if p is not None:
      ref_now, fut = P.held_reference(ref_now, p), P.held_reference(fut, p)
      push_feat = self.push_features(p, s, ctx)
    enc = O.encoder_features(self.kin_torso, s, ref_now, fut, j)
    feat = self.critic_features(s, prev, ctx_n, remaining, ref_now, enc, push_feat).detach()
    # The encoder stays FP32, like the FP32 deployment graph.
    latent, pre = self.tracker.encode(enc)
    with self._amp():
      action = self.tracker.decode(latent, hist.reshape(hist.shape[0], -1))
    action = action.float()
    clipped = (action.abs() > cfg.action_clip).float().mean()
    action = action.clamp(-cfg.action_clip, cfg.action_clip)
    with self._amp():
      inc = self.world.increment(O.local_state(s, j), action, self.world_context(ctx_n, p, s))
    s_next = SI.compose(s, inc.float(), j, self.default_q)
    if p is None:
      r = self.reward_terms(s_next, ref_next, action, prev)["total"]
      if cfg.contact_weight:
        r = r + R.contact_bonus(self.kin(s_next), contact, cfg.contact_weight)
      p_next = None
      p_fail = R.soft_failure(s_next, ref_next)
    else:
      bodies = self.kin(s_next)
      w = self.push.weights
      com, com_vel, *mom = self.push.mass(s_next, ctx, momentum=w.momentum > 0)
      p_next, push_terms, weight, window = P.advance(
        p, s_next, bodies, com, com_vel, ref_next, planted, w, *mom
      )
      ref_next = P.held_reference(ref_next, p_next)
      r = self.reward_terms(s_next, ref_next, action, prev, weight, window)["total"]
      r = r + push_terms["total"]
      if cfg.contact_weight:  # the held stance must not pull the stepping foot back down
        r = r + (~window).float() * R.contact_bonus(bodies, contact, cfg.contact_weight)
      p_fail = torch.where(window, P.soft_fall(bodies), R.soft_failure(s_next, ref_next))
    r = r * cfg.reward_scale
    obs = O.actor_observation(s_next, action, bias, self.default_q, j) + noise
    hist = torch.cat((hist[:, 1:], obs[:, None]), 1)
    return feat, latent.detach(), pre.detach(), clipped, action, s_next, r, p_fail, hist, p_next

  def _terminal_features(self, s, prev, ctx_n, ref_now, fut, remaining, p=None, ctx=None):
    push_feat = None
    if p is not None:
      ref_now, fut = P.held_reference(ref_now, p), P.held_reference(fut, p)
      push_feat = self.push_features(p, s, ctx)
    enc = O.encoder_features(self.kin_torso, s, ref_now, fut, self.joints)
    return self.critic_features(s, prev, ctx_n, remaining, ref_now, enc, push_feat)

  def _record(self, **values) -> None:
    """Accumulate metrics without reading the device; ``pop_stats`` syncs once."""
    for k, v in values.items():
      self.stats.setdefault(k, []).append(
        v.detach().float().reshape(-1) if torch.is_tensor(v) else v
      )

  def _record_samples(self, key: str, values: torch.Tensor) -> None:
    """Per-episode samples (averaged over episodes, not steps)."""
    self.stats.setdefault(key, []).append(values.detach().float().reshape(-1))

  # --- real collection ----------------------------------------------------
  @torch.no_grad()
  def collect(self, steps: int, noise_std: float) -> None:
    env = self.train_env
    for _ in range(steps):
      _, features, history = env.policy_inputs()
      action = self.tracker(features, history)
      if noise_std > 0:
        action = action + noise_std * torch.randn_like(action)
      clipped = action.abs() > self.cfg.action_clip
      action = action.clamp(-self.cfg.action_clip, self.cfg.action_clip)
      out = env.step(action)
      self.replay.add(**out["transition"])
      self.vector_steps += 1
      info, tr = out["info"], out["transition"]
      t = info["terms"]
      self._record(
        **{
          "real/reward": info["reward"].mean(),
          "real/failure_rate": tr["failure"].float().mean(),
          "real/err_body_pos_m": t["err_body_pos_m"].mean(),
          "real/err_body_ori_rad": t["err_body_ori_rad"].mean(),
          "real/err_body_lin_vel": t["err_body_lin_vel"].mean(),
          "real/err_anchor_pos_m": t["err_anchor_pos_m"].mean(),
          "real/err_anchor_ori_rad": t["err_anchor_ori_rad"].mean(),
          "real/reward_action_rate": t["action_rate"].mean(),
          "real/reward_joint_limit": t["joint_limit"].mean(),
          "real/actuator_saturation": info["saturation"].mean(),
          "real/action_clip_fraction": clipped.float().mean(),
          "real/action_abs_mean": action.abs().mean(),
          "sim/max_nefc": info["max_nefc"],
          "sim/diverged_envs": info["diverged"],
          "sim/nefc_overflow_fraction": info["nefc_overflow"],
          "sim/contacts_per_world": info["contacts_per_world"],
        }
      )
      if self.push is not None:
        self._record_push(info, tr)
      ep = info["episodes"]
      if ep and "length" in ep:
        self._record(**{"episodes/finished": len(ep["length"])})
        self._record_samples("episodes/length_s", ep["length"] / POLICY_HZ)
        self._record_samples("episodes/normalized_return", ep["normalized"])
        self._record_samples("episodes/diagnostic_normalized_return", ep["diagnostic_normalized"])
        self._record_samples("episodes/return", ep["ret"])
        done_fail = tr["failure"].sum()
        self._record(
          **{
            "episodes/failures": done_fail,
            "episodes/timeouts": tr["timeout"].sum(),
            "episodes/clip_ends": tr["clip_end"].sum(),
          }
        )

  def _record_push(self, info: dict, tr: dict) -> None:
    """Push-episode and anti-stutter metrics of one collection step."""
    t, ep = info["terms"], info["episodes"]
    held = P.col(tr["push"], "push") > 0.5
    win = t["window"] > 0.5
    n_held, n_win = held.float().sum().clamp_min(1), win.float().sum().clamp_min(1)
    track = (~held).float()
    self._record(
      **{
        "push/share_live": held.float().mean(),
        "push/force_max": self.push.force_max,
        "push/share_target": self.push.share,
        "push/window_fraction": win.float().mean(),
        "push/reward_step": t["push_step"].sum() / n_win,
        "push/reward_capture": t["push_capture"].sum() / n_win,
        "push/reward_tilt": t["push_tilt"].sum() / n_win,
        "push/reward_heading": t["push_heading"].sum() / n_win,
        "push/reward_cp_margin": t["push_cp_margin"].sum() / n_win,
        "push/reward_momentum": t["push_momentum"].sum() / n_win,
        "push/window_cp_margin_raw": (t["cp_margin_raw"] * win).sum() / n_win,
        "push/window_ang_mom2": (t["ang_mom2"] * win).sum() / n_win,
        "push/reward_settle": t["push_settle"].sum() / n_win,
        "push/reward_touchdown": (t["touchdown"] * held).sum() / n_held,
        "push/reward_foot_slide": (t["foot_slide"] * held).sum() / n_held,
        "push/reward_tracking": (t["tracking"] * held).sum() / n_held,
        "real/reward_foot_slide": (t["foot_slide"] * track).sum() / track.sum().clamp_min(1),
        "real/reward_touchdown": (t["touchdown"] * track).sum() / track.sum().clamp_min(1),
        "real/foot_slide_speed2": (t["slide_speed2"] * track).sum() / track.sum().clamp_min(1),
        "push/foot_slide_speed2": (t["slide_speed2"] * held).sum() / n_held,
        "push/window_tilt_rad": (t["tilt_rad"] * win).sum() / n_win,
        "push/window_heading_err_rad": (t["heading_err_rad"] * win).sum() / n_win,
        "push/steps_paid": t["step_paid"].sum(),
      }
    )
    paid = t["step_paid"] > 0.5
    if bool(paid.any()):
      self._record_samples("push/step_dist_m", t["step_dist_m"][paid])
    if ep and "push_failed" in ep and len(ep["push_failed"]):
      self._record_samples("push/episode_failed", ep["push_failed"])
      self._record_samples("push/episode_force_n", ep["push_force"])
      self._record_samples("push/episode_touchdowns", ep["push_touchdowns"])
      self._record_samples("push/episode_stepped", ep["push_stepped"])
      self.push_stats["success"].append(1 - ep["push_failed"])
      self.push_stats["force"].append(ep["push_force"])
      clean = (
        (ep["push_failed"] < 0.5)
        & (ep["push_touchdowns"] <= self.CLEAN_TOUCHDOWNS)
        & (ep["push_slide"] < self.CLEAN_SLIDE_M)
        & (ep["push_yaw_err"] < self.CLEAN_YAW_RAD)
      ).float()
      self._record_samples("push/episode_clean", clean)
      self._record_samples("push/episode_slide_m", ep["push_slide"])
      self._record_samples("push/episode_yaw_err_rad", ep["push_yaw_err"])
      if self.push.cell_prob is not None:
        self.push_stats.setdefault("cell", []).append(ep["push_cell"])
        self.push_stats.setdefault("clean", []).append(clean)

  # Clean recovery: no fall, at most two window touchdowns, under 5 cm of
  # planted-foot slide in the window and the pelvis within 15 degrees of the
  # held heading when the episode ends.
  CLEAN_TOUCHDOWNS, CLEAN_SLIDE_M, CLEAN_YAW_RAD = 2, 0.05, math.radians(15.0)
  # Success-guided sampling (SGS, arXiv 2610.12465): each cell keeps its last
  # SGS_HISTORY clean outcomes; weight (p+e)^(k t) (1-p+e)^(k (1-t)) sampled by
  # softmax(log w / T). Unvisited cells count as p = t.
  SGS_TARGET, SGS_KAPPA, SGS_TEMP, SGS_HISTORY, SGS_EPS = 0.66, 5.0, 2.0, 25, 0.05

  def _update_cells(self) -> dict[str, float]:
    cells = self.push_stats.pop("cell", [])
    clean = self.push_stats.pop("clean", [])
    if cells:
      for c, ok in zip(torch.cat(cells).long().tolist(), torch.cat(clean).tolist(), strict=True):
        if c >= 0:
          h = self.cell_hist[c]
          h.append(ok)
          del h[: -self.SGS_HISTORY]
    t, k, e = self.SGS_TARGET, self.SGS_KAPPA, self.SGS_EPS
    p = torch.tensor([sum(h) / len(h) if h else t for h in self.cell_hist], dtype=torch.float64)
    logw = k * t * torch.log(p + e) + k * (1 - t) * torch.log(1 - p + e)
    prob = torch.softmax(logw / self.SGS_TEMP, 0)
    self.push.cell_prob = prob.float().to(self.device)
    seen = [h for h in self.cell_hist if h]
    return {
      "push/cells_visited": float(len(seen)),
      "push/cell_clean_mean": float(sum(sum(h) / len(h) for h in seen) / max(len(seen), 1)),
      "push/cell_prob_max": float(prob.max()),
    }

  def update_push_curriculum(self) -> dict[str, float]:
    """Share ramps from ``push_share_start`` to ``push_share`` after
    ``push_start``. ``survival``: the force range widens by ``push_force_step``
    while pushes near the current maximum succeed at least
    ``push_success_gate``. ``clean``: cells are resampled by clean recovery."""
    cfg, push = self.cfg, self.push
    if self.iteration < cfg.push_start:
      push.share = 0.0
    else:
      x = min(1.0, (self.iteration - cfg.push_start) / max(cfg.push_share_ramp, 1))
      push.share = cfg.push_share_start + x * (cfg.push_share - cfg.push_share_start)
    out = {}
    if push.cell_prob is not None:
      out = self._update_cells()
      if self.iteration % cfg.log_interval == 0 and self.push_stats["success"]:
        out["push/success_rate"] = float(torch.cat(self.push_stats["success"]).mean())
        self.push_stats = {"success": [], "force": []}
      out["push/force_max"] = push.force_max
      out["push/share_target"] = push.share
      return out
    if self.iteration % cfg.log_interval == 0 and self.push_stats["success"]:
      ok = torch.cat(self.push_stats["success"])
      force = torch.cat(self.push_stats["force"])
      hard = force >= push.force_max - cfg.push_force_step
      out["push/success_rate"] = float(ok.mean())
      if int(hard.sum()) >= cfg.push_curriculum_episodes:
        rate = float(ok[hard].mean())
        out["push/success_rate_top"] = rate
        if rate >= cfg.push_success_gate and push.force_max < cfg.push_force_max:
          push.force_max = min(cfg.push_force_max, push.force_max + cfg.push_force_step)
        self.push_stats = {"success": [], "force": []}
    out["push/force_max"] = push.force_max
    out["push/share_target"] = push.share
    return out

  # --- normalization --------------------------------------------------------
  @torch.no_grad()
  def fit_normalizers(self, samples: int = 32768) -> None:
    st = self.replay.sample_starts(samples, O.HISTORY)
    clip, frame = st["clip"].long(), st["frame"].long()
    p = st.get("push")
    hold = None if p is None else P.col(p, "push") > 0.5
    ref_now, fut = reference_window(self.lib, clip, frame, self.cfg.reference_offsets, hold)
    if p is not None:
      ref_now, fut = P.held_reference(ref_now, p), P.held_reference(fut, p)
    j = self.joints
    enc = O.encoder_features(self.kin_torso, st["state"], ref_now, fut, j)
    self.tracker.encoder_norm.fit(enc)
    hist = st["history"]
    self.tracker.history_norm.fit(hist.reshape(samples, -1))
    # Previous-action channels are already normalized and their scale grows
    # with training; keep them unscaled.
    hn = self.tracker.history_norm
    for f in range(O.HISTORY):
      sl = slice(f * j.obs_dim + j.prev_action.start, f * j.obs_dim + j.prev_action.stop)
      hn.mean[sl], hn.std[sl] = 0.0, 1.0
    t, e = self.replay.sample_windows(samples, 1)
    w = self.replay.window(t, e, 1)
    s, s1 = w["state"][:, 0], w["next_state"][:, 0]
    self.world.local_norm.fit(O.local_state(s, j))
    self.world.increment_norm.fit(SI.increment(s, s1, j), min_std=1e-4)
    self.world.error_norm.fit(SI.state_error(s, s1, j), min_std=1e-4)
    ctx_n = normalize_context(st["context"])
    prev = hist[:, -1, j.prev_action]
    rem = self.remaining(self.lib, clip, frame)
    push_feat = None if p is None else self.push_features(p, st["state"], st["context"])
    cf = self.critic_features(st["state"], prev, ctx_n, rem, ref_now, enc, push_feat)
    self.critic.norm.fit(cf)
    if p is not None:  # push features are hand-scaled; most fill samples have none
      cn = self.critic.norm
      cn.mean[-P.CRITIC_DIM :], cn.std[-P.CRITIC_DIM :] = 0.0, 1.0
    cn = self.critic.norm
    a, b = j.local_dim, j.local_dim + self.ctx_dim + j.num
    cn.mean[a:b], cn.std[a:b] = 0.0, 1.0
    self.normalizers_fitted = True

  # --- world model ----------------------------------------------------------
  def model_rollout(self, w: dict, length: int):
    """Autoregressive prediction over a replay window; returns per-step errors."""
    s = w["state"][:, 0]
    ctx_n = normalize_context(w["context"][:, 0])
    std = self.world.error_norm.std
    pj = self.joints
    state_loss, preds = 0.0, []
    for j in range(length):
      p = w["push"][:, j] if "push" in w else None
      with self._amp():
        inc = self.world.increment(
          O.local_state(s, pj), w["action"][:, j], self.world_context(ctx_n, p, s)
        )
      s = SI.compose(s, inc.float(), pj, self.default_q)
      target = w["next_state"][:, j]
      err = SI.state_error(target, s, pj) / std
      state_loss = state_loss + (err * err).mean(-1)
      preds.append(s)
    return state_loss, torch.stack(preds, 1)

  def _world_update(self) -> dict[str, torch.Tensor]:
    """One model batch: sample windows, fit, step (graph-capturable)."""
    cfg = self.cfg
    t, e, valid = self.replay.sample_windows_fixed(cfg.model_batch_size, cfg.model_window)
    fields = ("state", "next_state", "action", "context")
    if self.push is not None:
      fields = (*fields, "push")
    w = self.replay.window(t, e, cfg.model_window, fields)
    state_loss, _ = self._rollout_fn(w, cfg.model_window)
    m = valid.float()
    n = m.sum().clamp_min(1)
    loss = (state_loss * m).sum() / n
    self.opt_world.zero_grad(set_to_none=True)
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(self.world.parameters(), cfg.grad_clip_norm)
    self.opt_world.step()
    return {
      "model/loss": loss.detach(),
      "model/state_loss": (state_loss.detach() * m).sum() / n,
      "model/grad_norm": gn.detach(),
      "model/valid_window_fraction": m.mean(),
    }

  def fit_world_model(self) -> None:
    for _ in range(self.cfg.model_batches):
      out = self._world_step()
    self._record(**out)  # last batch, as before

  # --- imagination ------------------------------------------------------------
  def imagine(self):
    """One actor update on imagined rollouts; returns detached critic data."""
    stats, data = self._imagine_update()
    self._record(**stats)
    return data

  def _imagine_update(self):
    """Actor update without host reads: (device metrics, critic data)."""
    cfg, lib = self.cfg, self.lib
    B, H, gamma = cfg.actor_batch, cfg.horizon, cfg.gamma
    st = self.replay.sample_starts(B, O.HISTORY)
    s, hist = st["state"], st["history"]
    ctx = st["context"]
    ctx_n, bias = normalize_context(ctx), ctx[:, 5 : 5 + NA]
    clip, frame = st["clip"].long(), st["frame"].long()
    length = lib.lengths[clip]
    prev = hist[:, -1, self.joints.prev_action]
    survival = torch.ones(B, device=self.device)
    valid = torch.ones(B, device=self.device)
    ret = torch.zeros(B, device=self.device)
    feats, rewards, dones, valids, clip_frac = [], [], [], [], []
    step = self._step_fn
    p = st.get("push")
    hold = None if p is None else P.col(p, "push") > 0.5
    push_args = {}
    for t in range(H):
      ref_now, fut = reference_window(lib, clip, frame, cfg.reference_offsets, hold)
      next_frame = torch.minimum(frame + 1, length - 1)
      if hold is not None:  # push episodes hold their standing frame
        next_frame = torch.where(hold, frame, next_frame)
        planted = self.train_env.planted(clip, next_frame)
        push_args = dict(p=p, ctx=ctx, planted=planted)
      contact = (
        self.ref_contact[lib.offsets[clip] + next_frame]
        if getattr(self, "ref_contact", None) is not None
        else torch.zeros(B, 2, device=self.device)
      )
      noise = (2.0 * torch.rand(B, self.joints.obs_dim, device=self.device) - 1.0) * self.noise
      feat, latent, pre, clipped, action, s_next, r, p_fail, hist, p_next = step(
        s,
        hist,
        prev,
        ctx_n,
        bias,
        ref_now,
        fut,
        lib.state(clip, frame + 1 if hold is None else next_frame),
        contact,
        self.remaining(lib, clip, frame),
        noise,
        **push_args,
      )
      if t == 0:
        latent0, pre0 = latent, pre
      feats.append(feat)
      clip_frac.append(clipped)
      end = (frame + 1 >= length - 1).float()
      if hold is not None:
        end = end * (~hold).float()
      d = end + (1 - end) * p_fail
      ret = ret + (gamma**t) * survival * r
      rewards.append(r.detach())
      dones.append(d.detach())
      valids.append(valid)
      survival = survival * (1 - d)
      valid = valid * (1 - end)
      prev, s = action, s_next
      frame = torch.minimum(frame + 1, length - 1)
      if hold is not None:
        frame, p = next_frame, p_next
        push_args["p"] = p
    ref_now, fut = reference_window(lib, clip, frame, cfg.reference_offsets, hold)
    terminal_push = {} if hold is None else dict(p=p, ctx=ctx)
    cf = self._terminal_fn(
      s, prev, ctx_n, ref_now, fut, self.remaining(lib, clip, frame), **terminal_push
    )
    feats.append(cf.detach())
    value_h = self.critic(cf)
    ret = ret + (gamma**H) * survival * value_h
    loss = -ret.mean() / H
    self.opt_actor.zero_grad(set_to_none=True)
    self.backward_actor(loss)
    enc_gn = _grad_norm_t(self.tracker.encoder.parameters())
    dec_gn = _grad_norm_t(self.tracker.decoder.parameters())
    gn = torch.nn.utils.clip_grad_norm_(self.tracker.parameters(), cfg.grad_clip_norm)
    torch.nn.utils.clip_grad_value_(self.tracker.parameters(), cfg.actor_grad_clip_value)
    self.opt_actor.step()
    stats = {
      "actor/loss": loss.detach(),
      "actor/imagined_return": ret.detach().mean(),
      "actor/imagined_reward": torch.stack(rewards).mean(),
      "actor/final_survival": survival.detach().mean(),
      "actor/grad_norm": gn.detach(),
      "actor/encoder_grad_norm": enc_gn,
      "actor/decoder_grad_norm": dec_gn,
      "actor/action_clip_fraction": torch.stack(clip_frac).detach().mean(),
      **latent_stats(latent0, pre0),
    }
    data = (torch.stack(feats), torch.stack(rewards), torch.stack(dones), torch.stack(valids))
    return stats, data

  def backward_actor(self, loss: torch.Tensor) -> None:
    """Backpropagate the actor objective; Stage 1.5 adds its consolidation term here."""
    loss.backward()

  def fit_critic(self, feats, rewards, dones, valids) -> None:
    self._record(**self._critic_update(feats, rewards, dones, valids))

  def _critic_update(self, feats, rewards, dones, valids) -> dict[str, torch.Tensor]:
    cfg = self.cfg
    H, B = rewards.shape
    with torch.no_grad():
      values = self.critic(feats)
      target = torch.empty_like(rewards)
      nxt = values[H]
      for t in reversed(range(H)):
        nxt = rewards[t] + cfg.gamma * (1 - dones[t]) * (
          (1 - cfg.lam) * values[t + 1] + cfg.lam * nxt
        )
        target[t] = nxt
    x, y, m = feats[:H].reshape(H * B, -1), target.reshape(-1), valids.reshape(-1)
    n = H * B
    for _ in range(cfg.critic_epochs):
      perm = torch.randperm(n, device=self.device)
      for chunk in perm.chunk(cfg.critic_minibatches):
        err = (self.critic(x[chunk]) - y[chunk]) ** 2
        loss = (err * m[chunk]).sum() / m[chunk].sum().clamp_min(1)
        self.opt_critic.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.grad_clip_norm)
        self.opt_critic.step()
    return {
      "critic/loss": loss.detach(),
      "critic/grad_norm": gn.detach(),
      "critic/value_mean": values[:H].mean(),
      "critic/target_mean": target.mean(),
    }

  def _policy_update(self) -> dict[str, torch.Tensor]:
    """Actor update on imagined rollouts, then the critic fit (graph-capturable)."""
    self.world.requires_grad_(False)
    self.critic.requires_grad_(False)
    stats, data = self._imagine_update()
    self.world.requires_grad_(True)
    self.critic.requires_grad_(True)
    return stats | self._critic_update(*data)

  # --- loop -------------------------------------------------------------------
  @contextlib.contextmanager
  def optimization_rng(self, phase: str):
    """Model/policy draws must not advance live collection's random stream."""
    if not hasattr(self, "optim_rng"):
      self.optim_rng = {}
    cuda = self.device.startswith("cuda")
    with torch.random.fork_rng(devices=[torch.device(self.device)] if cuda else []):
      state = self.optim_rng.get(phase)
      if state is None:
        torch.manual_seed(self.cfg.seed + (30000 if phase == "model" else 40000))
      else:
        torch.set_rng_state(state["cpu"].cpu())
        if cuda:
          torch.cuda.set_rng_state(state["cuda"].cpu(), self.device)
      try:
        yield
      finally:
        self.optim_rng[phase] = {"cpu": torch.get_rng_state()}
        if cuda:
          self.optim_rng[phase]["cuda"] = torch.cuda.get_rng_state(self.device)

  def set_lr(self) -> float:
    lr = self.cfg.lr_at(self.iteration)
    cfg = self.cfg
    if cfg.actor_lr_multiplier != 1.0 and self.lr_decay_at is None:
      if self.iteration >= cfg.actor_lr_decay_by:
        self.lr_decay_at = self.iteration
    mult = cfg.actor_lr_multiplier
    if self.lr_decay_at is not None:
      fraction = min(1.0, (self.iteration - self.lr_decay_at) / cfg.actor_lr_decay_steps)
      mult += (1 - mult) * fraction
    for opt in (self.opt_world, self.opt_actor, self.opt_critic):
      for g in opt.param_groups:
        value = lr * (mult if opt is self.opt_actor else 1.0)
        if torch.is_tensor(g["lr"]):
          g["lr"].fill_(value)
        else:
          g["lr"] = value
    return lr

  def initial_fill(self) -> None:
    """Collection-only start; a fine-tune keeps its loaded normalizers."""
    self.train_env.reset()
    self.collect(self.cfg.initial_fill_steps, self.cfg.action_noise_std)
    if not self.normalizers_fitted:
      self.fit_normalizers()
      if getattr(self, "ema", None) is not None:
        self.ema.load_state_dict(self.tracker.state_dict())

  def train_iteration(self) -> None:
    cfg = self.cfg
    # Phase timings need device syncs; take them on one iteration per log
    # interval so the others never wait for the GPU.
    timed = self.iteration % cfg.log_interval == 0
    sync = torch.cuda.synchronize if (timed and self.device.startswith("cuda")) else (lambda: None)
    sync()
    t0 = time.perf_counter()
    lr = self.set_lr()
    if self.push is not None:
      push_stats = self.update_push_curriculum()
      if timed:
        self._record(**push_stats)
    steps = cfg.steps_for_iteration(self.iteration)
    self.collect(steps, cfg.action_noise_std)
    sync()
    t1 = time.perf_counter()
    self.world.train()
    with self.optimization_rng("model"):
      self.fit_world_model()
    sync()
    t2 = time.perf_counter()
    with self.optimization_rng("policy"):
      if self.graphed:
        stats = self._policy_step()
        self._record(**stats)
        t3 = time.perf_counter()
      else:
        self.world.requires_grad_(False)
        self.critic.requires_grad_(False)
        data = self.imagine()
        self.world.requires_grad_(True)
        self.critic.requires_grad_(True)
        sync()
        t3 = time.perf_counter()
        self.fit_critic(*data)
    self.sampler.accumulate_history()
    ema_start = time.perf_counter()
    self.update_ema()
    if timed:
      sync()
      self._record(**{"time/ema_s": time.perf_counter() - ema_start})
    sync()
    t4 = time.perf_counter()
    self.iteration += 1
    if cfg.probe_share:
      self.probe_tick()
    self._record(**{"optim/lr": lr})
    if timed:
      self._record(
        **{
          "time/collect_s": t1 - t0,
          "time/model_s": t2 - t1,
          "time/actor_s": t3 - t2,  # actor and critic together when graphed
          "time/critic_s": t4 - t3,
          "time/iteration_s": t4 - t0,
          "throughput/env_steps_per_s": steps * cfg.num_envs / max(t1 - t0, 1e-9),
        }
      )

  @torch.no_grad()
  def update_ema(self) -> None:
    if getattr(self, "ema", None) is None:
      return
    decay = self.cfg.policy_ema_decay
    for target, live in zip(self.ema.parameters(), self.tracker.parameters(), strict=True):
      target.lerp_(live, 1 - decay)
    # Fixed fitted affine normalizers are inference state, not trainable weights.
    for target, live in zip(self.ema.buffers(), self.tracker.buffers(), strict=True):
      target.copy_(live)
    self.ema_updates += 1

  @torch.no_grad()
  def probe_tick(self) -> None:
    """EMA snapshot sweep, twenty side steps per update; apply only a full sweep.

    Separate simulator and forked RNG preserve continuing training episodes.
    The sweep is interleaved, not concurrently streamed: its full cost is timed.
    """
    cfg, env = self.cfg, self.probe_env
    if env is None:  # refinement has its own role-specific sampler
      return
    clock = time.perf_counter()
    devices = [torch.device(self.device)] if self.device.startswith("cuda") else []
    with torch.random.fork_rng(devices=devices):
      if self.probe_state is None:
        if self.iteration < cfg.probe_start or self.iteration % cfg.probe_every:
          return
        self.probe_policy.load_state_dict(self.ema.state_dict())
        clips, tiles = self.probe_tiles.unbind(-1)
        lead = int(torch.randint(200, 451, (1,), device=self.device, generator=self.probe_rng))
        start = (tiles - lead).clamp_min(0)
        env.reset(assignment=(clips, start))
        stop = torch.minimum(tiles + 300, self.lib.lengths[clips] - 1)
        self.probe_state = dict(
          active=torch.ones_like(clips, dtype=torch.bool),
          failed=torch.zeros_like(clips, dtype=torch.bool),
          frames=torch.full_like(clips, -1),
          stop=stop,
          began=self.iteration,
        )
      p = self.probe_state
      for _ in range(20):
        _, features, history = env.policy_inputs()
        action = self.probe_policy(features, history).clamp(-cfg.action_clip, cfg.action_clip)
        out = env.step(action, auto_reset=False)
        hit = p["active"] & out["transition"]["failure"]
        p["frames"][hit] = env.cmd.frame[hit]
        p["failed"] |= hit
        p["active"] &= ~hit & (env.cmd.frame < p["stop"])
        if not bool(p["active"].any()):
          self.sampler.record_probes(self.probe_tiles[:, 0], p["frames"], p["failed"])
          self._record(
            **{
              "probe/failure_fraction": p["failed"].float().mean(),
              "probe/snapshot_lag_updates": self.iteration - p["began"],
              "probe/worlds": len(self.probe_tiles),
            }
          )
          self.probe_state = None
          break
    self._record(**{"time/probe_s": time.perf_counter() - clock})

  def pop_stats(self) -> dict[str, float]:
    out: dict[str, float] = {}
    sums = ("episodes/finished", "episodes/failures", "episodes/timeouts", "episodes/clip_ends")
    keys, reduced = [], []  # device reductions, read back in one transfer
    for k, v in self.stats.items():
      ts = [x.to(self.device) for x in v if torch.is_tensor(x)]
      fs = [float(x) for x in v if not torch.is_tensor(x)]
      if ts:
        if fs:
          ts.append(torch.tensor(fs, device=self.device))
        vals = torch.cat(ts)
        if vals.numel():
          keys.append(k)
          reduced.append(vals.sum() if k in sums else vals.mean())
      elif fs:
        out[k] = float(sum(fs)) if k in sums else float(sum(fs) / len(fs))
    if reduced:
      out |= dict(zip(keys, torch.stack(reduced).cpu().tolist(), strict=True))
    if self.cfg.actor_lr_multiplier != 1.0 and self.lr_decay_at is None:
      if out.get("episodes/diagnostic_normalized_return", -math.inf) >= self.cfg.actor_lr_trigger:
        self.lr_decay_at = self.iteration
    out["optim/actor_lr_decay_at"] = float(self.lr_decay_at if self.lr_decay_at is not None else -1)
    out["optim/ema_updates"] = float(getattr(self, "ema_updates", 0))
    now = time.perf_counter()
    last_it, last_clock = getattr(self, "_log_iteration", None), getattr(self, "_log_clock", now)
    if last_it is not None and self.iteration > last_it:
      out["throughput/iterations_per_s"] = (self.iteration - last_it) / max(now - last_clock, 1e-9)
    self._log_clock, self._log_iteration = now, self.iteration
    ends = sum(
      out.get(k, 0.0) for k in ("episodes/failures", "episodes/timeouts", "episodes/clip_ends")
    )
    if ends > 0:
      out["episodes/failure_fraction"] = out.get("episodes/failures", 0.0) / ends
      out["episodes/timeout_fraction"] = out.get("episodes/timeouts", 0.0) / ends
      out["episodes/clip_end_fraction"] = out.get("episodes/clip_ends", 0.0) / ends
    s = self.sampler
    p = s.current()
    out["sampler/visited_bin_fraction"] = float((s.visits > 0).float().mean())
    out["sampler/estimate_mean"] = (
      float(s.estimate[s.visits > 0].mean()) if (s.visits > 0).any() else 0.0
    )
    out["sampler/current_entropy_ratio"] = float(-(p * (p + 1e-12).log()).sum() / math.log(len(p)))
    out["progress/iteration"] = float(self.iteration)
    out["progress/vector_steps"] = float(self.vector_steps)
    out["progress/transitions"] = float(self.vector_steps * self.cfg.num_envs)
    self.stats = {}
    return out

  # --- evaluation -------------------------------------------------------------
  def training_fingerprint(self) -> dict[str, str]:
    """Digests of everything a side rollout must leave untouched."""
    env = self.train_env
    sim = env.env.sim
    tensors = {
      "qpos": sim.data.qpos,
      "qvel": sim.data.qvel,
      "ctrl": sim.data.ctrl,
      "dr_fields": torch.cat(
        [getattr(sim.model, f).reshape(env.num_envs, -1) for f in env.phys.model_fields[:8]], -1
      ),
      "encoder_bias": env.robot.data.encoder_bias,
      "context": env.context,
      "motion_clip_frame": torch.stack(
        (env.cmd.clip, env.cmd.frame, env.cmd.start_bin, env.cmd.start_frame)
      ),
      "mjlab_episode_length": env.env.episode_length_buf,
      "history": env.history,
      "prev_action": env.prev_action,
      "push_state": env.pstate if env.push is not None else torch.zeros(1),
      "episode_counters": torch.stack(
        (
          env.ep_len.float(),
          env.ep_return,
          env.ep_disc_return,
          env.ep_diagnostic_return,
          env.episode.float(),
        )
      ),
      "sampler": torch.cat([v.float() for v in self.sampler.state_dict().values()]),
      "rng_cpu": torch.get_rng_state(),
    }
    if self.device.startswith("cuda"):
      tensors["rng_cuda"] = torch.cuda.get_rng_state(self.device)
    return {
      k: hashlib.sha256(v.detach().contiguous().cpu().numpy().tobytes()).hexdigest()[:16]
      for k, v in tensors.items()
    } | {"replay_count": str(self.replay.count), "next_episode_id": str(env.next_episode_id)}

  @torch.no_grad()
  def evaluate(self) -> tuple[dict[str, float], dict[str, str], dict[str, str]]:
    """Deterministic held-out/training-clip rollouts in the separate eval envs.

    Starts every eval clip at frame 0 with training physics randomization and
    sensor noise, no reset perturbation and no action noise; runs to failure,
    clip completion or the 10 s timeout. The global RNG is forked so training
    randomness is unchanged, and the training-state fingerprint is compared.
    """
    before = self.training_fingerprint()
    devices = [torch.device(self.device)] if self.device.startswith("cuda") else []
    metrics: dict[str, float] = {}
    with torch.random.fork_rng(devices=devices):
      for tag, env in self.eval_envs.items():
        torch.manual_seed(self.cfg.eval_seed)
        metrics |= self._eval_rollout(env, tag)
        if self.ema is not None:
          torch.manual_seed(self.cfg.eval_seed)
          metrics |= self._eval_rollout(env, tag + "_ema", policy=self.ema)
    after = self.training_fingerprint()
    metrics["eval/training_state_preserved"] = float(before == after)
    if before != after:
      raise RuntimeError("Evaluation changed continuing training state")
    return metrics, before, after

  def _eval_rollout(self, env: RealEnv, tag: str, policy=None) -> dict[str, float]:
    cfg = self.cfg
    n = env.num_envs
    clips = torch.arange(n, device=self.device)
    starts = torch.zeros_like(clips) if self.eval_starts is None else self.eval_starts
    env.reset(assignment=(clips, starts))
    alive = torch.ones(n, dtype=torch.bool, device=self.device)
    failed = torch.zeros_like(alive)
    acc: dict[str, torch.Tensor] = {}
    traj: dict[str, list[torch.Tensor]] = {
      k: []
      for k in (
        "state",
        "action",
        "next_state",
        "context",
        "clip",
        "frame",
        "alive",
        "reward",
        "prev_action",
      )
    }
    steps = torch.zeros(n, device=self.device)
    for _ in range(cfg.eval_steps):
      prev = env.prev_action.clone()
      _, features, history = env.policy_inputs()
      action = (self.tracker if policy is None else policy)(features, history).clamp(
        -cfg.action_clip, cfg.action_clip
      )
      out = env.step(action, auto_reset=False)
      tr, info = out["transition"], out["info"]
      for k in ("state", "action", "next_state", "context", "clip", "frame"):
        traj[k].append(tr[k])
      traj["alive"].append(alive.clone())
      traj["reward"].append(info["reward"])
      traj["prev_action"].append(prev)
      m = alive.float()
      steps += m
      vals = {
        "reward": info["reward"],
        "saturation": info["saturation"],
        **{k: v for k, v in info["terms"].items() if k.startswith("err_")},
      }
      if cfg.eval_manifest:
        ref = self.eval_lib.state(tr["clip"].long(), tr["frame"].long() + 1)
        rb, fb = self.kin(tr["next_state"]), self.kin(ref)
        vals |= {
          f"global_{name}_{quantity}": value
          for name, i in (("pelvis", 0), ("torso", 1))
          for quantity, value in (
            ("pos_m", (rb.pos[:, i] - fb.pos[:, i]).norm(dim=-1)),
            ("ori_rad", K.quat_angle_sq(rb.quat[:, i], fb.quat[:, i]).sqrt()),
          )
        }
        if self.eval_lib.contacts is not None:
          rows = self.eval_lib.offsets[tr["clip"].long()] + torch.minimum(
            tr["frame"].long() + 1, self.eval_lib.lengths[tr["clip"].long()] - 1
          )
          contact = self.eval_lib.contacts[rows]
          feet_v = rb.lin_vel[:, R.FEET, :2].norm(dim=-1)
          simulated = (rb.pos[:, R.FEET, 2] < R.CONTACT_Z).float()
          vals["contact_disagreement"] = (simulated - contact).abs().mean(-1)
          vals["stance_slip_m_per_s"] = (feet_v * contact).sum(-1) / contact.sum(-1).clamp_min(1)
      for k, v in vals.items():
        acc[k] = acc.get(k, torch.zeros(n, device=self.device)) + v * m
      failed |= alive & tr["failure"]
      alive &= ~info["done"]
      if not alive.any():
        break
    traj_t = {k: torch.stack(v) for k, v in traj.items()}
    # Physical target rates of the deterministic eval actions (jitter.py).
    live = traj_t["alive"][1:] & traj_t["alive"][:-1]
    live[: J.SETTLE_STEPS] = False
    actions = self.joints.expand(traj_t["action"])
    rates = J.target_rate_sums(actions * self.action_scale, live, POLICY_HZ)
    available = torch.minimum(
      self.eval_lib.lengths - 1 - starts, torch.full_like(self.eval_lib.lengths, cfg.eval_steps)
    ).float()
    metrics: dict[str, float] = {}
    for split in ("val", "train"):
      sel = torch.tensor([sp == split for sp in self.eval_split], device=self.device)
      if not sel.any():
        continue
      st = steps[sel].clamp_min(1)
      metrics[f"eval_{split}{tag}/success_rate"] = float((~failed[sel]).float().mean())
      metrics[f"eval_{split}{tag}/failure_rate"] = float(failed[sel].float().mean())
      metrics[f"eval_{split}{tag}/episode_length_s"] = float(steps[sel].mean() / POLICY_HZ)
      metrics[f"eval_{split}{tag}/normalized_return"] = float(
        (acc["reward"][sel] / (R.MAX_REWARD * available[sel])).mean()
      )
      metrics[f"eval_{split}{tag}/survived_fraction"] = float((steps[sel] / available[sel]).mean())
      for k, v in acc.items():
        metrics[f"eval_{split}{tag}/{k}"] = float((v[sel] / st).mean())
      metrics |= J.target_rate_metrics(
        {k: v[sel] for k, v in rates.items()}, G1.ACTION_JOINT_NAMES, f"eval_{split}{tag}/"
      )
      if cfg.eval_manifest:
        for dataset in sorted({c.get("dataset", "unknown") for c in self.eval_lib.clips}):
          ds = sel & torch.tensor(
            [c.get("dataset", "unknown") == dataset for c in self.eval_lib.clips],
            device=self.device,
          )
          if ds.any():
            metrics[f"eval_{split}{tag}/{dataset}/success_rate"] = float(
              (~failed[ds]).float().mean()
            )
            metrics[f"eval_{split}{tag}/{dataset}/survived_fraction"] = float(
              (steps[ds] / available[ds]).mean()
            )
    # Eval rollouts never enter replay; without a validation split the
    # model error is measured on all of them.
    val = torch.tensor([sp == "val" for sp in self.eval_split], device=self.device)
    metrics |= self.heldout_model_errors(traj_t, val if bool(val.any()) else ~val, tag)
    return metrics

  @torch.no_grad()
  def heldout_model_errors(
    self, traj: dict, envs: torch.Tensor, tag: str = "", max_windows: int = 4096
  ):
    """World-model error on held-out real eval transitions (never in replay)."""
    out: dict[str, float] = {}
    T = traj["state"].shape[0]
    alive = traj["alive"] & envs[None]
    for k in (1, 8, 32):
      if T < k:
        continue
      ok = torch.ones_like(alive[: T - k + 1])
      for j in range(k):
        ok &= alive[j : T - k + 1 + j]
      idx = ok.nonzero(as_tuple=False)
      if len(idx) == 0:
        continue
      idx = idx[torch.randperm(len(idx), device=self.device)[:max_windows]]
      t0, e = idx[:, 0], idx[:, 1]
      s = traj["state"][t0, e]
      ctx_n = normalize_context(traj["context"][t0, e])
      for j in range(k):
        a = traj["action"][t0 + j, e]
        inc = self.world.increment(
          O.local_state(s, self.joints), a, self.world_context(ctx_n, None, s)
        )
        s = SI.compose(s, inc, self.joints, self.default_q)
      true = traj["next_state"][t0 + k - 1, e]
      clip, frame = traj["clip"][t0 + k - 1, e].long(), traj["frame"][t0 + k - 1, e].long()
      ref = self.eval_lib.state(clip, frame + 1)
      a, prev = traj["action"][t0 + k - 1, e], traj["prev_action"][t0 + k - 1, e]
      r_pred = R.tracking_reward(
        self.kin(s), self.kin(ref), a, prev, s[:, 13:40], self.soft_lo, self.soft_hi
      )["total"]
      r_true = traj["reward"][t0 + k - 1, e]
      bp, bt = self.kin(s, velocities=False).pos, self.kin(true, velocities=False).pos
      out |= {
        f"model_heldout{tag}/pelvis_pos_err_m_{k}step": float(
          (s[:, :3] - true[:, :3]).norm(dim=-1).mean()
        ),
        f"model_heldout{tag}/pelvis_rot_err_rad_{k}step": float(
          K.quat_angle_sq(s[:, 3:7], true[:, 3:7]).sqrt().mean()
        ),
        f"model_heldout{tag}/joint_pos_rmse_rad_{k}step": float(
          (s[:, 13:40] - true[:, 13:40]).pow(2).mean().sqrt()
        ),
        f"model_heldout{tag}/joint_vel_rmse_{k}step": float(
          (s[:, 40:67] - true[:, 40:67]).pow(2).mean().sqrt()
        ),
        f"model_heldout{tag}/body_pos_err_m_{k}step": float((bp - bt).norm(dim=-1).mean()),
        f"model_heldout{tag}/reward_abs_err_{k}step": float((r_pred - r_true).abs().mean()),
        f"model_heldout{tag}/reward_true_{k}step": float(r_true.mean()),
        f"model_heldout{tag}/windows_{k}step": float(len(idx)),
      }
    return out

  # --- native state ---------------------------------------------------------
  def policy_state(self) -> dict:
    return {
      "tracker": self.tracker.state_dict(),
      "iteration": self.iteration,
      "vector_steps": self.vector_steps,
      "cfg": self.cfg.to_dict(),
      "ema": self.ema.state_dict() if getattr(self, "ema", None) is not None else None,
      "ema_updates": getattr(self, "ema_updates", 0),
      "lr_decay_at": getattr(self, "lr_decay_at", None),
    }

  def resumable_state(self) -> dict:
    rng = {"cpu": torch.get_rng_state()}
    if self.device.startswith("cuda"):
      rng["cuda"] = torch.cuda.get_rng_state(self.device)
    return {
      **self.policy_state(),
      "world": self.world.state_dict(),
      "critic": self.critic.state_dict(),
      "opt_world": self.opt_world.state_dict(),
      "opt_actor": self.opt_actor.state_dict(),
      "opt_critic": self.opt_critic.state_dict(),
      "sampler": self.sampler.state_dict(),
      "replay": self.replay.state_dict(),
      "rng": rng,
      "next_episode_id": self.train_env.next_episode_id,
      "normalizers_fitted": self.normalizers_fitted,
      "probe_rng": self.probe_rng.get_state() if hasattr(self, "probe_rng") else None,
      "optim_rng": getattr(self, "optim_rng", {}),
      "push_force_max": self.push.force_max if self.push is not None else None,
      "push_cell_hist": getattr(self, "cell_hist", None),
    }

  def load_resumable(self, state: dict) -> None:
    self.tracker.load_state_dict(state["tracker"])
    if getattr(self, "ema", None) is not None:
      self.ema.load_state_dict(state["ema"])
      self.ema_updates = state["ema_updates"]
    self.lr_decay_at = state.get("lr_decay_at")
    self.optim_rng = state.get("optim_rng", {})
    if self.push is not None and state.get("push_force_max") is not None:
      self.push.force_max = state["push_force_max"]
    if getattr(self, "cell_hist", None) is not None and state.get("push_cell_hist") is not None:
      self.cell_hist = state["push_cell_hist"]
      self._update_cells()
    if state.get("probe_rng") is not None:
      self.probe_rng.set_state(state["probe_rng"].cpu())
    self.world.load_state_dict(state["world"])
    self.critic.load_state_dict(state["critic"])
    self.opt_world.load_state_dict(state["opt_world"])
    self.opt_actor.load_state_dict(state["opt_actor"])
    self.opt_critic.load_state_dict(state["opt_critic"])
    self._device_lr()
    self.sampler.load_state_dict(state["sampler"])
    if state["replay"] is not None:  # lean (Hugging Face) states omit replay
      self.replay.load_state_dict(state["replay"])
    self.iteration, self.vector_steps = state["iteration"], state["vector_steps"]
    self._log_clock, self._log_iteration = time.perf_counter(), self.iteration
    self.normalizers_fitted = state["normalizers_fitted"]
    # torch.load(map_location=device) moves the RNG ByteTensors too; the
    # generator setters require CPU tensors.
    torch.set_rng_state(state["rng"]["cpu"].cpu())
    if "cuda" in state["rng"] and self.device.startswith("cuda"):
      torch.cuda.set_rng_state(state["rng"]["cuda"].cpu(), self.device)
    # Live simulator episodes are not part of the native state: restart them
    # with fresh episode ids so no replay window crosses the gap.
    self.train_env.next_episode_id = state["next_episode_id"]
    self.train_env.reset()
    if state["replay"] is None:  # refill replay as at the start, with the restored policy
      self.collect(self.cfg.initial_fill_steps, self.cfg.action_noise_std)


def _grad_norm(params) -> float:
  return float(_grad_norm_t(params))


def _grad_norm_t(params) -> torch.Tensor:
  sq = [p.grad.detach().float().pow(2).sum() for p in params if p.grad is not None]
  return torch.stack(sq).sum().sqrt() if sq else torch.zeros(())


@torch.no_grad()
def latent_stats(z: torch.Tensor, pre: torch.Tensor) -> dict[str, torch.Tensor]:
  """Latent usage and saturation over one imagination batch (device tensors).
  A dimension counts as active when its batch standard deviation exceeds 0.05."""
  std = z.std(0)
  return {
    "latent/abs_mean": z.abs().mean(),
    "latent/std_mean": std.mean(),
    "latent/min_dim_std": std.min(),
    "latent/active_dim_fraction": (std > 0.05).float().mean(),
    "latent/tanh_saturation_fraction": (z.abs() > 0.99).float().mean(),
    "latent/pre_abs_mean": pre.abs().mean(),
  }
