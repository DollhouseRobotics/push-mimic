"""Push-recovery episodes for the Stage 1 tracker (our adaptation, spec "Push recovery").

A share of training episodes start from a standing reference frame that the
reference then holds, and receive one horizontal push on ``torso_link``. After
the push the tracker gets one capture-point step target, an event reward when a
foot lands after real air time, and anti-stutter costs; leg and root tracking
step aside during the recovery window and the held reference follows the robot's
position (not its heading) until the window ends.

Everything the reward needs is carried in a per-env event state ``pstate``
(``P_DIM`` floats, layout ``IDX``) that real collection stores in replay.
``advance`` is a pure function of that state and the post-step generalized
state, so real collection and imagination share one implementation, and the
world model receives the scheduled push force as an extra input
(``force_input``). The actor never sees any of it: the critic does
(``critic_features``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np
import torch

from push_mimic.tasks.tracking.mdp import kinematics as K
from push_mimic.tasks.tracking.mdp import rewards as R

DT = 0.02  # policy step
GRAVITY = 9.81
FEET = (5, 8)  # left/right ankle_roll_link in TRACKED_BODIES
# Sole in the ankle-roll frame: middle of the foot capsules, heel/centre/toe
# probes 9 cm apart, support rectangle including the capsule radius.
SOLE_X_FRONT, SOLE_X_REAR = 0.132, -0.054  # longest capsule endpoints
SOLE_HALF_WIDTH = 0.026  # outermost capsule axis
SOLE_Z = -0.035  # capsule axis z (-0.025) minus radius (0.01)
SOLE_CENTER = (0.5 * (SOLE_X_FRONT + SOLE_X_REAR), 0.0, SOLE_Z)
SOLE_PROBES = (-0.09, 0.0, 0.09)
FOOT_HALF = (0.5 * (SOLE_X_FRONT - SOLE_X_REAR) + 0.01, SOLE_HALF_WIDTH + 0.01)
CONTACT_M = 0.01  # lowest probe below this is a stance foot (touchdowns, air time)
SLIDE_FULL_M, SLIDE_ZERO_M = 0.01, 0.03  # slide gate fades from 1 to 0 between these
MIN_AIR_S = 0.12
TARGET_DELAY = 5  # steps after the push ends: capture point fixed 0.1 s later
SUPPORT_MARGIN_M = 0.02
STEP_SIGMA_M = 0.08
DEADBAND_RAD = R.DEADBAND_RAD
ALLOWED_TOUCHDOWNS = 2  # capture step and one rejoin step per window
SETTLE_S = 0.5
PLANTED_LAG = 5
CELL_FORCE_N = 25.0  # clean-recovery curriculum force bin
CELL_DIRS = 8
CELL_DURATIONS = ((5, 8), (9, 11), (12, 15))  # push steps: about 0.1, 0.2, 0.3 s
CP_MARGIN_SIGMA_M = 0.05
FALL_HEIGHT_M = 0.4  # inside the window only a fall ends the episode
FALL_COS = (
  0.5  # torso tilt 60 degrees  # reference foot planted at the frame and this many frames earlier
)

_NAMES = (
  "push",  # 1 for a push episode (held standing reference)
  "fx",  # push force, world N
  "fy",
  "t0",  # push acts on transitions from episode step t0 ...
  "t1",  # ... up to, not including, t1
  "k",  # steps completed in the episode at this (pre-step) state
  "ax",  # held-reference anchor: translation x, y and yaw
  "ay",
  "ayaw",
  "target",  # 0 not fixed yet, 1 step needed, 2 capture point inside support
  "xi_x",  # capture point fixed 0.1 s after the push
  "xi_y",
  "tl_x",  # step targets of the left and right foot
  "tl_y",
  "tr_x",
  "tr_y",
  "air_l",  # air time per foot, s
  "air_r",
  "contact_l",  # stance flags at this state
  "contact_r",
  "touchdowns",  # touchdowns inside the recovery window
  "paid",  # step reward paid
  "slide",  # planted-foot slide in the recovery window, m (curriculum outcome)
  "yaw_err",  # |pelvis yaw - held reference yaw| at this state, rad (curriculum outcome)
  "cell",  # clean-recovery curriculum cell of this push, -1 without cells
)
IDX = {n: i for i, n in enumerate(_NAMES)}
P_DIM = len(_NAMES)
CRITIC_DIM = 23
REWARD_TERMS = (
  "push_step",
  "push_capture",
  "push_tilt",
  "push_heading",
  "push_cp_margin",
  "push_momentum",
  "push_settle",
  "touchdown",
  "foot_slide",
)
FORCE_SCALE = 100.0  # N per world-model input unit


@dataclass(frozen=True)
class PushWeights:
  """Unscaled reward weights (before ``reward_scale``), tracking maximum 5 per step."""

  window_steps: int = 75
  step: float = 20.0
  capture: float = 10.0
  tilt: float = 10.0
  heading: float = 0.0  # 0: no heading cost (every recipe before 2026-11-26)
  # Survey ablations (2026-11-26); 0 / 15 leave every recipe unchanged.
  cp_margin: float = 0.0  # dense capture-point margin reward after the push
  momentum: float = 0.0  # centroidal angular momentum cost in the window
  tilt_deadband_deg: float = 15.0
  settle: float = 1.0
  touchdown: float = 5.0
  slide_push: float = 1.2
  slide_track: float = 0.5
  touchdown_track: float = 0.5
  # False: push-only ablation. Episodes, pushes and the event state are the
  # same, but ``advance`` pays no event rewards or costs, never re-anchors the
  # reference and reports no recovery window, so the tracking reward, contact
  # bonus and termination stay exactly the baseline's.
  shaping: bool = True
  # False: no recovery-window objective (leg/root tracking fade, anchor
  # deadband, window-only fall check, contact bonus off). Event terms keep their
  # weights and the reference still re-anchors during the window.
  recovery_window: bool = True
  # True: the re-anchored reference also turns to the robot's heading, so yaw
  # tracking costs nothing in the window and the robot can turn freely (the
  # capture-point policy turned 80-120 degrees on backward pushes). False: the
  # anchor follows the robot's position only and the reference keeps its
  # heading.
  follow_yaw: bool = False


@dataclass
class PushSetup:
  """Push-episode configuration for one training environment. ``share`` and
  ``force_max`` are the curriculum values the trainer updates."""

  weights: PushWeights
  mass: MassModel
  ref_contact: torch.Tensor  # packed per-frame reference contacts of the library
  standing: torch.Tensor  # (S, 2) clip and frame of standing starts
  force_min: float = 50.0
  force_max: float = 100.0
  share: float = 0.0
  start_steps: tuple[int, int] = (15, 50)  # push onset 0.3-1.0 s into the episode
  duration_steps: tuple[int, int] = (5, 15)  # 0.1-0.3 s
  settle_steps: int = 50  # episode continues 1 s after the window
  # Clean-recovery curriculum (``enable_cells``): sampling probability per cell
  # of force bin x heading-relative direction x duration bin.
  cell_prob: torch.Tensor | None = None

  def enable_cells(self, force_cap: float) -> int:
    """Cells over force_min..force_cap in ``CELL_FORCE_N`` bins, ``CELL_DIRS``
    directions relative to the robot heading and ``CELL_DURATIONS`` step ranges;
    uniform until the trainer sets ``cell_prob``. Returns the cell count."""
    dev = self.standing.device
    lo = torch.arange(self.force_min, force_cap - 1e-6, CELL_FORCE_N, device=dev)
    nd, nt = CELL_DIRS, len(CELL_DURATIONS)
    f, d, t = torch.meshgrid(
      torch.arange(len(lo), device=dev),
      torch.arange(nd, device=dev),
      torch.arange(nt, device=dev),
      indexing="ij",
    )
    self.cell_force = lo[f.reshape(-1)]
    self.cell_dir = d.reshape(-1).float() * (2 * math.pi / nd)
    self.cell_dur = torch.tensor(CELL_DURATIONS, device=dev)[t.reshape(-1)]
    self.cell_prob = torch.full((len(self.cell_force),), 1.0 / len(self.cell_force), device=dev)
    self.force_max = force_cap
    return len(self.cell_force)

  def new_state(
    self, is_push: torch.Tensor, stance: torch.Tensor, heading: torch.Tensor | None = None
  ) -> torch.Tensor:
    """Fresh event states (n, P_DIM) with sampled push schedules for ``is_push``.
    With cells, the direction is relative to ``heading`` (pelvis yaw, rad)."""
    n, dev = len(is_push), is_push.device
    cell = torch.full((n,), -1.0, device=dev)
    if self.cell_prob is None:
      mag = self.force_min + torch.rand(n, device=dev) * max(self.force_max - self.force_min, 0.0)
      ang = torch.rand(n, device=dev) * (2 * math.pi)
      t0 = torch.randint(self.start_steps[0], self.start_steps[1] + 1, (n,), device=dev)
      dur = torch.randint(self.duration_steps[0], self.duration_steps[1] + 1, (n,), device=dev)
    else:
      c = torch.multinomial(self.cell_prob, n, replacement=True)
      cell = c.float()
      mag = self.cell_force[c] + torch.rand(n, device=dev) * CELL_FORCE_N
      ang = self.cell_dir[c] + (torch.rand(n, device=dev) - 0.5) * (2 * math.pi / CELL_DIRS)
      if heading is not None:
        ang = ang + heading
      t0 = torch.randint(self.start_steps[0], self.start_steps[1] + 1, (n,), device=dev)
      lo, hi = self.cell_dur[c, 0], self.cell_dur[c, 1]
      dur = lo + (torch.rand(n, device=dev) * (hi - lo + 1)).long().minimum(hi - lo)
    on = is_push.float()
    force = on[:, None] * mag[:, None] * torch.stack((ang.cos(), ang.sin()), -1)
    p = scheduled_state(force, t0, t0 + dur, stance, is_push)
    return _set(p, cell=torch.where(is_push, cell, torch.full_like(cell, -1.0)))

  def episode_steps(self, p: torch.Tensor, default: int) -> torch.Tensor:
    limit = col(p, "t1") + self.weights.window_steps + self.settle_steps
    return torch.where(col(p, "push") > 0.5, limit, torch.full_like(limit, default)).long()

  def standing_starts(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    pick = torch.randint(0, len(self.standing), (n,), device=self.standing.device)
    return self.standing[pick, 0], self.standing[pick, 1]


def scheduled_state(
  force_xy: torch.Tensor,
  t0: torch.Tensor,
  t1: torch.Tensor,
  stance: torch.Tensor,
  is_push: torch.Tensor | None = None,
) -> torch.Tensor:
  """Event states (n, P_DIM) at episode start: world force ``force_xy`` (n, 2)
  acting on transitions from step ``t0`` up to ``t1``, feet ``stance`` (n, 2).
  ``is_push`` defaults to all push episodes."""
  n = len(force_xy)
  if is_push is None:
    is_push = torch.ones(n, dtype=torch.bool, device=force_xy.device)
  p = torch.zeros(n, P_DIM, device=force_xy.device)
  return _set(
    p,
    push=is_push.float(),
    fx=force_xy[:, 0],
    fy=force_xy[:, 1],
    t0=t0.float(),
    t1=t1.float(),
    contact_l=stance[:, 0].float(),
    contact_r=stance[:, 1].float(),
    cell=torch.full((n,), -1.0, device=force_xy.device),
  )


def standing_frames(lib, ref_contact: torch.Tensor, speed: float = 0.3, planted: int = 10):
  """(S, 2) clip/frame pairs with both reference feet planted for ``planted``
  frames and pelvis planar speed below ``speed`` m/s: push-episode starts."""
  frames = torch.arange(len(ref_contact), device=ref_contact.device)
  clip = torch.repeat_interleave(torch.arange(lib.num_clips, device=frames.device), lib.lengths)
  local = frames - lib.offsets[clip]
  both = (ref_contact > 0.5).all(-1).float()
  # planted throughout the trailing window, within one clip
  run = torch.cumsum(both, 0)
  lag = (frames - planted).clamp_min(0)
  steady = (run - run[lag] + both[lag]) >= planted + 1
  slow = lib.qvel[:, :2].norm(dim=-1) < speed
  ok = steady & slow & (local >= planted) & (local < lib.lengths[clip] - 3)
  return torch.stack((clip[ok], local[ok]), -1)


def col(p: torch.Tensor, name: str) -> torch.Tensor:
  return p[..., IDX[name]]


def _set(p: torch.Tensor, **values: torch.Tensor) -> torch.Tensor:
  cols = list(p.unbind(-1))
  for name, v in values.items():
    cols[IDX[name]] = v.to(p.dtype)
  return torch.stack(cols, -1)


# --- geometry -------------------------------------------------------------------
_CONST: dict[tuple[str, str], torch.Tensor] = {}


def _const(name: str, device) -> torch.Tensor:
  """Small constant tensors built once per device (no copies inside CUDA graphs)."""
  key = (name, str(device))
  if key not in _CONST:
    c = torch.tensor(SOLE_CENTER)
    if name == "probes":
      v = c + torch.tensor([[x, 0.0, 0.0] for x in SOLE_PROBES])
    elif name == "corners":
      hx, hy = FOOT_HALF
      v = c + torch.tensor([[hx, hy, 0.0], [hx, -hy, 0.0], [-hx, hy, 0.0], [-hx, -hy, 0.0]])
    elif name == "dirs":
      a = torch.arange(16) * (2 * math.pi / 16)
      v = torch.stack((a.cos(), a.sin()), -1)
    else:
      raise KeyError(name)
    _CONST[key] = v.to(device)
  return _CONST[key]


def feet(x: torch.Tensor) -> torch.Tensor:
  """Left and right ankle-roll rows (..., 2, D) of per-body tensors (..., B, D).
  Slicing, not tuple indexing: no host index copy inside CUDA graph capture."""
  return torch.stack((x[..., FEET[0], :], x[..., FEET[1], :]), -2)


def _foot_points(bodies: K.BodyStates, local: torch.Tensor) -> torch.Tensor:
  """World points (..., 2, n, 3) of ankle-roll-frame points ``local`` (n, 3)."""
  pos, quat = feet(bodies.pos), feet(bodies.quat)
  R = K.quat_to_matrix(quat)  # (..., 2, 3, 3)
  return pos[..., None, :] + (R[..., None, :, :] @ local[..., None])[..., 0]


def foot_lowest(bodies: K.BodyStates) -> torch.Tensor:
  """Lowest of the heel, centre and toe sole probes per foot (..., 2), metres."""
  return _foot_points(bodies, _const("probes", bodies.pos.device))[..., 2].min(-1).values


def support_margin(point: torch.Tensor, bodies: K.BodyStates, stance: torch.Tensor):
  """Signed distance-like margin of ``point`` (..., 2) inside the convex hull of
  the stance feet's sole rectangles, from the hull's support function along 16
  directions: positive inside. Without a stance foot it is -1."""
  dev = point.device
  corners = _foot_points(bodies, _const("corners", dev))[..., :2]  # (..., 2, 4, 2)
  dirs = _const("dirs", dev)  # (16, 2)
  h = corners @ dirs.T  # (..., 2, 4, 16)
  h = torch.where(stance[..., None, None], h, torch.full_like(h, -1e3)).amax((-3, -2))
  return (h - point @ dirs.T).amin(-1).clamp_min(-1.0)


class MassModel(torch.nn.Module):
  """Whole-body centre of mass and its velocity from the generalized state,
  with the randomized torso mass and COM offset taken from the context."""

  def __init__(self, mj: mujoco.MjModel, joint_names: tuple[str, ...]):
    super().__init__()
    bodies = tuple(mj.body(b).name for b in range(1, mj.nbody) if mj.body_mass[b] > 0)
    self.kin = K.Kinematics(mj, joint_names, bodies)
    self.torso = bodies.index("torso_link")
    self.register_buffer("mass", torch.tensor(mj.body_mass[1:][mj.body_mass[1:] > 0]).float())
    ipos = [mj.body_ipos[mj.body(n).id] for n in bodies]
    self.register_buffer("ipos", torch.tensor(np.array(ipos)).float())
    ids = [mj.body(n).id for n in bodies]
    self.register_buffer("inertia", torch.tensor(np.array(mj.body_inertia[ids])).float())
    self.register_buffer("iquat", torch.tensor(np.array(mj.body_iquat[ids])).float())

  def forward(
    self, state: torch.Tensor, context: torch.Tensor | None = None, momentum: bool = False
  ):
    """(com, com_vel), and with ``momentum`` also the centroidal angular
    momentum L_G = sum m (x - c) x (v - c_dot) + R I R^T w (kg m^2/s, world)."""
    b = self.kin(state)
    mass = self.mass.expand(*state.shape[:-1], -1)
    ipos = self.ipos.expand(*state.shape[:-1], -1, -1)
    if context is not None:  # events.py context: added torso mass, torso COM offset
      t = self.torso
      mass = torch.cat(
        (mass[..., :t], mass[..., t : t + 1] + context[..., 1:2], mass[..., t + 1 :]), -1
      )
      it = ipos[..., t, :] + context[..., 2:5]
      ipos = torch.cat((ipos[..., :t, :], it[..., None, :], ipos[..., t + 1 :, :]), -2)
    r = K.quat_rotate(b.quat, ipos)
    x = b.pos + r
    v = b.lin_vel + K.cross(b.ang_vel, r)
    w = (mass / mass.sum(-1, keepdim=True))[..., None]
    com, com_vel = (w * x).sum(-2), (w * v).sum(-2)
    if not momentum:
      return com, com_vel
    orbital = mass[..., None] * K.cross(x - com[..., None, :], v - com_vel[..., None, :])
    q = K.quat_mul(b.quat, self.iquat.expand_as(b.quat))
    spin = K.quat_rotate(q, self.inertia * K.quat_rotate_inv(q, b.ang_vel))
    return com, com_vel, (orbital + spin).sum(-2)


def capture_point(com: torch.Tensor, com_vel: torch.Tensor) -> torch.Tensor:
  """Instantaneous capture point (DCM) xi = c + c_dot / omega0, omega0 = sqrt(g / z_c)."""
  omega = torch.sqrt(GRAVITY / com[..., 2:3].clamp_min(0.2))
  return com[..., :2] + com_vel[..., :2] / omega


def _heading(quat: torch.Tensor) -> torch.Tensor:
  """2x2 heading rotation (body x axis projected on the floor)."""
  return K.yaw_matrix_from(K.quat_to_matrix(quat))[..., :2, :2]


def _yaw(quat: torch.Tensor) -> torch.Tensor:
  R = K.quat_to_matrix(quat)
  return torch.atan2(R[..., 1, 0], R[..., 0, 0])


# --- schedule ---------------------------------------------------------------------
def timing(p: torch.Tensor, k: torch.Tensor, window_steps: int):
  """Leg/root tracking weight and recovery-window flag at episode step ``k``.

  The weight is 1 before the push, 0 while it acts and returns linearly to 1
  over the window that follows; the window spans push start to push end plus
  ``window_steps``. Non-push episodes always get weight 1 and no window."""
  push = col(p, "push") > 0.5
  t0, t1 = col(p, "t0"), col(p, "t1")
  since_end = k - t1
  ramp = (since_end / window_steps).clamp(0.0, 1.0)
  weight = torch.where(k <= t0, torch.ones_like(ramp), ramp)
  window = push & (k > t0) & (since_end <= window_steps)
  return torch.where(push, weight, torch.ones_like(weight)), window


def force_world(p: torch.Tensor) -> torch.Tensor:
  """Push force (..., 3) acting on the transition from this state."""
  k = col(p, "k")
  on = ((col(p, "push") > 0.5) & (k >= col(p, "t0")) & (k < col(p, "t1"))).to(p.dtype)
  zero = torch.zeros_like(on)
  return torch.stack((col(p, "fx") * on, col(p, "fy") * on, zero), -1)


def force_input(p: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
  """World-model input: the acting push force in the pelvis frame, per 100 N."""
  return K.quat_rotate_inv(state[..., 3:7], force_world(p)) / FORCE_SCALE


def held_reference(ref: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
  """Reference states (B, 67) or (B, F, 67) for push episodes: the held frame
  with zero velocities, moved by the anchor (yaw about the origin, then a
  translation). Other episodes are unchanged."""
  if ref.dim() == p.dim() + 1:
    p = p[..., None, :].expand(*ref.shape[:-1], -1)
  push = (col(p, "push") > 0.5)[..., None]
  yaw = col(p, "ayaw")
  c, s = torch.cos(yaw), torch.sin(yaw)
  x, y = ref[..., 0], ref[..., 1]
  pos = torch.stack((c * x - s * y + col(p, "ax"), s * x + c * y + col(p, "ay"), ref[..., 2]), -1)
  half = 0.5 * yaw
  zero = torch.zeros_like(half)
  dq = torch.stack((torch.cos(half), zero, zero, torch.sin(half)), -1)
  quat = K.quat_mul(dq, ref[..., 3:7])
  moved = torch.cat(
    (
      pos,
      quat,
      torch.zeros_like(ref[..., 7:13]),
      ref[..., 13:40],
      torch.zeros_like(ref[..., 40:67]),
    ),
    -1,
  )
  return torch.where(push, moved, ref)


# --- events and rewards -----------------------------------------------------------
def advance(
  p: torch.Tensor,
  s_next: torch.Tensor,
  bodies: K.BodyStates,
  com: torch.Tensor,
  com_vel: torch.Tensor,
  ref_raw: torch.Tensor,
  planted: torch.Tensor,
  w: PushWeights,
  ang_mom: torch.Tensor | None = None,
):
  """One step of the event state from pre-step ``p`` to post-step ``s_next``.

  ``bodies`` are the tracked bodies of ``s_next`` (with velocities), ``com``
  and ``com_vel`` its centre of mass, ``ref_raw`` the unmoved reference at the
  next frame and ``planted`` (B, 2) whether each reference foot is planted
  there (non-push episodes only charge touchdowns the reference lacks).
  Returns (next event state, unscaled reward terms with ``total``, leg/root
  tracking weight, recovery-window flag). Differentiable through ``s_next``.
  ``ang_mom`` is the centroidal angular momentum of ``s_next``, needed only
  when ``w.momentum`` is nonzero.
  """
  push = col(p, "push") > 0.5
  k = col(p, "k") + 1
  t1 = col(p, "t1")
  weight, window = timing(p, k, w.window_steps)
  since_end = k - t1

  # Follow the robot's position (and with ``follow_yaw`` its heading) with the
  # held reference while the window lasts.
  sd, rd = s_next.detach(), ref_raw.detach()
  yaw = _yaw(sd[:, 3:7]) - _yaw(rd[:, 3:7]) if w.follow_yaw else col(p, "ayaw")
  c, s = torch.cos(yaw), torch.sin(yaw)
  ax = sd[:, 0] - (c * rd[:, 0] - s * rd[:, 1])
  ay = sd[:, 1] - (s * rd[:, 0] + c * rd[:, 1])
  follow = window if w.shaping else torch.zeros_like(window)
  p = _set(
    p,
    ax=torch.where(follow, ax, col(p, "ax")),
    ay=torch.where(follow, ay, col(p, "ay")),
    ayaw=torch.where(follow, yaw, col(p, "ayaw")),
  )

  low = foot_lowest(bodies)
  stance = low < CONTACT_M
  was = torch.stack((col(p, "contact_l"), col(p, "contact_r")), -1) > 0.5
  air = torch.stack((col(p, "air_l"), col(p, "air_r")), -1)
  touchdown = stance & ~was
  air_before = air + DT  # air time of a foot landing on this step
  feet_xy = feet(bodies.pos)[..., :2]
  xi = capture_point(com, com_vel)

  # Fix the capture point and the step targets 0.1 s after the push ends.
  fix = push & (since_end == TARGET_DELAY) & (col(p, "target") == 0)
  xi_d = xi.detach()
  frozen = K.BodyStates(bodies.pos.detach(), bodies.quat.detach(), bodies.lin_vel, bodies.ang_vel)
  inside = support_margin(xi_d, frozen, stance) >= SUPPORT_MARGIN_M
  mid = feet_xy.detach().mean(-2)
  d = xi_d - mid
  d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
  off = feet_xy.detach() - mid[:, None]
  lateral = off - (off * d[:, None]).sum(-1, keepdim=True) * d[:, None]  # keep hip width
  targets = xi_d[:, None] + lateral  # (B, 2, 2)
  stored = torch.stack((col(p, "tl_x"), col(p, "tl_y"), col(p, "tr_x"), col(p, "tr_y")), -1)
  stored = torch.where(fix[:, None], targets.reshape(-1, 4), stored).reshape(-1, 2, 2)
  target = torch.where(fix, torch.where(inside, 2.0, 1.0), col(p, "target"))
  xi_fixed = torch.where(fix[:, None], xi_d, torch.stack((col(p, "xi_x"), col(p, "xi_y")), -1))

  # One paid capture step: the first touchdown after real air time.
  real_air = air_before >= MIN_AIR_S
  step_ok = window[:, None] & touchdown & real_air & (target == 1)[:, None]
  step_ok = step_ok & (col(p, "paid") < 0.5)[:, None]
  dist2 = ((feet_xy - stored) ** 2).sum(-1)
  step_r = torch.where(step_ok, torch.exp(-dist2 / STEP_SIGMA_M**2), torch.zeros_like(dist2))
  paid_now = step_ok.any(-1)
  margin = support_margin(xi, bodies, stance)
  capture_r = paid_now.float() * torch.sigmoid(margin / 0.01)

  # Touchdowns: two per window are free; extra ones and hops under 0.12 s cost.
  n_td = col(p, "touchdowns")
  in_win = (window[:, None] & touchdown).float()
  order = n_td[:, None] + in_win.cumsum(-1)
  extra = in_win * ((order > ALLOWED_TOUCHDOWNS).float().clamp_min((~real_air).float()))
  track_td = (~push)[:, None] & touchdown & planted
  touchdown_cost = w.touchdown * extra.sum(-1) + w.touchdown_track * track_td.float().sum(-1)

  # Foot slide: horizontal speed of feet within 1-3 cm of the floor.
  gate = ((SLIDE_ZERO_M - low) / (SLIDE_ZERO_M - SLIDE_FULL_M)).clamp(0.0, 1.0)
  slide = (gate * feet(bodies.lin_vel)[..., :2].square().sum(-1)).sum(-1)
  slide_w = torch.where(push, w.slide_push, w.slide_track)

  # Upright and settling inside the window.
  gz = K.quat_to_matrix(s_next[:, 3:7])[:, 2, 2]  # pelvis z axis against the vertical
  tilt = torch.acos(gz.clamp(-1 + 1e-6, 1 - 1e-6))
  tilt_cost = window.float() * torch.relu(tilt - math.radians(w.tilt_deadband_deg)).square()
  # Heading: pelvis yaw against the held reference's (its frame yaw plus the
  # anchor yaw), with the same deadband. A pelvis axis near vertical has no
  # heading; it costs nothing (the window's fall check handles it).
  ref_yaw = _yaw(rd[:, 3:7]) + col(p, "ayaw")
  ref_dir = torch.stack((torch.cos(ref_yaw), torch.sin(ref_yaw)), -1)
  rob_dir = K.quat_to_matrix(s_next[:, 3:7])[:, :2, 0]
  level = rob_dir.detach().norm(dim=-1) > 0.2
  rob_dir = torch.where(level[:, None], rob_dir, ref_dir)
  yaw_err = torch.atan2(
    ref_dir[:, 0] * rob_dir[:, 1] - ref_dir[:, 1] * rob_dir[:, 0], (ref_dir * rob_dir).sum(-1)
  )
  heading_cost = (window & level).float() * torch.relu(yaw_err.abs() - DEADBAND_RAD).square()
  # Dense capture-point margin after the push ends: xi inside the stance support.
  after = window & (since_end > 0) & stance.any(-1)
  cp_margin_r = after.float() * torch.exp(
    -torch.relu(SUPPORT_MARGIN_M - margin).square() / CP_MARGIN_SIGMA_M**2
  )
  mom_cost = window.float() * (
    ang_mom.square().sum(-1) if ang_mom is not None else torch.zeros_like(tilt)
  )
  settle = window & (since_end > w.window_steps - round(SETTLE_S / DT))
  settle_r = settle.float() * torch.exp(-com_vel[:, :2].square().sum(-1) / 0.2**2)

  terms = {
    "push_step": w.step * step_r.sum(-1),
    "push_capture": w.capture * capture_r,
    "push_tilt": -w.tilt * tilt_cost,
    "push_heading": -w.heading * heading_cost,
    "push_cp_margin": w.cp_margin * cp_margin_r,
    "push_momentum": -w.momentum * mom_cost,
    "push_settle": w.settle * settle_r,
    "touchdown": -touchdown_cost,
    "foot_slide": -slide_w * slide,
  }
  if not w.shaping:
    terms = {k: torch.zeros_like(v) for k, v in terms.items()}
  terms["total"] = sum(terms.values())
  terms |= {
    "slide_speed2": slide.detach(),
    "touchdown_events": touchdown.float().sum(-1),
    "window_touchdowns": in_win.sum(-1),
    "step_paid": paid_now.float(),
    "step_dist_m": torch.where(step_ok, dist2.detach().sqrt(), torch.zeros_like(dist2)).sum(-1),
    "tilt_rad": tilt.detach(),
    "heading_err_rad": yaw_err.detach().abs(),
    "cp_margin_raw": cp_margin_r.detach(),
    "ang_mom2": mom_cost.detach(),
  }
  air_next = torch.where(stance, torch.zeros_like(air), air + DT)
  planted_now = (window[:, None] & stance & was).float()
  slide_step = (planted_now * feet(bodies.lin_vel)[..., :2].detach().norm(dim=-1)).sum(-1)
  p = _set(
    p,
    k=k,
    target=target,
    xi_x=xi_fixed[:, 0],
    xi_y=xi_fixed[:, 1],
    tl_x=stored[:, 0, 0],
    tl_y=stored[:, 0, 1],
    tr_x=stored[:, 1, 0],
    tr_y=stored[:, 1, 1],
    air_l=air_next[:, 0],
    air_r=air_next[:, 1],
    contact_l=stance[:, 0].float(),
    contact_r=stance[:, 1].float(),
    touchdowns=n_td + in_win.sum(-1),
    paid=torch.maximum(col(p, "paid"), paid_now.float()),
    slide=col(p, "slide") + DT * slide_step,
    yaw_err=yaw_err.detach().abs(),
  )
  if not (w.shaping and w.recovery_window):
    weight, window = torch.ones_like(weight), torch.zeros_like(window)
  return p.detach(), terms, weight, window


def soft_fall(bodies: K.BodyStates) -> torch.Tensor:
  """Differentiable fall probability inside the recovery window: pelvis below
  0.4 m or torso tilted more than 60 degrees (sigmoid widths 0.02 m, 0.04)."""
  z = bodies.pos[..., 0, 2]
  up = K.quat_to_matrix(bodies.quat[..., 1, :])[..., 2, 2]
  alive = torch.sigmoid((z - FALL_HEIGHT_M) / 0.02) * torch.sigmoid((up - FALL_COS) / 0.04)
  return 1 - alive


def fallen(state: torch.Tensor, bodies: K.BodyStates) -> torch.Tensor:
  """Hard fall inside the window (same thresholds as ``soft_fall``)."""
  up = K.quat_to_matrix(bodies.quat[..., 1, :])[..., 2, 2]
  return (state[..., 2] < FALL_HEIGHT_M) | (up < FALL_COS)


def critic_features(
  p: torch.Tensor, state: torch.Tensor, bodies: K.BodyStates, com, com_vel, window_steps: int
) -> torch.Tensor:
  """Privileged push features (``CRITIC_DIM``), hand-scaled to about unit range."""
  push = (col(p, "push") > 0.5).float()
  k = col(p, "k")
  weight, window = timing(p, k, window_steps)
  active = (force_world(p)[..., :2].abs().sum(-1) > 0).float()
  H = _heading(state[..., 3:7])  # columns: heading x and y axes in world

  def to_local(v: torch.Tensor) -> torch.Tensor:  # world xy (..., [extra,] 2) to heading axes
    h = H.reshape(*H.shape[:-2], *([1] * (v.dim() - H.dim() + 1)), 2, 2)
    return (v[..., None, :] @ h)[..., 0, :]

  pelvis = state[..., :2]
  fixed = (col(p, "target") > 0).float()[..., None]
  xi_f = torch.stack((col(p, "xi_x"), col(p, "xi_y")), -1)
  tgt = torch.stack((col(p, "tl_x"), col(p, "tl_y"), col(p, "tr_x"), col(p, "tr_y")), -1).reshape(
    *p.shape[:-1], 2, 2
  )
  feet_xy = feet(bodies.pos)[..., :2]
  return torch.cat(
    (
      push[..., None],
      active[..., None],
      window.float()[..., None],
      (push * ((k - col(p, "t0")) / window_steps).clamp(-1.0, 2.0))[..., None],
      weight[..., None],
      to_local(torch.stack((col(p, "fx"), col(p, "fy")), -1)) / FORCE_SCALE,
      (col(p, "target") == 1).float()[..., None],
      (col(p, "target") == 2).float()[..., None],
      fixed * to_local(xi_f - pelvis),
      (fixed[..., None] * to_local(tgt - feet_xy)).reshape(*p.shape[:-1], 4),
      to_local(capture_point(com, com_vel) - pelvis),
      (torch.stack((col(p, "air_l"), col(p, "air_r")), -1) / MIN_AIR_S).clamp(0.0, 3.0),
      torch.stack((col(p, "contact_l"), col(p, "contact_r")), -1),
      (col(p, "touchdowns") / ALLOWED_TOUCHDOWNS)[..., None],
      col(p, "paid")[..., None],
    ),
    -1,
  )
