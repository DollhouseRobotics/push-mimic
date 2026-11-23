"""Prototype contact-aware tracking quality for Stage 1 tracker rollouts.

The SuperMimic success check only fails a rollout when the pelvis height
differs by more than 0.25 m or the pelvis tilts by more than 0.8. A jump the
robot performs flat-footed, or a crawl done on the knees instead of the hands,
passes it. This measure scores a rollout by how closely it reproduces the
reference both in body pose and in contact with the floor.

- Tracking: per frame, the mean distance of the 15 tracked bodies after the
  training reward's BeyondMimic torso-anchor alignment (``R.align_reference``),
  plus the absolute pelvis height error. ``track = mean_t exp(-body /
  SIGMA_BODY_M) * exp(-height / SIGMA_HEIGHT_M)``. A pelvis heading frame is
  not used: on all fours the pelvis points at the floor and its yaw is noise.
- Contact: a key body group touches the floor when its lowest collision-geom
  point is within ``CONTACT_HEIGHT_M`` of it. Reference and robot use the same
  geometric rule on the same canonical MJCF. The contact and air phases of
  each limb group, in the reference and in the robot, are events. An event
  scores the best fraction of its frames the other sequence agrees with when
  shifted by up to ``SHIFT_S``. A limb frame agrees when both sides are in the
  same state or their clearances differ by less than ``LIMB_TOLERANCE_M``: a
  reference foot hovering 5 cm above the floor while the robot plants it is
  not visible, a hand at shoulder height or a belly on the floor is.
  Reference events catch missed contacts; robot events catch extra ones.
- Flight: whole-body flight (no group touching) is strict. Every ballistic
  flight of at least ``MIN_PHASE_FRAMES``, in the reference (missed jumps) or
  the robot (extra hops), is an event; the other side agrees in frames where
  every group is above ``MATCH_AIR_M``. A flight is ballistic when the pelvis
  loses vertical velocity at least ``BALLISTIC_FRACTION`` of free fall across
  it: jump references measure a median 0.7-0.8 of g at any height, while
  references hovering slightly above the floor in crawl transitions measure
  about 0.3 and are not flights. A flight must also be visible: its lowest
  body point peaks at least ``FLIGHT_MIN_PEAK_M`` above the floor or it lasts
  at least ``FLIGHT_MIN_S``, so skipping a 5 cm, 0.08 s hop is not a failure.
  Ground phases are not events, so a flat-footed jump scores 0 here rather
  than being diluted by its stance.
- A group scores the mean of its events, and ``contact`` is the product over
  groups with events: every key group is a requirement.
- ``quality = track * contact``; ``PASS_QUALITY`` is a tentative pass line.

These constants are prototype choices, not calibrated values.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import mujoco
import numpy as np
import torch

from push_mimic.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
from push_mimic.rl.networks import Tracker
from push_mimic.tasks.tracking.mdp import kinematics as K
from push_mimic.tasks.tracking.mdp import observations as O
from push_mimic.tasks.tracking.mdp import rewards as R
from push_mimic.tasks.tracking.mdp.motion_library import POLICY_HZ, MotionLibrary
from push_mimic.tasks.tracking.tracking_env_cfg import DECIMATION

# Key body groups and the collision geoms (canonical MJCF names) of each.
CONTACT_GROUPS: dict[str, tuple[str, ...]] = {
  "left_foot": tuple(f"left_foot{i}_collision" for i in range(1, 8)),
  "right_foot": tuple(f"right_foot{i}_collision" for i in range(1, 8)),
  "left_knee": ("left_shin_collision", "left_linkage_brace_collision"),
  "right_knee": ("right_shin_collision", "right_linkage_brace_collision"),
  "left_hand": ("left_hand_collision", "left_wrist_collision"),
  "right_hand": ("right_hand_collision", "right_wrist_collision"),
  "left_elbow": ("left_elbow_yaw_collision", "left_shoulder_yaw_collision"),
  "right_elbow": ("right_elbow_yaw_collision", "right_shoulder_yaw_collision"),
  "pelvis": ("pelvis_collision", "left_hip_collision", "right_hip_collision"),
  "torso": ("torso_collision1", "torso_collision2", "torso_collision3", "head_collision"),
}
FLIGHT = "airborne"
CONTACT_HEIGHT_M = 0.03
LIMB_TOLERANCE_M = 0.10
MATCH_AIR_M = 0.015
BALLISTIC_FRACTION = 0.5
FLIGHT_MIN_PEAK_M = 0.08
FLIGHT_MIN_S = 0.15
GRAVITY = 9.81
MIN_PHASE_FRAMES = 3  # shorter phases are merged away as noise
SHIFT_S = 0.1
SIGMA_BODY_M = 0.2
SIGMA_HEIGHT_M = 0.2
MISSED_EVENT = 0.5  # an event scoring below this counts as missed
PASS_QUALITY = 0.5  # tentative pass line for ``quality``


class Geometry:
  """Lowest floor clearance of each contact group from generalized states."""

  def __init__(self, mj_model: mujoco.MjModel):
    self.model = mj_model
    self.data = mujoco.MjData(mj_model)
    names = G1.ACTION_JOINT_NAMES
    self.jq = np.array([mj_model.jnt_qposadr[mj_model.joint(n).id] for n in names])
    self.groups = {
      g: np.array([mj_model.geom(n).id for n in geoms]) for g, geoms in CONTACT_GROUPS.items()
    }

  def set_state(self, s: np.ndarray, data: mujoco.MjData | None = None) -> mujoco.MjData:
    d = self.data if data is None else data
    d.qpos[0:7] = s[0:7]
    d.qpos[self.jq] = s[13:40]
    mujoco.mj_kinematics(self.model, d)
    return d

  def lowest_points(self, d: mujoco.MjData) -> dict[str, np.ndarray]:
    """Per group, the lowest point (x, y, z) of its spheres and capsules."""
    out = {}
    for g, ids in self.groups.items():
      best = None
      for i in ids:
        c, r = d.geom_xpos[i], self.model.geom_size[i, 0]
        if self.model.geom_type[i] == mujoco.mjtGeom.mjGEOM_CAPSULE:
          axis = d.geom_xmat[i].reshape(3, 3)[:, 2] * self.model.geom_size[i, 1]
          c = c - axis if axis[2] > 0 else c + axis
        p = np.array([c[0], c[1], c[2] - r])
        if best is None or p[2] < best[2]:
          best = p
      out[g] = best
    return out

  def clearance(self, states: np.ndarray) -> np.ndarray:
    """(T, groups) lowest-point heights for (T, 67) states."""
    out = np.empty((len(states), len(self.groups)))
    for t, s in enumerate(states):
      low = self.lowest_points(self.set_state(s))
      out[t] = [low[g][2] for g in self.groups]
    return out


def contacts(clearance: np.ndarray) -> np.ndarray:
  """(T, groups + 1) booleans: each group touching, then whole-body flight."""
  c = clearance < CONTACT_HEIGHT_M
  return np.concatenate((c, ~c.any(1, keepdims=True)), 1)


def phases(x: np.ndarray) -> list[tuple[int, int, bool]]:
  """Runs (start, end, value) of a boolean sequence, with runs shorter than
  ``MIN_PHASE_FRAMES`` absorbed into the preceding run."""
  runs: list[list] = []
  for t, v in enumerate(x):
    if runs and runs[-1][2] == v:
      runs[-1][1] = t + 1
    else:
      runs.append([t, t + 1, bool(v)])
  merged: list[list] = []
  for r in runs:
    if merged and (r[1] - r[0] < MIN_PHASE_FRAMES or merged[-1][2] == r[2]):
      merged[-1][1] = r[1]
    else:
      merged.append(r)
  if len(merged) > 1 and merged[0][1] - merged[0][0] < MIN_PHASE_FRAMES:
    merged[1][0] = 0
    merged.pop(0)
  return [tuple(r) for r in merged]


def agree(own: np.ndarray, other: np.ndarray, value: bool, flight: bool) -> np.ndarray:
  """Frames of ``other`` that agree with a phase of ``own`` with ``value``.
  For flight the clearances are each frame's lowest point over all groups."""
  if flight:
    return other > MATCH_AIR_M if value else other < CONTACT_HEIGHT_M
  same = (other < CONTACT_HEIGHT_M) == value
  return same | (np.abs(own - other) < LIMB_TOLERANCE_M)


def phase_score(own: np.ndarray, other: np.ndarray, a: int, b: int, value: bool, flight: bool):
  """Best fraction of the phase's frames that ``other``, shifted by up to
  ``SHIFT_S``, agrees with."""
  shift = round(SHIFT_S * POLICY_HZ)
  t = np.arange(a, b)
  best = 0.0
  for d in range(-shift, shift + 1):
    u = t + d
    ok = (u >= 0) & (u < len(other))
    x = float(agree(own[t[ok]], other[u[ok]], value, flight).sum()) / (b - a)
    best = max(best, x)
  return best


@dataclass
class ContactReport:
  score: float
  events: int
  missed_events: int
  group_scores: dict[str, float] = field(default_factory=dict)
  ref_flight_phases: int = 0
  missed_flight_phases: int = 0
  ref_contact_frames: dict[str, int] = field(default_factory=dict)
  robot_contact_frames: dict[str, int] = field(default_factory=dict)
  missed: list[dict] = field(default_factory=list)


def ballistic(vz: np.ndarray, a: int, b: int) -> bool:
  """Whether the pelvis vertical velocity ``vz`` falls by at least
  ``BALLISTIC_FRACTION`` of free fall from just before to just after [a, b)."""
  a0, b0 = max(a - 1, 0), min(b, len(vz) - 1)
  return -(vz[b0] - vz[a0]) >= BALLISTIC_FRACTION * GRAVITY * (b0 - a0) / POLICY_HZ


def visible(low: np.ndarray, a: int, b: int) -> bool:
  """Whether a flight over [a, b) with lowest-point clearance ``low`` is big
  enough to see: high enough or long enough."""
  return low[a:b].max() >= FLIGHT_MIN_PEAK_M or (b - a) / POLICY_HZ >= FLIGHT_MIN_S


def contact_score(
  ref_clear: np.ndarray, robot_clear: np.ndarray, ref_vz: np.ndarray, robot_vz: np.ndarray
) -> ContactReport:
  names = [*CONTACT_GROUPS, FLIGHT]
  ref_c, robot_c = contacts(ref_clear), contacts(robot_clear)
  ref_low, robot_low = ref_clear.min(1), robot_clear.min(1)
  per_group, missed = {}, []
  events = flights = missed_flights = 0
  for k, g in enumerate(names):
    flight = g == FLIGHT
    if not flight and not ref_c[:, k].any() and not robot_c[:, k].any():
      continue  # neither side puts this group on the floor
    r, s = (ref_low, robot_low) if flight else (ref_clear[:, k], robot_clear[:, k])
    gs = []
    # Reference phases are checked against the robot and robot phases against
    # the reference.
    for side, own, other, seq, vz in (
      ("ref", r, s, ref_c, ref_vz),
      ("robot", s, r, robot_c, robot_vz),
    ):
      for a, b, v in phases(seq[:, k]):
        if flight and (not v or not ballistic(vz, a, b) or not visible(own, a, b)):
          continue
        x = phase_score(own, other, a, b, v, flight)
        gs.append(x)
        if x < MISSED_EVENT:
          missed.append(dict(group=g, source=side, contact=v, start=a, end=b, score=x))
        if flight and side == "ref":
          flights += 1
          missed_flights += int(x < MISSED_EVENT)
    if gs:
      events += len(gs)
      per_group[g] = float(np.mean(gs))
  return ContactReport(
    score=float(np.prod(list(per_group.values()))),
    events=events,
    missed_events=len(missed),
    group_scores=per_group,
    ref_flight_phases=flights,
    missed_flight_phases=missed_flights,
    ref_contact_frames={g: int(ref_c[:, k].sum()) for k, g in enumerate(names)},
    robot_contact_frames={g: int(robot_c[:, k].sum()) for k, g in enumerate(names)},
    missed=missed,
  )


def tracking_errors(kin: K.Kinematics, robot: torch.Tensor, ref: torch.Tensor):
  """Per frame: mean torso-aligned body error (m), pelvis height error (m)."""
  rb, fb = kin(robot, velocities=False), kin(ref, velocities=False)
  pos, _ = R.align_reference(rb, fb)
  e_body = (pos - rb.pos).norm(dim=-1).mean(-1)
  e_height = (robot[..., 2] - ref[..., 2]).abs()
  return e_body, e_height


def quality(kin: K.Kinematics, geometry: Geometry, robot: np.ndarray, ref: np.ndarray) -> dict:
  """Score a (T, 67) robot trajectory against its (T, 67) reference."""
  rt, ft = torch.from_numpy(robot).float(), torch.from_numpy(ref).float()
  e_body, e_height = tracking_errors(kin, rt, ft)
  track = torch.exp(-e_body / SIGMA_BODY_M) * torch.exp(-e_height / SIGMA_HEIGHT_M)
  ref_clear, robot_clear = geometry.clearance(ref), geometry.clearance(robot)
  report = contact_score(ref_clear, robot_clear, ref[:, 9], robot[:, 9])
  t = float(track.mean())
  return dict(
    track=t,
    contact=report.score,
    quality=t * report.score,
    quality_pass=t * report.score >= PASS_QUALITY,
    mean_aligned_body_err_m=float(e_body.mean()),
    mean_pelvis_height_err_m=float(e_height.mean()),
    max_pelvis_height_err_m=float(e_height.max()),
    contact_events=report.events,
    missed_contact_events=report.missed_events,
    missed_events=report.missed,
    contact_group_scores=report.group_scores,
    ref_flight_phases=report.ref_flight_phases,
    missed_flight_phases=report.missed_flight_phases,
    ref_flight_frames=report.ref_contact_frames[FLIGHT],
    robot_flight_frames=report.robot_contact_frames[FLIGHT],
    ref_contact_frames=report.ref_contact_frames,
    robot_contact_frames=report.robot_contact_frames,
  )


@torch.no_grad()
def rollout(
  model: mujoco.MjModel,
  lib: MotionLibrary,
  windows: list[tuple[str, int, int]],
  tracker: Tracker,
  kin_torso: K.Kinematics,
  action_clip: float,
  reference_offsets: tuple[int, ...] = O.DEFAULT_REFERENCE_OFFSETS,
) -> list[dict]:
  """Track each (clip, start, steps) window from its reference state with
  clean observations, without stopping at a SuperMimic failure. Returns per window the robot and
  reference states for frames start..start+steps and the first failure step."""
  names = G1.ACTION_JOINT_NAMES
  jq = [int(model.jnt_qposadr[model.joint(n).id]) for n in names]
  jv = [int(model.jnt_dofadr[model.joint(n).id]) for n in names]
  act = [model.actuator(f"{n}_actuator").id for n in names]
  default_q = torch.tensor([G1.DEFAULT_JOINT_POS[n] for n in names])
  scale = torch.tensor([G1.ACTION_SCALE[n] for n in names])
  j = O.tracker_joints(tracker)
  tracker = copy.deepcopy(tracker).cpu().eval()
  index = {c["name"]: i for i, c in enumerate(lib.clips)}
  n = len(windows)
  clip = torch.tensor([index[w[0]] for w in windows])
  start = torch.tensor([w[1] for w in windows])
  steps = [w[2] for w in windows]
  datas = [mujoco.MjData(model) for _ in range(n)]
  ref0 = lib.state(clip, start).float()
  for d, r in zip(datas, ref0, strict=True):
    d.qpos[0:7], d.qvel[0:6] = r[0:7].numpy(), r[7:13].numpy()
    d.qpos[jq], d.qvel[jv] = r[13:40].numpy(), r[40:67].numpy()
    mujoco.mj_forward(model, d)

  def state() -> torch.Tensor:
    s = [np.concatenate((d.qpos[0:7], d.qvel[0:6], d.qpos[jq], d.qvel[jv])) for d in datas]
    return torch.from_numpy(np.stack(s).astype(np.float32))

  T = max(steps)
  robot = [state()]
  failed_at = torch.full((n,), -1)
  prev, hist = torch.zeros(n, j.num), None
  offs = torch.tensor(O.validate_reference_offsets(reference_offsets))
  for i in range(T):
    s = robot[-1]
    obs = O.actor_observation(s, prev, torch.zeros(n, len(names)), default_q, j)
    hist = obs.repeat(1, O.HISTORY) if hist is None else torch.cat((hist[:, j.obs_dim :], obs), -1)
    f = start + i
    ref_now = lib.state(clip, f).float()
    fut = lib.state(clip[:, None], f[:, None] + offs).float()
    a = tracker(O.encoder_features(kin_torso, s, ref_now, fut, j), hist).clamp(
      -action_clip, action_clip
    )
    target = default_q + scale * j.expand(a)
    for w, d in enumerate(datas):
      if i < steps[w]:
        d.ctrl[act] = target[w].numpy()
        for _ in range(DECIMATION):
          mujoco.mj_step(model, d)
    s1 = state()
    robot.append(s1)
    live = torch.tensor([i < st for st in steps])
    fail = R.physical_failure(s1, lib.state(clip, f + 1).float())[0] & live & (failed_at < 0)
    failed_at = torch.where(fail, torch.full_like(failed_at, i + 1), failed_at)
    prev = a
  states = torch.stack(robot, 1).numpy()
  out = []
  for w, (name, s0, st) in enumerate(windows):
    frames = torch.arange(s0, s0 + st + 1)
    ref = lib.state(torch.full_like(frames, index[name]), frames).float().numpy()
    out.append(
      dict(
        clip=name,
        start=s0,
        steps=st,
        failed_at_step=int(failed_at[w]),
        robot=states[w, : st + 1],
        ref=ref,
      )
    )
  return out
