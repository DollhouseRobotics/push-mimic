"""Velocity-delta dynamics with SuperMimic's analytic pose integration.

Prediction: current-pelvis-frame linear/angular velocity deltas (3 each),
then 27 joint velocity deltas. Stored angular velocity is body-frame, so
next-state angular velocity must be transported between pelvis frames.
Pose integrates the current velocity plus 0.625 of the delta, matching four
semi-implicit physics substeps per control step. No pose correction is learned.
Full 66-channel state errors still supervise pose and velocity over rollouts.

Without fixed joints (``PolicyJoints``, owner 2026-11-21) the model predicts
only the controlled joints' velocity deltas and is supervised only on their
errors; ``compose`` holds fixed joints at the default pose with zero velocity,
as their PD targets do.
"""

from __future__ import annotations

import torch

from push_mimic.tasks.tracking.mdp import kinematics as K
from push_mimic.tasks.tracking.mdp.observations import PolicyJoints
from push_mimic.tasks.tracking.tracking_env_cfg import DECIMATION, PHYSICS_DT

INCREMENT_DIM = 33
STATE_ERROR_DIM = 66


def increment_dim(joints: PolicyJoints) -> int:
  return 6 + joints.num


def state_error_dim(joints: PolicyJoints) -> int:
  return 12 + 2 * joints.num


def _reduced(joints: PolicyJoints | None) -> bool:
  return joints is not None and not joints.full


def _heading(state: torch.Tensor) -> torch.Tensor:
  return K.yaw_matrix_from(K.quat_to_matrix(state[..., 3:7]))


def _to_heading(H: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
  return (v[..., None, :] @ H)[..., 0, :]


def increment(
  state: torch.Tensor, nxt: torch.Tensor, joints: PolicyJoints | None = None
) -> torch.Tensor:
  q, q_next = state[..., 3:7], nxt[..., 3:7]
  dvj = nxt[..., 40:67] - state[..., 40:67]
  return torch.cat(
    (
      K.quat_rotate_inv(q, nxt[..., 7:10] - state[..., 7:10]),
      K.quat_rotate_inv(q, K.quat_rotate(q_next, nxt[..., 10:13])) - state[..., 10:13],
      joints.select(dvj) if joints is not None else dvj,
    ),
    -1,
  )


def state_error(
  state: torch.Tensor, nxt: torch.Tensor, joints: PolicyJoints | None = None
) -> torch.Tensor:
  """Pose and velocity error in heading axes, with tangent-space rotation error."""
  H = _heading(state)
  dq = K.quat_to_rotvec(K.quat_mul(K.quat_conj(state[..., 3:7]), nxt[..., 3:7]))
  if _reduced(joints):
    d = nxt - state
    rest = (d[..., 10:13], joints.select(d[..., 13:40]), joints.select(d[..., 40:67]))
  else:
    rest = (nxt[..., 10:67] - state[..., 10:67],)
  return torch.cat(
    (
      _to_heading(H, nxt[..., 0:3] - state[..., 0:3]),
      dq,
      _to_heading(H, nxt[..., 7:10] - state[..., 7:10]),
      *rest,
    ),
    -1,
  )


def compose(
  state: torch.Tensor,
  inc: torch.Tensor,
  joints: PolicyJoints | None = None,
  default_q: torch.Tensor | None = None,
) -> torch.Tensor:
  """Next state; with ``joints`` fixed joints sit at ``default_q`` with zero velocity."""
  dt = PHYSICS_DT * DECIMATION
  c = (DECIMATION + 1) / (2 * DECIMATION)
  q, w = state[..., 3:7], state[..., 10:13]
  dv, dw, dvj = inc[..., :3], inc[..., 3:6], inc[..., 6:]
  quat = K.normalize(K.quat_mul(q, K.quat_from_rotvec((w + c * dw) * dt)))
  if _reduced(joints):
    dvj = joints.expand(dvj)
  joint_q = state[..., 13:40] + (state[..., 40:67] + c * dvj) * dt
  joint_v = state[..., 40:67] + dvj
  if _reduced(joints):
    joint_q = torch.where(joints.controlled, joint_q, default_q)
    joint_v = torch.where(joints.controlled, joint_v, torch.zeros_like(joint_v))
  return torch.cat(
    (
      state[..., 0:3] + (state[..., 7:10] + c * K.quat_rotate(q, dv)) * dt,
      quat,
      state[..., 7:10] + K.quat_rotate(q, dv),
      K.quat_rotate_inv(quat, K.quat_rotate(q, w + dw)),
      joint_q,
      joint_v,
    ),
    -1,
  )
