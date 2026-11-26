"""Push-recovery evaluation of a Stage 1 tracker in native MuJoCo.

The robot starts at a standing reference frame, which the reference holds
(``mdp/push.held_reference``), on the exported training embodiment with the
training ground plane, nominal physics and clean observations. A horizontal
force on ``torso_link`` (default 0.2 s from 0.6 s) pushes it in a direction
relative to its heading. The event state of ``mdp/push.py`` runs alongside,
so the capture point, the step targets, touchdowns and the re-anchored
reference follow the training definitions exactly.

Per rollout: fall (pelvis below 0.4 m or torso tilt above 60 degrees, at any
time), whether the capture point 0.1 s after the push left the support area
(step needed), touchdowns in the recovery window, the paid step's landing
distance to its target, foot slide (horizontal travel of feet whose lowest
sole probe stays within 1 cm of the floor), peak pelvis tilt and the final
pelvis displacement. ``render`` draws videos with the push arrow, the centre
of mass, the live and fixed capture point and the step targets.
"""

from __future__ import annotations

import copy
import math

import mujoco
import numpy as np
import torch

from push_mimic.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
from push_mimic.rl.networks import Tracker
from push_mimic.tasks.tracking.mdp import kinematics as K
from push_mimic.tasks.tracking.mdp import observations as O
from push_mimic.tasks.tracking.mdp import push as P
from push_mimic.tasks.tracking.mdp.motion_library import POLICY_HZ, MotionLibrary
from push_mimic.tasks.tracking.tracking_env_cfg import DECIMATION

DIRECTIONS = {"backward": 180.0, "forward": 0.0, "left": 90.0, "right": -90.0}


@torch.no_grad()
def rollouts(
  model: mujoco.MjModel,
  lib: MotionLibrary,
  cases: list[dict],
  tracker: Tracker,
  kin: K.Kinematics,
  kin_torso: K.Kinematics,
  mass: P.MassModel,
  action_clip: float,
  reference_offsets: tuple[int, ...],
  weights: P.PushWeights,
  push_start_s: float = 0.6,
  seconds: float = 3.5,
) -> list[dict]:
  """Each case: clip, frame (held standing frame), force (N), direction
  (degrees from the heading) and duration_s. Returns per case the metrics and
  the per-step arrays needed for rendering."""
  names = G1.ACTION_JOINT_NAMES
  jq = [int(model.jnt_qposadr[model.joint(n).id]) for n in names]
  jv = [int(model.jnt_dofadr[model.joint(n).id]) for n in names]
  act = [model.actuator(f"{n}_actuator").id for n in names]
  torso = model.body("torso_link").id
  default_q = torch.tensor([G1.DEFAULT_JOINT_POS[n] for n in names])
  scale = torch.tensor([G1.ACTION_SCALE[n] for n in names])
  tracker = copy.deepcopy(tracker).cpu().eval()
  n = len(cases)
  clip = torch.tensor([c["clip"] for c in cases])
  frame = torch.tensor([c["frame"] for c in cases])
  ref = lib.state(clip, frame).float()
  ref[:, 7:13] = 0.0
  ref[:, 40:67] = 0.0
  datas = [mujoco.MjData(model) for _ in range(n)]
  for d, r in zip(datas, ref, strict=True):
    d.qpos[0:7] = r[0:7].numpy()
    d.qpos[jq] = r[13:40].numpy()
    mujoco.mj_forward(model, d)

  def state() -> torch.Tensor:
    s = [np.concatenate((d.qpos[0:7], d.qvel[0:6], d.qpos[jq], d.qvel[jv])) for d in datas]
    return torch.from_numpy(np.stack(s).astype(np.float32))

  heading = P._yaw(ref[:, 3:7])
  ang = heading + torch.tensor([math.radians(c["direction"]) for c in cases])
  mag = torch.tensor([float(c["force"]) for c in cases])
  t0 = torch.full((n,), round(push_start_s * POLICY_HZ))
  t1 = t0 + torch.tensor([round(c.get("duration_s", 0.2) * POLICY_HZ) for c in cases])
  s = state()
  stance = P.foot_lowest(kin(s)) < P.CONTACT_M
  p = P.scheduled_state(mag[:, None] * torch.stack((ang.cos(), ang.sin()), -1), t0, t1, stance)
  steps = round(seconds * POLICY_HZ)
  offs = torch.tensor(O.validate_reference_offsets(reference_offsets))
  planted = torch.ones(n, 2, dtype=torch.bool)
  j = tracker.joints or O.PolicyJoints()
  prev, hist = torch.zeros(n, j.num), None
  rec = {
    k: []
    for k in ("state", "force", "com", "xi", "pstate", "fallen", "low", "terms", "window", "ref")
  }
  rec["state"].append(s)
  rec["pstate"].append(p)
  for _ in range(steps):
    obs = O.actor_observation(s, prev, torch.zeros(n, len(names)), default_q, j)
    hist = obs.repeat(1, O.HISTORY) if hist is None else torch.cat((hist[:, j.obs_dim :], obs), -1)
    ref_now = P.held_reference(ref, p)
    fut = P.held_reference(ref[:, None].expand(-1, len(offs), -1), p)
    a = tracker(O.encoder_features(kin_torso, s, ref_now, fut, j), hist).clamp(
      -action_clip, action_clip
    )
    target = default_q + scale * j.expand(a)
    force = P.force_world(p)
    for w, d in enumerate(datas):
      d.ctrl[act] = target[w].numpy()
      d.xfrc_applied[torso, :3] = force[w].numpy()
      for _ in range(DECIMATION):
        mujoco.mj_step(model, d)
    s1 = state()
    bodies = kin(s1)
    com, com_vel, *mom = mass(s1, momentum=weights.momentum > 0)
    p, terms, _, window = P.advance(p, s1, bodies, com, com_vel, ref, planted, weights, *mom)
    rec["state"].append(s1)
    rec["force"].append(force)
    rec["com"].append(com)
    rec["xi"].append(P.capture_point(com, com_vel))
    rec["pstate"].append(p)
    rec["fallen"].append(P.fallen(s1, bodies))
    rec["low"].append(P.foot_lowest(bodies))
    rec["window"].append(window)
    rec["ref"].append(P.held_reference(ref, p))
    rec["terms"].append({k: v for k, v in terms.items() if k in ("step_dist_m", "step_paid")})
    prev, s = a, s1
  arr = {k: torch.stack(v, 1).numpy() for k, v in rec.items() if k != "terms"}
  paid = torch.stack([t["step_paid"] for t in rec["terms"]], 1).numpy()
  dist = torch.stack([t["step_dist_m"] for t in rec["terms"]], 1).numpy()
  out = []
  for w, c in enumerate(cases):
    st, low = arr["state"][w], arr["low"][w]
    kin_s = kin(torch.from_numpy(st))
    feet = kin_s.pos[:, P.FEET, :2].numpy()
    on = low < P.CONTACT_M  # (T, 2), aligned with states 1..T
    moved = np.linalg.norm(np.diff(feet, axis=0), axis=-1)  # (T, 2)
    both_on = on & np.vstack((np.array([[True, True]]), on[:-1]))
    pf = arr["pstate"][w, -1]
    hit = np.flatnonzero(paid[w] > 0.5)
    gz = K.quat_to_matrix(torch.from_numpy(st[1:, 3:7]))[:, 2, 2].clamp(-1, 1)
    end_window = int(t1[w]) + weights.window_steps
    out.append(
      dict(
        case=c,
        fell=bool(arr["fallen"][w].any()),
        fall_time_s=float(np.argmax(arr["fallen"][w]) + 1) / POLICY_HZ
        if arr["fallen"][w].any()
        else None,
        step_needed=bool(pf[P.IDX["target"]] == 1),
        target_fixed=bool(pf[P.IDX["target"]] > 0),
        window_touchdowns=int(pf[P.IDX["touchdowns"]]),
        stepped=bool(len(hit)),
        landing_dist_m=float(dist[w, hit[0]]) if len(hit) else None,
        landing_time_s=float(hit[0] + 1) / POLICY_HZ if len(hit) else None,
        foot_slide_m=float((moved * both_on).sum()),
        foot_slide_window_m=float((moved * both_on)[int(t0[w]) : end_window].sum()),
        peak_tilt_deg=float(np.degrees(np.arccos(gz.numpy())).max()),
        pelvis_shift_m=float(np.linalg.norm(st[-1, :2] - st[0, :2])),
        xi_fixed=pf[P.IDX["xi_x"] : P.IDX["xi_y"] + 1].tolist(),
        arrays={k: v[w] for k, v in arr.items()},
      )
    )
  return out


def summarize(rows: list[dict]) -> list[dict]:
  """Per force (all directions) and per force and direction."""
  out = []
  keys = sorted({(r["case"]["force"], r["case"]["direction_name"]) for r in rows})
  groups = [
    ((f, "all"), [r for r in rows if r["case"]["force"] == f]) for f in sorted({k[0] for k in keys})
  ]
  groups += [
    ((f, d), [r for r in rows if (r["case"]["force"], r["case"]["direction_name"]) == (f, d)])
    for f, d in keys
  ]
  for (f, d), rs in groups:
    ok = [r for r in rs if not r["fell"]]
    landed = [r["landing_dist_m"] for r in rs if r["landing_dist_m"] is not None]
    out.append(
      dict(
        force=f,
        direction=d,
        rollouts=len(rs),
        fall_rate=float(np.mean([r["fell"] for r in rs])),
        step_needed_rate=float(np.mean([r["step_needed"] for r in rs])),
        clean_step_rate=float(np.mean([r["stepped"] for r in rs if r["step_needed"]]))
        if any(r["step_needed"] for r in rs)
        else None,
        touchdowns_mean=float(np.mean([r["window_touchdowns"] for r in ok])) if ok else None,
        landing_dist_m_mean=float(np.mean(landed)) if landed else None,
        foot_slide_m_mean=float(np.mean([r["foot_slide_window_m"] for r in ok])) if ok else None,
        peak_tilt_deg_mean=float(np.mean([r["peak_tilt_deg"] for r in rs])),
      )
    )
  return out


# --- videos ----------------------------------------------------------------------
RED, YELLOW, ORANGE = (0.9, 0.1, 0.1, 1.0), (1.0, 0.85, 0.1, 1.0), (1.0, 0.55, 0.0, 0.9)
MAGENTA, GREEN = (0.85, 0.2, 0.85, 0.9), (0.1, 0.8, 0.25, 0.9)


def _geom(scene, kind, size, pos, mat, rgba):
  if scene.ngeom >= scene.maxgeom:
    return None
  g = scene.geoms[scene.ngeom]
  mujoco.mjv_initGeom(
    g,
    kind,
    np.asarray(size, float),
    np.asarray(pos, float),
    np.asarray(mat, float).ravel(),
    np.asarray(rgba, np.float32),
  )
  scene.ngeom += 1
  return g


def _arrow(scene, a, b, width, rgba):
  g = _geom(scene, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3), rgba)
  if g is not None:
    mujoco.mjv_connector(
      g, mujoco.mjtGeom.mjGEOM_ARROW, width, np.asarray(a, float), np.asarray(b, float)
    )


def _disc(scene, xy, radius, rgba, z=0.003):
  _geom(
    scene,
    mujoco.mjtGeom.mjGEOM_CYLINDER,
    (radius, 0.002, 0.0),
    (xy[0], xy[1], z),
    np.eye(3),
    rgba,
  )


def _foot_box(scene, xy, yaw, rgba):
  c, s = math.cos(yaw), math.sin(yaw)
  mat = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
  _geom(scene, mujoco.mjtGeom.mjGEOM_BOX, (0.1, 0.04, 0.004), (xy[0], xy[1], 0.004), mat, rgba)


class Painter:
  """One renderer for every video (a second EGL context garbles frames)."""

  def __init__(self, model: mujoco.MjModel, width: int, height: int):
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, height)
    model.vis.headlight.ambient[:] = 0.45
    model.vis.headlight.diffuse[:] = 0.7
    model.vis.headlight.specular[:] = 0.15
    model.mat_reflectance[:] = 0.0
    plane = model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
    model.geom_rgba[plane] = (0.62, 0.64, 0.68, 1.0)
    self.model, self.width, self.height = model, width, height
    self.renderer = mujoco.Renderer(model, height, width)
    self.data = mujoco.MjData(model)
    names = G1.ACTION_JOINT_NAMES
    self.jq = [int(model.jnt_qposadr[model.joint(n).id]) for n in names]
    self.torso = model.body("torso_link").id
    self.cam = mujoco.MjvCamera()

  def frame(self, row: dict, t: int, lookat: np.ndarray, azimuth: float, title: str):
    from PIL import Image, ImageDraw, ImageFont

    a = row["arrays"]
    s = a["state"][t]
    d = self.data
    d.qpos[0:7], d.qpos[self.jq] = s[0:7], s[13:40]
    mujoco.mj_kinematics(self.model, d)
    mujoco.mj_comPos(self.model, d)
    cam = self.cam
    cam.lookat[:] = (lookat[0], lookat[1], 0.55)
    cam.distance, cam.elevation, cam.azimuth = 3.0, -20.0, azimuth
    self.renderer.update_scene(d, cam)
    scene = self.renderer.scene
    k = max(t - 1, 0)  # arrays other than state are indexed by transition
    f = a["force"][min(t, len(a["force"]) - 1)] if t < len(a["force"]) else np.zeros(3)
    if np.linalg.norm(f) > 0:
      tip = d.xipos[self.torso].copy()
      _arrow(scene, tip - f / 400.0, tip, 0.03, RED)
    if t > 0:
      com = a["com"][k]
      _geom(scene, mujoco.mjtGeom.mjGEOM_SPHERE, (0.035, 0, 0), com, np.eye(3), YELLOW)
      _disc(scene, a["xi"][k], 0.04, MAGENTA)  # live capture point
    p = a["pstate"][t]
    if p[P.IDX["target"]] > 0:
      _disc(scene, (p[P.IDX["xi_x"]], p[P.IDX["xi_y"]]), 0.07, RED, z=0.002)
      if p[P.IDX["target"]] == 1:
        yaw = float(P._yaw(torch.from_numpy(s[3:7])))
        col = GREEN if p[P.IDX["paid"]] > 0.5 else ORANGE
        for i in ("tl", "tr"):
          xy = (p[P.IDX[f"{i}_x"]], p[P.IDX[f"{i}_y"]])
          _foot_box(scene, (xy[0] + 0.039 * math.cos(yaw), xy[1] + 0.039 * math.sin(yaw)), yaw, col)
    image = Image.fromarray(self.renderer.render())
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=22)
    small = ImageFont.load_default(size=16)
    draw.rectangle((0, 0, self.width, 62), fill=(0, 0, 0))
    draw.text((10, 6), title, fill="white", font=font)
    td = int(p[P.IDX["touchdowns"]])
    status = "FELL" if a["fallen"][:t].any() else ("stepped" if p[P.IDX["paid"]] > 0.5 else "")
    tgt = {0: "", 1: "step target fixed", 2: "capture point inside support"}[
      int(p[P.IDX["target"]])
    ]
    draw.text(
      (10, 36),
      f"t={t / POLICY_HZ:4.2f} s  touchdowns {td}  {tgt}  {status}",
      fill=(255, 220, 120),
      font=small,
    )
    return np.asarray(image)


def render(painter: Painter, panels: list[tuple[str, dict]], out, slow: float = 2.0) -> None:
  """Side-by-side panels (label, rollout row) of the same push case."""
  import imageio.v2 as imageio

  c = panels[0][1]["case"]
  st = panels[0][1]["arrays"]["state"]
  ang = math.radians(c["direction"]) + float(P._yaw(torch.from_numpy(st[0, 3:7])))
  azimuth = math.degrees(ang) + 90.0  # view across the push direction
  looks = [None] * len(panels)
  # Frames go to the encoder as they are drawn; a whole 1920x720 clip held in
  # memory is about 2 GB.
  writer = imageio.get_writer(
    out,
    fps=round(POLICY_HZ / slow),
    codec="libx264",
    quality=8,
    macro_block_size=8,
    # x264 sizes its pool from the visible cores; under a container CPU quota
    # (256 visible, 30 allowed on Vast) that pool thrashes for minutes per clip.
    output_params=["-threads", "4"],
  )
  with writer:
    for t in range(len(st)):
      row_imgs = []
      for j, (label, row) in enumerate(panels):
        s = row["arrays"]["state"][t]
        looks[j] = s[:2].copy() if looks[j] is None else 0.92 * looks[j] + 0.08 * s[:2]
        title = (
          f"{label}: {c['force']:.0f} N {c['direction_name']}, {c.get('duration_s', 0.2):.1f} s"
        )
        row_imgs.append(painter.frame(row, t, looks[j], azimuth, title))
      writer.append_data(np.concatenate(row_imgs, 1))
