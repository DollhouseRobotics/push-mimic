"""Prototype contact-aware quality evaluation of a Stage 1 tracker.

Tracks every clip whose name matches ``--clips`` in consecutive windows of up
to ``--seconds`` from frame 0, in native MuJoCo on the exported training
embodiment with the training ground plane (nominal physics, clean
observations). Each
window records the SuperMimic success check (pelvis height and tilt) next to
the contact-aware score of ``rl/contact_quality.py``. Robot and reference
states are saved so ``--render`` can draw overlay videos without rerunning.

Examples:
  push-mimic-evaluate-contact-quality --motions data/motions --out runs/cq \\
    --checkpoint runs/baseline/checkpoints/policy_0008000.pt --clips 'jump' 'crawl'
  MUJOCO_GL=egl push-mimic-evaluate-contact-quality --motions data/motions --out runs/cq \\
    --checkpoint ... --render 'frog_jump_001__A359:0' --video-dir runs/cq/videos
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import mujoco
import numpy as np
import torch

from push_mimic.rl.networks import tracker_weights
from push_mimic.tasks.tracking.mdp.motion_library import POLICY_HZ

CHUNK = 16  # each MjData holds a 15 MB arena


def embodiment(out: Path) -> Path:
  from push_mimic.tasks.tracking.rl.export import write_embodiment

  xml = out / "embodiment" / "robot.xml"
  if not xml.exists():
    write_embodiment(out / "embodiment")
  return xml


def floor_model(xml: Path) -> mujoco.MjModel:
  spec = mujoco.MjSpec.from_file(str(xml))
  spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.0, 0.0, 0.05])
  return spec.compile()


def windows_for(clips: list[dict], patterns: list[str], seconds: float) -> list:
  steps = round(seconds * POLICY_HZ)
  rx = re.compile("|".join(patterns), re.I)
  out = []
  for c in sorted(clips, key=lambda c: c["name"]):
    if not rx.search(c["name"]):
      continue
    last = c["frames"] - 1
    for s in range(0, last, steps):
      n = min(steps, last - s)
      if n >= POLICY_HZ:
        out.append((c["name"], s, n))
  return out


_W: dict = {}


def _init(
  motions: str,
  names: list[str],
  tracker_state: dict,
  xml: str,
  clip_v: float,
  reference_offsets: tuple[int, ...],
  controlled_joints: tuple[str, ...],
):
  from push_mimic.rl.networks import Tracker
  from push_mimic.tasks.tracking.mdp import observations as O
  from push_mimic.tasks.tracking.mdp.motion_library import MotionLibrary
  from push_mimic.tasks.tracking.rl import contact_quality as CQ
  from push_mimic.tasks.tracking.rl.stage1 import build_kinematics

  torch.set_num_threads(1)
  j = O.PolicyJoints(controlled_joints)
  tracker = Tracker(j.encoder_dim, j.history_dim, j.num, joints=j)
  tracker.load_state_dict(tracker_state)
  kin, kin_torso = build_kinematics("cpu")
  model = floor_model(Path(xml))
  _W.update(
    tracker=tracker.eval(),
    kin=kin,
    kin_torso=kin_torso,
    lib=MotionLibrary(Path(motions), "cpu", clip_names=names),
    model=model,
    geometry=CQ.Geometry(model),
    action_clip=clip_v,
    reference_offsets=reference_offsets,
  )


def _run(chunk: list, states_dir: str) -> list[dict]:
  from push_mimic.tasks.tracking.rl import contact_quality as CQ

  w = _W
  rows = []
  for r in CQ.rollout(
    w["model"],
    w["lib"],
    chunk,
    w["tracker"],
    w["kin_torso"],
    w["action_clip"],
    w["reference_offsets"],
  ):
    q = CQ.quality(w["kin"], w["geometry"], r["robot"], r["ref"])
    key = f"{r['clip']}:{r['start']}"
    np.savez_compressed(
      Path(states_dir) / f"{key.replace(':', '__')}.npz", robot=r["robot"], ref=r["ref"]
    )
    rows.append(
      dict(key=key, clip=r["clip"], start=r["start"], steps=r["steps"])
      | dict(failed_at_step=r["failed_at_step"], naive_success=r["failed_at_step"] < 0)
      | q
    )
  return rows


def evaluate(args) -> None:
  import multiprocessing
  from concurrent.futures import ProcessPoolExecutor

  from push_mimic.tasks.tracking.mdp import observations as O

  clips = json.loads((args.motions / "clips.json").read_text())
  windows = windows_for(clips, args.clips, args.seconds)
  if args.limit:
    windows = windows[: args.limit]
  states = args.out / "states"
  states.mkdir(parents=True, exist_ok=True)
  done_path = args.out / "windows.jsonl"
  done = set()
  if done_path.exists():
    done = {json.loads(line)["key"] for line in done_path.read_text().splitlines()}
  todo = [w for w in windows if f"{w[0]}:{w[1]}" not in done]
  print(f"{len(windows)} windows, {len(todo)} to run", flush=True)
  state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
  xml = embodiment(args.out)
  names = sorted({w[0] for w in todo})
  chunks = [todo[i : i + CHUNK] for i in range(0, len(todo), CHUNK)]
  init = (
    str(args.motions),
    names,
    tracker_weights(state),
    str(xml),
    state["cfg"]["action_clip"],
    tuple(state["cfg"].get("reference_offsets", range(1, 11))),
    O.PolicyJoints.from_stage1(state["cfg"]).names,
  )
  with done_path.open("a") as f:
    if args.workers <= 1:
      _init(*init)
      results = (_run(c, str(states)) for c in chunks)
    else:
      pool = ProcessPoolExecutor(
        args.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init,
        initargs=init,
      )
      results = (fut.result() for fut in [pool.submit(_run, c, str(states)) for c in chunks])
    for k, rows in enumerate(results):
      for row in rows:
        f.write(json.dumps(row) + "\n")
      f.flush()
      print(f"chunk {k + 1}/{len(chunks)}", flush=True)
  rows = [json.loads(line) for line in done_path.read_text().splitlines()]
  meta = dict(
    checkpoint=str(args.checkpoint),
    checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
    iteration=state.get("iteration"),
    motions_revision=json.loads((args.motions / "manifest.json").read_text())["revision"],
    clip_patterns=args.clips,
    seconds=args.seconds,
    windows=len(rows),
    naive_success_rate=float(np.mean([r["naive_success"] for r in rows])),
    mean_quality=float(np.mean([r["quality"] for r in rows])),
    quality_pass_rate=float(np.mean([r["quality_pass"] for r in rows])),
  )
  (args.out / "summary.json").write_text(json.dumps(meta, indent=2))
  print(json.dumps(meta, indent=2))


# --- overlay videos -------------------------------------------------------------------

ROBOT_RGBA = (0.75, 0.75, 0.78, 1.0)
GHOST_RGBA = (0.35, 0.6, 1.0, 0.45)
AGREE, ROBOT_ONLY, REF_ONLY = (0.1, 0.8, 0.2), (0.95, 0.15, 0.1), (1.0, 0.6, 0.0)


def _marker(scene, pos, rgba, radius=0.035):
  if scene.ngeom >= scene.maxgeom:
    return
  g = scene.geoms[scene.ngeom]
  p = np.array([pos[0], pos[1], max(pos[2], 0.0) + 0.005])
  mujoco.mjv_initGeom(
    g,
    mujoco.mjtGeom.mjGEOM_CYLINDER,
    np.array([radius, radius, 0.004]),
    p,
    np.eye(3).ravel(),
    np.asarray(rgba, dtype=np.float32),
  )
  scene.ngeom += 1


def render(args) -> None:
  import imageio.v2 as imageio
  from PIL import Image, ImageDraw, ImageFont

  from push_mimic.tasks.tracking.mdp import kinematics as K
  from push_mimic.tasks.tracking.rl import contact_quality as CQ

  rows = {
    json.loads(line)["key"]: json.loads(line)
    for line in (args.out / "windows.jsonl").read_text().splitlines()
  }
  model = floor_model(embodiment(args.out))
  model.vis.global_.offwidth, model.vis.global_.offheight = args.width, args.height
  model.vis.headlight.ambient[:] = 0.45
  model.vis.headlight.diffuse[:] = 0.6
  plane = model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE
  model.geom_rgba[plane] = (0.62, 0.64, 0.68, 1.0)
  geometry = CQ.Geometry(model)
  renderer = mujoco.Renderer(model, args.height, args.width)
  d_robot, d_ref = mujoco.MjData(model), mujoco.MjData(model)
  opt, pert, cam = mujoco.MjvOption(), mujoco.MjvPerturb(), mujoco.MjvCamera()
  font = ImageFont.load_default(size=22)
  small = ImageFont.load_default(size=16)
  groups = [*CQ.CONTACT_GROUPS, CQ.FLIGHT]
  args.video_dir.mkdir(parents=True, exist_ok=True)
  for key in args.render:
    row = rows[key]
    z = np.load(args.out / "states" / f"{key.replace(':', '__')}.npz")
    robot, ref = z["robot"], z["ref"]
    rc = CQ.contacts(geometry.clearance(robot))
    fc = CQ.contacts(geometry.clearance(ref))
    shown = [k for k, g in enumerate(groups) if rc[:, k].any() or fc[:, k].any()]
    # Ghost: the reference pose beside the robot, offset perpendicular to the
    # reference's initial heading so both stay in a side view.
    yaw0 = K.yaw_matrix_from(K.quat_to_matrix(torch.tensor(ref[0, 3:7])))[..., 0].numpy()
    side = np.array([-yaw0[1], yaw0[0], 0.0])
    side /= np.linalg.norm(side) + 1e-9
    offset = args.ghost_offset * side
    # MuJoCo's azimuth is the viewing direction: face the robot from the
    # front, slightly to the side, so robot and ghost stand side by side.
    azimuth = float(np.degrees(np.arctan2(yaw0[1], yaw0[0]))) + 160.0
    lookat = None
    frames = []
    span = max(len(robot) - 1, 1)

    def xs(i: int, span: int = span) -> float:  # timeline x of frame i
      return 120 + (args.width - 132) * i / span

    for t in range(0, len(robot), args.every):
      geometry.set_state(robot[t], d_robot)
      gstate = ref[t].copy()
      gstate[0:2] = robot[t, 0:2] + offset[:2]
      geometry.set_state(gstate, d_ref)
      mid = robot[t, 0:3] + 0.5 * offset
      lookat = mid if lookat is None else 0.9 * lookat + 0.1 * mid
      cam.lookat[:] = (lookat[0], lookat[1], 0.4)
      cam.distance, cam.elevation, cam.azimuth = 4.0, -15.0, azimuth
      renderer.update_scene(d_robot, cam)
      scene = renderer.scene
      for i in range(scene.ngeom):
        if scene.geoms[i].category == mujoco.mjtCatBit.mjCAT_DYNAMIC:
          scene.geoms[i].rgba[:] = ROBOT_RGBA
          scene.geoms[i].matid = -1
      n0 = scene.ngeom
      mujoco.mjv_addGeoms(model, d_ref, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
      for i in range(n0, scene.ngeom):
        scene.geoms[i].rgba[:] = GHOST_RGBA
        scene.geoms[i].matid = -1
      low_r, low_f = geometry.lowest_points(d_robot), geometry.lowest_points(d_ref)
      for k, g in enumerate(CQ.CONTACT_GROUPS):
        if rc[t, k]:
          _marker(scene, low_r[g], (*(AGREE if fc[t, k] else ROBOT_ONLY), 1.0))
        if fc[t, k]:
          _marker(scene, low_f[g], (*(AGREE if rc[t, k] else REF_ONLY), 1.0))
      image = Image.fromarray(renderer.render())
      draw = ImageDraw.Draw(image)
      W, H = args.width, args.height
      draw.rectangle((0, 0, W, 96), fill=(0, 0, 0))
      naive = (
        "PASS" if row["naive_success"] else f"FAIL at {row['failed_at_step'] / POLICY_HZ:.1f} s"
      )
      draw.text(
        (12, 6),
        f"{row['clip']}  [{row['start'] / POLICY_HZ:.0f} s +]  t={t / POLICY_HZ:4.1f} s",
        fill="white",
        font=font,
      )
      draw.text(
        (12, 34),
        f"naive (pelvis height/tilt): {naive}   new: {'PASS' if row['quality_pass'] else 'FAIL'}"
        f"  track {row['track']:.2f}  contact"
        f" {row['contact']:.2f}  quality {row['quality']:.2f}   flight {row['robot_flight_frames']}"
        f"/{row['ref_flight_frames']} frames",
        fill=(255, 220, 120),
        font=small,
      )
      draw.text(
        (12, 72),
        "grey: robot   blue: reference   floor marks: green agree, red robot-only, orange"
        " reference-only   timeline: blue reference, grey robot",
        fill=(230, 230, 230),
        font=small,
      )
      # contact timeline: per group, reference (top) and robot (bottom)
      lane = 9
      top = H - len(shown) * (2 * lane + 3) - 10
      draw.rectangle((0, top - 6, W, H), fill=(0, 0, 0))
      for j, k in enumerate(shown):
        y = top + j * (2 * lane + 3)
        draw.text((8, y + 2), groups[k], fill="white", font=small)
        for lane_k, (c, col) in enumerate(((fc, (90, 150, 255)), (rc, (200, 200, 200)))):
          yy = y + lane_k * lane
          for a, b, v in CQ.phases(c[:, k]):
            if v:
              draw.rectangle((xs(a), yy, xs(b), yy + lane - 2), fill=col)
      draw.line((xs(t), top - 4, xs(t), H), fill=(255, 60, 60), width=2)
      frames.append(np.asarray(image))
    out = args.video_dir / f"{key.replace(':', '__')}.mp4"
    imageio.mimwrite(out, frames, fps=POLICY_HZ // args.every, codec="libx264", quality=7)
    print(out, flush=True)


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("--motions", type=Path, required=True)
  p.add_argument("--checkpoint", type=Path, required=True)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--clips", nargs="*", default=[], help="regexes on clip names")
  p.add_argument("--seconds", type=float, default=10.0)
  p.add_argument("--limit", type=int, default=0)
  p.add_argument("--workers", type=int, default=1)
  p.add_argument("--render", nargs="*", help="window keys clip:start to render instead")
  p.add_argument("--video-dir", type=Path)
  p.add_argument("--every", type=int, default=2)
  p.add_argument("--width", type=int, default=1280)
  p.add_argument("--height", type=int, default=720)
  p.add_argument("--ghost-offset", type=float, default=1.0)
  args = p.parse_args()
  if args.render:
    args.video_dir = args.video_dir or args.out / "videos"
    render(args)
  else:
    evaluate(args)


if __name__ == "__main__":
  main()
