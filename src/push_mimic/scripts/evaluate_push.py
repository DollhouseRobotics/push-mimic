"""Push-recovery evaluation and videos of Stage 1 trackers (``rl/push_eval.py``).

Pushes each checkpoint's robot from standing reference frames at every force
and direction, writes per-rollout rows and per-force summaries, and renders
side-by-side videos of the checkpoints for the chosen cases.

Example:
  MUJOCO_GL=egl push-mimic-evaluate-push --motions data/motions --out runs/push-eval \\
    --checkpoint push=runs/push/checkpoints/policy_0008000.pt \\
    --checkpoint baseline=runs/base/checkpoints/policy_0008000.pt \\
    --forces 50 100 150 200 250 --directions backward forward left right \\
    --render-directions backward left
  One pose, eight rollouts per force and direction (repeat 0 is rendered):
    ... --pose Idle_001:120 --repeats 8 --jitter-deg 15
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import torch

from push_mimic.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
from push_mimic.rl.networks import Tracker, tracker_weights
from push_mimic.scripts.evaluate_contact_quality import embodiment, floor_model
from push_mimic.tasks.tracking.mdp import observations as O
from push_mimic.tasks.tracking.mdp import push as P
from push_mimic.tasks.tracking.mdp.motion_library import MotionLibrary
from push_mimic.tasks.tracking.rl import push_eval as PE
from push_mimic.tasks.tracking.rl.stage1 import build_kinematics
from push_mimic.tasks.tracking.rl.stage1_cfg import Stage1Cfg


def standing_cases(lib: MotionLibrary, count: int, seed: int) -> list[tuple[int, int]]:
  """``count`` standing frames from distinct clips, fixed by ``seed``."""
  frames = P.standing_frames(lib, lib.contacts)
  gen = torch.Generator().manual_seed(seed)
  order = torch.randperm(len(frames), generator=gen)
  out, seen = [], set()
  for i in order.tolist():
    c, f = (int(v) for v in frames[i])
    q = lib.qpos[lib.offsets[c] + f]
    upright = float(q[2]) > 0.70 and abs(float(q[4])) < 0.08 and abs(float(q[5])) < 0.08
    if c not in seen and upright:
      seen.add(c)
      out.append((c, f))
    if len(out) == count:
      break
  return out


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("--motions", type=Path, required=True)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--checkpoint", action="append", required=True, help="label=path")
  p.add_argument("--forces", type=float, nargs="+", default=[50, 100, 150, 200, 250])
  p.add_argument("--directions", nargs="+", default=list(PE.DIRECTIONS))
  p.add_argument("--poses", type=int, default=4)
  p.add_argument("--pose", help="CLIP:FRAME, one standing frame instead of --poses")
  p.add_argument("--repeats", type=int, default=1, help="rollouts per pose, force and direction")
  p.add_argument("--jitter-deg", type=float, default=0.0, help="heading jitter of repeats 2..N")
  p.add_argument("--seed", type=int, default=7)
  p.add_argument("--duration", type=float, default=0.2)
  p.add_argument("--render-directions", nargs="*", default=[])
  p.add_argument("--render-pose", type=int, default=0)
  p.add_argument("--width", type=int, default=640)
  p.add_argument("--height", type=int, default=720)
  p.add_argument("--threads", type=int, default=8)
  args = p.parse_args()
  torch.set_num_threads(args.threads)
  args.out.mkdir(parents=True, exist_ok=True)
  kin, kin_torso = build_kinematics("cpu")
  mj = mujoco.MjModel.from_xml_path(str(G1.mjcf_path()))
  mass = P.MassModel(mj, G1.ACTION_JOINT_NAMES)
  if args.pose:
    name, frame = args.pose.rsplit(":", 1)
    names, poses = [name], [(0, int(frame))]
  else:
    full = MotionLibrary(args.motions, "cpu", split="train")
    if full.contacts is None:
      from push_mimic.tasks.tracking.mdp import rewards as R

      full.contacts = torch.cat(
        [
          R.calibrated_reference_contact(kin(full.state(torch.full((n,), c), torch.arange(n))))
          for c, n in enumerate(full.lengths.tolist())
        ]
      )
    poses = standing_cases(full, args.poses, args.seed)
    names = [full.clips[c]["name"] for c, _ in poses]
    del full
  lib = MotionLibrary(args.motions, "cpu", clip_names=names)
  # Repeat 0 pushes exactly along the named direction; later repeats add a
  # seeded heading offset, so one pose still gives several distinct rollouts.
  gen = torch.Generator().manual_seed(args.seed)
  offsets = (torch.rand(args.repeats - 1, generator=gen) * 2 - 1) * args.jitter_deg
  jitter = [0.0, *offsets.tolist()]
  cases = [
    dict(
      clip=i,
      frame=f,
      clip_name=names[i],
      pose=i,
      repeat=r,
      force=force,
      direction=PE.DIRECTIONS[d] + jitter[r],
      direction_name=d,
      duration_s=args.duration,
    )
    for i, (_, f) in enumerate(poses)
    for force in args.forces
    for d in args.directions
    for r in range(args.repeats)
  ]
  model = floor_model(embodiment(args.out))
  results, report = (
    {},
    {"poses": [dict(clip=n, frame=f) for n, (_, f) in zip(names, poses, strict=True)]},
  )
  for spec in args.checkpoint:
    label, path = spec.split("=", 1)
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Stage1Cfg(
      **{k: v for k, v in state["cfg"].items() if k in Stage1Cfg.__dataclass_fields__}
    )
    j = O.PolicyJoints.from_stage1(state["cfg"])
    tracker = Tracker(j.encoder_dim, j.history_dim, j.num, joints=j)
    tracker.load_state_dict(tracker_weights(state))
    rows = PE.rollouts(
      model,
      lib,
      cases,
      tracker,
      kin,
      kin_torso,
      mass,
      cfg.action_clip,
      tuple(cfg.reference_offsets),
      # Checkpoints from before push_follow_yaw existed were trained with it on.
      Stage1Cfg(push_follow_yaw=state["cfg"].get("push_follow_yaw", True)).push_weights(),
    )
    results[label] = rows
    with (args.out / f"{label}_rollouts.jsonl").open("w") as f:
      for r in rows:
        f.write(json.dumps({k: v for k, v in r.items() if k != "arrays"}) + "\n")
    report[label] = dict(
      checkpoint=path,
      iteration=state.get("iteration"),
      push_share=cfg.push_share,
      summary=PE.summarize(rows),
    )
    print(
      json.dumps(
        {label: [s for s in report[label]["summary"] if s["direction"] == "all"]}, indent=1
      )
    )
  (args.out / "summary.json").write_text(json.dumps(report, indent=2))
  if args.render_directions:
    painter = PE.Painter(model, args.width, args.height)
    video = args.out / "videos"
    video.mkdir(exist_ok=True)
    for i, c in enumerate(cases):
      if (
        c["direction_name"] in args.render_directions
        and c["pose"] == args.render_pose
        and c["repeat"] == 0
      ):
        panels = [(label, rows[i]) for label, rows in results.items()]
        out = video / f"{c['direction_name']}_{c['force']:.0f}N.mp4"
        PE.render(painter, panels, out)
        print(out, flush=True)


if __name__ == "__main__":
  main()
