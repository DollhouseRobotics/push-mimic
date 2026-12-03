"""Train or resume a Stage 1 tracker run.

Example:
  push-mimic-train --motions data/motions --run-dir runs/touchdown --iterations 8000 \\
    --recipe touchdown --set seed=1
``--recipe`` applies one of the compared recipes (``stage1_cfg.RECIPES``)
before the ``--set`` overrides.
Re-running the same command resumes from ``<run-dir>/resume.pt`` and the same
Miniverse run. Use ``--no-miniverse`` for local metrics and native checkpoints
only; the run directory retains this mode on resume. Otherwise view the local
Miniverse run with ``miniverse serve`` on the run directory's parent.

``--hub-run-id ID`` makes every resumable state durable on the private branch
``run/ID`` of ``--hub-repo`` (lean, without replay; ``rl/hub.py``). A run
directory without ``resume.pt`` then resumes from that branch's latest verified
checkpoint, so the same command continues a run on a fresh machine.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from push_mimic.tasks.tracking.rl.hub import HubCheckpoints
from push_mimic.tasks.tracking.rl.stage1_cfg import RECIPES, Stage1Cfg
from push_mimic.tasks.tracking.rl.stage1_run import (
  Stage1Run,
  env_device,
  parse_overrides,
  provenance,
)


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
  p.add_argument("--motions", type=Path, required=True, help="prepared motion directory")
  p.add_argument("--run-dir", type=Path, required=True)
  p.add_argument("--iterations", type=int, required=True, help="stop after this iteration")
  p.add_argument("--device", default=env_device())
  p.add_argument("--recipe", choices=sorted(RECIPES), help="compared training recipe")
  p.add_argument("--set", nargs="*", default=[], help="Stage1Cfg overrides, key=json")
  p.add_argument("--no-miniverse", action="store_true", help="local-only run without Miniverse")
  p.add_argument("--hub-run-id", help="durable checkpoints on run/<ID> of --hub-repo")
  p.add_argument("--hub-repo", default="dollhouserobotics/dollhouse-g1-25dof-push-mimic")
  args = p.parse_args()
  hub = (
    HubCheckpoints(args.hub_repo, args.hub_run_id, args.run_dir / "hub-staging")
    if args.hub_run_id
    else None
  )
  fetched = None
  if hub is not None and not (args.run_dir / "resume.pt").exists():
    fetched = hub.fetch_latest(args.run_dir / "hub-download")
    if fetched is not None:
      args.run_dir.mkdir(parents=True, exist_ok=True)
      if not (args.run_dir / "config.json").exists():
        shutil.copyfile(fetched / "config.json", args.run_dir / "config.json")
      shutil.copyfile(fetched / "resume.pt", args.run_dir / "resume.pt")
  overrides = (RECIPES[args.recipe] if args.recipe else {}) | parse_overrides(args.set)
  config_path = args.run_dir / "config.json"
  if config_path.exists():  # resume: the stored configuration is authoritative
    stored = json.loads(config_path.read_text())
    for key in ("actor_betas", "example_clips", "reference_offsets", "fixed_joints"):
      if key in stored:
        stored[key] = tuple(stored[key])
      if key in overrides:
        overrides[key] = tuple(overrides[key])
    cfg = Stage1Cfg(**stored)
    if any(getattr(cfg, k) != v for k, v in overrides.items()):
      raise SystemExit(f"overrides differ from stored config {config_path}")
  else:
    cfg = Stage1Cfg(**overrides)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(cfg.to_dict(), indent=2))
  run = Stage1Run(
    cfg, args.motions, args.run_dir, args.device, args.run_dir.name, args.no_miniverse
  )
  if hub is not None:
    if fetched is None and not (args.run_dir / "resume.pt").exists():  # new run
      prov = provenance(cfg, args.motions, args.device, run.examples_names)
      prov["hardware"] = {k: v for k, v in prov.get("hardware", {}).items() if k != "host"}
      hub.start(
        prov
        | {
          "run_id": args.hub_run_id,
          "model_repository": args.hub_repo,
          "run_branch": hub.branch,
          "resume_command": " ".join(["push-mimic-train", *sys.argv[1:]]),
          "omitted_state": "replay buffer; resume refills it by collection",
        }
      )
    run.hub = hub
  print(
    json.dumps(
      {
        "miniverse_run": str(run.telemetry.run.dir) if run.telemetry.run is not None else None,
        "bundle": run.binding["bundle_id"],
      }
    ),
    flush=True,
  )
  run.run(args.iterations)


if __name__ == "__main__":
  main()
