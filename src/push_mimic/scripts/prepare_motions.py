"""Download, verify and convert pinned motion corpora to 50 Hz references.

Each ``--datasets`` key names a pinned private Hugging Face dataset revision in
``DATASETS``. Every one stores packed 30 Hz ProtoMotions libraries for the
27-joint Dollhouse G1 (``dps`` in MJCF tree order, ``grs`` XYZW, ``gts[:, 0]``
the pelvis origin; see docs/gpc-mjlab/stage1-implementation.md). The default is the
50-hour corpus alone. Several keys build their union into one prepared
directory: clip names must be unique across datasets, categories are prefixed
by the dataset key. Every clip is a training clip: the owner decision of
2026-11-06 removed the held-out split (``VAL_PERCENT`` 0). The source-group
hash rule is kept so a nonzero percentage would still keep a take and its
mirror in one split.

With one dataset ``--source`` is its download directory; with several each
dataset downloads into ``--source/<key>``. Only the manifest and the packed
chunks are downloaded, and both are checked against the dataset's SHA256SUMS.
``--subset-10h`` requires the basic/advanced/floor/getups/crawl union and fixes
selection seed 20261117 independently of training seeds. ``--selection-only``
writes its frozen selection.json from verified metadata without loading tensors.
Subset conversion also writes contacts.npy, calibrated per complete clip from
the Dollhouse MJCF's world-frame ankle link heights and planar velocities.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
import torch

from push_mimic.asset_zoo.robots.dollhouse_g1 import dollhouse_g1_constants as G1
from push_mimic.tasks.tracking.mdp.kinematics import Kinematics
from push_mimic.tasks.tracking.mdp.motion_library import (
  POLICY_HZ,
  SOURCE_HZ,
  resample_shard,
  split_of,
)
from push_mimic.tasks.tracking.mdp.rewards import FEET, calibrated_reference_contact

DATASETS = {
  "bones-50h": (
    "dollhouserobotics/bones-seed-50hrs-dollhouse-g1",
    "7dae6da0c589375dd9e5d8d1a1c4bdc132333d8c",
  ),
  "bones-15h-basic": (
    "dollhouserobotics/dollhouse-g1-bones-15hrs-basic",
    "940f7173f590eac9c71338ef507f66d1474a6c5b",
  ),
  "bones-advanced": (
    "dollhouserobotics/dollhouse-g1-bones-advanced",
    "230a55803436e28c9f667ccdd75cff26428636e4",
  ),
  "bones-floor": (
    "dollhouserobotics/dollhouse-g1-bones-floor",
    "164c84a23bcb4218d815d6dd8c5b8c29d984f3a7",
  ),
  "g1-getups": (
    "dollhouserobotics/dollhouse-g1-getups",
    "0079f8caa1b103dd573110c2e4f58324538ef020",
  ),
  "g1-crawl": ("dollhouserobotics/dollhouse-g1-crawl", "f13d344d6718156b6238523fba44e0209d44d8ef"),
}
VAL_PERCENT = 0  # owner decision 2026-11-06: every stage trains on all data, no held-out split
SUBSET_SEED = 20261117
SUBSET_DATASETS = ("bones-15h-basic", "bones-advanced", "bones-floor", "g1-getups", "g1-crawl")


def sha256(path: Path) -> str:
  h = hashlib.sha256()
  with path.open("rb") as f:
    while chunk := f.read(1 << 24):
      h.update(chunk)
  return h.hexdigest()


def load_dataset(
  key: str, source: Path, download: bool, *, metadata_only: bool = False
) -> tuple[dict, list[dict]]:
  """Verified source checksums and normalized clip records of one dataset."""
  repo, revision = DATASETS[key]
  if download:
    from huggingface_hub import snapshot_download

    snapshot_download(
      repo,
      repo_type="dataset",
      revision=revision,
      local_dir=source,
      allow_patterns=["SHA256SUMS", "manifest.json"] + ([] if metadata_only else ["chunk_*.pt"]),
    )
  sums = dict(reversed(line.split()) for line in (source / "SHA256SUMS").read_text().splitlines())
  if sha256(source / "manifest.json") != sums["manifest.json"]:
    raise RuntimeError(f"{key}/manifest.json: checksum mismatch")
  manifest = json.loads((source / "manifest.json").read_text())
  raw = manifest["training"]["motions"] if "training" in manifest else manifest["motions"]
  records = []
  for r in raw:
    name = r["filename"]
    records.append(
      dict(
        name=name,
        filename=name,
        group=r.get("pairId") or name.removesuffix("_M"),
        category=r.get("bucket") or r.get("category") or key,
        mirror=bool(r.get("isMirror", name.endswith("_M"))),
        file=r.get("outputShard") or f"chunk_{r['shard']:02d}.pt",
        outputIndex=r["outputIndex"],
        frames=r["frames"],
        # The advanced set's CSV-converted clips have no source shard entry;
        # their packed name is the filename.
        sourceName=r.get("sourceName") or f"{name}.motion",
        sourceIndex=r.get("sourceIndex", -1),
        description=r.get("description", ""),
        selectionCategory=r.get("bucket")
        or r.get("category")
        or "+".join(sorted(r.get("floorTags", [])))
        or key,
      )
    )
  checks = {}
  for name in ["manifest.json", *([] if metadata_only else sorted({r["file"] for r in records}))]:
    actual = sha256(source / name)
    if actual != sums[name]:
      raise RuntimeError(f"{key}/{name}: sha256 {actual} != {sums[name]}")
    checks[name] = actual
  return dict(key=key, repository=repo, revision=revision, sourceChecksums=checks), records


def select_10h(records_by_key: dict[str, list[dict]]) -> tuple[dict[str, list[dict]], dict]:
  """Frozen hash-order, duration-stratified whole-group sample (no training RNG)."""
  selected, reports = {}, {}
  remaining = 10 * 3600 * POLICY_HZ

  def ticks(r: dict) -> int:
    # Exactly the floor-to-50-Hz duration used by resample_shard.
    return int(np.floor((r["frames"] - 1) / SOURCE_HZ * POLICY_HZ + 1e-9))

  # Floor fills the balance after the rounded basic/advanced and complete small sets.
  for key in ("g1-getups", "g1-crawl", "bones-15h-basic", "bones-advanced", "bones-floor"):
    records = records_by_key[key]
    groups = {}
    for r in records:
      groups.setdefault(r["group"], []).append(r)
    strata = {}
    for group, members in sorted(groups.items()):
      category = "+".join(sorted({r["selectionCategory"] for r in members}))
      strata.setdefault(category, []).append((group, sum(ticks(r) for r in members)))
    target = {"bones-15h-basic": 5, "bones-advanced": 3}.get(key)
    budget = round(target * 3600 * POLICY_HZ) if target else remaining
    total = sum(ticks(r) for r in records)
    if key in ("g1-getups", "g1-crawl"):
      budget = total
    chosen, categories = set(), {}
    for category, candidates in sorted(strata.items()):
      available = sum(n for _, n in candidates)
      quota = budget * available / total
      ordered = sorted(
        candidates,
        key=lambda g: (hashlib.sha256(f"{SUBSET_SEED}/{key}/{g[0]}".encode()).hexdigest(), g[0]),
      )
      used = 0
      for group, n in ordered:
        if key in ("g1-getups", "g1-crawl") or abs(used + n - quota) < abs(used - quota):
          chosen.add(group)
          used += n
      categories[category] = dict(
        availableHours=available / POLICY_HZ / 3600,
        targetHours=quota / POLICY_HZ / 3600,
        actualHours=used / POLICY_HZ / 3600,
      )
    selected[key] = [r for r in records if r["group"] in chosen]
    actual = sum(ticks(r) for r in selected[key])
    remaining -= actual
    reports[key] = dict(
      clips=len(selected[key]),
      groups=len(chosen),
      availableClips=len(records),
      targetHours=(total if key in ("g1-getups", "g1-crawl") else budget) / POLICY_HZ / 3600,
      actualHours=actual / POLICY_HZ / 3600,
      categories=categories,
    )
  identities = [dict(dataset=k, **r) for k in SUBSET_DATASETS for r in selected[k]]
  digest = hashlib.sha256(json.dumps(identities, sort_keys=True).encode()).hexdigest()
  return selected, dict(
    mode="stage1-10h-v1",
    seed=SUBSET_SEED,
    targetHours=10,
    actualHours=(10 * 3600 * POLICY_HZ - remaining) / POLICY_HZ / 3600,
    durationRule="floor((sourceFrames-1)/30*50+1e-9)/50 seconds per clip",
    algorithm="per-dataset category duration shares; SHA256(seed/dataset/group) order; "
    "include a whole group iff it reduces absolute category quota error; floor fills balance",
    groupRule="pairId or filename without terminal _M; dataset-scoped",
    datasets=reports,
    selectedRecordsSha256=digest,
    selectedRecords=identities,
  )


def main() -> None:
  parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawTextHelpFormatter
  )
  parser.add_argument("--source", type=Path, required=True, help="download/cache directory")
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--datasets", nargs="+", default=["bones-50h"], choices=sorted(DATASETS))
  parser.add_argument("--skip-download", action="store_true")
  parser.add_argument(
    "--zero-joints",
    nargs="+",
    default=[],
    choices=G1.ACTION_JOINT_NAMES,
    help="hold these joints at zero position and velocity in every reference frame",
  )
  parser.add_argument("--subset-10h", action="store_true", help="fixed Stage 1 ablation sample")
  parser.add_argument(
    "--selection-only", action="store_true", help="with --subset-10h: metadata only, no tensors"
  )
  args = parser.parse_args()
  if args.selection_only and not args.subset_10h:
    parser.error("--selection-only requires --subset-10h")
  selection = None
  prepared = {}
  if args.subset_10h:
    if set(args.datasets) != set(SUBSET_DATASETS) or len(args.datasets) != len(SUBSET_DATASETS):
      parser.error("--subset-10h requires --datasets " + " ".join(SUBSET_DATASETS))
    args.datasets = list(SUBSET_DATASETS)
    prepared = {
      k: load_dataset(k, args.source / k, not args.skip_download, metadata_only=True)
      for k in args.datasets
    }
    selected, selection = select_10h({k: v[1] for k, v in prepared.items()})
    selection["sources"] = json.loads(json.dumps([v[0] for v in prepared.values()]))
    for k in args.datasets:
      prepared[k] = (prepared[k][0], selected[k])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "selection.json").write_text(json.dumps(selection, indent=2))
    print(json.dumps({k: v for k, v in selection.items() if k != "selectedRecords"}, indent=2))
    if args.selection_only:
      return
  union = len(args.datasets) > 1

  model = mujoco.MjModel.from_xml_path(str(G1.mjcf_path()))
  tree = [model.joint(i).name for i in range(1, model.njnt)]
  tree_to_action = np.array([tree.index(n) for n in G1.ACTION_JOINT_NAMES])
  zeroed = [G1.ACTION_JOINT_NAMES.index(n) for n in args.zero_joints]
  kin = Kinematics(model, G1.ACTION_JOINT_NAMES, G1.TRACKED_BODIES) if selection else None

  args.output.mkdir(parents=True, exist_ok=True)
  qpos_all, qvel_all, clips, sources = [], [], [], []
  contacts_all = []
  offset = 0
  for key in args.datasets:
    source = args.source / key if union else args.source
    if selection is None:
      info, records = load_dataset(key, source, not args.skip_download)
    else:
      info, records = prepared[key]
      files = sorted({r["file"] for r in records})
      if not args.skip_download:
        from huggingface_hub import snapshot_download

        snapshot_download(
          DATASETS[key][0],
          repo_type="dataset",
          revision=DATASETS[key][1],
          local_dir=source,
          allow_patterns=files,
        )
      sums = dict(
        reversed(line.split()) for line in (source / "SHA256SUMS").read_text().splitlines()
      )
      for file in files:
        actual = sha256(source / file)
        if actual != sums[file]:
          raise RuntimeError(f"{key}/{file}: checksum mismatch")
        info["sourceChecksums"][file] = actual
    sources.append(info)
    for file in sorted({r["file"] for r in records}):
      shard_records = sorted(
        (r for r in records if r["file"] == file), key=lambda r: r["outputIndex"]
      )
      data = torch.load(source / file, mmap=True, weights_only=True)
      dt = data["motion_dt"].numpy()
      if not np.allclose(dt, 1 / SOURCE_HZ):
        raise ValueError(f"{key}/{file}: unexpected source rate")
      if tuple(data["dps"].shape[1:]) != (27,) or tuple(data["gts"].shape[1:]) != (32, 3):
        raise ValueError(f"{key}/{file}: unexpected source layout")
      names = data["motion_files"]
      for r in shard_records:
        if Path(names[r["outputIndex"]]).name != Path(r["sourceName"]).name:
          raise ValueError(f"{key}/{file}: manifest/shard name mismatch at {r['outputIndex']}")
      qp, qv, frames = resample_shard(data, tree_to_action, shard_records)
      for p in qp:
        p[:, [7 + j for j in zeroed]] = 0.0
      for v in qv:
        v[:, [6 + j for j in zeroed]] = 0.0
      for r, p, v, m in zip(shard_records, qp, qv, frames, strict=True):
        clips.append(
          dict(
            name=r["name"],
            group=r["group"],
            split=split_of(r["group"], VAL_PERCENT),
            offset=offset,
            frames=m,
            category=f"{key}/{r['category']}" if union else r["category"],
            mirror=r["mirror"],
            dataset=key,
            shard=file,
            sourceIndex=r["sourceIndex"],
            outputIndex=r["outputIndex"],
            description=r["description"],
          )
        )
        if selection is not None:
          # Calibrate each complete resampled clip, never the concatenated corpus.
          # Release body states immediately; only two float32 contacts per row persist.
          state = torch.from_numpy(np.concatenate((p[:, :7], v[:, :6], p[:, 7:], v[:, 6:]), 1))
          with torch.no_grad():
            contacts = calibrated_reference_contact(kin(state)).numpy()
          del state
          contacts_all.append(contacts)
          clips[-1].update(
            qposSha256=hashlib.sha256(p.tobytes(order="C")).hexdigest(),
            qvelSha256=hashlib.sha256(v.tobytes(order="C")).hexdigest(),
            contactsSha256=hashlib.sha256(contacts.tobytes(order="C")).hexdigest(),
          )
        offset += m
        qpos_all.append(p)
        qvel_all.append(v)
      del data
  duplicates = [n for n, c in Counter(c["name"] for c in clips).items() if c > 1]
  if duplicates:
    raise RuntimeError(f"clip names repeat across datasets: {duplicates[:10]}")
  qpos = np.concatenate(qpos_all)
  qvel = np.concatenate(qvel_all)
  np.save(args.output / "qpos.npy", qpos)
  np.save(args.output / "qvel.npy", qvel)
  if selection is not None:
    np.save(args.output / "contacts.npy", np.concatenate(contacts_all))
  (args.output / "clips.json").write_text(json.dumps(clips))
  groups = {s: {c["group"] for c in clips if c["split"] == s} for s in ("train", "val")}
  if groups["train"] & groups["val"]:
    raise RuntimeError("train/validation source groups overlap")
  seconds, counts = Counter(), Counter()
  per_dataset = {s["key"]: Counter() for s in sources}
  for c in clips:
    seconds[c["split"]] += (c["frames"] - 1) / POLICY_HZ
    counts[c["split"]] += 1
    per_dataset[c["dataset"]][c["split"]] += (c["frames"] - 1) / POLICY_HZ / 3600
  for s in sources:
    s["hours"] = dict(per_dataset[s["key"]])
  out = dict(
    dataset="+".join(s["repository"] for s in sources),
    revision="+".join(s["revision"] for s in sources),
    datasets=sources,
    sourceRate=SOURCE_HZ,
    policyRate=POLICY_HZ,
    jointOrder=list(G1.ACTION_JOINT_NAMES),
    sourceJointOrder=tree,
    stateLayout="qpos: pelvis pos3, wxyz4, joints27; qvel: lin3 world, ang3 body, joints27",
    splitRule=f"sha256(pairId or filename without _M)[:8] mod 100 < {VAL_PERCENT} -> val",
    clips={k: counts[k] for k in counts},
    hours={k: seconds[k] / 3600 for k in seconds},
    sourceGroups={k: len(v) for k, v in groups.items()},
    excludedClips=[],
    zeroedJoints=list(args.zero_joints),
    qposSha256=sha256(args.output / "qpos.npy"),
    qvelSha256=sha256(args.output / "qvel.npy"),
    clipsSha256=sha256(args.output / "clips.json"),
  )
  if not union:
    out["sourceChecksums"] = sources[0]["sourceChecksums"]
  if selection is not None:
    out["selection"] = selection
    out["selectionSha256"] = sha256(args.output / "selection.json")
    out["contactsSha256"] = sha256(args.output / "contacts.npy")
    out["contactCalibration"] = dict(
      function="calibrated_reference_contact",
      scope="complete resampled clip",
      bodies=[G1.TRACKED_BODIES[i] for i in FEET],
      margin=0.015,
      vmax=0.5,
      q=0.05,
      layout="float32 (T, 2), left then right",
      mjcfSha256=sha256(Path(G1.mjcf_path())),
    )
  (args.output / "manifest.json").write_text(json.dumps(out, indent=2))
  print(
    json.dumps(
      {k: v for k, v in out.items() if k not in ("datasets", "sourceJointOrder", "selection")},
      indent=2,
    )
  )
  print(json.dumps([{k: s[k] for k in ("key", "revision", "hours")} for s in sources], indent=2))


if __name__ == "__main__":
  main()
