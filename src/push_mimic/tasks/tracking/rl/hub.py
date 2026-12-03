"""Durable resumable checkpoints on a private Hugging Face run branch.

Follows the ``saving-training-artifacts`` protocol (AGENTS.md "Vast.ai compute
efficiency and spot training"): each resumable state is staged as an immutable
directory with a SHA-256 manifest, uploaded to ``checkpoints/step-<N>/`` on
``run/<run-id>``, verified against the remote metadata at the payload commit,
marked ``complete.json``, and only then pointed to by ``latest.json``. The
uploaded state omits the replay buffer, which a resume refills by collection
(``Stage1Trainer.load_resumable``).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from huggingface_hub.utils import (
  EntryNotFoundError,
  RepositoryNotFoundError,
  RevisionNotFoundError,
)

ORG = "dollhouserobotics"


def _sha256(path: Path) -> str:
  h = hashlib.sha256()
  with path.open("rb") as f:
    for block in iter(lambda: f.read(1 << 22), b""):
      h.update(block)
  return h.hexdigest()


def manifest(folder: Path) -> list[dict]:
  return [
    {"path": p.relative_to(folder).as_posix(), "size": p.stat().st_size, "sha256": _sha256(p)}
    for p in sorted(folder.rglob("*"))
    if p.is_file() and p.name != "manifest.json"
  ]


class HubCheckpoints:
  def __init__(self, repo_id: str, run_id: str, staging: Path):
    if not repo_id.startswith(f"{ORG}/"):
      raise ValueError(f"checkpoint repository must be under {ORG}/")
    self.api, self.repo_id, self.run_id = HfApi(), repo_id, run_id
    self.branch = f"run/{run_id}"
    self.staging = Path(staging)

  def start(self, run_json: dict) -> None:
    """Create or reuse the private repository and the run branch; upload run.json."""
    api = self.api
    api.create_repo(self.repo_id, repo_type="model", private=True, exist_ok=True)
    if api.repo_info(self.repo_id, repo_type="model").private is not True:
      raise RuntimeError(f"{self.repo_id} is not private; refusing to upload")
    branches = {b.name for b in api.list_repo_refs(self.repo_id).branches}
    if self.branch not in branches:
      init = api.list_repo_commits(self.repo_id, revision="main")[-1].commit_id
      api.create_branch(self.repo_id, branch=self.branch, revision=init)
      run_json = run_json | {"initialization_revision": init}
    api.upload_file(
      path_or_fileobj=json.dumps(run_json, indent=2).encode(),
      path_in_repo="run.json",
      repo_id=self.repo_id,
      revision=self.branch,
      commit_message=f"{self.run_id}: run manifest",
    )

  def publish(self, step: int, files: dict[str, Path]) -> str:
    """Upload ``files`` (name -> local path) as checkpoint ``step``; return the payload commit."""
    prefix = f"checkpoints/step-{step:012d}"
    snap = self.staging / f"step-{step:012d}"
    tmp = snap.with_suffix(".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for name, src in files.items():
      shutil.copyfile(src, tmp / name)
    entries = manifest(tmp)
    (tmp / "manifest.json").write_text(json.dumps(entries, indent=2))
    shutil.rmtree(snap, ignore_errors=True)
    tmp.rename(snap)
    for attempt in range(5):
      try:
        commit = self.api.upload_folder(
          repo_id=self.repo_id,
          folder_path=snap,
          path_in_repo=prefix,
          revision=self.branch,
          commit_message=f"{self.run_id}: checkpoint at step {step}",
        )
        break
      except Exception as error:  # transient network or Hub errors: bounded backoff
        if attempt == 4:
          raise
        print(f"[hub] upload of step {step} failed ({error!r}); retrying", flush=True)
        time.sleep(15 * 2**attempt)
    payload = commit.oid
    remote = {
      i.path[len(prefix) + 1 :]: i
      for i in self.api.get_paths_info(
        self.repo_id, [f"{prefix}/{e['path']}" for e in entries], revision=payload
      )
    }
    for e in entries:
      info = remote.get(e["path"])
      sha = info.lfs.sha256 if info is not None and info.lfs is not None else None
      if info is None or info.size != e["size"] or (sha is not None and sha != e["sha256"]):
        raise RuntimeError(f"remote {prefix}/{e['path']} does not match the local manifest")
    marker = {
      "run_id": self.run_id,
      "step": step,
      "manifest": f"{prefix}/manifest.json",
      "payload_revision": payload,
    }
    self.api.upload_file(
      path_or_fileobj=json.dumps(marker, indent=2).encode(),
      path_in_repo=f"{prefix}/complete.json",
      repo_id=self.repo_id,
      revision=self.branch,
      commit_message=f"{self.run_id}: step {step} complete",
    )
    self.api.upload_file(
      path_or_fileobj=json.dumps(marker | {"path": prefix}, indent=2).encode(),
      path_in_repo="latest.json",
      repo_id=self.repo_id,
      revision=self.branch,
      commit_message=f"{self.run_id}: latest is step {step}",
    )
    for old in self.staging.glob("step-*"):  # keep only this verified snapshot locally
      if old != snap:
        shutil.rmtree(old, ignore_errors=True)
    return payload

  def fetch_latest(self, dest: Path) -> Path | None:
    """Download and verify the latest completed checkpoint; None if the run has none."""
    try:
      path = hf_hub_download(self.repo_id, "latest.json", revision=self.branch)
    except (EntryNotFoundError, RevisionNotFoundError, RepositoryNotFoundError):
      return None  # a new run: no branch or no completed checkpoint yet
    latest = json.loads(Path(path).read_text())
    prefix, payload = latest["path"], latest["payload_revision"]
    json.loads(
      Path(
        hf_hub_download(self.repo_id, f"{prefix}/complete.json", revision=self.branch)
      ).read_text()
    )
    local = Path(
      snapshot_download(
        self.repo_id, revision=payload, allow_patterns=f"{prefix}/*", local_dir=dest
      )
    )
    folder = local / prefix
    expected = json.loads((folder / "manifest.json").read_text())
    if manifest(folder) != expected:
      raise RuntimeError(f"downloaded {prefix} does not match its manifest")
    print(f"[hub] fetched {self.branch} step {latest['step']} at {payload[:10]}", flush=True)
    return folder
