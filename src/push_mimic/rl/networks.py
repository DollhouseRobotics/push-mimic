"""Stage 1 networks: SuperMimic tracker, learned dynamics and critic.

Widths and the tracker latent follow SuperMimic Table A.4: a 32-dimensional
continuous motion latent bounded by tanh (no quantization).
Activations, normalization and initialization are not published; the choices
here are recorded in docs/gpc-mjlab/stage1-implementation.md.
"""

from __future__ import annotations

import torch
from torch import nn

LATENT_DIM = 32  # SM Table A.4


def tracker_weights(checkpoint: dict) -> dict:
  """Inference uses the EMA policy; older checkpoints have only live weights."""
  return checkpoint["ema"] if checkpoint.get("ema") is not None else checkpoint["tracker"]


def mlp(
  inp: int, hidden: tuple[int, ...], out: int, act: type[nn.Module], layer_norm: bool = False
) -> nn.Sequential:
  layers: list[nn.Module] = []
  for h in hidden:
    layers.append(nn.Linear(inp, h))
    if layer_norm:
      layers.append(nn.LayerNorm(h))
    layers.append(act())
    inp = h
  layers.append(nn.Linear(inp, out))
  return nn.Sequential(*layers)


class Normalizer(nn.Module):
  """Fixed affine input normalization, fitted once from the initial replay fill."""

  def __init__(self, dim: int):
    super().__init__()
    self.register_buffer("mean", torch.zeros(dim))
    self.register_buffer("std", torch.ones(dim))

  @torch.no_grad()
  def fit(self, x: torch.Tensor, min_std: float = 1e-2) -> None:
    x = x.reshape(-1, x.shape[-1]).double()
    self.mean.copy_(x.mean(0).float())
    self.std.copy_(x.std(0).clamp_min(min_std).float())

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return (x - self.mean) / self.std


def bounded_latent(pre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """SuperMimic motion latent: z = tanh(e), continuous and bounded to (-1, 1).
  Returns (z, e)."""
  return torch.tanh(pre), pre


class Tracker(nn.Module):
  """Reference encoder -> 32-dim tanh latent -> sensor-history-conditioned decoder.

  ``joints`` (an ``observations.PolicyJoints``, not saved with the weights)
  names the controlled joints of a tracker without its fixed joints, whose
  action and observation widths are smaller; None means all 27 joints.
  Exports and downstream stages read it to size their interfaces."""

  def __init__(
    self,
    encoder_dim: int,
    history_dim: int,
    action_dim: int,
    joints=None,
  ):
    super().__init__()
    self.joints = joints
    widths = (2048, 1024, 512, 256)
    self.encoder_norm = Normalizer(encoder_dim)
    self.history_norm = Normalizer(history_dim)
    self.encoder = mlp(encoder_dim, widths, LATENT_DIM, nn.ELU)
    self.decoder = mlp(history_dim + LATENT_DIM, widths, action_dim, nn.ELU)
    with torch.no_grad():  # start near the default pose
      self.decoder[-1].weight.mul_(0.01)
      self.decoder[-1].bias.zero_()

  def encode(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(latent z, pre-tanh encoder output)."""
    return bounded_latent(self.encoder(self.encoder_norm(features)))

  def decode(self, latent: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
    return self.decoder(torch.cat((self.history_norm(history), latent), -1))

  def forward(self, features: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
    return self.decode(self.encode(features)[0], history)


class WorldModel(nn.Module):
  """Deterministic velocity-delta dynamics with fixed normalization.

  ``dynamics`` maps normalized (local state, executed action, normalized
  context) to normalized velocity deltas. Full-state error normalization
  retains pose supervision after analytic integration; termination is analytic.
  """

  def __init__(
    self,
    local_dim: int,
    action_dim: int,
    context_dim: int,
    increment_dim: int,
    state_error_dim: int,
  ):
    super().__init__()
    self.local_norm = Normalizer(local_dim)
    self.increment_norm = Normalizer(increment_dim)
    self.error_norm = Normalizer(state_error_dim)
    self.dynamics = mlp(
      local_dim + action_dim + context_dim,
      (2048, 2048, 2048),
      increment_dim,
      nn.SiLU,
      layer_norm=True,
    )

  def increment(self, local: torch.Tensor, action: torch.Tensor, context: torch.Tensor):
    out = self.dynamics(torch.cat((self.local_norm(local), action, context), -1))
    return out * self.increment_norm.std + self.increment_norm.mean


class Critic(nn.Module):
  VALUE_SCALE = 100.0  # returns reach 5 / (1 - 0.99) = 500

  def __init__(self, dim: int):
    super().__init__()
    self.norm = Normalizer(dim)
    self.net = mlp(dim, (256, 128), 1, nn.ELU)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.VALUE_SCALE * self.net(self.norm(x))[..., 0]
