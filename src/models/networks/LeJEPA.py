"""LeJEPA network (Balestriero & LeCun, 2025): encoder -> image descriptor -> linear head -> MLP projector.

No teacher, stop-gradient, predictor, centring or temperature: SIGReg
(``losses.LeJEPASIGReg``) prevents collapse. The views come from
``DINOv2.MultiCropAugment``. Band dropout is applied to every view independently,
so the invariance term maps band subsets of a tile onto one embedding. The probes
read the encoder tokens, in front of the head.
"""

from typing import Dict

import torch
from torch import nn

from models.networks.encoder.ViT import pool_tokens


class LeJEPAProjector(nn.Module):
    """(Linear -> BatchNorm -> ReLU) x (n_layers - 1) -> Linear."""

    def __init__(self, in_dim: int, hidden_dim: int = 2048, out_dim: int = 128, n_layers: int = 3):
        super().__init__()
        layers = []
        dim = in_dim
        for _ in range(max(n_layers, 1) - 1):
            layers += [nn.Linear(dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(inplace=True)]
            dim = hidden_dim
        layers.append(nn.Linear(dim, out_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class LeJEPANetwork(nn.Module):
    """Single-branch multi-view network.

    Args:
        encoder: the backbone, stored as ``encoder`` so checkpoints load like MAE ones.
        augment: a ``MultiCropAugment``.
        head_dim: width of the linear head between descriptor and projector; 0 disables it.
        proj_hidden_dim / proj_dim / proj_layers: projector shape.
        global_pool: image descriptor, "registers" (register 0 as CLS), "patch_mean"
            or "concat" (register 0 + patch mean).
    """

    def __init__(
        self,
        encoder: nn.Module,
        augment: nn.Module,
        proj_hidden_dim: int = 2048,
        proj_dim: int = 128,
        proj_layers: int = 3,
        global_pool: str = "registers",
        head_dim: int = 512,
    ):
        super().__init__()
        if global_pool not in ("patch_mean", "registers", "concat"):
            raise ValueError(f"global_pool must be patch_mean|registers|concat, got {global_pool}")
        if global_pool != "patch_mean" and encoder.n_registers < 1:
            raise ValueError(f"global_pool={global_pool!r} uses register 0 as CLS, the encoder has none")
        self.encoder = encoder
        self.augment = augment
        self.n_registers = encoder.n_registers
        self.global_pool = global_pool
        self.n_global = augment.n_global
        self.n_local = augment.n_local

        embed_dim = encoder.patch_embed.out_channels
        feat_dim = 2 * embed_dim if global_pool == "concat" else embed_dim
        self.head = nn.Linear(feat_dim, head_dim) if head_dim > 0 else nn.Identity()
        self.projector = LeJEPAProjector(head_dim if head_dim > 0 else feat_dim,
                                         hidden_dim=proj_hidden_dim, out_dim=proj_dim, n_layers=proj_layers)

    def _pool(self, tokens: torch.Tensor) -> torch.Tensor:
        return pool_tokens(tokens, self.n_registers, self.global_pool)

    def forward(self, imgs: torch.Tensor) -> Dict[str, torch.Tensor]:
        """(B, C, H, W) tiles -> projections of all views, view-major, global views first."""
        crops_global, crops_local = self.augment(imgs)
        # global and local crops have different token counts, so they are encoded
        # separately, then projected together (one BatchNorm statistic over all views)
        feats = [self._pool(self.encoder(self.augment.spectral_dropout(crops_global)))]
        if self.n_local > 0:
            feats.append(self._pool(self.encoder(self.augment.spectral_dropout(crops_local))))
        proj = self.projector(self.head(torch.cat(feats, dim=0)))
        return {
            "proj": proj,               # [(n_global + n_local) * B, proj_dim]
            "n_global": self.n_global,
            "n_local": self.n_local,
        }
