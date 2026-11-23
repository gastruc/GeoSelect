
import math

import torch
from torch import nn


class MAENetwork(nn.Module):
    """MAE network: masks patches, encodes the visible ones, predicts the masked ones.

    Args:
        spatial_ratio: fraction of patches masked.
        spectral_drop_proba: per-band probability of zeroing a band of the input.
        mask_mode: "random" scatters the visible patches; "block" keeps them in one
            square window (used for S1, where scattered visible patches make the task easy).
    """
    def __init__(self,
        encoder,
        predictor,
        spatial_ratio: float = 0.,
        spectral_drop_proba: float = 0.,
        mask_mode: str = "random",
        ):
        super().__init__()
        self.spatial_ratio = spatial_ratio
        self.spectral_drop_proba = spectral_drop_proba
        self.mask_mode = str(mask_mode).lower()
        assert self.mask_mode in ("random", "block"), (
            f"mask_mode must be 'random' or 'block', got {mask_mode!r}"
        )

        self.encoder = encoder
        self.predictor = predictor
        self.num_patches = encoder.num_patches

        self.grid_size = int(round(self.num_patches ** 0.5))
        assert self.mask_mode != "block" or self.grid_size ** 2 == self.num_patches, (
            f"block masking needs a square patch grid, got {self.num_patches} patches"
        )
        # smallest square window holding the kept patches
        n_keep = math.ceil(self.num_patches * (1 - self.spatial_ratio))
        self.block_side = min(self.grid_size, math.ceil(n_keep ** 0.5))

    def _mask_scores(self, B: int, device) -> torch.Tensor:
        """Random per-patch keys; the lowest ones are kept. Block mode lowers one window's keys by 2."""
        value = torch.rand((B, self.num_patches), device=device)
        if self.mask_mode == "random":
            return value

        G, side = self.grid_size, self.block_side
        origin = torch.randint(0, G - side + 1, (B, 2), device=device)
        axis = torch.arange(G, device=device)[None, :]
        inside_y = (axis >= origin[:, :1]) & (axis < origin[:, :1] + side)
        inside_x = (axis >= origin[:, 1:]) & (axis < origin[:, 1:] + side)
        inside = (inside_y[:, :, None] & inside_x[:, None, :]).reshape(B, self.num_patches)
        return value - 2.0 * inside.to(value.dtype)

    def forward(self, imgs):
        B = imgs.shape[0]
        C = imgs.shape[1]
        value = self._mask_scores(B, imgs.device)
        indices = torch.argsort(value, dim=1)
        cutoff = math.ceil(self.num_patches * (1-self.spatial_ratio))
        keep_indices, drop_indices = torch.sort(indices[:, :cutoff], dim=1)[0], torch.sort(indices[:, cutoff:], dim=1)[0]

        if self.spectral_drop_proba > 0:
            mask = torch.rand((B, C), device=imgs.device) < self.spectral_drop_proba
            # where every band dropped, restore a random one (branch-free for torch.compile)
            all_dropped = mask.all(dim=1)
            rows = torch.arange(B, device=imgs.device)
            keep_idx = torch.randint(C, (B,), device=imgs.device)
            mask[rows, keep_idx] = mask[rows, keep_idx] & ~all_dropped

            # out of place: the caller's tensor is the reconstruction target
            imgs = imgs * (~mask)[:, :, None, None].to(imgs.dtype)

        tokens = self.encoder(imgs, keep_indices)[:, self.encoder.n_registers:, :]
        pred = self.predictor(tokens, keep_indices, drop_indices)
        return pred, drop_indices
