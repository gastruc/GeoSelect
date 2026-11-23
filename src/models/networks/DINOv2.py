"""DINOv2 network: student, EMA teacher, DINO / iBOT head and GPU multi-crop augmentation.

Adapted to an S2 ViT with registers and no CLS token:
  * the image descriptor is the mean of the patch tokens (``global_pool="patch_mean"``),
    or register 0 used as a CLS token (``"registers"``, the other registers stay
    unsupervised); the probes read the same feature;
  * no photometric augmentation (undefined on 12-band reflectance): multi-crop,
    flips, Gaussian blur and band dropout. Band dropout is applied to the student
    input only, so every loss term maps a band subset onto the full-spectrum teacher.
The teacher lives in this module (frozen, updated by ``update_teacher``) so that
``torch.compile`` sees the whole step.
"""

import copy
import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from models.networks.encoder.ViT import pool_tokens


class DINOHead(nn.Module):
    """MLP bottleneck -> L2 normalisation -> weight-normalised linear (gain 1) to ``out_dim``."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int = 65536,
        hidden_dim: int = 2048,
        bottleneck_dim: int = 256,
        n_layers: int = 3,
        init_std: float = 0.02,
    ):
        super().__init__()
        n_layers = max(n_layers, 1)
        if n_layers == 1:
            self.mlp = nn.Linear(in_dim, bottleneck_dim)
        else:
            layers = [nn.Linear(in_dim, hidden_dim), nn.GELU()]
            for _ in range(n_layers - 2):
                layers += [nn.Linear(hidden_dim, hidden_dim), nn.GELU()]
            layers += [nn.Linear(hidden_dim, bottleneck_dim)]
            self.mlp = nn.Sequential(*layers)

        self.last_layer = nn.Linear(bottleneck_dim, out_dim, bias=False)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=init_std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mlp(x)
        x = F.normalize(x, dim=-1, p=2)
        return F.linear(x, F.normalize(self.last_layer.weight, dim=-1, p=2))


class MultiCropAugment(nn.Module):
    """Batched multi-crop augmentation of (B, C, H, W) tiles, shape-static and branch-free for torch.compile.

    Returns global crops (n_global * B, C, G, G) and local crops (n_local * B, C, L, L),
    view-major. Band dropout is separate (``spectral_dropout``), for the student only.
    """

    def __init__(
        self,
        global_size: int = 224,
        local_size: int = 96,
        n_global: int = 2,
        n_local: int = 8,
        global_scale: Tuple[float, float] = (0.32, 1.0),
        local_scale: Tuple[float, float] = (0.05, 0.32),
        ratio: Tuple[float, float] = (3 / 4, 4 / 3),
        blur_proba_global: float = 0.5,
        blur_proba_local: float = 0.5,
        blur_sigma: Tuple[float, float] = (0.1, 2.0),
        blur_radius: int = 4,
        spectral_drop_proba: float = 0.1,
    ):
        super().__init__()
        self.global_size = global_size
        self.local_size = local_size
        self.n_global = n_global
        self.n_local = n_local
        self.global_scale = global_scale
        self.local_scale = local_scale
        self.log_ratio = (math.log(ratio[0]), math.log(ratio[1]))
        self.blur_proba_global = blur_proba_global
        self.blur_proba_local = blur_proba_local
        self.blur_sigma = blur_sigma
        self.blur_radius = blur_radius
        self.spectral_drop_proba = spectral_drop_proba

    def _random_resized_crop(
        self, x: torch.Tensor, out_size: int, scale: Tuple[float, float]
    ) -> torch.Tensor:
        """RandomResizedCrop + random h/v flip, as one batched affine resample."""
        B, C = x.shape[0], x.shape[1]
        dev, dt = x.device, x.dtype

        area = torch.empty(B, device=dev, dtype=dt).uniform_(*self.scale_or(scale))
        log_ar = torch.empty(B, device=dev, dtype=dt).uniform_(*self.log_ratio)
        ar = torch.exp(log_ar)
        # half-widths and centre of the window in [-1, 1] coordinates, inside the tile
        w = torch.sqrt(area * ar).clamp(max=1.0)
        h = torch.sqrt(area / ar).clamp(max=1.0)
        cx = (torch.rand(B, device=dev, dtype=dt) * 2 - 1) * (1 - w)
        cy = (torch.rand(B, device=dev, dtype=dt) * 2 - 1) * (1 - h)
        # random h / v flips, as the sign of the affine scale
        sx = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0).to(dt)
        sy = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0).to(dt)

        theta = torch.zeros(B, 2, 3, device=dev, dtype=dt)
        theta[:, 0, 0] = w * sx
        theta[:, 1, 1] = h * sy
        theta[:, 0, 2] = cx
        theta[:, 1, 2] = cy

        grid = F.affine_grid(theta, (B, C, out_size, out_size), align_corners=False)
        return F.grid_sample(
            x, grid.to(x.dtype), mode="bilinear", padding_mode="reflection", align_corners=False
        )

    @staticmethod
    def scale_or(scale: Tuple[float, float]) -> Tuple[float, float]:
        return float(scale[0]), float(scale[1])

    def _blur(self, x: torch.Tensor, proba: float) -> torch.Tensor:
        """Separable Gaussian blur with a per-sample sigma, applied with prob `proba`."""
        if proba <= 0 or self.blur_radius <= 0:
            return x
        B, C, H, W = x.shape
        r = self.blur_radius
        dev, dt = x.device, x.dtype

        sigma = torch.empty(B, 1, device=dev, dtype=dt).uniform_(*self.scale_or(self.blur_sigma))
        offsets = torch.arange(-r, r + 1, device=dev, dtype=dt)[None, :]
        k = torch.exp(-(offsets ** 2) / (2 * sigma ** 2))
        k = k / k.sum(dim=1, keepdim=True)

        # samples that skip the blur convolve with a delta
        delta = torch.zeros(1, 2 * r + 1, device=dev, dtype=dt)
        delta[0, r] = 1.0
        apply = (torch.rand(B, 1, device=dev) < proba).to(dt)
        k = apply * k + (1 - apply) * delta

        kx = k[:, None, None, :].repeat_interleave(C, dim=0)  # [B*C, 1, 1, K]
        ky = kx.transpose(-1, -2)                             # [B*C, 1, K, 1]
        x = x.reshape(1, B * C, H, W)
        x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), kx, groups=B * C)
        x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), ky, groups=B * C)
        return x.reshape(B, C, H, W)

    def spectral_dropout(self, x: torch.Tensor) -> torch.Tensor:
        """Zero whole bands (independently per row), keeping at least one."""
        if self.spectral_drop_proba <= 0:
            return x
        B, C = x.shape[0], x.shape[1]
        mask = torch.rand((B, C), device=x.device) < self.spectral_drop_proba
        # where every band dropped, restore a random one (branch-free)
        all_dropped = mask.all(dim=1)
        rows = torch.arange(B, device=x.device)
        keep_idx = torch.randint(C, (B,), device=x.device)
        mask[rows, keep_idx] = mask[rows, keep_idx] & ~all_dropped
        return x * (~mask)[:, :, None, None].to(x.dtype)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        globals_ = torch.cat(
            [
                self._blur(
                    self._random_resized_crop(x, self.global_size, self.global_scale),
                    self.blur_proba_global,
                )
                for _ in range(self.n_global)
            ],
            dim=0,
        )
        if self.n_local == 0:
            locals_ = globals_.new_zeros((0, x.shape[1], self.local_size, self.local_size))
        else:
            locals_ = torch.cat(
                [
                    self._blur(
                        self._random_resized_crop(x, self.local_size, self.local_scale),
                        self.blur_proba_local,
                    )
                    for _ in range(self.n_local)
                ],
                dim=0,
            )
        return globals_, locals_


class DINOv2Network(nn.Module):
    """Student + EMA teacher for DINO (image level) and iBOT (masked patches), sharing one head.

    Args:
        encoder: the student backbone; the teacher is a copy of it.
        augment: a ``MultiCropAugment``.
        out_dim: number of prototypes.
        mask_ratio: (low, high) range of the per-crop iBOT masking rate.
        mask_proba: fraction of global crops that are masked at all.
        ibot_token_budget: fraction of the patch tokens the iBOT loss is computed on.
        global_pool: image descriptor, "patch_mean" or "registers" (register 0).
    """

    def __init__(
        self,
        encoder: nn.Module,
        augment: nn.Module,
        out_dim: int = 65536,
        hidden_dim: int = 2048,
        bottleneck_dim: int = 256,
        n_layers: int = 3,
        mask_ratio: Tuple[float, float] = (0.1, 0.5),
        mask_proba: float = 0.5,
        ibot_token_budget: float = 0.25,
        global_pool: str = "patch_mean",
    ):
        super().__init__()
        if global_pool not in ("patch_mean", "registers"):
            raise ValueError(f"global_pool must be patch_mean|registers, got {global_pool}")
        if global_pool == "registers" and encoder.n_registers < 1:
            raise ValueError("global_pool='registers' uses register 0 as CLS, the encoder has none")
        self.encoder = encoder
        self.augment = augment
        self.n_registers = encoder.n_registers
        self.global_pool = global_pool
        self.mask_ratio = (float(mask_ratio[0]), float(mask_ratio[1]))
        self.mask_proba = mask_proba
        self.ibot_token_budget = float(ibot_token_budget)
        self.n_global = augment.n_global
        self.n_local = augment.n_local

        embed_dim = encoder.patch_embed.out_channels
        self.embed_dim = embed_dim
        self.head = DINOHead(embed_dim, out_dim=out_dim, hidden_dim=hidden_dim, bottleneck_dim=bottleneck_dim,
                             n_layers=n_layers)
        # replaces the masked patches in the student input
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        self.teacher_encoder = copy.deepcopy(encoder)
        self.teacher_head = copy.deepcopy(self.head)
        for p in self._teacher_parameters():
            p.requires_grad_(False)

    # -- teacher bookkeeping -------------------------------------------------

    def _student_teacher_pairs(self):
        return [(self.encoder, self.teacher_encoder), (self.head, self.teacher_head)]

    def _teacher_parameters(self):
        for _, teacher in self._student_teacher_pairs():
            yield from teacher.parameters()

    @torch.no_grad()
    def update_teacher(self, momentum: float) -> None:
        """teacher <- momentum * teacher + (1 - momentum) * student."""
        for student, teacher in self._student_teacher_pairs():
            for ps, pt in zip(student.parameters(), teacher.parameters()):
                pt.lerp_(ps.detach(), 1.0 - momentum)
            for bs, bt in zip(student.buffers(), teacher.buffers()):
                bt.copy_(bs)

    # -- forward -------------------------------------------------------------

    def _pool(self, tokens: torch.Tensor) -> torch.Tensor:
        return pool_tokens(tokens, self.n_registers, self.global_pool)

    def _sample_mask(self, n: int, num_patches: int, device) -> torch.Tensor:
        """Bernoulli iBOT mask (n, num_patches): rate drawn per crop in ``mask_ratio``, a ``mask_proba`` share of crops masked."""
        low, high = self.mask_ratio
        ratio = torch.empty(n, 1, device=device).uniform_(low, high)
        enabled = torch.rand(n, 1, device=device) < self.mask_proba
        return (torch.rand(n, num_patches, device=device) < ratio) & enabled

    def _select_masked(self, masked_pos: torch.Tensor):
        """A fixed budget of masked positions over the flattened batch, for the 65536-wide iBOT head.

        Returns ``idx`` (budget,) into the flattened (n * N) tokens, ``weight`` (0 on
        slots that missed the mask, else 1 / masked count of the crop) and ``denom``
        (number of masked crops); the loss is ``(per_token * weight).sum() / denom``.
        """
        n, num_patches = masked_pos.shape
        flat = masked_pos.reshape(-1)
        budget = max(1, min(int(self.ibot_token_budget * flat.numel()), flat.numel()))

        # masked positions first, ties broken at random
        scores = flat.to(torch.float32) + torch.rand(flat.shape, device=flat.device)
        idx = scores.topk(budget, dim=0, sorted=False).indices
        valid = flat.gather(0, idx)

        n_masked = masked_pos.sum(dim=1).clamp(min=1).to(torch.float32)
        rows = idx.div(num_patches, rounding_mode="floor")
        weight = valid.to(torch.float32) / n_masked.gather(0, rows)
        denom = (masked_pos.any(dim=1).sum()).clamp(min=1).to(torch.float32)
        return idx, weight, denom

    def forward(self, imgs: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """(B, C, H, W) tiles -> (student, teacher) dicts for the DINO, iBOT and KoLeo losses."""
        crops_global, crops_local = self.augment(imgs)
        n_patches = (crops_global.shape[-1] // self.encoder.patch_embed.kernel_size[0]) ** 2
        masked_pos = self._sample_mask(crops_global.shape[0], n_patches, imgs.device)
        ibot_idx, ibot_weight, ibot_denom = self._select_masked(masked_pos)

        def _ibot_project(tokens, head):
            flat = tokens.reshape(-1, tokens.shape[-1])
            return head(flat.index_select(0, ibot_idx))

        # teacher: intact global crops, all bands
        with torch.no_grad():
            t_tokens = self.teacher_encoder(crops_global)
            t_cls = self.teacher_head(self._pool(t_tokens))
            t_patch = _ibot_project(t_tokens[:, self.n_registers:, :], self.teacher_head)

        # student: band-dropped, patch-masked global crops, and local crops
        s_tokens = self.encoder(
            self.augment.spectral_dropout(crops_global),
            masked_pos=masked_pos,
            mask_token=self.mask_token,
        )
        s_pooled = self._pool(s_tokens)
        s_cls = self.head(s_pooled)
        s_patch = _ibot_project(s_tokens[:, self.n_registers:, :], self.head)

        if self.n_local > 0:
            s_cls_local = self.head(
                self._pool(self.encoder(self.augment.spectral_dropout(crops_local)))
            )
        else:
            s_cls_local = s_cls.new_zeros((0, s_cls.shape[-1]))

        student = {
            "cls_global": s_cls,          # [n_global * B, K]
            "cls_local": s_cls_local,     # [n_local  * B, K]
            "patch": s_patch,             # [budget, K] budgeted masked positions
            "cls_feat": s_pooled,         # [n_global * B, D] backbone feature, for KoLeo
            "n_global": self.n_global,
            "n_local": self.n_local,
        }
        teacher = {
            "cls_global": t_cls,          # [n_global * B, K]
            "patch": t_patch,             # [budget, K] same positions as the student
            "patch_weight": ibot_weight,  # [budget] 0 where the slot missed the mask
            "patch_denom": ibot_denom,    # scalar: crops that carry any mask
            "mask": masked_pos,           # [n_global * B, N] bool, for diagnostics
            "n_global": self.n_global,
        }
        return student, teacher
