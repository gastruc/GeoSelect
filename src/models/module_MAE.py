import einops
import torch

from models.module_base import SSLModule


class ModuleMultiMAE(SSLModule):
    """Masked-autoencoder pretraining.

    ``no_decay_on_1d`` takes 1-D parameters, registers and the mask token out of
    weight decay (used for S1); the S2 runs keep one flat parameter list.
    """

    def __init__(self, *args, no_decay_on_1d: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.no_decay_on_1d = no_decay_on_1d

    @property
    def probe_encoder(self):
        return self.model.encoder

    def forward(self, x):
        prediction, mask_pred = self.model(x)
        target = patchify_and_apply_mask(x, mask_pred, self.model.encoder.patch_embed.kernel_size[0])
        return prediction, target

    def compute_loss(self, batch) -> dict:
        pred, target = self.forward(batch)
        return self.loss(pred, target, average=True)

    def parameter_groups(self):
        return self.decay_split_groups() if self.no_decay_on_1d else super().parameter_groups()

    def on_load_checkpoint(self, checkpoint):
        # A resumed run restores each param group's flags from the checkpoint; keep fused AdamW
        # (model.optimizer.fused, S2-NAIP) fused. Same update either way.
        if (getattr(self.optimizer, "keywords", None) or {}).get("fused"):
            for state in checkpoint.get("optimizer_states", []):
                for group in state.get("param_groups", []):
                    group["fused"], group["foreach"] = True, None
        return super().on_load_checkpoint(checkpoint)


def patchify_and_apply_mask(x: torch.Tensor, mask: torch.Tensor, patch_size: int) -> torch.Tensor:
    """(B, C, H, W) images -> (B, N_keep, C * P * P) pixels of the patches indexed by ``mask`` (B, N_keep)."""
    B, C, H, W = x.shape
    P = int(patch_size)
    assert H % P == 0 and W % P == 0, "Image dimensions must be divisible by the patch size."
    x = einops.rearrange(x, "B C (gh ph) (gw pw) -> B (gh gw) C (ph pw)", ph=P, pw=P).flatten(2, 3)
    return torch.gather(x, dim=1, index=mask[:, :, None].expand(-1, -1, x.shape[-1]))
