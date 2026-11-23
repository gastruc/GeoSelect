
import torch
from torch import nn

from models.networks.encoder.utils.pos_embed import get_coords
from models.networks.encoder.utils.utils_ViT import Block

class TransformerPredictor(nn.Module):
    """
    MAE decoder: from the visible-patch tokens, predicts tokens at the masked positions.
    It has no register tokens.

    Args:
        num_patches:    Total number of patches in the image (e.g. 256).
        embed_dim:      Token embedding dimension.
        depth:          Number of transformer blocks.
        num_heads:      Number of attention heads.
        mlp_ratio:      MLP hidden-dim expansion factor.
        qkv_bias:       Whether to use bias in QKV projection.
        attn_drop_rate: Attention dropout rate.
        drop_path_rate: Stochastic depth drop-path rate.
        norm_layer:     Normalisation layer class.
        init_std:       Std for mask-token initialisation.
        gating:         Whether to use gating in attention.
        final_norm:     LayerNorm on the output tokens (MAE's decoder_norm); used for S1.
    """

    def __init__(
        self,
        num_patches,
        embed_dim=768,
        depth=6,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
        init_std=0.02,
        gating=False,
        final_norm=False,
    ):
        super().__init__()
        self.num_patches = num_patches
        self.grid_size = int(num_patches ** 0.5)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.normal_(self.mask_token, std=init_std)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.predictor_blocks = nn.ModuleList([
            Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                gating=gating,
                n_registers=0,      # predictor has no register tokens
                rope_size=self.grid_size,
            )
            for i in range(depth)
        ])

        self.norm = norm_layer(embed_dim) if final_norm else nn.Identity()

    def forward(self, x: torch.Tensor, masks_x: torch.Tensor, masks_out: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:         (B, N_ctx, D)  — context encoder output (no registers).
            masks_x:   (B, N_ctx)     — patch indices kept by the context encoder.
            masks_out: (B, N_pred)    — patch indices to be predicted.

        Returns:
            (B, N_pred, D) — predicted token representations.
        """
        assert masks_out is not None and masks_x is not None, \
            "Cannot run predictor without mask indices."

        B, N_ctx, D = x.shape
        N_pred = masks_out.shape[1]

        pred_tokens = self.mask_token.expand(B, N_pred, -1)
        x = torch.cat([x, pred_tokens], dim=1)          # (B, N_ctx + N_pred, D)

        coords_full = get_coords(x, self.grid_size, 1, 0)  # (B, num_patches, 2)

        coords_ctx  = torch.gather(coords_full, dim=1,
                                   index=masks_x[:, :, None].expand(-1, -1, 2))    # (B, N_ctx,  2)
        coords_pred = torch.gather(coords_full, dim=1,
                                   index=masks_out[:, :, None].expand(-1, -1, 2))  # (B, N_pred, 2)
        coords = torch.cat([coords_ctx, coords_pred], dim=1)  # (B, N_ctx + N_pred, 2)

        for blk in self.predictor_blocks:
            x = blk(x, coords)

        return self.norm(x[:, N_ctx:])   # (B, N_pred, D)
