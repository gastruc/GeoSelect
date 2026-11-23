import torch
import torch.nn as nn

from models.networks.encoder.utils.utils_ViT import Block
from models.networks.encoder.utils.pos_embed import get_coords


def pool_tokens(tokens: torch.Tensor, n_registers: int, pooling: str = "patch_mean") -> torch.Tensor:
    """(B, n_registers + N, D) tokens -> image descriptor.

    "patch_mean": mean of the patch tokens (B, D); "registers": register 0, the
    CLS token (B, D); "concat": both (B, 2D).
    """
    patches = tokens[:, n_registers:, :].mean(dim=1)
    if pooling == "patch_mean":
        return patches
    if n_registers < 1:
        raise ValueError(f"pooling={pooling!r} needs register tokens, the encoder has none")
    if pooling == "registers":
        return tokens[:, 0, :]
    if pooling == "concat":
        return torch.cat([tokens[:, 0, :], patches], dim=-1)
    raise ValueError(f"pooling must be patch_mean|registers|concat, got {pooling!r}")


class S2VisionTransformer(nn.Module):
    """ViT with register tokens and 2-D RoPE; returns (B, n_registers + N, D) tokens."""
    def __init__(
        self,
        in_channels=3,
        embed_dim=768,
        depth=6,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
        init_std=0.02,
        patch_size=14,
        n_registers=4,
        gating=True,
        num_patches=256,
    ):
        super().__init__()
        self.gating = gating
        self.n_registers = n_registers
        self.num_patches = num_patches

        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.registers = nn.Parameter(torch.empty(1, self.n_registers, embed_dim))
        nn.init.normal_(self.registers, std=init_std)
        
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        rope_size = int(num_patches ** 0.5)
        self.size = rope_size
        self.blocks = nn.ModuleList([
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, rope_size=rope_size,
                  attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, gating=gating, n_registers=n_registers)
            for i in range(depth)])

    def forward(self, x, mask=None, masked_pos=None, mask_token=None):
        """
        mask: (B, N_keep) patch indices to keep; the others are removed (MAE).
        masked_pos, mask_token: (B, N) bool positions whose embedding is replaced by
            ``mask_token``, keeping every token (iBOT).
        """
        x = self.patch_embed(x).flatten(2, 3).transpose(1, 2)
        # the grid follows the input size (square inputs); RoPE adapts to any grid
        grid_size = int(round(x.shape[1] ** 0.5))
        coords = get_coords(x, grid_size, 1, 0)

        if masked_pos is not None:
            x = torch.where(masked_pos[:, :, None], mask_token.to(x.dtype), x)

        if mask is not None:
            D = x.shape[-1]
            x = torch.gather(x, dim=1, index=mask[:, :, None].expand(-1, -1, D))
            coords = torch.gather(coords, dim=1, index=mask[:, :, None].expand(-1, -1, 2))
        
        x = torch.cat([self.registers.expand(x.shape[0], -1, -1), x], dim=1)

        for blk in self.blocks:
            x = blk(x, coords)

        return x