import collections
from itertools import repeat
from typing import Union

import torch
import numpy as np
import einops
import torch.nn as nn
import torch.nn.functional as F

from models.networks.encoder.utils.utils import DropPath

class Attention(nn.Module):
    def __init__(
            self,
            dim,
            num_heads=8,
            qkv_bias=False,
            qk_norm=False,
            attn_drop=0.,
            proj_drop=0.,
            norm_layer=nn.LayerNorm,
            n_registers=1,
            RoPE=False,
            gating=False,
            rope_size=0,
            reg_theta=10000.0,
        ):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.gating = gating
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.n_registers = n_registers
        self.qk_norm = qk_norm
        
        if self.qk_norm:
            self.q_norm = norm_layer(dim // num_heads)
            self.k_norm = norm_layer(dim // num_heads)

        if self.gating:
            self.wq = nn.Linear(dim, dim * 2, bias=qkv_bias)
        else:
            self.wq = nn.Linear(dim, dim, bias=qkv_bias)
        self.wk = nn.Linear(dim, dim, bias=qkv_bias)
        self.wv = nn.Linear(dim, dim, bias=qkv_bias)
        
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        
        self.rope = None
        self.rope_reg = None
        if RoPE:
            self.rope = Rope2D(self.head_dim)
            self.rope_reg = VisionRotaryEmbedding(self.head_dim//2, int(n_registers ** 0.5), theta=reg_theta) if n_registers > 0 else None

    def forward(self, x, coords):
        B, N, C = x.shape

        if self.gating:
            q = self.wq(x).view(B, N, self.num_heads, -1)
            q, gate_score = torch.split(q, [C // self.num_heads, C // self.num_heads], dim=-1)
            gate_score = gate_score.reshape(B, N, self.num_heads, C // self.num_heads)
            q = q.reshape(B, N, self.num_heads, C // self.num_heads)
        else:
            q = self.wq(x).reshape(B, N, self.num_heads, C // self.num_heads)
        
        k = self.wk(x).reshape(B, N, self.num_heads, C // self.num_heads)
        v = self.wv(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        
        if self.rope is not None:
            q_spatial = self.rope(q[:, self.n_registers:].permute(0, 2, 1, 3), coords)
            k_spatial = self.rope(k[:, self.n_registers:].permute(0, 2, 1, 3), coords)
            q_registers = q[:, :self.n_registers]
            k_registers = k[:, :self.n_registers]
            if self.rope_reg is not None:
                q_registers = self.rope_reg(q_registers)
                k_registers = self.rope_reg(k_registers)
            q_registers = q_registers.permute(0, 2, 1, 3)
            k_registers = k_registers.permute(0, 2, 1, 3)
            q = torch.cat((q_registers, q_spatial), dim=2)
            k = torch.cat((k_registers, k_spatial), dim=2)

        x = F.scaled_dot_product_attention(q, k, v)
            
        x = x.transpose(1, 2).contiguous() 
        
        if self.gating:
            x = x * torch.sigmoid(gate_score)

        x = x.reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class Block(nn.Module):
    def __init__(
            self,
            dim,
            num_heads,
            mlp_ratio=4.,
            qkv_bias=False,
            qk_norm=False,
            proj_drop=0.,
            attn_drop=0.,
            drop_path=0.,
            act_layer=nn.GELU,
            norm_layer=nn.LayerNorm,
            n_registers=1,
            RoPE=True,
            gating=False,
            rope_size=0,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            norm_layer=norm_layer,
            n_registers=n_registers,
            RoPE=RoPE,
            gating=gating,
            rope_size=rope_size,
        )
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=proj_drop,
        )
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.gamma_1 = nn.Parameter(1e-1 * torch.ones(dim))  # LayerScale
        self.gamma_2 = nn.Parameter(1e-1 * torch.ones(dim))  # LayerScale

    def forward(self, x, coords=None):
        x = x + self.drop_path1(self.gamma_1 * self.attn(self.norm1(x), coords))
        x = x + self.drop_path2(self.gamma_2 * self.mlp(self.norm2(x)))
        return x


class Mlp(nn.Module):
    """ MLP as used in Vision Transformer, MLP-Mixer and related networks
    """
    def __init__(
            self,
            in_features,
            hidden_features=None,
            out_features=None,
            act_layer=nn.GELU,
            norm_layer=None,
            bias=True,
            drop=0.,
            use_conv=False,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        to_2tuple = _ntuple(2)
        bias = to_2tuple(bias)
        drop_probs = to_2tuple(drop)

        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias[0])
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop_probs[0])
        self.norm = norm_layer(hidden_features) if norm_layer is not None else nn.Identity()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias[1])
        self.drop2 = nn.Dropout(drop_probs[1])

    def forward(self, x):
        # if x to big and not training, do in chunks to save memory
        if x.numel() > 2**24 and not torch.is_grad_enabled():
            chunk_size = 2**24 // (x.numel() // x.shape[0]) # keep approx 1G elements per chunk
            x_chunks = []
            for i in range(0, len(x), chunk_size):
                x_chunk = x[i:i+chunk_size]
                x_chunk = self.fc1(x_chunk)
                x_chunk = self.act(x_chunk)
                x_chunk = self.drop1(x_chunk)
                x_chunk = self.norm(x_chunk)
                x_chunk = self.fc2(x_chunk)
                x_chunk = self.drop2(x_chunk)
                x_chunks.append(x_chunk)
            x = torch.cat(x_chunks, dim=0)
            return x
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.norm(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x

# From PyTorch internals
def _ntuple(n):
    def parse(x):
        if isinstance(x, collections.abc.Iterable) and not isinstance(x, str):
            return tuple(x)
        return tuple(repeat(x, n))
    return parse

def broadcat(freqss, dim = -1):
    num_freqss = len(freqss)
    shape_lens = set(list(map(lambda t: len(t.shape), freqss)))
    assert len(shape_lens) == 1, 'freqss must all have the same number of dimensions'
    shape_len = list(shape_lens)[0]
    dim = (dim + shape_len) if dim < 0 else dim
    dims = list(zip(*map(lambda t: list(t.shape), freqss)))
    expandable_dims = [(i, val) for i, val in enumerate(dims) if i != dim]
    assert all([*map(lambda t: len(set(t[1])) <= 2, expandable_dims)]), 'invalid dimensions for broadcastable concatentation'
    max_dims = list(map(lambda t: (t[0], max(t[1])), expandable_dims))
    expanded_dims = list(map(lambda t: (t[0], (t[1],) * num_freqss), max_dims))
    expanded_dims.insert(dim, (dim, dims[dim]))
    expandable_shapes = list(zip(*map(lambda t: t[1], expanded_dims)))
    freqss = list(map(lambda t: t[0].expand(*t[1]), zip(freqss, expandable_shapes)))
    return torch.cat(freqss, dim = dim)

def rotate_half(x):
    x = einops.rearrange(x, '... (d r) -> ... d r', r = 2)
    x1, x2 = x.unbind(dim = -1)
    x = torch.stack((-x2, x1), dim = -1)
    return einops.rearrange(x, '... d r -> ... (d r)')

class VisionRotaryEmbedding(nn.Module):
    def __init__(
        self,
        dim,
        pt_seq_len=14,
        custom_freqs = None,
        freqs_for = 'lang',
        theta = 10000,
        max_freq = 10,
        num_freqs = 1,
    ):
        super().__init__()
        if custom_freqs:
            freqs = custom_freqs
        elif freqs_for == 'lang':
            freqs = 1. / (theta ** (torch.arange(0, dim, 2)[:(dim // 2)].float() / dim))
        elif freqs_for == 'pixel':
            freqs = torch.linspace(1., max_freq / 2, dim // 2) * pi
        elif freqs_for == 'constant':
            freqs = torch.ones(num_freqs).float()
        else:
            raise ValueError(f'unknown modality {freqs_for}')

        self.pt_seq_len=pt_seq_len
        self.register_buffer("freqs", freqs)

    def forward(self, x): 
        ft_seq_len = int(np.sqrt(x.shape[1]))
        t = torch.arange(ft_seq_len).to(x.device) / ft_seq_len * self.pt_seq_len

        freqs = torch.einsum('..., f -> ... f', t, self.freqs)
        freqs = einops.repeat(freqs, '... n -> ... (n r)', r = 2) 
        freqs = broadcat((freqs[:, None, :], freqs[None, :, :]), dim = -1) 

        freqs_cos = freqs.cos().view(-1, 1, freqs.shape[-1])
        freqs_sin = freqs.sin().view(-1, 1, freqs.shape[-1])
        return  x * freqs_cos + rotate_half(x) * freqs_sin

class Rope2D(nn.Module):
    def __init__(
        self,
        dim: int,
        max_freq: Union[float, int] = 10,
        min_freq: Union[float, int] = 1,
    ):
        super().__init__()
        self.dim = dim
        self.max_freq = max_freq
        self.min_freq = min_freq
        self.freqs = nn.Parameter(torch.empty(2, self.dim), requires_grad=False)
        self._device_weight_init()

    def _device_weight_init(self):
        # Create freqs in 1d
        freqs_1d = self.max_freq * (self.max_freq / self.min_freq) ** torch.linspace(0, -1, self.dim // 4)
        # duplicate freqs for rotation pairs of channels
        freqs_1d = torch.cat([freqs_1d, freqs_1d])
        # First half of channels do x, second half do y
        freqs_2d = torch.zeros(2, self.dim)
        freqs_2d[0, : self.dim // 2] = freqs_1d
        freqs_2d[1, -self.dim // 2 :] = freqs_1d
        # it's an angular freq here
        self.freqs.data.copy_(freqs_2d * 2 * torch.pi)

    def forward(self, x, coords):
        angle = coords @ self.freqs

        angle = angle.unsqueeze(1)

        return x * angle.cos() + rotate_half(x) * angle.sin()