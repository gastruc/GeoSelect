import torch

def get_2d_sincos_pos_embed_from_grid_torch(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid_torch(
        embed_dim // 2, grid[0]
    )  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid_torch(
        embed_dim // 2, grid[1]
    )  # (H*W, D/2)

    emb = torch.cat([emb_h, emb_w], dim=1)  # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid_torch(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    old_shape = pos
    omega = torch.arange(embed_dim // 2, dtype=torch.float32, device=pos.device)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = torch.einsum("m,d->md", pos, omega)  # (M, D/2), outer product

    emb_sin = torch.sin(out)  # (M, D/2)
    emb_cos = torch.cos(out)  # (M, D/2)

    emb = torch.cat([emb_sin, emb_cos], dim=1)  # (M, D)
    return emb

def get_edge_coordinates(n: int, dtype: torch.dtype, device: torch.device):
    side = n // 4
    assert n == 4 * side
    reg_coords = torch.zeros(1, n, 2, dtype=dtype, device=device)
    c = torch.arange(side, dtype=dtype, device=device) / side
    reg_coords[:, 0 * side : 1 * side, 0] = c
    reg_coords[:, 0 * side : 1 * side, 1] = 0
    reg_coords[:, 1 * side : 2 * side, 0] = 1
    reg_coords[:, 1 * side : 2 * side, 1] = c
    reg_coords[:, 2 * side : 3 * side, 0] = 1 - c
    reg_coords[:, 2 * side : 3 * side, 1] = 1
    reg_coords[:, 3 * side : 4 * side, 0] = 0
    reg_coords[:, 3 * side : 4 * side, 1] = 1 - c
    return reg_coords

def get_coords(x, grid_size, n_modalities, register, res=1, modis=False):
    """
    Generate 2D coordinates for patches, including optional register and MODIS tokens.

    Args:
        x (torch.Tensor): Input tensor used to determine batch size, device, and dtype.
        grid_size (int): Number of patches along one spatial dimension.
        n_modalities (int): Number of modalities to repeat the coordinates for.
        register (int): Number of register tokens to prepend coordinates for.
        res (float, optional): Resolution or scale factor for the coordinates. Defaults to 1.
        modis (bool, optional): If True, prepends an additional zero coordinate. Defaults to False.

    Returns:
        torch.Tensor: A tensor of coordinates with shape (b, total_tokens, 2).
    """
    b = x.shape[0]
    # compute coord for ropes

    coord_x = torch.linspace(0, 1, grid_size, device=x.device, dtype=torch.float32) * res
    coord_y = torch.linspace(0, 1, grid_size, device=x.device, dtype=torch.float32) * res
    
    coords_all = torch.cartesian_prod(coord_x, coord_y)
    coords_all = coords_all.repeat(n_modalities, 1)
    # Mask out
    coords_all = coords_all[None].expand(b, -1, -1)
    # if mask is not None:
    #     coords_all = coords_all[mask]
    if modis:
        coords_all = torch.cat([torch.zeros(b, 1, 2, device=x.device, dtype=torch.float32), coords_all], dim=1)
    if register > 3:
        reg_coords = get_edge_coordinates(register, torch.float32, x.device).expand(b, -1, -1)
    else:
        reg_coords = torch.zeros(b, register, 2, device=x.device, dtype=torch.float32)
    coords = torch.cat([reg_coords, coords_all], dim=1)
    
    return coords
