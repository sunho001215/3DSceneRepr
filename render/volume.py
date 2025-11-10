from typing import Dict
import torch
import torch.nn.functional as F

from render.sampling import sample_coarse, sample_fine

def raw2alpha(sigma: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
    """
    Convert raw densities (sigma) to alpha values using deltas.
    alpha = 1 - exp(-sigma * delta)
    """
    return 1.0 - torch.exp(-sigma * deltas)

def composite(
    rgb: torch.Tensor,
    sigma: torch.Tensor,
    z_samples: torch.Tensor,
    rays_d: torch.Tensor
) -> Dict[str, torch.Tensor]:
    """
    Composite the raw RGB and alpha values along rays using volume rendering.
    - rgb: (B, N_samples, 3) - raw color values
    - alpha: (B, N_samples) - alpha values
    - z_samples: (B, N_samples) - depth samples along rays
    - rays_d: (B, 3) - ray directions
    """
    # Distance between samples
    deltas = z_samples[:, 1:] - z_samples[:, :-1]
    # A big delta for the last sample to push transmittance to zero
    last_delta = 1e10 * torch.ones_like(deltas[..., :1])
    delta = torch.cat([deltas, last_delta], dim=-1)

    # Compute alpha values
    alpha = raw2alpha(sigma.squeeze(-1), delta)
    T = torch.cumprod(
        torch.cat([
            torch.ones_like(alpha[..., :1]),
            1.0 - alpha + 1e-10],
        dim=-1),
    dim=-1)[:, :-1]
    weights = alpha * T  # contribution of each sample

    # Composite RGB
    rgb_map = (weights[..., None] * rgb).sum(dim=-2)
    acc_map = weights.sum(dim=-1)
    depth_map = (weights * z_samples).sum(dim=-1)

    return rgb_map, acc_map, depth_map, weights

def render_batch(
    radiance_field,
    feature_field,
    z_state: torch.Tensor,
    pts: torch.Tensor,
    viewdirs: torch.Tensor,
    z_vals: torch.Tensor,
    rays_o: torch.Tensor,
    rays_d: torch.Tensor,
    only_radiance: bool = False,
):
    """
    Evaluate fields at sampled points and composite outputs.
    """
    R, S, _ = pts.shape
    pts_flat = pts.view(-1, 3)
    dirs_flat = viewdirs[:, None, :].expand(R, S, 3).contiguous().view(-1, 3)
    # z_state: (B,D); R = B * n_rays
    # we need (R*S, D) by repeating each batch code for its rays and samples
    B = z_state.shape[0]
    n_rays_per_b = R // B
    z_state_flat = (
        z_state[:, None, None, :]              # (B,1,1,D)
        .expand(B, n_rays_per_b, S, z_state.shape[-1])
        .reshape(-1, z_state.shape[-1])        # (R*S, D)
    )

    # Radiance
    rgb, sigma = radiance_field(pts_flat, dirs_flat, z_state_flat)
    rgb = rgb.reshape(R, S, 3)
    sigma = sigma.reshape(R, S, 1)

    # Composite RGB
    rgb_map, acc_map, depth_map, weights = composite(rgb, sigma, z_vals, rays_d)
    outs = {
        'rgb_map': rgb_map,
        'acc_map': acc_map,
        'depth_map': depth_map,
        'weights': weights,
    }
    if only_radiance:
        return outs

    # Features
    dino_f, clip_f = feature_field(pts_flat, z_state_flat)
    dino_f = dino_f.reshape(R, S, -1)
    clip_f = clip_f.reshape(R, S, -1)

    # Composite features
    dino_map = (weights[..., None].detach() * dino_f).sum(dim=-2)
    clip_map = (weights[..., None].detach() * clip_f).sum(dim=-2)
    outs.update({
        'dino_map': dino_map,
        'clip_map': clip_map,
    })

    return outs
