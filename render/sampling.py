import torch
import torch.nn.functional as F

def sample_coarse(z_near, z_far, N_coarse, perturb=True):
    """
    Stratified Samples in [near, far] per ray.
    Return t_vals (bin edges) and z_samples (midpoints).
    """
    # Create N_coarse stratified samples in [z_near, z_far]
    t_vals = torch.linspace(0.0, 1.0, steps=N_coarse+1, device=z_near.device)  # (N_coarse+1)
    z_vals = z_near[..., None] * (1.0 - t_vals) + z_far[..., None] * t_vals  # (num_rays, N_coarse+1)
    mids = 0.5 * (z_vals[..., 1:] + z_vals[..., :-1])  # (num_rays, N_coarse)
    
    # Jittered sampling
    if perturb:
        rand = torch.rand_like(mids)
        lower = z_vals[..., :-1]
        upper = z_vals[..., 1:]
        z_samples = lower + (upper - lower) * rand  # (num_rays, N_coarse)
    else:
        z_samples = mids  # (num_rays, N_coarse)
    
    return z_vals, z_samples

def sample_fine(z_vals_coarse, weights, N_fine, eps=1e-5):
    """
    Hierarchical sampling (importance sampling, PDF sampling) to get additional fine samples.
    - z_vals_coarse: (num_rays, N_coarse+1) bin edges
    - weights: (num_rays, N_coarse) weights from coarse pass (w - transmittance) * alpha
    - Return fine samples z_fine (num_rays, N_fine)
    """
    # Convert weights to PDF
    w = weights + eps  # prevent nans
    pdf = w / torch.sum(w, dim=-1, keepdim=True)  #
    cdf = torch.cumsum(pdf, dim=-1)  # (num_rays, N_coarse)
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], dim=-1)  # (num_rays, N_coarse+1)

    # Sample uniformly
    u = torch.rand(list(cdf.shape[:-1]) + [N_fine], device=weights.device)  # (num_rays, N_fine)

    # Invert CDF (piecewise constant) - searchsorted
    # Find the indices in the CDF where each u would be inserted
    inds = torch.searchsorted(cdf, u, right=True)
    # Indices immediately below/above u (clamped to valid range for boundaries)
    below = torch.clamp(inds - 1, 0, cdf.shape[-1] - 1)
    above = torch.clamp(inds,     0, cdf.shape[-1] - 1)
    # Gather CDF values at the below/above indices
    cdf_g0 = torch.gather(cdf, -1, below)
    cdf_g1 = torch.gather(cdf, -1, above)
    # Gather corresponding z bin edges at the below/above indices
    z_g0 = torch.gather(z_vals_coarse, -1, below)
    z_g1 = torch.gather(z_vals_coarse, -1, above)
    # Relative position t within the CDF interval: (u - cdf0) / (cdf1 - cdf0)
    t = (u - cdf_g0) / torch.clamp(cdf_g1 - cdf_g0, min=1e-5)
    # Linearly interpolate z to produce final fine samples
    z_fine = z_g0 + t * (z_g1 - z_g0)
    return z_fine
