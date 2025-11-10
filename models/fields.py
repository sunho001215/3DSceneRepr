from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from render.posenc import PositionalEncoding


class RadianceField(nn.Module):
    """
    NeRF (density + RGB) MLP conditioned on latent state z by CONCATENATION.
    We concat z_state to the input of the first layer and also to the skip input.
    """
    def __init__(
        self,
        W: int = 8,
        D: int = 256,
        skips: List[int] = [4],
        use_viewdirs: bool = True,
        cond_dim: int = 512,      # dimension of z_state
    ):
        super().__init__()

        self.skips = set(skips)
        self.use_viewdirs = use_viewdirs
        self.cond_dim = int(cond_dim)

        # Positional encodings
        self.posenc_xyz = PositionalEncoding(num_freqs=10, include_input=True)
        self.posenc_dir = PositionalEncoding(num_freqs=4, include_input=True) if use_viewdirs else None
        in_xyz = 3 + 3 * 2 * 10                          # PE(x)
        in_dir = 3 + 3 * 2 * 4 if use_viewdirs else 0    # PE(d)

        # Backbone with skip connections (z is concatenated)
        self.layers = nn.ModuleList()
        self.activs = nn.ModuleList()

        last = in_xyz + self.cond_dim        # first layer sees [x_enc, z]
        for i in range(W):
            lin = nn.Linear(last, D)
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)
            self.layers.append(lin)
            self.activs.append(nn.ReLU(True))
            # if skip, next layer input gets concatenated with the original [x_enc, z]
            last = D + (in_xyz + self.cond_dim if i in self.skips else 0)

        # Heads
        self.fc_sigma = nn.Linear(last, 1)
        self.fc_feat  = nn.Linear(last, D)
        rgb_in = D + in_dir
        self.fc_rgb   = nn.Sequential(
            nn.Linear(rgb_in, D // 2),
            nn.ReLU(True),
            nn.Linear(D // 2, 3),
            nn.Sigmoid()
        )


    def forward(self, x: torch.Tensor, d: torch.Tensor, z_state: torch.Tensor) -> tuple:
        """
        x: (B, N, 3)
        d: (B, N, 3)
        z_state: (B, cond_dim)
        """
        # Positional encodings
        x_enc = self.posenc_xyz(x)  # (B, N, Cx)

        # First input & skip input both include z
        h = torch.cat([x_enc, z_state], dim=-1)
        skip_in = h

        # MLP trunk
        for li, (lin, act) in enumerate(zip(self.layers, self.activs)):
            h = act(lin(h))
            if li in self.skips:
                h = torch.cat([h, skip_in], dim=-1)

        # Density
        sigma = F.softplus(self.fc_sigma(h))  # (B, N, 1)

        # RGB
        trunk = self.fc_feat(h)               # (B, N, D)
        if self.use_viewdirs:
            d_enc = self.posenc_dir(d)        # (B, N, Cd)
            rgb_in = torch.cat([trunk, d_enc], dim=-1)
        else:
            rgb_in = trunk
        rgb = self.fc_rgb(rgb_in)             # (B, N, 3) in [0,1]

        return rgb, sigma


class FeatureField(nn.Module):
    """
    MLP to produce feature vectors at 3D points, conditioned by CONCATENATING z_state.
    z is concatenated to the first layer input and to the skip input (mirrors RadianceField).
    """
    def __init__(
        self,
        W: int = 8,
        D: int = 256,
        skips: List[int] = [4],
        dino_dim: int = 768,
        clip_dim: int = 768,
        cond_dim: int = 512,      # dimension of z_state
    ):
        super().__init__()

        self.skips = set(skips)
        self.cond_dim = int(cond_dim)

        # Positional encoding
        self.posenc_xyz = PositionalEncoding(num_freqs=10, include_input=True)
        in_xyz = 3 + 3 * 2 * 10

        # Backbone (z concatenated)
        self.layers = nn.ModuleList()
        self.activs = nn.ModuleList()

        last = in_xyz + self.cond_dim
        for i in range(W):
            lin = nn.Linear(last, D)
            nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)
            self.layers.append(lin)
            self.activs.append(nn.ReLU(True))
            last = D + (in_xyz + self.cond_dim if i in self.skips else 0)

        # Heads
        self.fc_dino = nn.Linear(last, dino_dim)
        self.fc_clip = nn.Sequential(
            nn.Linear(last, D),
            nn.ReLU(True),
            nn.Linear(D, D),
            nn.ReLU(True),
            nn.Linear(D, clip_dim)
        )

    def forward(self, x: torch.Tensor, z_state: torch.Tensor) -> tuple:
        """
        x: (B, N, 3)
        z_state: (B, cond_dim)
        """
        # Positional encoding
        x_enc = self.posenc_xyz(x)                                   # (B, N, Cx)

        # First input & skip input both include z
        h = torch.cat([x_enc, z_state], dim=-1)                        # (B, N, Cx+Dz)
        skip_in = h

        # MLP trunk
        for li, (lin, act) in enumerate(zip(self.layers, self.activs)):
            h = act(lin(h))
            if li in self.skips:
                h = torch.cat([h, skip_in], dim=-1)

        # DINO features
        dino = self.fc_dino(h)                                       # (B, N, dino_dim)
        
        # CLIP features
        clip = self.fc_clip(h)                                       # (B, N, clip_dim)
        clip = clip / (clip.norm(dim=-1, keepdim=True) + 1e-10)

        return dino, clip
