from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class ViTEncoder(nn.Module):
    """
    ViT backbone + projection head for encoding images into feature vectors.
    """
    def __init__(self, model_name: str = 'vit_b_16', pretrained: bool = True, projection_dim: int = 512):
        super().__init__()

        # Load the ViT model
        vit_model = getattr(models, model_name)
        if pretrained:
            self.backbone = vit_model(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        else:
            self.backbone = vit_model(weights=None)
        self.hidden = self.backbone.heads.head.in_features

        # Remove the original classification head
        self.backbone.heads = nn.Identity()
        # Projection head
        self.projection_head = nn.Sequential(
            nn.LayerNorm(self.hidden),
            nn.Linear(self.hidden, projection_dim, bias=False),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.backbone(x)
        z = self.projection_head(z)
        z = F.normalize(z, dim=-1)
        return z