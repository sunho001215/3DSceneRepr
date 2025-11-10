import os
import yaml
import torch
import numpy as np
from typing import Dict, Any

def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_cfg(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def psnr_from_mse(mse: torch.Tensor, max_val: float = 1.0) -> torch.Tensor:
    """PSNR = 10 log10(MAX^2 / MSE)."""
    return 10.0 * torch.log10(max_val * max_val / (mse + 1e-8))


def params_only(model, requires_grad=True):
    for p in model.parameters():
        p.requires_grad = requires_grad
    return [p for p in model.parameters() if p.requires_grad]