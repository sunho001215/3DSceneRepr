
import json
import numpy as np
import cv2
from pathlib import Path
from typing import Tuple


# ------------------------------ array helpers ------------------------------

def l2_normalize_lastdim(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    L2-normalize on the last axis: x / ||x||_2.
    """
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, eps)

def resize_feat_grid_numpy(feat_hwC: np.ndarray, out_hw: Tuple[int, int]) -> np.ndarray:
    """
    Resize a feature grid (H,W,C) to (H_out,W_out,C) using per-channel bilinear.
    Uses OpenCV cv2.resize with INTER_LINEAR. :contentReference[oaicite:3]{index=3}
    """
    H, W, C = feat_hwC.shape
    Hout, Wout = int(out_hw[0]), int(out_hw[1])
    out = np.empty((Hout, Wout, C), dtype=np.float32)
    for c in range(C):
        out[..., c] = cv2.resize(feat_hwC[..., c], (Wout, Hout), interpolation=cv2.INTER_LINEAR)
    return out

# ------------------------------- ray helpers -------------------------------

def get_rays(H: int, W: int, fx: float, fy: float, cx: float, cy: float, c2w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute per-pixel ray origins & directions in world coordinates for a pinhole camera.
    - OpenGL camera-to-world matrix: x right, y up, z -forward.
    - OpenCV camera frame: x right, y down, z forward.
    """
    i, j = np.meshgrid(np.arange(W), np.arange(H), indexing='xy')

    # Convert OpenGL cam frame (x right, y up, z -forward) to OpenCV (x right, y down, z +forward)
    # This is equivalent to multiplying by diag([1, -1, -1]) on the camera side.
    R = c2w[:3,:3] @ np.diag([1, -1, -1])
    t = c2w[:3, 3]
    dirs = np.stack([(i - cx)/fx, (j - cy)/fy, np.ones_like(i)], axis=-1)
    rays_d = dirs @ R.T
    rays_o = np.broadcast_to(t, rays_d.shape)

    # Normalize ray directions
    rays_d = rays_d / np.linalg.norm(rays_d, axis=-1, keepdims=True)

    return rays_o.astype(np.float32), rays_d.astype(np.float32)