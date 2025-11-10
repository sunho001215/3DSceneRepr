#!/usr/bin/env python3
"""
Visualize a single image's precomputed DINO features with PCA (3 comps).

This version supports BOTH:
  1) **New** patch-level .npz (feat is [Ht,Wt,C], plus metadata), and
  2) **Old** per-pixel .npz (feat is [H,W,C] already).

If patch-level is detected, we **upsample at load time** to image size for PCA visualization.

Usage:
  python preprocess/visualize_dino_pca.py \
    --image-path /data/scene_000/images/cam00/000123.png \
    [--feat-path /data/scene_000/features/dino/cam00/000123.npz] \
    [--out /data/scene_000/vis/dino_pca/cam00/000123.png] \

If --feat-path is omitted, it is inferred by:
  images/.../<cam>/<frame>.png  →  features/dino/<cam>/<frame>.npz

Output defaults:
  PCA: scene_xxx/vis/dino_pca/<cam>/<frame>.png
"""

import os
import argparse
from typing import Tuple, Optional
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from preprocess.utils import ensure_dir


# ----------------------------- utils -----------------------------

def split_scene_cam_stem(image_path: str) -> Tuple[str, str, str, str]:
    """
    Parse .../scene_xxx/images/<cam>/<frame>.png
    Returns: (scene_root, scene_name, cam_id, stem)
    """
    ap = os.path.abspath(image_path)
    parts = ap.split(os.sep)
    try:
        idx_images = len(parts) - 1 - parts[::-1].index("images")
    except ValueError:
        raise ValueError("Could not find '/images/' in the image path; provide --feat-path explicitly.")

    scene_root = os.sep.join(parts[:idx_images])                           # .../scene_xxx
    scene_name = os.path.basename(scene_root)                              # scene_xxx
    cam_id     = parts[idx_images + 1]                                     # camXX
    stem       = os.path.splitext(parts[idx_images + 2])[0]                # 000123
    return scene_root, scene_name, cam_id, stem


def infer_feat_path_from_image(image_path: str) -> str:
    scene_root, _, cam_id, stem = split_scene_cam_stem(image_path)
    return os.path.join(scene_root, "features", "dino", cam_id, f"{stem}.npz")


def infer_out_paths(image_path: str, out: Optional[str] = None) -> str:
    """
    Returns pca_out path
    """
    scene_root, _, cam_id, stem = split_scene_cam_stem(image_path)
    if out is None:
        pca_dir = os.path.join(scene_root, "vis", "dino_pca", cam_id)
        ensure_dir(pca_dir)
        pca_out = os.path.join(pca_dir, f"{stem}.png")
    else:
        ensure_dir(os.path.dirname(os.path.abspath(out)))
        pca_out = out
    return pca_out


def load_feat_npz(feat_path: str):
    """
    Load .npz with flexible schema:
      - New format (patch-level): 'feat' is [Ht,Wt,C], dtype float16/float32; metadata keys present.
      - Old format (per-pixel):   'feat' is [H,W,C].

    Returns:
      feat_hw_c (torch.FloatTensor): [H,W,C] **at image size** (upsampled if needed)
      meta (dict): optional metadata (may be empty for old files)
    """
    if not os.path.exists(feat_path):
        raise FileNotFoundError(f"Feature file not found: {feat_path}")
    data = np.load(feat_path)

    if "feat" not in data:
        raise KeyError(f"'feat' key not found in {feat_path}")

    feat = data["feat"]
    meta = {k: data[k] for k in data.files if k != "feat"}  # collect any stored metadata
    feat = feat.astype(np.float32, copy=False)

    return feat, meta


def pca_first3(X: torch.Tensor) -> torch.Tensor:
    """
    PCA to 3 components using SVD.
    X: [N,C] float32
    Returns [N,3] (no whitening).
    """
    mu = X.mean(dim=0, keepdim=True)  # (1,C)
    X0 = X - mu                       # (N,C)
    # economy SVD
    U, S, Vt = torch.linalg.svd(X0, full_matrices=False)
    Vt3 = Vt[:3, :]               # (3,C)
    proj = X0 @ Vt3.T             # (N,3)
    return proj


def minmax_01(arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mn = arr.min(axis=(0, 1), keepdims=True)
    mx = arr.max(axis=(0, 1), keepdims=True)
    return (arr - mn) / (mx - mn + eps)


# ----------------------------- main -----------------------------

def main(args):
    # Resolve paths
    image_path = os.path.abspath(args.image_path)
    feat_path  = os.path.abspath(args.feat_path) if args.feat_path else infer_feat_path_from_image(image_path)
    pca_out = infer_out_paths(image_path, args.out)

    # Load image (to know target H,W and for optional overlay, if needed)
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        W_img, H_img = im.size

    # Load features (could be patch-level or per-pixel)
    feat_np, meta = load_feat_npz(feat_path)  # numpy array; shape either [Ht,Wt,C] or [H,W,C]
    # Move to torch channel-first
    # We'll detect which case by comparing metadata or shapes.

    # -------- Case A: New patch-level format (preferred) --------
    if ("image_size" in meta) and ("patch_grid" in meta):
        # Metadata exists → patch-level file
        H_meta, W_meta = meta["image_size"].tolist()
        Ht, Wt = meta["patch_grid"].tolist()

        # Sanity: feat shape must match patch grid
        if list(feat_np.shape[:2]) != [Ht, Wt]:
            raise ValueError(f"feat shape {feat_np.shape[:2]} != patch_grid {Ht,Wt}")

        # Convert to torch and upsample to the **current target image size**
        feat_t = torch.from_numpy(feat_np).permute(2, 0, 1).unsqueeze(0).to(args.device)  # [1,C,Ht,Wt]
        # We upsample to the actual image size on disk (H_img, W_img), not the stored H_meta/W_meta.
        # This makes the visualization robust even if the original image on disk has changed size.
        feat_up = F.interpolate(
            feat_t, size=(H_img, W_img), mode="bilinear", align_corners=False
        ).squeeze(0)  # [C,H,W]
        feat_hw_c = feat_up.permute(1, 2, 0)  # [H,W,C]

    # -------- Case B: Old format (already per-pixel) --------
    else:
        # Old files might already be [H,W,C] at image size (or a different size; we handle both).
        Hf, Wf, C = feat_np.shape
        feat_t = torch.from_numpy(feat_np).permute(2, 0, 1).unsqueeze(0).to(args.device)  # [1,C,Hf,Wf]

        # If sizes do not match, upsample to the target image size
        if (Hf != H_img) or (Wf != W_img):
            feat_up = F.interpolate(
                feat_t, size=(H_img, W_img), mode="bilinear", align_corners=False
            ).squeeze(0)  # [C,H,W]
        else:
            feat_up = feat_t.squeeze(0)  # [C,Hf,Wf] == [C,H,W]

        feat_hw_c = feat_up.permute(1, 2, 0)  # [H,W,C]

    # -------- PCA to 3 comps for visualization --------
    H, W, C = feat_hw_c.shape
    X = feat_hw_c.reshape(-1, C)          # [H*W, C]
    proj = pca_first3(X)                  # [H*W, 3]
    proj_img = proj.reshape(H, W, 3).cpu().numpy()  # [H,W,3]
    viz_01 = minmax_01(proj_img)          # [0,1]
    viz_u8 = (viz_01 * 255.0 + 0.5).astype(np.uint8)

    ensure_dir(os.path.dirname(pca_out))
    Image.fromarray(viz_u8).save(pca_out)
    print(f"[OK] wrote PCA viz: {pca_out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Visualize DINO features with PCA (handles patch-level .npz).")
    ap.add_argument("--image-path", required=True, help="Path to image: .../scene_xxx/images/<cam>/<frame>.png")
    ap.add_argument("--feat-path", default=None, help="Optional: explicit path to .npz features (.../features/dino/<cam>/<frame>.npz)")
    ap.add_argument("--out", default=None, help="Optional: output path for PCA png; default inferred under scene_xxx/vis/dino_pca/<cam>/<frame>.png")
    ap.add_argument("--device", default="cuda", help="torch device (default: cuda)")
    args = ap.parse_args()
    main(args)
