#!/usr/bin/env python3
"""
Visualize CLIP relevancy (rendered visual tokens × text queries) with a thresholded overlay.

CHANGED: uses **relevancy score** instead of raw cosine similarity.
For each pixel embedding v:
  logits = [cos(v, query), cos(v, 'object'), cos(v, 'things'), cos(v, 'stuff'), cos(v, 'texture')] / temperature
  relevancy = softmax(logits)[0]  # probability mass on 'query'

Example:
  python visualize/visualize_clip_similarity.py \
    --image-path ./data/scene_000/images/cam00/000001.png \
    --clip-model "ViT-L/14" \
    --text "fingers" \
    --temperature 0.01 \
    --threshold 0.25 --alpha 0.75 --bg-strength 0.9
"""

import os
import re
import json
import argparse
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
import clip  # OpenAI CLIP

from visualize.visualize_dino_pca import pca_first3, minmax_01

# ----------------------------- path helpers -----------------------------

def split_scene_cam_stem(image_path: str) -> Tuple[str, str, str, str]:
    ap = os.path.abspath(image_path)
    parts = ap.split(os.sep)
    try:
        idx_images = len(parts) - 1 - parts[::-1].index("images")
    except ValueError:
        raise ValueError("Could not find '/images/' in the image path.")
    scene_root = os.sep.join(parts[:idx_images])     # .../scene_xxx
    scene_name = os.path.basename(scene_root)        # scene_xxx
    cam_id     = parts[idx_images + 1]               # camXX
    stem       = os.path.splitext(parts[idx_images + 2])[0]  # 000123
    return scene_root, scene_name, cam_id, stem

def infer_scale_files(image_path: str) -> List[Tuple[int, str]]:
    scene_root, _, cam_id, stem = split_scene_cam_stem(image_path)
    base = os.path.join(scene_root, "features", "clip_pyramid")
    if not os.path.isdir(base):
        return []
    scales = []
    for name in os.listdir(base):
        m = re.match(r"scale_(\d+)$", name)
        if not m:
            continue
        i = int(m.group(1))
        npz = os.path.join(base, name, cam_id, f"{stem}.npz")
        if os.path.exists(npz):
            scales.append((i, npz))
    scales.sort(key=lambda x: x[0])
    return scales

# ----------------------------- load NPZ (saved visual tokens) -----------------------------

def load_patch_npz(npz_path: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    data = np.load(npz_path, allow_pickle=True)
    if "tokens" not in data or "boxes" not in data or "meta" not in data:
        raise KeyError(f"Expected keys 'tokens', 'boxes', 'meta' in {npz_path}")
    tokens = data["tokens"]  # (N, Ht, Wt, D) float16 (L2-normalized per token before saving)
    boxes  = data["boxes"]   # (N, 4) int32
    meta   = json.loads(str(data["meta"].item())) if data["meta"].shape == () else json.loads(str(data["meta"]))
    return tokens, boxes, meta

@torch.no_grad()
def tokens_to_dense(tokens_np: np.ndarray,
                    boxes_np: np.ndarray,
                    H: int, W: int,
                    win: int,
                    device: torch.device) -> torch.Tensor:
    """
    Reconstruct dense (H,W,D) from per-crop (Ht,Wt,D) by upsampling to (win,win) and averaging overlaps.
    Re-normalize per pixel after averaging (cosine).
    """
    if tokens_np.size == 0:
        D = 512 if tokens_np.ndim == 0 else 0
        return torch.zeros((H, W, D), dtype=torch.float32, device=device)

    tokens = torch.from_numpy(tokens_np).to(device).float()     # (N,Ht,Wt,D)
    boxes  = torch.from_numpy(boxes_np).to(device)              # (N,4)
    N, Ht, Wt, D = tokens.shape

    feat_sum = torch.zeros((H, W, D), dtype=torch.float32, device=device)
    weight   = torch.zeros((H, W, 1), dtype=torch.float32, device=device)

    for n in range(N):
        x0, y0, x1, y1 = boxes[n].tolist()
        eff_h, eff_w = y1 - y0, x1 - x0
        if eff_h <= 0 or eff_w <= 0:
            continue
        tk = tokens[n].permute(2, 0, 1).unsqueeze(0)           # (1, D, Ht, Wt)
        up = F.interpolate(tk, size=(win, win), mode="bilinear", align_corners=False).squeeze(0)  # (D,win,win)
        up = up.permute(1, 2, 0)                                # (win,win,D)
        up_eff = up[:eff_h, :eff_w, :]
        feat_sum[y0:y1, x0:x1, :] += up_eff
        weight[y0:y1, x0:x1, :]   += 1.0

    eps = 1e-6
    dense = feat_sum / weight.clamp_min(eps)                    # (H, W, D)
    dense = torch.where(weight > 0, dense, torch.zeros_like(dense))
    # IMPORTANT: re-normalize per pixel for cosine similarity
    dense = F.normalize(dense, dim=-1)
    return dense

# ----------------------------- color maps + viz helpers -----------------------------

def _turbo(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    c = np.array([
        [0.13572138, 4.61539260, -42.66032258, 132.13108234, -152.94239396, 59.28637943],
        [0.09140261, 2.19418839,   4.84296658, -14.18503333,   4.27729857,  2.82956604],
        [0.10667330,11.60249327, -41.70399613,  65.23421880, -50.28170630, 15.16720570],
    ])
    p = np.stack([np.ones_like(x), x, x**2, x**3, x**4, x**5], axis=-1)
    rgb = p @ c.T
    return np.clip(rgb, 0.0, 1.0)

def apply_colormap(x01: np.ndarray, kind: str = "turbo") -> np.ndarray:
    if kind == "turbo":
        rgb01 = _turbo(x01)
    elif kind == "jet":
        # simple jet
        r = np.clip(1.5 - np.abs(4*x01 - 3), 0, 1)
        g = np.clip(1.5 - np.abs(4*x01 - 2), 0, 1)
        b = np.clip(1.5 - np.abs(4*x01 - 1), 0, 1)
        rgb01 = np.stack([r, g, b], axis=-1)
    else:
        rgb01 = np.repeat(x01[..., None], 3, axis=-1)
    return (rgb01 * 255.0 + 0.5).astype(np.uint8)

def percentile_normalize(m: np.ndarray, vmin_pct: float, vmax_pct: float) -> np.ndarray:
    lo = np.percentile(m, vmin_pct)
    hi = np.percentile(m, vmax_pct)
    if hi <= lo:
        hi = m.max()
        lo = m.min()
    return ((m - lo) / (hi - lo + 1e-6)).clip(0, 1)

def make_faint_background(rgb: np.ndarray, strength: float = 0.25) -> np.ndarray:
    strength = float(np.clip(strength, 0.0, 1.0))
    bg = (strength * rgb.astype(np.float32) + (1.0 - strength) * 255.0).clip(0, 255)
    return bg.astype(np.uint8)

def overlay_heatmap_thresholded(bg_rgb: np.ndarray,
                                m01: np.ndarray,
                                colormap: str = "turbo",
                                alpha: float = 0.75,
                                threshold: float = 0.25,
                                rescale_in_mask: bool = True) -> np.ndarray:
    thr = float(threshold)
    alpha = float(np.clip(alpha, 0.0, 1.0))
    H, W = m01.shape

    mask = (m01 >= thr)
    if rescale_in_mask:
        denom = max(1e-6, 1.0 - thr)
        cm_input = np.zeros_like(m01, dtype=np.float32)
        cm_input[mask] = (m01[mask] - thr) / denom
    else:
        cm_input = m01

    heat_rgb = apply_colormap(cm_input, kind=colormap)          # (H,W,3) uint8
    bgf   = bg_rgb.astype(np.float32)
    heatf = heat_rgb.astype(np.float32)

    out = bgf.copy()
    if mask.any():
        m3 = np.repeat(mask[..., None], 3, axis=-1)
        out[m3] = alpha * heatf[m3] + (1.0 - alpha) * bgf[m3]

    return out.clip(0, 255).astype(np.uint8)

def slugify(s: str) -> str:
    import re as _re
    return _re.sub(r"[^a-z0-9]+", "_", s.strip().lower())

# ----------------------------- OpenAI-CLIP text features -----------------------------

@torch.no_grad()
def clip_text_embeddings(model, texts: List[str], device: torch.device):
    toks = clip.tokenize(texts).to(device)
    z = model.encode_text(toks)
    z = z / (z.norm(dim=-1, keepdim=True) + 1e-10)
    return z.float()

# ----------------------------- main -----------------------------

@torch.no_grad()
def main(args):
    image_path = os.path.abspath(args.image_path)
    scene_root, _, cam_id, stem = split_scene_cam_stem(image_path)

    # scan NPZs
    scales = infer_scale_files(image_path)
    if not scales:
        raise FileNotFoundError("No clip_pyramid scale files found for this image.")

    # original RGB (for background)
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        rgb_np = np.array(im)

    # device + OpenAI CLIP
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    model, preprocess = clip.load(args.clip_model, device=device)
    model.eval()

    # texts
    texts: List[str] = []
    texts.extend(args.text or [])
    if args.text_file:
        with open(args.text_file, "r") as f:
            for line in f:
                t = line.strip()
                if t:
                    texts.append(t)
    if not texts:
        raise ValueError("Provide at least one --text or a --text-file.")

    # canonical prompts for relevancy
    canonicals = ["object", "things", "stuff", "texture"]
    Zc = clip_text_embeddings(model, canonicals, device=device)     # (C,D)

    out_base = os.path.join(scene_root, "vis", "clip_rel")  # changed default dir
    faint_bg = make_faint_background(rgb_np, strength=args.bg_strength)

    for i, npz_path in scales:
        tokens_np, boxes_np, meta = load_patch_npz(npz_path)
        H, W, win = int(meta["H"]), int(meta["W"]), int(meta["win"])
        dense = tokens_to_dense(tokens_np, boxes_np, H, W, win, device)  # (H,W,D), L2 per pixel
        Hm, Wm, D = dense.shape
        dense_flat = dense.reshape(-1, D)  # (H*W, D)

        out_dir = os.path.join(out_base, f"scale_{i}", cam_id)
        os.makedirs(out_dir, exist_ok=True)

        for text in texts:
            # Query pooled text embedding
            Zq = clip_text_embeddings(model, [text], device=device)   # (1,D)
            # logits per pixel for [query] + canonicals
            lq = dense_flat @ Zq.t()                                  # (N,1)
            lc = dense_flat @ Zc.t()                                  # (N,C)
            logits = torch.cat([lq, lc], dim=1) / max(1e-6, float(args.temperature))
            p = F.softmax(logits, dim=1)[:, 0]                        # relevance probability ∈ [0,1]
            m = p.view(Hm, Wm).detach().cpu().numpy()

            # Directly visualize probability map (optionally thresholded + overlay)
            if args.normalize_percentile:
                # optional—NOT required (prob already in [0,1])
                m01 = percentile_normalize(m, args.vmin_pct, args.vmax_pct)
            else:
                m01 = np.clip(m, 0.0, 1.0)

            vis = overlay_heatmap_thresholded(
                faint_bg, m01,
                colormap=args.colormap,
                alpha=args.alpha,
                threshold=args.threshold
            )
            Image.fromarray(vis).save(os.path.join(out_dir, f"{stem}__{slugify(text)}.png"))

        print(f"[OK] scale_{i}: wrote relevancy maps for {len(texts)} text(s) → {out_dir}")

    print("[DONE] CLIP relevancy visualizations written.")

# ----------------------------- CLI -----------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Visualize CLIP relevancy with canonical prompts.")
    ap.add_argument("--image-path", required=True, help=".../scene_xxx/images/<cam>/<frame>.png")
    ap.add_argument("--clip-model", default="ViT-L/14")

    # Text
    ap.add_argument("--text", action="append", help="Can repeat, e.g., --text 'robot' --text 'red cube'")
    ap.add_argument("--text-file", default=None, help="One prompt per line")
    ap.add_argument("--normalize-percentile", action="store_true", help="Optionally apply percentile normalization before overlay.")
    ap.add_argument("--vmin-pct", type=float, default=1.0)
    ap.add_argument("--vmax-pct", type=float, default=99.0)

    # Temperature for relevancy softmax
    ap.add_argument("--temperature", type=float, default=0.01)

    # Overlay
    ap.add_argument("--colormap", default="turbo", choices=["turbo", "jet", "grayscale"])
    ap.add_argument("--threshold", type=float, default=0.45, help="Only show coloring where normalized score >= threshold (0..1).")
    ap.add_argument("--bg-strength", type=float, default=0.5, help="0..1; 0=white bg, 1=original RGB")
    ap.add_argument("--alpha", type=float, default=0.75, help="heatmap opacity on masked regions")

    # Device
    ap.add_argument("--device", default="cuda")

    args = ap.parse_args()
    main(args)
