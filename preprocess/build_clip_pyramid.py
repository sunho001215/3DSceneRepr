#!/usr/bin/env python3
"""
Build LERF-style CLIP pyramid (per-image, compressed files) — PATCH-LEVEL STORAGE (OpenAI CLIP, ClearCLIP-style).

For each image and each scale level, write:
  <scene>/features/clip_pyramid/scale_<i>/<cam>/<frame>.npz
    - 'tokens': (N, Ht, Wt, D) float16    # ClearCLIP-style patch features (last block attention output → ln_post → proj → L2)
    - 'boxes' : (N, 4) int32              # crop paste boxes in image pixels: [x0, y0, x1, y1]
    - 'meta'  : JSON string               # tiling + model metadata (tile_ratio, win, stride, Ht, Wt, H, W, ...)

Notes:
  • We follow the example behavior: grab the output of model.visual.transformer.resblocks[-1].attn (before residual),
    then apply model.visual.ln_post and model.visual.proj (if exists), L2-normalize per token, drop CLS, reshape to (Ht,Wt).
  • This matches the “patch_features” path in your example (used for CLEARCLIP similarity).
"""

import os
import json
import math
import argparse
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
import clip  # OpenAI CLIP repo

# ---- your helpers (from your project) ----
from preprocess.utils import ensure_dir, load_manifest, frame_iter

# ----------------------------- tiling schedule (LERF-style) -----------------------------

def linspace_fracs(min_frac: float, max_frac: float, levels: int) -> List[float]:
    if levels == 1:
        return [min_frac]
    return list(np.linspace(min_frac, max_frac, levels).astype(float))

def stride_scaler_for_ratio(tile_ratio: float, stride_scaler_target: float) -> float:
    lo_r, hi_r = 0.05, 0.15
    lo_s, hi_s = 1.0, stride_scaler_target
    if tile_ratio <= lo_r: return lo_s
    if tile_ratio >= hi_r: return hi_s
    a = (tile_ratio - lo_r) / (hi_r - lo_r)
    return (1 - a) * lo_s + a * hi_s

def centers_from_stride(H: int, W: int, win: int, stride: int) -> Tuple[np.ndarray, np.ndarray]:
    half = win // 2
    ys = list(range(half, H - half + 1, stride))
    xs = list(range(half, W - half + 1, stride))
    if ys and (H - half - ys[-1]) > 0: ys.append(H - half)
    if xs and (W - half - xs[-1]) > 0: xs.append(W - half)
    if not ys: ys = [H // 2]
    if not xs: xs = [W // 2]
    return np.array(ys, np.int32), np.array(xs, np.int32)

def crop_square(pil: Image.Image, cy: int, cx: int, win: int) -> Tuple[Image.Image, int, int, int, int]:
    W, H = pil.size
    half = win // 2
    left   = max(0, cx - half)
    upper  = max(0, cy - half)
    right  = min(W, cx + half)
    lower  = min(H, cy + half)
    crop = pil.crop((left, upper, right, lower))
    x0, y0, x1, y1 = left, upper, right, lower
    if (x1 - x0 != win) or (y1 - y0 != win):
        pad = Image.new("RGB", (win, win))
        pad.paste(crop, (0, 0))
        crop = pad
    return crop, x0, y0, x1, y1

# ----------------------------- OpenAI-CLIP loader -----------------------------

def load_openai_clip(model_name: str, device: torch.device):
    """
    Load OpenAI CLIP model + preprocess transform.
    Returns:
      model (on device, eval mode), preprocess (torchvision-like transform)
    """
    model, preprocess = clip.load(model_name, device=str(device))
    model.eval()
    return model, preprocess

# ----------------------------- patch tokens from last attn (ClearCLIP-style) -----------------------------

@torch.no_grad()
def encode_crops_tokens_clip_attn(
    model,
    preprocess,
    pil_crops: List[Image.Image],
    device: torch.device,
    amp: bool = True,
    batch_size: int = 64,
    l2norm: bool = True,
) -> Tuple[torch.Tensor, int, int, int]:
    """
    Extract patch features from the LAST visual block's attention output (before residual),
    but with ClearCLIP's q–q variant in that last block:
        - Q = W_q X + b_q
        - K = Q  (i.e., *not* W_k X)
        - V = W_v X + b_v
      attn = softmax(Q K^T / sqrt(d)) V
      out  = W_o attn

    Then: ln_post -> proj (if exists) -> L2 -> drop CLS -> reshape (Ht, Wt, D).

    Returns:
        tokens_hwD: (N, Ht, Wt, D) float32
        Ht, Wt:     token grid size
        D:          projected dim
    """
    vis = model.visual
    assert hasattr(vis, "transformer") and hasattr(vis, "ln_post"), "ViT-based OpenAI CLIP expected."
    blk = vis.transformer.resblocks[-1]

    # ---- Helper: detect token grid size from model input resolution & patch size if available
    input_res = getattr(vis, "input_resolution", getattr(vis, "image_size", 224))
    if isinstance(input_res, (tuple, list)):
        input_res = input_res[0]
    patch_size = getattr(vis, "patch_size", 16)
    Ht = Wt = int(round(input_res / patch_size))

    # ---- Wrap the last block's attention with q–q behavior
    orig_attn = blk.attn  # keep to restore later

    class QQAttention(torch.nn.Module):
        """
        A thin wrapper around the original attention module that:
          - reuses all learned projections/heads/out_proj from the original
          - computes K from Q (q–q)
          - returns the "pre-residual attention branch output" in the same layout the
            block expects (usually (L, B, C)).
        """
        def __init__(self, attn_mod: torch.nn.Module):
            super().__init__()
            self.attn = attn_mod
            # Try to introspect weights from torch.nn.MultiheadAttention-style
            self.embed_dim = getattr(attn_mod, "embed_dim", None)
            self.num_heads = getattr(attn_mod, "num_heads", None)
            self.out_proj  = getattr(attn_mod, "out_proj", None)

            # Weight/bias layouts (three possible layouts in the wild)
            self.has_inproj = hasattr(attn_mod, "in_proj_weight") and (attn_mod.in_proj_weight is not None)
            self.has_qkv_linear = all(hasattr(attn_mod, name) for name in ["q_proj_weight", "k_proj_weight", "v_proj_weight"])
            self.has_qkv_layers = all(hasattr(attn_mod, name) for name in ["q_proj", "k_proj", "v_proj"])

            if self.embed_dim is None:
                # Fallback: infer from an existing linear
                if self.has_inproj:
                    self.embed_dim = attn_mod.in_proj_weight.shape[1]
                elif self.has_qkv_linear:
                    self.embed_dim = attn_mod.q_proj_weight.shape[1]
                elif self.has_qkv_layers:
                    self.embed_dim = attn_mod.q_proj.in_features
                else:
                    raise RuntimeError("Cannot infer embed_dim for attention wrapper (unknown layout).")
            if self.num_heads is None:
                # Try common attributes
                self.num_heads = getattr(attn_mod, "num_heads", getattr(attn_mod, "num_head", None))
                if self.num_heads is None:
                    raise RuntimeError("Cannot infer num_heads for attention wrapper.")

            self.head_dim = self.embed_dim // self.num_heads
            assert self.head_dim * self.num_heads == self.embed_dim, "embed_dim must be divisible by num_heads."

        def _linear(self, x, W, b):
            # x: (..., C); W: (C_out, C); b: (C_out,)
            return torch.matmul(x, W.t()) + (b if b is not None else 0.0)

        def _qkv_from_x(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """
            Project x to q, k, v in a way compatible with the original module,
            but we will override K <- Q for q–q.
            x shape: (L, B, C) or (B, L, C)
            Returns q, k, v with same leading dims as x.
            """
            # Resolve projection weights depending on the layout
            if self.has_inproj:
                W = self.attn.in_proj_weight   # (3C, C)
                b = self.attn.in_proj_bias     # (3C,)
                q = self._linear(x, W[:self.embed_dim], b[:self.embed_dim])
                k_ = self._linear(x, W[self.embed_dim:2*self.embed_dim], b[self.embed_dim:2*self.embed_dim])
                v = self._linear(x, W[2*self.embed_dim:], b[2*self.embed_dim:])
            elif self.has_qkv_linear:
                q = self._linear(x, self.attn.q_proj_weight, getattr(self.attn, "in_proj_bias", None))
                # NOTE: we ignore k_proj_weight for q–q
                v = self._linear(x, self.attn.v_proj_weight, getattr(self.attn, "in_proj_bias", None))
            elif self.has_qkv_layers:
                q = self.attn.q_proj(x)
                # NOTE: we ignore k_proj(x) for q–q
                v = self.attn.v_proj(x)
            else:
                raise RuntimeError("Unknown attention projection layout; cannot compute qkv.")

            # q–q: set k = q (matching ClearCLIP's self–self (q–q))
            k = q
            return q, k, v

        def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
            """
            Accepts input in either (L,B,C) or (B,L,C) and returns in the same layout.
            """
            original_layout = "LBC" if x.dim() == 3 and x.shape[0] < x.shape[1] else "BLC"
            if original_layout == "BLC":
                # convert to (L,B,C)
                x = x.permute(1, 0, 2).contiguous()

            L, B, C = x.shape
            q, k, v = self._qkv_from_x(x)   # each (L,B,C)

            # reshape to (B, heads, L, head_dim)
            def split_heads(t):
                return t.view(L, B, self.num_heads, self.head_dim).permute(1, 2, 0, 3)

            q = split_heads(q)
            k = split_heads(k)
            v = split_heads(v)

            # scaled dot-product attention with q–q
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))   # (B,h,L,L)
            attn = attn_scores.softmax(dim=-1)
            y = torch.matmul(attn, v)                                                                # (B,h,L,d)

            # merge heads back -> (L,B,C)
            y = y.permute(2, 0, 1, 3).reshape(L, B, C)

            # output projection (reuse original)
            if self.out_proj is not None:
                y = self.out_proj(y)

            # return in original layout
            if original_layout == "BLC":
                y = y.permute(1, 0, 2).contiguous()
            return y

    # Patch
    qq_attn = QQAttention(orig_attn).to(device)
    blk.attn = qq_attn  # swap in

    outs: List[torch.Tensor] = []

    # We can capture the pre-residual attention output by hooking the patched module
    activation = {}
    def hook_store(_m, _inp, out):
        activation["attn_out"] = out  # shape either (L,B,C) or (B,L,C)
    h = blk.attn.register_forward_hook(hook_store)

    use_amp = (amp and device.type == "cuda")
    try:
        i = 0
        while i < len(pil_crops):
            batch = pil_crops[i:i + batch_size]
            i += batch_size

            imgs = torch.stack([preprocess(img.convert("RGB")) for img in batch], 0).to(device, non_blocking=True)

            activation.clear()
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                _ = model.encode_image(imgs)  # runs through patched last-block attention

            attn_out = activation.get("attn_out", None)
            if attn_out is None:
                # Fallback without AMP in case of oddities
                _ = model.encode_image(imgs.float())
                attn_out = activation.get("attn_out", None)
                if attn_out is None:
                    raise RuntimeError("q–q attention hook did not capture any output.")

            # Normalize layout to (B,L,C)
            if attn_out.dim() != 3:
                raise RuntimeError(f"Unexpected attn_out shape: {tuple(attn_out.shape)}")
            if attn_out.shape[0] in (imgs.shape[0],):   # maybe already (B,L,C)
                x_blc = attn_out
            elif attn_out.shape[1] == imgs.shape[0]:    # likely (L,B,C)
                x_blc = attn_out.permute(1, 0, 2).contiguous()
            else:
                # best effort
                x_blc = attn_out

            # ln_post -> proj (if any)
            x_blc = vis.ln_post(x_blc)
            if getattr(vis, "proj", None) is not None:
                x_blc = x_blc @ vis.proj  # (B, L, D)

            # L2 normalize per token (optional but typical for cosine)
            if l2norm:
                x_blc = F.normalize(x_blc, dim=-1)

            # drop CLS, reshape to grid
            x_blc = x_blc[:, 1:, :]                         # (B, T, D)
            B_, T, D = x_blc.shape
            # Try to infer Ht, Wt from T robustly (works for 224, 336, etc.)
            Ht_infer = int(round(math.sqrt(T)))
            if Ht_infer * Ht_infer != T:
                # fallback to precomputed Ht,Wt if present
                Ht_infer = Wt_infer = int(round(T ** 0.5))
                if Ht_infer * Wt_infer != T:
                    raise RuntimeError(f"Token grid mismatch: T={T} not a perfect square.")
            else:
                Wt_infer = Ht_infer

            x_hwD = x_blc.view(B_, Ht_infer, Wt_infer, D).float()
            outs.append(x_hwD)

            # small cleanup
            del imgs, x_blc, x_hwD, attn_out
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        # Always restore modules & hooks
        h.remove()
        blk.attn = orig_attn

    tokens_hwD = torch.cat(outs, dim=0)  # (N, Ht, Wt, D)
    return tokens_hwD, Ht_infer, Wt_infer, tokens_hwD.shape[-1]

# ----------------------------- per-image / per-level (PATCH STORAGE) -----------------------------

@torch.no_grad()
def build_patchlevel_for_level(
    pil: Image.Image,
    model,
    preprocess,
    device: torch.device,
    tile_ratio: float,
    overlap: float,
    stride_scaler: float,
    batch_size: int,
    amp: bool,
    save_dtype: torch.dtype = torch.float16,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    W, H = pil.size
    short = min(H, W)

    win = max(8, int(round(short * tile_ratio)))
    if win % 2 == 0:
        win += 1

    base_stride = max(1, int(round(win * (1.0 - overlap))))
    stride = max(1, int(round(base_stride * stride_scaler)))

    cy, cx = centers_from_stride(H, W, win, stride)

    crops: List[Image.Image] = []
    boxes: List[Tuple[int, int, int, int]] = []
    for yy in cy:
        for xx in cx:
            crop, x0, y0, x1, y1 = crop_square(pil, yy, xx, win)
            crops.append(crop)
            boxes.append((x0, y0, x1, y1))

    if len(crops) == 0:
        # use model.visual.proj/out dim if available
        D = getattr(getattr(model, "visual", object()), "proj", None)
        D = D.shape[1] if (hasattr(D, "shape")) else 512
        tokens_np = np.zeros((0, 1, 1, D), dtype=np.float16)
        boxes_np  = np.zeros((0, 4), dtype=np.int32)
        meta = {"tile_ratio": float(tile_ratio), "win": int(win), "stride": int(stride),
                "Ht": 0, "Wt": 0, "H": int(H), "W": int(W)}
        return tokens_np, boxes_np, meta

    tokens_hwD, Ht, Wt, proj_dim = encode_crops_tokens_clip_attn(
        model, preprocess, crops, device, amp=amp, batch_size=batch_size, l2norm=True
    )

    tokens_np = tokens_hwD.to(save_dtype).cpu().numpy()
    boxes_np  = np.asarray(boxes, dtype=np.int32)

    meta = {"tile_ratio": float(tile_ratio), "win": int(win), "stride": int(stride),
            "Ht": int(Ht), "Wt": int(Wt), "H": int(H), "W": int(W)}

    # free a bit
    del tokens_hwD
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return tokens_np, boxes_np, meta

# ----------------------------- main -----------------------------

@torch.no_grad()
def main(args):
    torch.backends.cudnn.benchmark = True
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    amp = args.amp and (device.type == "cuda")

    model, preprocess = load_openai_clip(args.clip_model, device=device)
    proj_dim = getattr(getattr(model, "visual", object()), "proj", None)
    proj_dim = proj_dim.shape[1] if (hasattr(proj_dim, "shape")) else 512
    print(f"[CLIP] {args.clip_model} | proj_dim={proj_dim} | device={device} | amp={amp}")

    manifest = load_manifest(args.root, args.manifest)
    scenes = manifest.get("scenes", [])
    if not scenes:
        raise ValueError("No scenes in manifest.")

    tile_ratios = linspace_fracs(args.tile_size_range[0], args.tile_size_range[1], args.tile_size_res)
    print(f"[Pyramid] tile_ratios={np.round(tile_ratios, 4).tolist()}  stride_scalar_target={args.stride_scaler}  overlap={args.overlap}")

    for scene in scenes:
        scene_name = scene["name"]
        print(f"\n[Scene] {scene_name}")
        scene_root = os.path.join(args.root, scene_name)

        for _, cam_id, img_path, stem in frame_iter(scene, args.root):
            if not os.path.exists(img_path):
                continue

            with Image.open(img_path) as im:
                im = im.convert("RGB")

                for li, tr in enumerate(tile_ratios):
                    ssc = stride_scaler_for_ratio(tr, args.stride_scaler)

                    tokens_np, boxes_np, meta = build_patchlevel_for_level(
                        im, model, preprocess, device,
                        tile_ratio=tr, overlap=args.overlap, stride_scaler=ssc,
                        batch_size=args.batch_size, amp=amp, save_dtype=torch.float16
                    )

                    out_dir = os.path.join(scene_root, "features", "clip_pyramid", f"scale_{li}", cam_id)
                    ensure_dir(out_dir)
                    out_path = os.path.join(out_dir, f"{stem}.npz")
                    if (not args.overwrite) and os.path.exists(out_path):
                        continue

                    np.savez_compressed(
                        out_path,
                        tokens=tokens_np,
                        boxes=boxes_np,
                        meta=json.dumps({
                            **meta,
                            "model_id": args.clip_model,       # e.g., "ViT-B/16"
                            "projection_dim": int(proj_dim),
                            "overlap": args.overlap,
                            "stride_scaler": ssc,
                        })
                    )
            print(f"  [ok] {os.path.basename(img_path)}")
    print("[DONE] Per-image CLIP PATCH pyramid written.")

# ----------------------------- CLI -----------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build LERF-style CLIP pyramid (OpenAI CLIP, last-attn patch features).")
    ap.add_argument("--root", required=True, help="Dataset root with dataset.json and scene_xxx folders")
    ap.add_argument("--manifest", default="dataset.json")

    # Model (OpenAI CLIP names, e.g., ViT-B/16, ViT-L/14, ViT-L/14@336px)
    ap.add_argument("--clip-model", default="ViT-L/14",
                    help="OpenAI CLIP model name (e.g., 'ViT-B/16', 'ViT-L/14', 'ViT-L/14@336px').")

    # LERF-style schedule
    ap.add_argument("--tile-size-range", nargs=2, type=float, default=[0.50, 1.00],
                    help="min & max crop size as fraction of min(H,W) (linear schedule)")
    ap.add_argument("--tile-size-res", type=int, default=6, help="number of evenly spaced tile ratios")
    ap.add_argument("--stride-scaler", type=float, default=0.5,
                    help="stride scaler target at ratio=0.15 (interp from 1.0 at 0.05)")
    ap.add_argument("--overlap", type=float, default=0.5, help="tile overlap in [0,1)")

    # Performance
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", action="store_true", help="use torch.cuda.amp")

    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    main(args)