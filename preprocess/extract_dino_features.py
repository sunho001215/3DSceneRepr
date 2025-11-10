#!/usr/bin/env python3
"""
Extract DINO ViT features using the ViTExtractor-style approach (hooks, selectable facet/layer/stride),
iterating scenes defined by dataset.json.

This version stores **patch-level** features only (H_tokens x W_tokens x C), along with metadata
so downstream code can upsample to the original image resolution on demand.

Output per scene:
  scene_xxx/
    features/
      dino/<camera_id>/<frame>.npz
        - feat: float16 array, shape [Ht, Wt, C]   (patch-grid feature; **NOT** resized to HxW)
        - image_size: int32 tuple [H_image, W_image]  (original image size in pixels)
        - patch_grid: int32 tuple [Ht, Wt]           (token grid size)
        - patch_size: int32 scalar p                 (ViT patch size)
        - stride: int32 tuple [sh, sw]               (embedding stride used to make the grid)
        - load_size: int32 scalar L                  (square resize used before ViT)
        - layer, facet, model_type: saved for provenance/debug

Example:
  python preprocess/extract_dino_features.py \
    --root /path/to/output_root \
    --manifest dataset.json \
    --model_type dino_vitb16 \
    --stride 4 \
    --layer 11 --facet key \
    --load_size 224 \
    --device cuda
"""

import os
import argparse
from typing import Any, Dict, List, Tuple

import math
import types
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F  # (still useful if you later add an option to upsample)
import torch.nn.modules.utils as nn_utils
import torchvision.transforms as T

from preprocess.utils import ensure_dir, load_manifest, frame_iter


class DINOExtractor:
    def __init__(
        self,
        model_type: str = "dino_vitb8",
        stride: int = 8,
        device: str = "cuda",
    ):
        # Initialize DINO model
        self.model_type = model_type
        self.device = device
        self.model = self.create_model(model_type)
        self.model = self.patch_vit_resolution(self.model, stride)
        self.model.eval().to(self.device)

        # Patch size (p) and internal stride (may be (sh, sw))
        self.p = self.model.patch_embed.patch_size
        # In some DINO repos this attribute is .proj.stride; in others it is set at .stride.
        # We read from the actual module to be robust.
        self.stride = getattr(self.model.patch_embed, "stride",
                              getattr(self.model.patch_embed, "proj").stride)

        # Normalization for DINO
        self.mean = (0.485, 0.456, 0.406)
        self.std = (0.229, 0.224, 0.225)

        # Hook state
        self._feats: List[torch.Tensor] = []
        self.hook_handlers = []

        # For reshaping tokens to grid
        self.load_size = None
        self.num_patches = None

    @staticmethod
    def create_model(model_type: str) -> nn.Module:
        # Pull the DINO ViT model from the official hub.
        return torch.hub.load("facebookresearch/dino:main", model_type)

    @staticmethod
    def _fix_pos_enc(patch_size: int, stride_hw: Tuple[int, int]):
        """
        Create an interpolate_pos_encoding method that adapts the learned positional embeddings
        to the current token grid implied by (patch_size, stride_hw) and input size.
        """
        def interpolate_pos_encoding(self, x: torch.Tensor, w: int, h: int) -> torch.Tensor:
            # x: [B, T, C] tokens incl. CLS; w,h: resized input spatial size
            npatch = x.shape[1] - 1                      # tokens excluding CLS
            N = self.pos_embed.shape[1] - 1              # pretrain tokens excluding CLS
            if npatch == N and w == h:
                return self.pos_embed

            class_pos_embed = self.pos_embed[:, 0]       # [C]
            patch_pos_embed = self.pos_embed[:, 1:]      # [N, C]
            dim = x.shape[-1]

            # Token grid expected for current input/stride
            w0 = 1 + (w - patch_size) // stride_hw[1]
            h0 = 1 + (h - patch_size) // stride_hw[0]
            assert (w0 * h0 == npatch), (
                f"pos-enc grid mismatch: {h0}x{w0}={h0*w0} vs tokens {npatch}"
            )

            w0, h0 = w0 + 0.1, h0 + 0.1  # avoid boundary artifacts

            # Interpolate pretrained square grid to (h0, w0)
            side = int(math.sqrt(N))
            patch_pos_embed = F.interpolate(
                patch_pos_embed.reshape(1, side, side, dim).permute(0, 3, 1, 2),
                scale_factor=(h0 / side, w0 / side),
                mode="bicubic", align_corners=False
            )
            patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
            return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1)
        return interpolate_pos_encoding

    @staticmethod
    def patch_vit_resolution(model: nn.Module, stride: int) -> nn.Module:
        """
        Change the patch-embedding stride to control token density. Smaller stride → denser grid.
        """
        patch_size = model.patch_embed.patch_size
        if stride == patch_size:
            return model  # no change (non-overlapping patches)

        stride_pair = nn_utils._pair(stride)
        assert all([(patch_size // s_) * s_ == patch_size for s_ in stride_pair]), \
            f"stride {stride_pair} should divide patch_size {patch_size}"

        # Some DINO repos store stride on model.patch_embed, others on model.patch_embed.proj.
        if hasattr(model.patch_embed, "proj"):
            model.patch_embed.proj.stride = stride_pair
        if hasattr(model.patch_embed, "stride"):
            model.patch_embed.stride = stride_pair

        # Patch positional encoding interpolation for new grid
        model.interpolate_pos_encoding = types.MethodType(
            DINOExtractor._fix_pos_enc(patch_size, stride_pair), model
        )
        return model

    def preprocess(self, pil_list: List[Image.Image], load_size: int = 500) -> torch.Tensor:
        """
        Preprocess a list of PIL images to a batch tensor for DINO ViT input.

        We:
          1) Resize shortest side to `load_size` (keeps aspect by torchvision's Resize(int)).
          2) Convert to tensor in [0,1].
          3) Normalize by ImageNet/DINO mean/std.
        Output: Tensor [B, C, H_load, W_load]
        """
        t = T.Compose([
            T.Resize(load_size, interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=self.mean, std=self.std),
        ])
        tensors = [t(pil) for pil in pil_list]
        return torch.stack(tensors, dim=0)

    def _get_hook(self, facet: str):
        """
        Create a forward hook function for a chosen facet:
          - 'token': block output tokens  [B, T, C]
          - 'attn' : attention maps       [B, h, T, T]
          - 'key'/'query'/'value': per-head q/k/v [B, h, T, d_h]
        """
        if facet in ["attn", "token"]:
            def _hook(model, input, output):
                self._feats.append(output)
            return _hook

        facet_idx = {"query": 0, "key": 1, "value": 2}.get(facet, None)
        if facet_idx is None:
            raise TypeError(f"{facet} is not supported facet.")

        def _inner_hook(module, input, output):
            # Input tokens to attention: [B, T, C]
            x = input[0]
            B, N, C = x.shape
            qkv = module.qkv(x).reshape(B, N, 3, module.num_heads, C // module.num_heads).permute(2, 0, 3, 1, 4)
            self._feats.append(qkv[facet_idx])  # [B, h, T, d_h]
        return _inner_hook

    def _register_hooks(self, layers: List[int], facet: str) -> None:
        """Attach hooks to the chosen transformer blocks."""
        for idx, block in enumerate(self.model.blocks):
            if idx in layers:
                if facet == "token":
                    self.hook_handlers.append(block.register_forward_hook(self._get_hook(facet)))
                elif facet == "attn":
                    self.hook_handlers.append(block.attn.attn_drop.register_forward_hook(self._get_hook(facet)))
                else:  # key/query/value
                    self.hook_handlers.append(block.attn.register_forward_hook(self._get_hook(facet)))

    def _unregister_hooks(self) -> None:
        """Remove all hooks (must do this to avoid memory leaks)."""
        for handle in self.hook_handlers:
            handle.remove()
        self.hook_handlers = []

    def _extract_features(self, batch: torch.Tensor, layers: List[int], facet: str) -> List[torch.Tensor]:
        """
        Run a forward pass and collect the selected intermediate tensors into self._feats.

        Also compute the token grid size (Ht, Wt) based on (H_load, W_load), patch size p and stride.
        """
        B, C, H, W = batch.shape
        self._feats = []
        self._register_hooks(layers, facet)
        _ = self.model(batch.to(self.device))
        self._unregister_hooks()
        self.load_size = (H, W)
        sh, sw = self.stride
        self.num_patches = (1 + (H - self.p) // sh, 1 + (W - self.p) // sw)
        return self._feats

    def extract_descriptors(
        self,
        batch: torch.Tensor,
        layer: int,
        facet: str = "key",
        include_cls: bool = False,
    ) -> torch.Tensor:
        """
        Return descriptors as [B, 1, T, D'] where T is token count (w/ or w/o CLS).
        - For 'key'/'query'/'value', we concat heads to make channel dim D' = h * d_h.
        - For 'token', D' = hidden size.
        """
        assert facet in ["key", "query", "value", "token", "attn"], f"facet {facet} not supported"
        feats = self._extract_features(batch, [layer], facet)
        x = torch.concat(feats)  # shape depends on facet

        if facet in ["key", "query", "value"]:
            # [B, h, T, d_h] → concat heads → [B, T, h*d_h]
            x = x.permute(0, 2, 1, 3).reshape(x.shape[0], x.shape[2], -1)

        # Drop CLS to keep only patch tokens
        if not include_cls:
            x = x[:, 1:, :]  # [B, T-1, D']

        return x.unsqueeze(1)  # [B, 1, T', D']


@torch.no_grad()
def main(args):
    torch.backends.cudnn.benchmark = True  # speedup for fixed-size inputs

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    extractor = DINOExtractor(args.model_type, args.stride, device=str(device))

    manifest = load_manifest(args.root, args.manifest)
    scenes = manifest.get("scenes", [])
    if not scenes:
        raise ValueError("No scenes in manifest")

    for scene in scenes:
        scene_name = scene["name"]
        print(f"\n[Scene] {scene_name}")
        scene_root = os.path.join(args.root, scene_name)
        out_root = os.path.join(scene_root, "features", "dino")

        # Gather (scene_root, cam_id, frame_path, stem, W_img, H_img) to process in batches
        entries: List[Tuple[str, str, str, str, int, int]] = []
        for _, cam_id, frame_path, stem in frame_iter(scene, args.root):
            if not os.path.exists(frame_path):
                continue
            with Image.open(frame_path) as im:
                im = im.convert("RGB")
                W_img, H_img = im.size
            entries.append((scene_root, cam_id, frame_path, stem, W_img, H_img))

        B = args.batch_size
        total = len(entries)
        i = 0
        num_written = 0

        while i < total:
            chunk = entries[i:i + B]
            i += B

            # Load PILs for the chunk
            pils = []
            for _, _, frame_path, _, _, _ in chunk:
                pil = Image.open(frame_path).convert("RGB")
                pils.append(pil)

            # Preprocess to ViT input resolution (keeps aspect, shortest side = load_size)
            batch = extractor.preprocess(pils, args.load_size).to(device, non_blocking=True)

            # Extract descriptors ONCE per batch
            desc = extractor.extract_descriptors(
                batch, layer=args.layer, facet=args.facet, include_cls=False
            )  # [B, 1, T', D']
            desc = desc.squeeze(1)  # [B, T', D']

            # Token grid size at this load size
            Ht, Wt = extractor.num_patches

            # Save one file per image — **patch-level only** + metadata
            for n, (scene_root_n, cam_id_n, _, stem_n, Wn, Hn) in enumerate(chunk):
                out_dir = os.path.join(out_root, cam_id_n)
                ensure_dir(out_dir)
                out_path = os.path.join(out_dir, f"{stem_n}.npz")
                if (not args.overwrite) and os.path.exists(out_path):
                    continue

                # Reshape token sequence to 2D patch grid: [T', D'] → [Ht, Wt, D']
                vec = desc[n]  # [T', D']
                grid_patch = vec.reshape(Ht, Wt, -1).contiguous()  # [Ht, Wt, C]
                grid_patch_np = grid_patch.cpu().numpy().astype(np.float16)
               
                # Store metadata so loaders can upsample later without recomputation
                meta = {
                    "image_size": np.array([Hn, Wn], dtype=np.int32),          # original image size
                    "patch_grid": np.array([Ht, Wt], dtype=np.int32),          # token grid size
                    "patch_size": np.int32(extractor.p),                        # ViT patch size (e.g., 8/16)
                    "stride":     np.array(list(extractor.stride), dtype=np.int32),  # (sh, sw)
                    "load_size":  np.int32(args.load_size),                     # ViT input resize (shortest side)
                    "layer":      np.int32(args.layer),
                    "facet":      np.bytes_(args.facet),
                    "model_type": np.bytes_(args.model_type),
                }

                # Save compressed NPZ (patch grid only)
                np.savez_compressed(
                    out_path,
                    feat=grid_patch_np,
                    **meta
                )
                num_written += 1

            # Close PIL handles
            for pil in pils:
                pil.close()

            print(f"  wrote {num_written}/{total}", end="\r")

        print(f"[OK] DINO features written (patch-level): {num_written}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Batched DINO ViT feature extraction (patch-level saving).")
    ap.add_argument("--root", required=True)
    ap.add_argument("--manifest", default="dataset.json")
    ap.add_argument("--model_type", default="dino_vitb8")
    ap.add_argument("--stride", type=int, default=8, help="<= patch size for denser token grid")
    ap.add_argument("--layer", type=int, default=11)
    ap.add_argument("--facet", type=str, default="key", choices=["key", "query", "value", "token"])
    ap.add_argument("--load_size", type=int, default=500, help="shortest side resize for ViT")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    main(args)
