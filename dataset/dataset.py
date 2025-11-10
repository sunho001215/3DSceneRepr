import os
import cv2
import json
import random

from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset
from preprocess.utils import (
    load_manifest,
    list_frames,
    infer_scene_paths,
    clip_npz_paths_for_frame
)
from dataset.utils import (
    l2_normalize_lastdim,
    resize_feat_grid_numpy,
    get_rays
)

class SceneDataset(Dataset):
    """
    Dataset for multi-scene, multi-view temporal data.

    It returns 3 images, and per-step sampled rays & targets from the supervision view (cam_j_t):
      - image_i_t   : RGB-only at time t   (torch.float32, (3,H,W) on device)
      - image_j_t   : RGB-only at time t   (torch.float32, (3,H,W) on device)
      - image_i_t1  : RGB-only at time t+1 (torch.float32, (3,H,W) on device)
      - rays_o      : (N,3) on device (from cam_j_t)
      - rays_d      : (N,3) on device (from cam_j_t)
      - rgb_target  : (N,3) on device (from cam_j_t)
      - dino_target : (N,Cdino) on device or None (from cam_j_t)
      - clip_target : (N,Cclip) on device or None (from cam_j_t)

    Dense DINO/CLIP are computed entirely in CPU, then we gather only the sampled pixels.
    """

    def __init__(self, cfg: Dict[str, Any], train: bool):
        super().__init__()

        # -------------------------- config & device --------------------------
        self.cfg = cfg
        self.root = Path(cfg["root"])
        self.manifest = load_manifest(cfg["root"], cfg.get("manifest", "dataset.json"))
        self.device = "cpu"

        self.clip_scale_index = int(cfg.get("clip_scale_index", 0))
        self.use_dino = bool(cfg.get("use_dino", True))
        self.use_clip = bool(cfg.get("use_clip", True))
        self.rays_per_step = int(cfg.get("rays_per_step", 4096))

        # ----------------------- load camera calibration ---------------------
        cams_json_path = self.root / cfg.get("cameras_json", "cameras.json")
        with open(cams_json_path, "r") as f:
            self.cam_params_all = json.load(f)["cameras"]  # {cam_id: {fx,fy,cx,cy,c2w}}

        # ---------------------- build per-frame metadata ---------------------
        self.entries: List[Dict[str, Any]] = []
        self.by_scene_time: Dict[int, Dict[int, List[int]]] = {}

        for s_idx, scene_entry in enumerate(self.manifest.get("scenes", [])):
            scene_name = scene_entry["name"]
            scene_paths = infer_scene_paths(self.root, scene_name)

            for cam_id, rel_png, t in list_frames(scene_entry):
                abs_png = scene_paths["images"] / rel_png
                if not abs_png.exists():
                    continue
                idx = len(self.entries)
                self.entries.append(
                    {
                        "scene_id": s_idx,
                        "scene_paths": scene_paths,
                        "time_id": t,
                        "cam_id": cam_id,
                        "rgb_path": abs_png,
                    }
                )
                self.by_scene_time.setdefault(s_idx, {}).setdefault(t, []).append(idx)

        # (scene_id, time_id) that also have t+1 for temporal pairing
        self.scene_time_keys: List[Tuple[int, int]] = []
        for s_id, times in self.by_scene_time.items():
            for t_id in times.keys():
                if (t_id + 1) in times:
                    self.scene_time_keys.append((s_id, t_id))

        if train:
            random.shuffle(self.scene_time_keys)

    # ------------------------------ magic methods ------------------------------
    def __len__(self) -> int:
        return len(self.scene_time_keys)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Returns a single training sample as described in the class docstring.
        All per-pixel features (DINO/CLIP) are processed on CPU with NumPy and only
        the sampled targets are moved to device.
        """
        scene_id, t = self.scene_time_keys[idx]

        # Choose two views at time t (or duplicate if only one)
        idxs_t = self.by_scene_time[scene_id][t]
        if len(idxs_t) < 2:
            cam_i_idx = random.choice(idxs_t)
            cam_j_idx = cam_i_idx
        else:
            cam_i_idx, cam_j_idx = random.sample(idxs_t, 2)

        entry_i_t = self.entries[cam_i_idx]
        entry_j_t = self.entries[cam_j_idx]

        # Try to get same cam_i at t+1; else duplicate cam_i_t
        entry_i_t1 = None
        t1 = t + 1
        if t1 in self.by_scene_time[scene_id]:
            for idx_next in self.by_scene_time[scene_id][t1]:
                cand = self.entries[idx_next]
                if cand["cam_id"] == entry_i_t["cam_id"]:
                    entry_i_t1 = cand
                    break
        if entry_i_t1 is None:
            entry_i_t1 = entry_i_t

        # Load three images (RGB only; small and cheap)
        image_i_t  = self._load_rgb_as_tensor(entry_i_t["rgb_path"])
        image_j_t  = self._load_rgb_as_tensor(entry_j_t["rgb_path"])
        image_i_t1 = self._load_rgb_as_tensor(entry_i_t1["rgb_path"])

        # Read RGB NumPy for supervision view (cam_j_t)
        rgb_np = self._load_rgb_numpy(entry_j_t["rgb_path"])  # (H,W,3) uint8

        # Build rays (NumPy) for the supervision view (cam_j_t)
        H, W = rgb_np.shape[0], rgb_np.shape[1]
        cam_j = self.cam_params_all[entry_j_t["cam_id"]]
        fx, fy, cx, cy = float(cam_j["fx"]), float(cam_j["fy"]), float(cam_j["cx"]), float(cam_j["cy"])
        c2w = np.array(cam_j["c2w"], dtype=np.float32)
        rays_o_full, rays_d_full = get_rays(H, W, fx, fy, cx, cy, c2w)  # (H,W,3) each

        # Sample random pixels for this step
        n = min(self.rays_per_step, H * W)
        ys = np.random.randint(0, H, size=(n,), dtype=np.int32)
        xs = np.random.randint(0, W, size=(n,), dtype=np.int32)

        # RGB target
        rgb_target = rgb_np[ys, xs, :].astype(np.float32) / 255.0  # (n,3)

        # DINO & CLIP targets (computed entirely in NumPy)
        dino_target = None
        clip_target = None

        if self.use_dino:
            dino_dense = self._build_dino_dense_numpy(
                dino_npz_path=entry_j_t["scene_paths"]["dino"] / entry_j_t["cam_id"] / f"{entry_j_t['rgb_path'].stem}.npz",
                out_hw=(H, W),
            )  # (H,W,C_dino) float32
            if dino_dense is not None:
                dino_target = dino_dense[ys, xs, :]  # (n,Cdino)
                # free dense to keep memory low
                del dino_dense

        if self.use_clip:
            clip_dense = self._build_clip_dense_at_scale_numpy(
                scene_paths=entry_j_t["scene_paths"],
                cam_id=entry_j_t["cam_id"],
                stem=entry_j_t["rgb_path"].stem,
                out_hw=(H, W),
                scale_index=self.clip_scale_index,
            )  # (H,W,Cclip) float32 or None
            if clip_dense is not None:
                clip_target = clip_dense[ys, xs, :]  # (n,Cclip)
                del clip_dense

        # Pack sampled rays (NumPy -> torch)
        rays_o = rays_o_full[ys, xs, :]  # (n,3)
        rays_d = rays_d_full[ys, xs, :]  # (n,3)

        # ------------------------------ to device ------------------------------
        # images already on device
        rays_o_t = torch.from_numpy(rays_o).to(self.device)
        rays_d_t = torch.from_numpy(rays_d).to(self.device)
        rgb_t    = torch.from_numpy(rgb_target).to(self.device)
        dino_t   = torch.from_numpy(dino_target).to(self.device) if dino_target is not None else None
        clip_t   = torch.from_numpy(clip_target).to(self.device) if clip_target is not None else None

        return {
            "image_i_t":  image_i_t,   # (3,H,W) float32 on device
            "image_j_t":  image_j_t,   # (3,H,W) float32 on device
            "image_i_t1": image_i_t1,  # (3,H,W) float32 on device
            "rays_o":     rays_o_t,    # (n,3) float32 on device
            "rays_d":     rays_d_t,    # (n,3) float32 on device
            "rgb_target": rgb_t,       # (n,3) float32 on device
            "dino_target": dino_t,     # (n,Cdino) float32 on device or None
            "clip_target": clip_t,     # (n,Cclip) float32 on device or None
        }

    # ------------------------------- I/O helpers -------------------------------
    def _load_rgb_numpy(self, path: Path) -> np.ndarray:
        """
        Read an RGB image as HxWx3 uint8 NumPy (PIL→NumPy).
        """
        with Image.open(path) as im:
            im = im.convert("RGB")
            arr = np.asarray(im, dtype=np.uint8)
        
        return arr

    def _load_rgb_as_tensor(self, path: Path) -> torch.Tensor:
        """
        Read an RGB image → resize → normalize → return (3,H,W) float32 tensor
        """
        # Load image as NumPy
        with Image.open(path) as im:
            im = im.convert("RGB")
            arr = np.asarray(im, dtype=np.uint8)  # (H,W,3)

        H0, W0 = int(arr.shape[0]), int(arr.shape[1])

        # Determine target size
        target_hw = self.cfg.get("resize_hw", None)
        Ht, Wt = int(target_hw[0]), int(target_hw[1])

        # Resize if needed (per-channel bilinear)
        if (Ht != H0) or (Wt != W0):
            # ITERN_AREA for downscale, INTER_LINEAR for upscale
            interp = cv2.INTER_AREA if (Ht < H0 or Wt < W0) else cv2.INTER_LINEAR
            arr = cv2.resize(arr, (Wt, Ht), interpolation=interp)  # still RGB uint8

        # To float tensor in [0,1]
        t = torch.from_numpy(arr).permute(2, 0, 1).contiguous().float() / 255.0  # (3,H,W)

        # Normalize (ImageNet by default) 
        if bool(self.cfg.get("normalize", True)):
            mean = torch.tensor(self.cfg.get("norm_mean"), dtype=torch.float32).view(3, 1, 1)
            std  = torch.tensor(self.cfg.get("norm_std"), dtype=torch.float32).view(3, 1, 1)
            t = (t - mean) / std

        return t.to(self.device)

    # ---------------------------- feature builders (NumPy) ----------------------------
    def _build_dino_dense_numpy(self, dino_npz_path: Path, out_hw: Tuple[int, int]) -> Optional[np.ndarray]:
        """
        Load a DINO npz and return per-pixel dense features as NumPy float32 (H,W,C).
        Handles both patch-grid [Ht,Wt,C] and already-dense [H,W,C] inputs.
        Uses OpenCV bilinear resize per channel. :contentReference[oaicite:4]{index=4}
        """
        if not dino_npz_path.exists():
            return None
        data = np.load(dino_npz_path)

        if "feat" not in data:
            return None

        feat = data["feat"].astype(np.float32)  # [Ht,Wt,C] or [H,W,C]
        if feat.ndim != 3:
            return None

        H, W = out_hw
        if feat.shape[0] == H and feat.shape[1] == W:
            dense = feat
        else:
            dense = resize_feat_grid_numpy(feat, out_hw=(H, W))  # (H,W,C)

        # Optional: per-pixel L2 (depends on your training; often good for cosine) 
        dense = l2_normalize_lastdim(dense)
        return dense

    def _build_clip_dense_at_scale_numpy(
        self,
        scene_paths: Dict[str, Path],
        cam_id: str,
        stem: str,
        out_hw: Tuple[int, int],
        scale_index: int,
    ) -> Optional[np.ndarray]:
        """
        Reconstruct **single-scale** CLIP dense map as NumPy float32 (H,W,C):
          - Find npz at features/clip_pyramid/scale_{scale_index}/{cam}/{stem}.npz
          - tokens: (N,Ht,Wt,D), boxes: (N,4) in pixel space
          - For each tile, bilinear-upsample its token grid to the *crop window* and paste/average.
        Finally per-pixel L2-normalize.  (Resize via cv2.INTER_LINEAR). :contentReference[oaicite:5]{index=5}
        """
        all_scales = clip_npz_paths_for_frame(scene_paths, cam_id, stem)  # [(si, Path), ...]
        selected_path = None
        for si, p in all_scales:
            if int(si) == int(scale_index):
                selected_path = p
                break
        if selected_path is None or (not selected_path.exists()):
            return None

        data = np.load(selected_path, allow_pickle=True)
        tokens = data["tokens"]  # (N,Ht,Wt,D)
        boxes  = data["boxes"]   # (N,4)
        if tokens.size == 0:
            return None

        tokens = tokens.astype(np.float32)
        N, Ht, Wt, D = tokens.shape
        H, W = out_hw

        feat_sum = np.zeros((H, W, D), dtype=np.float32)
        weight   = np.zeros((H, W, 1), dtype=np.float32)

        for n in range(N):
            x0, y0, x1, y1 = boxes[n].astype(int).tolist()

            # Clamp box to image just in case
            x0 = max(0, min(x0, W))
            x1 = max(0, min(x1, W))
            y0 = max(0, min(y0, H))
            y1 = max(0, min(y1, H))

            h_eff, w_eff = y1 - y0, x1 - x0
            if h_eff <= 0 or w_eff <= 0:
                continue

            # (Ht,Wt,D) -> per-channel resize to (h_eff,w_eff)
            up = resize_feat_grid_numpy(tokens[n], out_hw=(h_eff, w_eff))  # (h_eff,w_eff,D)

            # Protect against any residual rounding: crop to fit the target window
            hh = min(h_eff, up.shape[0])
            ww = min(w_eff, up.shape[1])
            if (hh != h_eff) or (ww != w_eff):
                # reduce paste window if resize overshot (should be rare)
                y1 = y0 + hh
                x1 = x0 + ww

            up = up[:hh, :ww, :]

            # Paste & accumulate
            feat_sum[y0:y1, x0:x1, :] += up
            weight[y0:y1, x0:x1, 0]  += 1.0

        # Average overlaps; zero where no tile wrote
        eps = 1e-6
        dense = feat_sum / np.maximum(weight, eps)
        dense[weight[..., 0] == 0] = 0.0

        # Per-pixel L2 for cosine alignment later
        dense = l2_normalize_lastdim(dense)
        return dense


class ValFullImageDataset(SceneDataset):
    """
    Validation dataset that returns FULL-IMAGE rays/targets for the supervision view (cam_j_t).

    For each (scene_id, t) that also has t+1 (to mirror training), we produce items for each
    available camera at time t as supervision view cam_j_t, and pick some cam_i_t (same t) as
    the query image for encoding z_state.

    Returned dict:
      - image_i_t:   (3,Hq,Wq) float32 (normalized)  -- query image at time t (any camera from t)
      - image_j_t:   (3,H,W)   float32 (normalized)  -- supervision view at time t (full image)
      - H, W:        ints
      - rays_o_full: (H*W, 3) float32
      - rays_d_full: (H*W, 3) float32
      - rgb_full:    (H*W, 3) float32 in [0,1]
      - dino_full:   (H*W, Cdino) float32 or None (L2-normalized per pixel)
      - clip_full:   (H*W, Cclip) float32 or None (L2-normalized per pixel)
      - meta:        dict with {'scene_id', 'time_id', 'cam_j', 'rgb_path'}
    """

    def __init__(self, cfg: Dict[str, Any], train: bool = False):
        super().__init__(cfg, train=False)  # build indices from base class
        # Build a per-frame-per-camera validation list
        self.val_items: List[Tuple[int, int, int]] = []  # (scene_id, t, entry_idx_for_cam_j)
        for (s_id, t_id) in self.scene_time_keys:
            for idx in self.by_scene_time[s_id][t_id]:
                self.val_items.append((s_id, t_id, idx))

    def __len__(self) -> int:
        return len(self.val_items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        scene_id, t, cam_j_idx = self.val_items[idx]
        entry_j_t = self.entries[cam_j_idx]

        # Pick a query view cam_i_t at same time (just use the first one)
        idxs_t = self.by_scene_time[scene_id][t]
        cam_i_idx = idxs_t[0]
        entry_i_t = self.entries[cam_i_idx]

        # Load query & supervision RGBs (tensors for encoder and for normalization parity)
        image_i_t = self._load_rgb_as_tensor(entry_i_t["rgb_path"])  # (3,Hq,Wq)
        image_j_t = self._load_rgb_as_tensor(entry_j_t["rgb_path"])  # (3,H,W) normalized for parity

        # Load full-resolution **uint8** supervision RGB (for targets & size)
        with Image.open(entry_j_t["rgb_path"]) as im:
            im = im.convert("RGB")
            rgb_np = np.asarray(im, dtype=np.uint8)  # (H,W,3)
        H, W = int(rgb_np.shape[0]), int(rgb_np.shape[1])

        # Camera & rays for supervision view
        cam_j = self.cam_params_all[entry_j_t["cam_id"]]
        fx, fy = float(cam_j["fx"]), float(cam_j["fy"])
        cx, cy = float(cam_j["cx"]), float(cam_j["cy"])
        c2w = np.array(cam_j["c2w"], dtype=np.float32)
        rays_o_full, rays_d_full = get_rays(H, W, fx, fy, cx, cy, c2w)  # (H,W,3) each
        rays_o_full = rays_o_full.reshape(-1, 3)
        rays_d_full = rays_d_full.reshape(-1, 3)

        # Targets (dense per-pixel features computed on CPU, then flattened)
        rgb_full = (rgb_np.reshape(-1, 3).astype(np.float32) / 255.0)  # (N,3)

        dino_full = None
        clip_full = None
        if self.use_dino:
            dino_dense = self._build_dino_dense_numpy(
                dino_npz_path=entry_j_t["scene_paths"]["dino"] / entry_j_t["cam_id"] / f"{entry_j_t['rgb_path'].stem}.npz",
                out_hw=(H, W),
            )  # (H,W,Cdino) float32
            if dino_dense is not None:
                dino_full = dino_dense.reshape(-1, dino_dense.shape[-1])  # (N,Cdino)

        if self.use_clip:
            clip_dense = self._build_clip_dense_at_scale_numpy(
                scene_paths=entry_j_t["scene_paths"],
                cam_id=entry_j_t["cam_id"],
                stem=entry_j_t["rgb_path"].stem,
                out_hw=(H, W),
                scale_index=self.clip_scale_index,
            )  # (H,W,Cclip) float32 or None
            if clip_dense is not None:
                clip_full = clip_dense.reshape(-1, clip_dense.shape[-1])  # (N,Cclip)

        # Pack to tensors (CPU tensors are fine; train loop moves to device)
        out: Dict[str, Any] = {
            "image_i_t": image_i_t,            # (3,Hq,Wq) float32 normalized
            "image_j_t": image_j_t,            # (3,H,W)   float32 normalized
            "H": H, "W": W,
            "rays_o_full": torch.from_numpy(rays_o_full),   # (N,3)
            "rays_d_full": torch.from_numpy(rays_d_full),   # (N,3)
            "rgb_full": torch.from_numpy(rgb_full),         # (N,3) in [0,1]
            "dino_full": torch.from_numpy(dino_full) if dino_full is not None else None,
            "clip_full": torch.from_numpy(clip_full) if clip_full is not None else None,
            "meta": {
                "scene_id": scene_id,
                "time_id": t,
                "cam_j": entry_j_t["cam_id"],
                "rgb_path": str(entry_j_t["rgb_path"]),
            }
        }
        return out