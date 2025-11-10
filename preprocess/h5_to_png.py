#!/usr/bin/env python3

import argparse
import os
from glob import glob
from typing import Dict, List, Tuple

import h5py
import numpy as np
import cv2
import json

# ----------------------------- helpers -----------------------------

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def list_h5_files(input_dir: str) -> List[str]:
    files = sorted(glob(os.path.join(input_dir, "episode_*.h5")))
    if not files:
        raise FileNotFoundError(f"No 'episode_*.h5' files found under: {input_dir}")
    return files

def discover_cameras(h5: h5py.File) -> Tuple[List[str], Dict[str, str]]:
    """
    Returns:
      camera_ids: display ids like ["cam00", "cam01", ..., "cam_09"]
      id_to_ds: mapping from camera_id -> dataset name in H5
    """
    # third-person cams: cam_0, cam_1, ...
    tp = sorted([k for k in h5.keys() if k.startswith("cam_") and k != "cam_ego"],
                key=lambda s: int(s.split("_")[1]))
    camera_ids: List[str] = []
    id_to_ds: Dict[str, str] = {}
    for i, ds in enumerate(tp):
        cid = f"cam{i:02d}"
        camera_ids.append(cid)
        id_to_ds[cid] = ds

    if not camera_ids:
        raise RuntimeError("No camera datasets found (expected cam_*).")

    # sanity-check shapes
    for cid in camera_ids:
        ds = h5[id_to_ds[cid]]
        if ds.ndim != 4 or ds.shape[-1] != 3:
            raise ValueError(f"Dataset '{id_to_ds[cid]}' has shape {ds.shape}; expected [T,H,W,3].")
    return camera_ids, id_to_ds

def downscale_half(img_rgb: np.ndarray) -> np.ndarray:
    """
    Downscale image to exactly half width and height using INTER_AREA.
    Expects uint8 RGB (H,W,3).
    """
    h, w = img_rgb.shape[:2]
    new_w = max(1, w // 2)
    new_h = max(1, h // 2)
    # OpenCV writes BGR; convert RGB->BGR, resize, then back to RGB (keeps code consistent).
    img_bgr = img_rgb[..., ::-1]
    resized_bgr = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    resized_rgb = resized_bgr[..., ::-1]
    return resized_rgb

def save_png(path: str, img_rgb: np.ndarray) -> None:
    if img_rgb.dtype != np.uint8:
        img_rgb = np.clip(img_rgb, 0, 255).astype(np.uint8)
    img_bgr = img_rgb[..., ::-1]
    cv2.imwrite(path, img_bgr)

# ----------------------------- conversion -----------------------------

def export_scene(h5_path: str, scene_idx: int, out_root: str) -> dict:
    """
    Export one .h5 file into one scene folder:
      scene_XXX/images/<camera_id>/<frame>.png
    Returns a dict with JSON manifest entry for the scene.
    """
    scene_name = f"scene_{scene_idx:03d}"
    scene_root = os.path.join(out_root, scene_name)
    images_root = os.path.join(scene_root, "images")
    ensure_dir(images_root)

    with h5py.File(h5_path, "r") as h5:
        camera_ids, id_to_ds = discover_cameras(h5)

        # Gather frame count (T) from first camera; discard t=0 => saved_count = T-1
        ref_ds = id_to_ds[camera_ids[0]]
        T = int(h5[ref_ds].shape[0])
        if T <= 1:
            print(f"[WARN] {os.path.basename(h5_path)} has T={T}. Skipping (nothing after discarding first).")
            return {
                "id": scene_idx,
                "name": scene_name,
                "images_root": f"{scene_name}/images",
                "frame_index": { "start": 1, "count": 0, "step": 1 },
                "cameras": {}
            }

        # Export images per camera; frame numbers start from 1 (since t=0 is dropped)
        saved_count = T - 1
        cameras_block: Dict[str, dict] = {}

        for c_display_id in camera_ids:
            ds = h5[id_to_ds[c_display_id]]
            # Compute downscaled size from a sample (t=1 exists since T>1)
            sample = ds[1]  # (H,W,3)
            sample_small = downscale_half(sample)
            H_small, W_small = int(sample_small.shape[0]), int(sample_small.shape[1])

            cam_dir = os.path.join(images_root, c_display_id)
            ensure_dir(cam_dir)

            frame_num = 1
            for t in range(1, T):  # discard t=0
                frame = ds[t]
                frame = downscale_half(frame)
                out_path = os.path.join(cam_dir, f"{frame_num:06d}.png")
                save_png(out_path, frame)
                frame_num += 1

            # Add compact camera entry (no per-frame listing)
            cameras_block[c_display_id] = {
                "size": [H_small, W_small],             # (H, W) after downscale
                "path_format": f"{c_display_id}/" + "{:06d}.png"
            }

        scene_entry = {
            "id": scene_idx,
            "name": scene_name,
            "images_root": f"{scene_name}/images",
            "frame_index": { "start": 1, "count": saved_count, "step": 1 },
            "cameras": cameras_block
        }
        print(f"[OK] {scene_name} from {os.path.basename(h5_path)}  | frames per camera: {saved_count}")
        return scene_entry

# ----------------------------- main -----------------------------

def main():
    ap = argparse.ArgumentParser(description="Convert .h5 episodes to per-scene images and a compact dataset.json manifest.")
    ap.add_argument("--input-dir", required=True, help="Directory containing episode_*.h5 files")
    ap.add_argument("--output-root", required=True, help="Output root directory")
    ap.add_argument("--start-scene-index", type=int, default=0, help="Starting scene number (default: 0)")
    ap.add_argument("--manifest-name", default="dataset.json", help="Manifest filename (default: dataset.json)")
    args = ap.parse_args()

    ensure_dir(args.output_root)
    h5_files = list_h5_files(args.input_dir)

    scenes = []
    scene_idx = int(args.start_scene_index)

    for h5_path in h5_files:
        entry = export_scene(h5_path, scene_idx, args.output_root)
        scenes.append(entry)
        scene_idx += 1

    manifest = {
        "version": 1,
        "root": os.path.basename(os.path.abspath(args.output_root)),
        "scenes": scenes
    }

    manifest_path = os.path.join(args.output_root, args.manifest_name)
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"[DONE] Wrote manifest with {len(scenes)} scene(s): {manifest_path}")

if __name__ == "__main__":
    main()
