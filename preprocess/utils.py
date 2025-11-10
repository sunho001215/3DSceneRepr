import os
import json
import cv2
import numpy as np
from typing  import Tuple, Any, Dict, List
from pathlib import Path

def grid_resize(feat: np.ndarray, out_hw: Tuple[int, int]) -> np.ndarray:
    """
    Resize a feature grid [H, W, C] to out size using bilinear on each channel.
    """
    H, W, C = feat.shape
    out = np.zeros((*out_hw, C), dtype=feat.dtype)
    for c in range(C):
        out[..., c] = cv2.resize(feat[..., c], (out_hw[1], out_hw[0]), interpolation=cv2.INTER_LINEAR)
    return out

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def load_manifest(root_dir: str, manifest_name: str) -> Dict[str, Any]:
    mpath = os.path.join(root_dir, manifest_name)
    if not os.path.exists(mpath):
        raise FileNotFoundError(f"Manifest not found: {mpath}")
    with open(mpath, "r") as f:
        return json.load(f)

def list_frames(scene_entry: Dict[str, Any]) -> List[Tuple[str, str, int]]:
    """
    Returns a list of (rel_cam_dir, frame_stem, t_index) for that scene.
    We treat sequential index as the time id.
    """
    frames: List[Tuple[str, str, int]] = []
    start = int(scene_entry["frame_index"]["start"])
    count = int(scene_entry["frame_index"]["count"])
    step = int(scene_entry["frame_index"]["step"]) or 1
    for cam_id, cam_info in scene_entry["cameras"].items():
        fmt = cam_info["path_format"] # e.g. "cam00/{:06d}.png"
        t = 0
        for idx in range(start, start + count, step):
            frames.append((cam_id, fmt.format(idx), t))
            t += 1
    return frames

def frame_iter(scene_entry: Dict[str, Any], dataset_root: str):
    """
    Yields (scene_root, cam_id, frame_abspath, frame_stem) for each frame listed in dataset.json
    """
    scene_name = scene_entry["name"]
    scene_root = os.path.join(dataset_root, scene_name)

    # scene_entry["images_root"] is like "scene_000/images" (or "images")
    if scene_entry["images_root"].startswith(scene_name + "/"):
        images_root = os.path.join(scene_root, scene_entry["images_root"].split("/", 1)[1])
    else:
        images_root = os.path.join(scene_root, scene_entry["images_root"])

    start  = scene_entry["frame_index"]["start"]
    count  = scene_entry["frame_index"]["count"]
    step   = scene_entry["frame_index"]["step"]

    for cam_id, cam_info in scene_entry["cameras"].items():
        fmt = cam_info["path_format"]   # e.g., "cam00/{:06d}.png"
        for idx in range(start, start + count, step):
            rel_path = fmt.format(idx)  # camXX/000001.png
            yield scene_root, cam_id, os.path.join(images_root, rel_path), f"{idx:06d}"

def infer_scene_paths(root: Path, scene_name: str) -> Dict[str, Path]:
    """
    Return important subroots for this scene: images/, features/dino/, features/clip_pyramid/scale_x/.
    """
    scene_root = root / scene_name
    d = {
        "scene_root": scene_root,
        "images": scene_root / "images",
        "dino": scene_root / "features" / "dino",
        "clip_pyramid": scene_root / "features" / "clip_pyramid",
    }
    return d

def clip_scales_for_frame(scene_paths: Dict[str, Path], cam_id: str, stem: str) -> List[Tuple[int, Path]]:
    """
    Find all pyramid scales for this frame.
    Returns sorted list [(scale_idx:int, npz_path:Path), ...]
    """
    base = scene_paths["clip_pyramid"]
    if not base.is_dir():
        return []
    out: List[Tuple[int, Path]] = []
    for scale_dir in base.iterdir():
        if not scale_dir.is_dir():
            continue
        if not scale_dir.name.startswith("scale_"):
            continue
        try:
            s_idx = int(scale_dir.name.split("_")[-1])
        except ValueError:
            continue
        npz_path = scale_dir / cam_id / f"{stem}.npz"
        if npz_path.exists():
            out.append((s_idx, npz_path))
    out.sort(key=lambda x: x[0])
    return out

def clip_npz_paths_for_frame(scene_paths: Dict[str, Path], cam_id: str, stem: str) -> List[Tuple[int, Path]]:
    """
    Scan scene_root/features/clip_pyramid/scale_*/<cam_id>/<stem>.npz
    Return sorted list [(scale_idx, npz_path), ...]
    """
    base = scene_paths["clip_pyramid"]
    out: List[Tuple[int, Path]] = []
    if base.is_dir():
        for scale_dir in base.iterdir():
            if not scale_dir.is_dir():
                continue
            if not scale_dir.name.startswith("scale_"):
                continue
            try:
                s_idx = int(scale_dir.name.split("_")[-1])
            except ValueError:
                continue
            npz_path = scale_dir / cam_id / f"{stem}.npz"
            if npz_path.exists():
                out.append((s_idx, npz_path))
    out.sort(key=lambda x: x[0])
    return out

def read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)
    
def load_cameras_db(root: Path, cameras_name: str = "cameras.json") -> Dict[str, Any]:
    """
    cameras.json format (per your example):
    {
      "version": 1,
      "root": "data",
      "cameras": {
        "cam00": {
            "fx": ...,
            "fy": ...,
            "cx": ...,
            "cy": ...,
            "c2w": [[...4], [...4], [...4], [...4]]
        },
        "cam01": { ... },
        ...
      }
    }
    """
    cams_json = read_json(root / cameras_name)
    # we only really care about cams_json["cameras"][cam_id]
    return cams_json["cameras"]