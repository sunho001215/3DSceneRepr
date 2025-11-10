import os
import math
from typing import Tuple, Optional, List, Dict
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def square_side(n: int) -> int:
    """Small helper to pack N vectors into an s×s image."""
    return int(math.ceil(math.sqrt(max(1, int(n)))))


def pack_rgb_to_square(rgb: torch.Tensor) -> np.ndarray:
    """
    rgb: (N,3) in [0,1]
    Returns uint8 HxWx3 (square mosaic)
    """
    n = rgb.shape[0]
    s = square_side(n)
    canvas = torch.zeros((s * s, 3), dtype=rgb.dtype, device=rgb.device)
    canvas[:n] = rgb.clamp(0, 1)
    canvas = canvas.view(s, s, 3).detach().cpu().numpy()
    return (canvas * 255.0 + 0.5).astype(np.uint8)


def pca_3(x: torch.Tensor) -> torch.Tensor:
    """
    PCA to 3 dims via SVD. x: (N,C) float32.
    Returns (N,3) float32 (no whitening).
    """
    x = x.float()
    mu = x.mean(dim=0, keepdim=True)
    x0 = x - mu
    # economy SVD
    U, S, Vt = torch.linalg.svd(x0, full_matrices=False)
    V3 = Vt[:3, :]                # (3,C)
    return x0 @ V3.T              # (N,3)


def colorize_pca_pair(
    pred: torch.Tensor,       # (N,C)
    target: torch.Tensor,     # (N,C)
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute a **shared** PCA basis on [pred; target] and colorize both consistently.
    Returns two uint8 square mosaics (HxWx3).
    """
    have_target = target is not None
    if have_target:
        cat = torch.cat([pred, target], dim=0)
    else:
        cat = pred
    proj = pca_3(cat)                     # (N_all,3)
    proj_pred = proj[:pred.shape[0]]
    if have_target:
        proj_tgt = proj[pred.shape[0]:]
    # joint min/max over concatenated projections to keep colormap identical
    mn = proj.min(dim=0, keepdim=True).values
    mx = proj.max(dim=0, keepdim=True).values
    denom = (mx - mn).clamp_min(1e-6)
    pred_01 = ((proj_pred - mn) / denom).clamp(0, 1)
    pred_rgb = pack_rgb_to_square(pred_01)
    tgt_rgb = None
    if have_target:
        tgt_01 = ((proj_tgt - mn) / denom).clamp(0, 1)
        tgt_rgb = pack_rgb_to_square(tgt_01)
    return pred_rgb, tgt_rgb


def turbo_colormap(x01: np.ndarray) -> np.ndarray:
    """
    x01: 2D array in [0,1]
    Returns uint8 HxWx3 turbo colormap.
    """
    # Polynomial approximation from Google Turbo
    x = np.clip(x01, 0.0, 1.0)
    c = np.array([
        [0.13572138, 4.61539260, -42.66032258, 132.13108234, -152.94239396, 59.28637943],
        [0.09140261, 2.19418839,   4.84296658, -14.18503333,   4.27729857,  2.82956604],
        [0.10667330,11.60249327, -41.70399613,  65.23421880, -50.28170630, 15.16720570],
    ], dtype=np.float32)
    p = np.stack([np.ones_like(x), x, x**2, x**3, x**4, x**5], axis=-1)
    rgb = np.clip(p @ c.T, 0.0, 1.0)
    return (rgb * 255.0 + 0.5).astype(np.uint8)


@torch.no_grad()
def clip_text_embeddings(
    texts: List[str],
    device: torch.device,
):
    """
    Encode CLIP text prompts and L2-normalize. Returns (T, D) tensor.
    """
    import clip as openai_clip  # OpenAI CLIP
    model, _pre = openai_clip.load("ViT-L/14", device=str(device))
    model.eval()
    toks = openai_clip.tokenize(texts).to(device)
    z = model.encode_text(toks)
    z = z / (z.norm(dim=-1, keepdim=True) + 1e-10)
    return z.float()


def relevancy_scores(
    clip_pred: torch.Tensor,        # (N, D) L2-normalized
    query_texts: List[str],
    device: torch.device,
    canonicals: List[str] = ("object", "things", "stuff", "texture"),
    temperature: float = 0.01,
) -> Dict[str, np.ndarray]:
    """
    Compute relevancy score per sample for each query text:
      prob(query) from softmax over [query] + canonical prompts, using cosine logits / temperature.
    Returns dict: {text -> (S,S) float32 in [0,1] as numpy}
    """
    # Encode text once
    with torch.no_grad():
        Zq = clip_text_embeddings(query_texts, device=device)   # (T,D)
        Zc = clip_text_embeddings(list(canonicals), device=device)  # (C,D)
    # logits: (N,T) and (N,C)
    lq = clip_pred @ Zq.t()                  # (N,T)
    lc = clip_pred @ Zc.t()                  # (N,C)
    # For each query independently, softmax over [lq[:,i], lc]
    N = clip_pred.shape[0]
    out: Dict[str, np.ndarray] = {}
    s = square_side(N)
    for i, q in enumerate(query_texts):
        logits = torch.cat([lq[:, i:i+1], lc], dim=1) / max(1e-6, float(temperature))  # (N, 1+C)
        p = F.softmax(logits, dim=1)[:, 0]                                             # (N,)
        m = torch.zeros((s * s,), dtype=torch.float32, device=clip_pred.device)
        m[:N] = p
        m = m.view(s, s).detach().cpu().numpy()
        out[q] = m
    return out


def save_image(path: str, img_uint8: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    import imageio.v2 as iio
    iio.imwrite(path, img_uint8)


def save_gray_heatmap(path: str, m01: np.ndarray) -> None:
    save_image(path, turbo_colormap(m01))


def to_u8_img(rgb01: np.ndarray) -> np.ndarray:
    """
    Convert float [0,1] HxWx3 to uint8.
    """
    x = np.clip(rgb01, 0.0, 1.0)
    return (x * 255.0 + 0.5).astype(np.uint8)


@torch.inference_mode()
def _pca_first3_cpu(X: torch.Tensor) -> torch.Tensor:
    """
    PCA → 3 comps on CPU using SVD. X: (N,C) float32.
    Returns (N,3). Handles N<3 by padding safely.
    """
    X = X.float()
    if X.numel() == 0:
        return torch.zeros((0, 3), dtype=torch.float32)
    mu = X.mean(dim=0, keepdim=True)
    X0 = X - mu
    # economy SVD
    U, S, Vt = torch.linalg.svd(X0, full_matrices=False)
    k = min(3, Vt.shape[0])
    V3 = Vt[:k, :]                          # (k,C)
    proj = X0 @ V3.T                        # (N,k)
    if k < 3:                               # pad if rank<3
        proj = torch.nn.functional.pad(proj, (0, 3 - k), value=0.0)
    return proj


@torch.inference_mode()
def colorize_pca_pair_full(
    pred: torch.Tensor,                 # (N, C)
    target: torch.Tensor | None,        # (N, C) or None
    H: int, W: int
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Full-res PCA colorization on CPU with a **shared** basis (pred & target).
    Always returns (pred_u8, tgt_u8_or_None).
    """
    # Move to CPU, standardize dtypes
    pred = pred.detach().to("cpu", dtype=torch.float32)
    have_t = target is not None
    if have_t:
        target = target.detach().to("cpu", dtype=torch.float32)

    # Sanity on pixel count; clamp if mismatched
    N = int(H) * int(W)
    if pred.shape[0] != N:
        n = min(N, pred.shape[0])
        pred = pred[:n]
        if have_t:
            target = target[:n] if target.shape[0] >= n else target
        H = int(np.floor(np.sqrt(n)))
        W = int(np.ceil(n / max(H, 1)))
        N = H * W
        pred = pred[:N]
        if have_t:
            target = target[:N] if target is not None else None

    # Compute shared PCA basis on concatenated data (or only pred)
    if have_t and target is not None:
        cat = torch.cat([pred, target], dim=0)        # (2N, C)
    else:
        cat = pred

    proj_all = _pca_first3_cpu(cat)                   # (N or 2N, 3)
    proj_pred = proj_all[:pred.shape[0]]
    proj_tgt  = proj_all[pred.shape[0]:] if have_t else None

    # Joint min/max for consistent colors
    mn = proj_all.min(dim=0, keepdim=True).values
    mx = proj_all.max(dim=0, keepdim=True).values
    denom = (mx - mn).clamp_min(1e-6)
    pred_01 = ((proj_pred - mn) / denom).clamp_(0, 1)
    pred_img = pred_01.view(H, W, 3).numpy()
    pred_u8 = (pred_img * 255.0 + 0.5).astype(np.uint8)

    tgt_u8 = None
    if have_t and proj_tgt is not None and proj_tgt.numel() > 0:
        tgt_01 = ((proj_tgt - mn) / denom).clamp_(0, 1)
        tgt_img = tgt_01.view(H, W, 3).numpy()
        tgt_u8 = (tgt_img * 255.0 + 0.5).astype(np.uint8)

    return pred_u8, tgt_u8


@torch.inference_mode()
def relevancy_scores_full(
    clip_pred: torch.Tensor,      # (N, D) from renderer
    H: int, W: int,
    query_texts: list[str],
    device: torch.device,
    temperature: float = 0.01,
    canonicals: list[str] = ("object", "things", "stuff", "texture"),
) -> dict[str, np.ndarray]:
    """
    Full-res CLIP relevancy on CPU. Returns {text: HxW float32}.
    """
    import clip as openai_clip

    # Pixel embeddings to CPU
    clip_pred = clip_pred.detach().to("cpu", dtype=torch.float32)
    N = clip_pred.shape[0]
    # Guard against mismatch
    if N != H * W:
        N = min(N, H * W)
        clip_pred = clip_pred[:N]
        H = int(np.floor(np.sqrt(N)))
        W = int(np.ceil(N / max(H, 1)))
        clip_pred = clip_pred[:H * W]

    # Build text embeddings on given device, then bring to CPU
    model, _pre = openai_clip.load("ViT-L/14", device=str(device))
    model.eval()
    toks_q = openai_clip.tokenize(query_texts).to(device)
    toks_c = openai_clip.tokenize(list(canonicals)).to(device)
    Zq = model.encode_text(toks_q); Zq = (Zq / (Zq.norm(dim=-1, keepdim=True) + 1e-10)).float().cpu()
    Zc = model.encode_text(toks_c); Zc = (Zc / (Zc.norm(dim=-1, keepdim=True) + 1e-10)).float().cpu()

    # CPU matmuls
    lq = clip_pred @ Zq.t()  # (N, T)
    lc = clip_pred @ Zc.t()  # (N, C)

    out: dict[str, np.ndarray] = {}
    for i, q in enumerate(query_texts):
        logits = torch.cat([lq[:, i:i+1], lc], dim=1) / max(1e-6, float(temperature))
        p = torch.softmax(logits, dim=1)[:, 0]   # (N,)
        m = p.view(H, W).cpu().numpy().astype(np.float32)
        out[q] = m
    return out


def as_int_scalar(x):
    """Return an int from tensor/list/tuple/python number."""
    import numpy as _np
    if isinstance(x, (int, float, _np.integer, _np.floating)):
        return int(x)
    if isinstance(x, torch.Tensor):
        # works for 0-d or 1-d (length-1) tensors
        return int(x.detach().cpu().flatten()[0].item())
    if isinstance(x, (list, tuple)):
        return as_int_scalar(x[0])
    raise TypeError(f"Cannot convert type {type(x)} to int")
