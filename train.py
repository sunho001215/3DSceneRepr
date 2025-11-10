import os
import argparse
from typing import Dict, Any, List, Tuple

import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Utils
from utils.train_utils import set_seed, load_cfg, ensure_dir, psnr_from_mse
from utils.valid_utils import (
    pack_rgb_to_square, colorize_pca_pair, save_image,
    relevancy_scores, save_gray_heatmap, as_int_scalar,
    colorize_pca_pair_full, relevancy_scores_full, to_u8_img
)

# Dataset
from dataset.dataset import SceneDataset, ValFullImageDataset

# Models
from models.encoders import ViTEncoder
from models.fields import RadianceField, FeatureField
from models.losses import infonce_loss, cosine_loss
from models.moco import MoCo, MoCoCfg

# Rendering & sampling
from render.sampling import sample_coarse, sample_fine
from render.volume import render_batch


# ----------------------------
# Collate: keeps tensors on device-friendly layout
# ----------------------------
def collate_cuda(batch):
    """
    Default collate works fine for dicts of tensors as long as shapes align.
    Everything in SceneDataset is already on CPU tensors; we just stack to create the mini-batch.
    (We move to `device` later in the training step with non_blocking=True.)
    """
    out = {}
    keys = batch[0].keys()
    for k in keys:
        vals = [b[k] for b in batch]
        if vals[0] is None:
            out[k] = None
            continue
        if isinstance(vals[0], torch.Tensor):
            out[k] = torch.stack(vals, dim=0)
        else:
            out[k] = vals
    return out


# ----------------------------
# Model factory
# ----------------------------
def make_models(cfg: Dict[str, Any], device: torch.device):
    """
    Build encoder, radiance field, feature field.
    Returns encoder, rf, ff, and the encoder projection dimension for MoCo construction.
    """
    # Encoder (ViT) → latent z_state
    enc_name = cfg.get("encoder_name", "vit_b_16")
    enc_pretrained = bool(cfg.get("encoder_pretrained", True))
    proj_dim = int(cfg.get("projection_dim", 512))
    encoder = ViTEncoder(model_name=enc_name, pretrained=enc_pretrained, projection_dim=proj_dim)

    # Radiance / Feature fields (conditioned by the encoder state)
    rf = RadianceField(
        W=int(cfg.get("rf_W", 8)),
        D=int(cfg.get("rf_D", 256)),
        skips=list(cfg.get("rf_skips", [4])),
        use_viewdirs=bool(cfg.get("rf_use_viewdirs", True)),
        cond_dim=proj_dim,
    )
    ff = FeatureField(
        W=int(cfg.get("ff_W", 8)),
        D=int(cfg.get("ff_D", 256)),
        skips=list(cfg.get("ff_skips", [4])),
        dino_dim=int(cfg.get("dino_dim", 768)),
        clip_dim=int(cfg.get("clip_dim", 768)),
        cond_dim=proj_dim,
    )

    encoder.to(device)
    rf.to(device)
    ff.to(device)
    return encoder, rf, ff, proj_dim

# ----------------------------
# Main step-based training loop with MoCo
# ----------------------------
def train_steps(
    loader: DataLoader,
    valid_loader: DataLoader,
    moco: MoCo,
    rf: RadianceField,
    ff: FeatureField,
    optimizer: optim.Optimizer,
    cfg: Dict[str, Any],
    device: torch.device,
    max_steps: int,
    eval_every: int,
    save_every: int,
    out_dir: str,
):
    """
    Train until `max_steps` updates are completed.

    Training:
      • MoCo contrastive objective on (image_i_t, image_j_t) + NeRF RGB/DINO/CLIP supervision.
    Validation (every `eval_every` steps):
      • Uses a batch from **valid_loader** (not train) and saves:
          - rgb_target / rgb_pred mosaics
          - DINO pred/target visualizations with a **shared PCA** color basis
          - CLIP relevancy heatmaps for each configured text in cfg['val_texts']
    Checkpointing:
      • Saves a checkpoint every `save_every` steps.
    """

    # ---------------------- Setup & config ----------------------
    encoder_q = moco.encoder_q
    encoder_q.train()
    rf.train()
    ff.train()

    # Sampling / renderer config
    z_near = float(cfg.get("z_near", 0.1))
    z_far = float(cfg.get("z_far", 5.0))
    N_coarse = int(cfg.get("N_coarse", 64))
    use_perturb = bool(cfg.get("jitter_samples", True))
    N_fine = int(cfg.get("N_fine", 64))

    # Loss weights
    w_rgb  = float(cfg.get("w_rgb", 1.0))
    w_dino = float(cfg.get("w_dino", 1.0))
    w_clip = float(cfg.get("w_clip", 1.0))
    w_nce  = float(cfg.get("w_nce", 0.1))
    nce_temperature = float(cfg.get("nce_temperature", 0.07))

    # Validation text & CLIP relevancy temperature
    val_texts: List[str] = list(cfg.get("val_texts", []))
    clip_rel_temp = float(cfg.get("clip_relevancy_temperature", 0.01))

    # Logging
    log_every = int(cfg.get("log_every", 100))
    running = {"loss": 0.0, "rgb": 0.0, "dino": 0.0, "clip": 0.0, "nce": 0.0, "psnr": 0.0}
    val_rays_per_step = int(cfg.get("val_rays_per_step", 4096))

    # Iterators over data loaders
    step = 0
    it_train = iter(loader)
    it_valid = iter(valid_loader)  # <- validation iterator

    # ---------------------- Main loop ----------------------
    while step < max_steps:
        # ------------------ Fetch a training batch ------------------
        try:
            batch = next(it_train)
        except StopIteration:
            it_train = iter(loader)
            batch = next(it_train)

        # ----- Move training batch to device -----
        img_i_t  = batch["image_i_t"].to(device, non_blocking=True)   # query image
        img_j_t  = batch["image_j_t"].to(device, non_blocking=True)   # key image
        img_i_t1 = batch["image_i_t1"].to(device, non_blocking=True)  # temporal neighbor

        rays_o = batch["rays_o"].to(device, non_blocking=True)        # (B, n, 3)
        rays_d = batch["rays_d"].to(device, non_blocking=True)        # (B, n, 3)
        rgb_t  = batch["rgb_target"].to(device, non_blocking=True)    # (B, n, 3)

        dino_t = batch["dino_target"]
        clip_t = batch["clip_target"]
        if dino_t is not None:
            dino_t = dino_t.to(device, non_blocking=True)
        if clip_t is not None:
            clip_t = clip_t.to(device, non_blocking=True)

        B, n_rays, _ = rays_o.shape

        # ------------------ MoCo (state-level contrast) ------------------
        # Produce z_i_t, z_j_t (normalized), and negatives from the queue.
        z_i_t, z_j_t, negs = moco.forward_for_moco(img_i_t, img_j_t)
        z_i_t1 = moco.encoder_k(img_i_t1)  # momentum encoder feature for temporal neighbor

        loss_nce = infonce_loss(
            query=z_i_t,
            positive_keys=z_j_t,
            negative_keys=torch.cat([negs, z_i_t1], dim=0),
            temperature=nce_temperature,
            negative_mode="unpaired",
        )

        # ------------------ Ray prep & hierarchical sampling ------------------
        R = B * n_rays
        rays_o_flat = rays_o.reshape(R, 3)
        rays_d_flat = F.normalize(rays_d.reshape(R, 3), dim=-1)

        z_near_t = torch.full((R,), z_near, device=device)
        z_far_t  = torch.full((R,), z_far,  device=device)

        # Coarse samples
        z_edges_c, z_samp_c = sample_coarse(z_near_t, z_far_t, N_coarse, perturb=use_perturb)
        pts_c = rays_o_flat[:, None, :] + z_samp_c[:, :, None] * rays_d_flat[:, None, :]
        viewdirs = rays_d_flat

        with torch.no_grad():
            outs_c = render_batch(
                radiance_field=rf, feature_field=ff, z_state=z_i_t,
                pts=pts_c, viewdirs=viewdirs, z_vals=z_samp_c,
                rays_o=rays_o_flat, rays_d=rays_d_flat, only_radiance=True,
            )
            weights_c = outs_c["weights"]  # (R, N_coarse)

        # Fine samples from importance pdf
        z_samp_f = sample_fine(z_edges_c, weights_c, N_fine)

        # Merge, sort, and render
        z_all = torch.cat([z_samp_c, z_samp_f], dim=1)
        z_all, _ = torch.sort(z_all, dim=1)
        pts_all = rays_o_flat[:, None, :] + z_all[:, :, None] * rays_d_flat[:, None, :]

        outs = render_batch(
            radiance_field=rf, feature_field=ff, z_state=z_i_t,
            pts=pts_all, viewdirs=viewdirs, z_vals=z_all,
            rays_o=rays_o_flat, rays_d=rays_d_flat,
        )
        rgb_pred  = outs["rgb_map"]   # (R, 3)
        dino_pred = outs["dino_map"]  # (R, C_dino)
        clip_pred = outs["clip_map"]  # (R, C_clip)  (FeatureField already L2-normalizes)

        # ------------------ Losses ------------------
        rgb_gt   = rgb_t.reshape(R, 3)
        loss_rgb = F.mse_loss(rgb_pred, rgb_gt, reduction="mean")
        loss_dino = torch.zeros((), device=device)
        loss_clip = torch.zeros((), device=device)
        if dino_t is not None:
            loss_dino = F.mse_loss(dino_pred, dino_t.reshape(R, -1), reduction="mean")
        if clip_t is not None:
            loss_clip = cosine_loss(clip_pred, clip_t.reshape(R, -1))

        loss = w_rgb * loss_rgb + w_dino * loss_dino + w_clip * loss_clip + w_nce * loss_nce

        # ------------------ Optim step ------------------
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(encoder_q.parameters()) + list(rf.parameters()) + list(ff.parameters()),
            max_norm=float(cfg.get("grad_clip", 1.0)),
        )
        optimizer.step()

        # ------------------ Logging ------------------
        with torch.no_grad():
            psnr = psnr_from_mse(F.mse_loss(rgb_pred, rgb_gt, reduction="mean"))
            running["loss"] += float(loss)
            running["rgb"]  += float(loss_rgb)
            running["dino"] += float(loss_dino)
            running["clip"] += float(loss_clip)
            running["nce"]  += float(loss_nce)
            running["psnr"] += float(psnr)
            step += 1

            if step % log_every == 0:
                denom = log_every
                print(
                    f"[it {step:06d}] "
                    f"loss={running['loss']/denom:.4f} | "
                    f"rgb={running['rgb']/denom:.4f} | "
                    f"dino={running['dino']/denom:.4f} | "
                    f"clip={running['clip']/denom:.4f} | "
                    f"nce={running['nce']/denom:.4f} | "
                    f"psnr={running['psnr']/denom:.2f} dB"
                )
                for k in running:
                    running[k] = 0.0

        # ------------------ Periodic validation (full-resolution) ------------------
        if (eval_every > 0) and (step % eval_every == 0):
            was_training = encoder_q.training
            encoder_q.eval(); rf.eval(); ff.eval()

            # Pull ONE validation item (full frame)
            try:
                vbatch = next(it_valid)
            except StopIteration:
                it_valid = iter(valid_loader)
                vbatch = next(it_valid)

            # Move to device
            v_img_i_t   = vbatch["image_i_t"].to(device, non_blocking=True)     # (1,3,Hq,Wq)
            H = as_int_scalar(vbatch["H"])
            W = as_int_scalar(vbatch["W"])

            rays_o_full = vbatch["rays_o_full"].to(device, non_blocking=True).reshape(-1, 3)  # (N,3)
            rays_d_full = F.normalize(vbatch["rays_d_full"].to(device, non_blocking=True).reshape(-1, 3), dim=-1)
            rgb_full_gt = vbatch["rgb_full"].to(device, non_blocking=True).reshape(-1, 3)     # (N,3)
            dino_full_t = vbatch.get("dino_full", None)
            clip_full_t = vbatch.get("clip_full", None)
            if isinstance(dino_full_t, torch.Tensor): dino_full_t = dino_full_t.to(device, non_blocking=True).reshape(-1, dino_full_t.shape[-1])
            if isinstance(clip_full_t, torch.Tensor): clip_full_t = clip_full_t.to(device, non_blocking=True).reshape(-1, clip_full_t.shape[-1])

            Npix = H * W

            with torch.no_grad():
                # Encode query → z_state (batch size = 1)
                z_val = encoder_q(v_img_i_t)  # (1, D)

                # Prepare per-chunk outputs
                rgb_pred_full  = torch.empty((Npix, 3), dtype=torch.float32, pin_memory=True)
                dino_pred_full = torch.empty((Npix, ff.fc_dino.out_features), dtype=torch.float32, pin_memory=True)
                clip_pred_full = torch.empty((Npix, ff.fc_clip[-1].out_features), dtype=torch.float32, pin_memory=True)
                
                # Chunked rendering to control memory
                z_near_vec = torch.full((Npix,), z_near, device=device)
                z_far_vec  = torch.full((Npix,), z_far,  device=device)

                # Iterate over pixels in chunks
                for start in range(0, Npix, val_rays_per_step):
                    end = min(Npix, start + val_rays_per_step)
                    ro = rays_o_full[start:end, :]
                    rd = rays_d_full[start:end, :]
                    zn = z_near_vec[start:end]
                    zf = z_far_vec[start:end]

                    # Coarse+fine sampling
                    vz_edges_c, vz_samp_c = sample_coarse(zn, zf, N_coarse, perturb=False)
                    vpts_c = ro[:, None, :] + vz_samp_c[:, :, None] * rd[:, None, :]

                    outs_c = render_batch(
                        radiance_field=rf, feature_field=ff, z_state=z_val,
                        pts=vpts_c, viewdirs=rd, z_vals=vz_samp_c,
                        rays_o=ro, rays_d=rd, only_radiance=True,
                    )
                    vweights_c = outs_c["weights"]
                    vz_samp_f = sample_fine(vz_edges_c, vweights_c, N_fine)

                    vz_all = torch.cat([vz_samp_c, vz_samp_f], dim=1)
                    vz_all, _ = torch.sort(vz_all, dim=1)
                    vpts_all = ro[:, None, :] + vz_all[:, :, None] * rd[:, None, :]

                    vouts = render_batch(
                        radiance_field=rf, feature_field=ff, z_state=z_val,
                        pts=vpts_all, viewdirs=rd, z_vals=vz_all,
                        rays_o=ro, rays_d=rd,
                    )

                    rgb_pred_full[start:end, :].copy_(
                        vouts["rgb_map"].detach().cpu(),
                        non_blocking=True
                    )
                    dino_pred_full[start:end, :].copy_(
                        vouts["dino_map"].detach().cpu(),
                        non_blocking=True
                    )
                    clip_pred_full[start:end, :].copy_(
                        vouts["clip_map"].detach().cpu(),
                        non_blocking=True
                    )

                # -------- Save validation outputs (FULL-RES) --------
                vis_root = os.path.join(out_dir, f"val_step_{step:06d}")
                os.makedirs(vis_root, exist_ok=True)

                # RGB GT / Pred
                rgb_pred_img = (rgb_pred_full.reshape(H, W, 3).clamp(0, 1).detach().cpu().numpy())
                rgb_gt_img   = rgb_full_gt.reshape(H, W, 3).clamp(0, 1).detach().cpu().numpy()
                save_image(os.path.join(vis_root, "rgb_pred.png"), (rgb_pred_img * 255.0 + 0.5).astype(np.uint8))
                save_image(os.path.join(vis_root, "rgb_target.png"), (rgb_gt_img * 255.0 + 0.5).astype(np.uint8))

                # DINO PCA
                if dino_full_t is not None:
                    pred_u8, tgt_u8 = colorize_pca_pair_full(
                        pred=dino_pred_full.detach().cpu(),
                        target=dino_full_t.detach().cpu(),
                        H=H, W=W
                    )
                    if tgt_u8 is not None:
                        save_image(os.path.join(vis_root, "dino_target_pca.png"), tgt_u8)
                    save_image(os.path.join(vis_root, "dino_pred_pca.png"), pred_u8)
                else:
                    pred_u8, _ = colorize_pca_pair_full(
                        pred=dino_pred_full.detach().cpu(),
                        target=None,
                        H=H, W=W
                    )
                    save_image(os.path.join(vis_root, "dino_pred_pca.png"), pred_u8)

                # CLIP relevancy
                if len(val_texts) > 0:
                    rel_maps = relevancy_scores_full(
                        clip_pred=clip_pred_full.detach().cpu(),
                        H=H, W=W, query_texts=val_texts,
                        device=device,   
                        temperature=clip_rel_temp
                    )
                    for tstr, m in rel_maps.items():
                        save_gray_heatmap(os.path.join(
                            vis_root, f"clip_relevancy__{tstr.replace(' ', '_')}.png"), m
                        )

            print(f"[val] wrote FULL-RES outputs → {vis_root}")

            # Clear GPU memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if was_training:
                encoder_q.train(); rf.train(); ff.train()

        # ------------------ Periodic checkpoint ------------------
        if (save_every > 0) and (step % save_every == 0):
            ckpt_path = os.path.join(out_dir, f"ckpt_step_{step:06d}.pt")
            torch.save(
                {
                    "encoder_q": moco.encoder_q.state_dict(),
                    "encoder_k": moco.encoder_k.state_dict(),
                    "rf": rf.state_dict(),
                    "ff": ff.state_dict(),
                    "optim": optimizer.state_dict(),
                    "cfg": cfg,
                    "steps": step,
                },
                ckpt_path,
            )
            print(f"[ckpt] {ckpt_path} written.")

    print(f"[train] Reached max_steps={max_steps}.")


# ----------------------------
# Entry point
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True, help="Path to YAML config")
    args = ap.parse_args()

    # Load config & set global seed
    cfg = load_cfg(args.cfg)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    # Device
    device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

    # ---------------- Dataset & DataLoaders (train/valid manifests) ----------------
    data_cfg = cfg["data"]
    train_set = SceneDataset(
        {**data_cfg, "manifest": data_cfg.get("train_manifest", "train.json")},
        train=True
    )

    # Use full-image validation dataset by default
    valid_set = ValFullImageDataset(
        {**data_cfg, "manifest": data_cfg.get("valid_manifest", "valid.json")},
        train=False
    )

    batch_size = int(cfg.get("batch_size", 1))
    num_workers = int(cfg.get("num_workers", 4))

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_cuda,
        drop_last=False,
        persistent_workers=True if num_workers > 0 else False,
    )

    valid_loader = DataLoader(
        valid_set,
        batch_size=1,                    # full-frame per batch
        shuffle=False,
        num_workers=1,                   # keep low; heavy CPU work already
        pin_memory=True,
        collate_fn=collate_cuda,
        drop_last=False,
        persistent_workers=True if num_workers > 0 else False,
    )

    # ---------------- Models ----------------
    encoder, rf, ff, proj_dim = make_models(cfg, device)

    # Wrap encoder with MoCo (momentum encoder + large FIFO queue)
    moco_cfg_dict = cfg.get("moco", {})
    moco = MoCo(
        encoder_q=encoder,
        cfg=MoCoCfg(
            dim=proj_dim,
            K=int(moco_cfg_dict.get("K", 65536)),
            m=float(moco_cfg_dict.get("m", 0.999)),
        ),
        device=device
    ).to(device)

    # ---------------- Optimizer ----------------
    lr = float(cfg.get("lr", 1e-4))
    wd = float(cfg.get("weight_decay", 1e-6))
    optimizer = optim.AdamW(
        list(moco.encoder_q.parameters()) + list(rf.parameters()) + list(ff.parameters()),
        lr=lr, weight_decay=wd
    )

    # ---------------- Optional resume ----------------
    out_dir = cfg.get("out_dir", "./outputs")
    ensure_dir(out_dir)
    resume = cfg.get("resume", "")
    if resume and os.path.isfile(resume):
        ckpt = torch.load(resume, map_location=device)
        # Prefer loading both encoders if they exist (encoder_q/encoder_k)
        if "encoder_q" in ckpt:
            moco.encoder_q.load_state_dict(ckpt["encoder_q"])
        if "encoder_k" in ckpt:
            moco.encoder_k.load_state_dict(ckpt["encoder_k"])
        # Backwards-compat for older checkpoints
        if "encoder" in ckpt and "encoder_q" not in ckpt:
            moco.encoder_q.load_state_dict(ckpt["encoder"])
        rf.load_state_dict(ckpt["rf"])
        ff.load_state_dict(ckpt["ff"])
        if "optim" in ckpt:
            optimizer.load_state_dict(ckpt["optim"])
        print(f"[resume] Loaded checkpoint: {resume}")

    # ---------------- Train by max steps ----------------
    max_steps = int(cfg.get("max_steps", 10000))
    eval_every = int(cfg.get("eval_every", 1000))      # how often to run validation
    save_every = int(cfg.get("save_every", 2000))      # how often to write checkpoints (in addition to final)
    train_steps(
        train_loader, valid_loader, moco, rf, ff, optimizer, cfg, device,
        max_steps=max_steps, eval_every=eval_every, save_every=save_every, out_dir=out_dir
    )

    # ---------------- Final checkpoint ----------------
    ckpt_path = os.path.join(out_dir, f"ckpt_step_{max_steps:06d}.pt")
    torch.save(
        {
            "encoder_q": moco.encoder_q.state_dict(),
            "encoder_k": moco.encoder_k.state_dict(),
            "rf": rf.state_dict(),
            "ff": ff.state_dict(),
            "optim": optimizer.state_dict(),
            "cfg": cfg,
            "steps": max_steps,
        },
        ckpt_path
    )
    print(f"[ckpt] {ckpt_path} written.")


if __name__ == "__main__":
    main()