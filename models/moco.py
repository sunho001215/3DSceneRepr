from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def _momentum_update(q_net: nn.Module, k_net: nn.Module, m: float):
    """
    Update key encoder parameters as: k = m * k + (1 - m) * q
    """
    for p_q, p_k in zip(q_net.parameters(), k_net.parameters()):
        p_k.data.mul_(m).add_(p_q.data, alpha=1.0 - m)


@dataclass
class MoCoCfg:
    dim: int = 512    # feature dimension
    K: int = 65536    # queue (dictionary) size
    m: float = 0.999  # momentum for updating key encoder


class MoCo(nn.Module):
    """
    MoCo wrapper around the encoder network that outputs a single vector per image.
    - encoder_q: updated by SGD
    - encoder_k: momentum copy, no gradient, provides keys
    - queue: FIFO of negative samples, updated per step
    """
    def __init__(self, encoder_q: nn.Module, cfg: MoCoCfg, device: torch.device):
        super().__init__()
        self.encoder_q = encoder_q

        # Build momentum encoder as a deep copy and freeze
        self.encoder_k = copy.deepcopy(encoder_q)
        for p in self.encoder_k.parameters():
            p.requires_grad_(False)
        
        # MoCo parameters
        self.cfg = cfg
        # Create the FIFO queue
        self.register_buffer("queue", torch.zeros(cfg.dim, cfg.K))
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
        # How many REAL entries are currently in the queue
        self.register_buffer("queue_len", torch.zeros(1, dtype=torch.long))
        self.m = float(cfg.m)
        self.device = device
    
    @torch.no_grad()
    def momentum_update(self):
        _momentum_update(self.encoder_q, self.encoder_k, self.m)
    
    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys: torch.Tensor):
        """
        Keys: (B, dim)
        """
        keys = keys.detach()
        B = keys.shape[0]
        K = self.queue.shape[1]
        ptr = int(self.queue_ptr.item())

        # FIFO replace at ptr
        end = ptr + B
        if end <= K:
            self.queue[:, ptr:end] = keys.t()
        else:
            first = K - ptr
            self.queue[:, ptr:] = keys[:first].T
            self.queue[:, :end - K] = keys[first:].T
        
        # Update ptr
        self.queue_ptr[0] = (ptr + B) % K

        # Update valid length
        new_len = int(self.queue_len.item()) + B
        if new_len > K:
            new_len = K
        self.queue_len[0] = new_len
    
    def forward_for_moco(
        self,
        img_q: torch.Tensor,
        img_k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Produce:
          - q:  (B, D) normalized
          - k:  (B, D) normalized (momentum encoder, no grad)
          - negs: (K, D) from queue (transposed later as needed)
        """
        # Query branch
        q = self.encoder_q(img_q)  # (B, D)

        # Key branch (no gradient)
        with torch.no_grad():
            self.momentum_update()  # update the key encoder
            k = self.encoder_k(img_k)  # (B, D)
        
        # Current negatives
        cur_len = int(self.queue_len.item())
        negs = self.queue[:, :cur_len].t().contiguous()

        # Update queue
        self._dequeue_and_enqueue(k)

        return q, k, negs
        