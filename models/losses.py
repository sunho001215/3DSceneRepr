import torch
import torch.nn.functional as F


def infonce_loss(query, positive_keys, negative_keys=None, temperature=0.1, negative_mode='unpaired'):
    # Validate input dimensions
    if query.dim() != 2 or positive_keys.dim() != 2:
        raise ValueError("query/positive must be 2D [B, D]")
    if negative_keys is not None:
        if negative_mode == 'unpaired' and negative_keys.dim() != 2:
            raise ValueError("negative_keys must be (M, D) when negative_mode='unpaired'")
        if negative_mode in ('paired', 'mixed') and negative_keys.dim() != 3:
            raise ValueError("negative_keys must be (B, M, D) when negative_mode in ['paired','mixed']")

    # L2 normalize the query and keys
    q = F.normalize(query, dim=-1)
    kpos = F.normalize(positive_keys, dim=-1)
    if negative_keys is not None:
        knegs = F.normalize(negative_keys, dim=-1)

    if negative_mode == 'mixed':
        # Logits for all pairs in the batch
        logits_full = q @ kpos.t()
        labels_full = torch.arange(q.size(0), device=q.device)
        loss_full = F.cross_entropy(logits_full / temperature, labels_full, reduction='mean')

        # Logits for explicitly paired negatives
        pos_logit = (q * kpos).sum(dim=1, keepdim=True)      # (B, 1)
        # q: (B, D), knegs: (B, M, D) -> (B, M)
        neg_logits = torch.einsum('bd,bmd->bm', q, knegs)
        logits_mix = torch.cat([pos_logit, neg_logits], dim=1)   # (B, 1+M)
        labels_mix = torch.zeros(q.size(0), dtype=torch.long, device=q.device)
        loss_mix = F.cross_entropy(logits_mix / temperature, labels_mix, reduction='mean')

        return 0.5 * (loss_full + loss_mix)

    elif negative_keys is not None and negative_mode == 'paired':
        # Paired negatives
        pos_logit = (q * kpos).sum(dim=1, keepdim=True)      # (B, 1)
        neg_logits = torch.einsum('bd,bmd->bm', q, knegs)    # (B, M)
        logits = torch.cat([pos_logit, neg_logits], dim=1)   # (B, 1+M)
        labels = torch.zeros(q.size(0), dtype=torch.long, device=q.device)
        return F.cross_entropy(logits / temperature, labels, reduction='mean')
    
    elif negative_keys is not None and negative_mode == 'unpaired':
        # MoCo-style negatives
        # Each query has one positive and shares a bank of M unpaired negatives
        pos_logit = (q * kpos).sum(dim=1, keepdim=True)      # (B, 1)
        neg_logits = q @ knegs.t()                          # (B, M)
        logits = torch.cat([pos_logit, neg_logits], dim=1)   # (B, 1+M)
        labels = torch.zeros(q.size(0), dtype=torch.long, device=q.device)
        return F.cross_entropy(logits / temperature, labels, reduction='mean')

    else:
        # Basic case with no negatives
        logits = q @ kpos.t()                                # (B, B)
        labels = torch.arange(q.size(0), device=q.device)
        return F.cross_entropy(logits / temperature, labels, reduction='mean')
    
def cosine_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    1 - cosine similarity (averaged). Both tensors (N, C).
    """
    pred = F.normalize(pred, dim=-1, eps=eps)
    target = F.normalize(target, dim=-1, eps=eps)
    return 1.0 - (pred * target).sum(dim=-1).mean()