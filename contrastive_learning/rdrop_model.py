from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

KLDReduction = Literal["none", "batchmean", "sum", "mean"]
LossReduction = Literal["none", "mean", "sum"]


def _flatten_targets(y_true: Tensor) -> Tensor:
    if y_true.ndim == 0:
        return y_true.reshape(1).long()
    if y_true.ndim > 1 and y_true.size(-1) == 1:
        return y_true.reshape(-1).long()
    return y_true.long().reshape(-1)


def symmetric_kl_divergence(
    logits_p: Tensor,
    logits_q: Tensor,
    reduction: KLDReduction = "batchmean",
) -> Tensor:
    """Symmetric KL divergence between two logits tensors."""

    log_probs_p = F.log_softmax(logits_p, dim=-1)
    log_probs_q = F.log_softmax(logits_q, dim=-1)
    probs_p = log_probs_p.exp()
    probs_q = log_probs_q.exp()

    loss_pq = F.kl_div(log_probs_p, probs_q, reduction=reduction)
    loss_qp = F.kl_div(log_probs_q, probs_p, reduction=reduction)
    return loss_pq + loss_qp


def crossentropy_with_rdrop(
    y_true: Tensor,
    y_pred: Tensor,
    alpha: float = 4.0,
    reduction: LossReduction = "mean",
) -> Tensor:
    """
    Cross entropy with R-Drop regularization.

    ``y_pred`` can either be:
    - stacked logits of shape ``(2 * batch_size, num_classes)`` with alternating duplicate forward passes
    - or logits whose batch size already matches ``y_true`` and whose rows are arranged as alternating pairs
    """

    if y_pred.size(0) % 2 != 0:
        raise ValueError("R-Drop expects an even batch size so logits can be split into prediction pairs.")

    targets = _flatten_targets(y_true).to(device=y_pred.device)
    paired_batch_size = y_pred.size(0) // 2

    if targets.numel() == y_pred.size(0):
        ce_loss = F.cross_entropy(y_pred, targets, reduction=reduction)
    elif targets.numel() == paired_batch_size:
        logits_a = y_pred[::2]
        logits_b = y_pred[1::2]
        ce_loss = 0.5 * (
            F.cross_entropy(logits_a, targets, reduction=reduction)
            + F.cross_entropy(logits_b, targets, reduction=reduction)
        )
    else:
        raise ValueError(
            "Target size must match either the full logits batch or the deduplicated paired batch. "
            f"Got {targets.numel()} targets for {y_pred.size(0)} logits."
        )

    kl_loss = symmetric_kl_divergence(y_pred[::2], y_pred[1::2], reduction="batchmean")
    return ce_loss + alpha * kl_loss / 4.0


class RDropCrossEntropyLoss(nn.Module):
    def __init__(self, alpha: float = 4.0, reduction: LossReduction = "mean") -> None:
        super().__init__()
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        return crossentropy_with_rdrop(targets, logits, alpha=self.alpha, reduction=self.reduction)
