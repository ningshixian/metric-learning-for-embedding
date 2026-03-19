from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

Reduction = Literal["none", "mean", "sum"]


def _flatten_targets(y_true: Tensor) -> Tensor:
    if y_true.ndim == 0:
        return y_true.reshape(1).long()
    if y_true.ndim > 1 and y_true.size(-1) == 1:
        return y_true.reshape(-1).long()
    return y_true.long().reshape(-1)


def _targets_to_one_hot(y_true: Tensor, num_classes: int, dtype: torch.dtype, device: torch.device) -> tuple[Tensor, Tensor]:
    if y_true.shape[-1:] == (num_classes,) and y_true.ndim >= 2:
        one_hot = y_true.to(device=device, dtype=dtype)
        labels = one_hot.argmax(dim=-1).reshape(-1).long()
        return one_hot.reshape(-1, num_classes), labels

    labels = _flatten_targets(y_true).to(device=device)
    one_hot = F.one_hot(labels, num_classes=num_classes).to(dtype=dtype)
    return one_hot, labels


def sparse_logits_categorical_crossentropy(
    y_true: Tensor,
    y_pred: Tensor,
    scale: float = 30.0,
    reduction: Reduction = "mean",
) -> Tensor:
    """Sparse categorical cross entropy on logits after optional scaling."""

    labels = _flatten_targets(y_true).to(device=y_pred.device)
    return F.cross_entropy(scale * y_pred, labels, reduction=reduction)


def sparse_categorical_crossentropy(
    y_true: Tensor,
    y_pred: Tensor,
    reduction: Reduction = "mean",
    eps: float = 1e-12,
) -> Tensor:
    """Sparse categorical cross entropy where ``y_pred`` is already a probability distribution."""

    labels = _flatten_targets(y_true).to(device=y_pred.device)
    probs = y_pred.clamp_min(eps)
    losses = -torch.log(torch.gather(probs, dim=1, index=labels.unsqueeze(1))).squeeze(1)

    if reduction == "none":
        return losses
    if reduction == "sum":
        return losses.sum()
    if reduction == "mean":
        return losses.mean()
    raise ValueError(f"Unsupported reduction: {reduction}")


def amsoftmax_loss(
    y_true: Tensor,
    y_pred: Tensor,
    scale: float = 30.0,
    margin: float = 0.35,
    reduction: Reduction = "mean",
) -> Tensor:
    """AM-Softmax loss for one-hot or sparse labels."""

    one_hot, labels = _targets_to_one_hot(
        y_true,
        num_classes=y_pred.size(-1),
        dtype=y_pred.dtype,
        device=y_pred.device,
    )
    logits = (y_pred - one_hot * margin) * scale
    return F.cross_entropy(logits, labels, reduction=reduction)


def sparse_amsoftmax_loss(
    y_true: Tensor,
    y_pred: Tensor,
    scale: float = 30.0,
    margin: float = 0.45,
    reduction: Reduction = "mean",
) -> Tensor:
    """Sparse AM-Softmax loss implemented directly in PyTorch."""

    labels = _flatten_targets(y_true).to(device=y_pred.device)
    logits = y_pred.clone()
    logits.scatter_add_(
        dim=1,
        index=labels.unsqueeze(1),
        src=torch.full((labels.size(0), 1), -margin, device=y_pred.device, dtype=y_pred.dtype),
    )
    return F.cross_entropy(logits * scale, labels, reduction=reduction)


def sparse_simpler_asoftmax_loss(
    y_true: Tensor,
    y_pred: Tensor,
    scale: float = 30.0,
    reduction: Reduction = "mean",
) -> Tensor:
    """Simplified A-Softmax (m=4) using the same cosine-domain transform as the Keras version."""

    labels = _flatten_targets(y_true).to(device=y_pred.device)
    positive_logits = y_pred.gather(1, labels.unsqueeze(1))
    positive_margin = 1 - 8 * positive_logits.square() + 8 * positive_logits.pow(4)
    positive_margin = torch.minimum(positive_margin, positive_logits)

    logits = y_pred.clone()
    logits.scatter_(1, labels.unsqueeze(1), positive_margin)
    return F.cross_entropy(logits * scale, labels, reduction=reduction)
