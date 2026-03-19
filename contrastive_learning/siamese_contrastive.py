from __future__ import annotations

import random
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import Dataset

"""PyTorch reimplementation of the classic MNIST Siamese contrastive example."""

NUM_CLASSES = 10


def euclidean_distance(x: Tensor, y: Tensor, eps: float = 1e-12) -> Tensor:
    return torch.sqrt(torch.sum((x - y) ** 2, dim=1).clamp_min(eps))


def contrastive_loss(
    y_true: Tensor,
    y_pred: Tensor,
    margin: float = 1.0,
    reduction: str = "mean",
) -> Tensor:
    """Contrastive loss from Hadsell et al. 2006."""

    labels = y_true.float().view(-1)
    distances = y_pred.view(-1)
    losses = labels * distances.square() + (1.0 - labels) * F.relu(margin - distances).square()

    if reduction == "none":
        return losses
    if reduction == "sum":
        return losses.sum()
    if reduction == "mean":
        return losses.mean()
    raise ValueError(f"Unsupported reduction: {reduction}")


class ContrastiveLoss(nn.Module):
    def __init__(self, margin: float = 1.0, reduction: str = "mean") -> None:
        super().__init__()
        self.margin = margin
        self.reduction = reduction

    def forward(self, distances: Tensor, labels: Tensor) -> Tensor:
        return contrastive_loss(labels, distances, margin=self.margin, reduction=self.reduction)


def create_pairs(
    x: Tensor | np.ndarray,
    y: Tensor | np.ndarray,
    num_classes: int = NUM_CLASSES,
    rng: random.Random | None = None,
) -> tuple[Tensor, Tensor]:
    """Create alternating positive and negative pairs."""

    if rng is None:
        rng = random.Random()

    features = torch.as_tensor(x, dtype=torch.float32)
    labels = torch.as_tensor(y, dtype=torch.long)

    digit_indices = [(labels == class_id).nonzero(as_tuple=False).view(-1) for class_id in range(num_classes)]
    if any(len(indices) < 2 for indices in digit_indices):
        raise ValueError("Each class must contain at least two samples to form positive pairs.")
    n = min(len(indices) for indices in digit_indices) - 1

    pairs: list[Tensor] = []
    pair_labels: list[int] = []
    for class_id in range(num_classes):
        for i in range(n):
            z1, z2 = digit_indices[class_id][i], digit_indices[class_id][i + 1]
            pairs.append(torch.stack([features[z1], features[z2]], dim=0))

            inc = rng.randrange(1, num_classes)
            negative_class = (class_id + inc) % num_classes
            z1, z2 = digit_indices[class_id][i], digit_indices[negative_class][i]
            pairs.append(torch.stack([features[z1], features[z2]], dim=0))

            pair_labels.extend([1, 0])

    if not pairs:
        raise ValueError("No contrastive pairs could be generated from the provided data.")

    return torch.stack(pairs, dim=0), torch.tensor(pair_labels, dtype=torch.float32)


class PairDataset(Dataset[tuple[Tensor, Tensor, Tensor]]):
    def __init__(self, pairs: Tensor, labels: Tensor) -> None:
        self.pairs = pairs.float()
        self.labels = labels.float()

    def __len__(self) -> int:
        return self.labels.size(0)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor]:
        pair = self.pairs[index]
        return pair[0], pair[1], self.labels[index]


class BaseNetwork(nn.Module):
    def __init__(self, input_shape: Sequence[int], embedding_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        flat_dim = int(np.prod(input_shape))
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.network(x)


class SiameseNetwork(nn.Module):
    def __init__(self, input_shape: Sequence[int], embedding_dim: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = BaseNetwork(input_shape=input_shape, embedding_dim=embedding_dim, dropout=dropout)

    def forward(self, input_a: Tensor, input_b: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        embedding_a = self.encoder(input_a)
        embedding_b = self.encoder(input_b)
        distance = euclidean_distance(embedding_a, embedding_b)
        return distance, embedding_a, embedding_b


def compute_accuracy(y_true: Tensor, y_pred: Tensor, threshold: float = 0.5) -> float:
    predictions = (y_pred.view(-1) < threshold).to(dtype=y_true.dtype)
    return predictions.eq(y_true.view(-1)).float().mean().item()
