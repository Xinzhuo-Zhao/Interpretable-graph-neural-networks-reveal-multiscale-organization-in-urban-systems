import torch
from torch.nn import functional as F

def sigmoid_focal_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2,
    reduction: str = "mean",
) -> torch.Tensor:
    p = torch.sigmoid(inputs)
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    if reduction == "mean":
        loss = loss.mean()
    elif reduction == "sum":
        loss = loss.sum()

    return loss

def weighted_cross_entropy_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    class_weights: torch.Tensor = None,
    reduction: str = "mean",
) -> torch.Tensor:
    target_indices = torch.argmax(targets, dim=1)

    if class_weights is None:
        class_counts = torch.sum(targets, dim=0)
        total_samples = torch.sum(class_counts)
        class_weights = total_samples / (len(class_counts) * class_counts + 1e-8)
        class_weights = class_weights / torch.sum(class_weights) * len(class_weights)

    if class_weights.device != inputs.device:
        class_weights = class_weights.to(inputs.device)

    ce_loss = F.cross_entropy(inputs, target_indices, weight=class_weights, reduction=reduction)

    return ce_loss

def compute_class_weights_from_dataloader(dataloader=None, num_classes=None, class_counts=None):
    if class_counts is not None:
        counts = list(class_counts.values())
        counts = torch.tensor(counts, dtype=torch.float)
        if num_classes is None:
            num_classes = len(counts)
        total_samples = torch.sum(counts)
        class_weights = total_samples / (num_classes * counts + 1e-8)
        class_weights = class_weights / torch.sum(class_weights) * num_classes
        return class_weights
    else:
        assert dataloader is not None and num_classes is not None, "dataloader and num_classes cannot both be None"
        class_counts = torch.zeros(num_classes)
        for batch_data_idxs in dataloader.batch_sampler:
            for data_idx in batch_data_idxs:
                data = dataloader.dataset[data_idx]
                class_idx = torch.argmax(data.y).item()
                class_counts[class_idx] += 1
        total_samples = torch.sum(class_counts)
        class_weights = total_samples / (num_classes * class_counts + 1e-8)
        class_weights = class_weights / torch.sum(class_weights) * num_classes
        return class_weights

def weighted_focal_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    class_weights: torch.Tensor = None,
    alpha: float = 0.25,
    gamma: float = 2,
    reduction: str = "mean",
) -> torch.Tensor:
    target_indices = torch.argmax(targets, dim=1)

    if class_weights is None:
        class_counts = torch.sum(targets, dim=0)
        total_samples = torch.sum(class_counts)
        class_weights = total_samples / (len(class_counts) * class_counts + 1e-8)
        class_weights = class_weights / torch.sum(class_weights) * len(class_weights)

    if class_weights.device != inputs.device:
        class_weights = class_weights.to(inputs.device)

    ce_loss = F.cross_entropy(inputs, target_indices, reduction="none")
    pt = torch.exp(-ce_loss)
    focal_loss = alpha * (1 - pt) ** gamma * ce_loss

    weighted_focal_loss = focal_loss * class_weights[target_indices]

    if reduction == "mean":
        return weighted_focal_loss.mean()
    elif reduction == "sum":
        return weighted_focal_loss.sum()
    else:
        return weighted_focal_loss
