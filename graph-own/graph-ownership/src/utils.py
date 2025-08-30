# src/utils.py
import torch
import random
import numpy as np


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_feature_mask(num_features: int,
                      mask_ratio: float = 0.15,
                      seed: int = None,
                      device='cpu'):
    """
    Create a binary mask over features.
    - num_features: total number of features
    - mask_ratio: fraction of features to mask
    - seed: optional random seed for reproducibility
    - device: torch device
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
        idx = rng.choice(num_features,
                         size=int(num_features * mask_ratio),
                         replace=False)
    else:
        idx = np.random.choice(num_features,
                               size=int(num_features * mask_ratio),
                               replace=False)

    mask = torch.ones(num_features, device=device)
    if len(idx) > 0:
        mask[idx] = 0.0
    return mask, idx


def apply_mask_features(x: torch.Tensor,
                        mask: torch.Tensor,
                        mode: str = 'zero') -> torch.Tensor:
    """
    Apply a feature mask to node feature matrix x.
    - x: [num_nodes, num_features]
    - mask: [num_features]
    - mode: 'zero' (set masked features to 0) or 'noise' (replace with random noise)
    """
    if mode == 'zero':
        return x * mask
    elif mode == 'noise':
        noise = torch.randn_like(x) * (1.0 - mask)
        return x * mask + noise
    else:
        return x * mask
