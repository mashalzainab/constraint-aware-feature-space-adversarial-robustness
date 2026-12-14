"""Mutability restriction for RePAIR PGD.

Only ``observed_mutable`` coordinates may change when enabled. The mask is
learned from empirical transformations, not a proof of realizability.
"""
from __future__ import annotations

from typing import Any
import numpy as np
import torch


def load_observed_mutable_mask(loader: Any = None) -> np.ndarray:
    """Load the mask lazily, so unconstrained PGD needs no catalogs."""
    if loader is None:
        from constraint_mining.load_constraints import ConstraintLoader
        loader = ConstraintLoader()
    mask = np.asarray(loader.observed_mutable_mask())
    if mask.dtype != np.bool_ or mask.ndim != 1 or not mask.any():
        raise ValueError("Expected a nonempty 1-D boolean observed-mutable mask")
    return mask.copy()


def prepare_mask(mask: Any, x: torch.Tensor) -> torch.Tensor:
    """Validate/convert a mask for x; shape is [1, feature_dimension]."""
    if isinstance(mask, torch.Tensor):
        if mask.dtype != torch.bool or mask.ndim != 1:
            raise ValueError("mutability mask must be 1-D boolean")
        result = mask.to(device=x.device)
    else:
        arr = np.asarray(mask)
        if arr.dtype != np.bool_ or arr.ndim != 1:
            raise ValueError("mutability mask must be 1-D boolean")
        result = torch.as_tensor(arr, device=x.device)
    if result.numel() != x.shape[1] or not bool(result.any()):
        raise ValueError("mutability mask must match feature dimension and select features")
    return result.unsqueeze(0)


def project_mutability(candidate: torch.Tensor, original: torch.Tensor,
                       mask: torch.Tensor) -> torch.Tensor:
    """Restore all disallowed coordinates exactly to their original values."""
    if candidate.shape != original.shape or mask.shape != (1, candidate.shape[1]):
        raise ValueError("Incompatible shapes for mutability projection")
    return torch.where(mask, candidate, original)


def restrict_gradient(gradient: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Remove disallowed gradient components *before* L2 normalization."""
    return torch.where(mask, gradient, torch.zeros_like(gradient))
