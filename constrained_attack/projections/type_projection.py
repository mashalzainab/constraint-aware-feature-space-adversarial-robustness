"""Type-domain projection on authoritative raw EMBER feature vectors.

The catalog is schema-v2. No standardization, inverse standardization, or
lossy conversion of the original raw reference occurs in this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
import torch


@dataclass(frozen=True)
class TypeProjector:
    kinds: tuple[str, ...]
    values: tuple[tuple[float, ...], ...]
    integer_indices: tuple[int, ...]
    binary_indices: tuple[int, ...]
    categorical_indices: tuple[int, ...]

    @classmethod
    def from_catalog(cls, loader: Any = None) -> "TypeProjector":
        if loader is None:
            from constraint_mining.load_constraints import ConstraintLoader
            loader = ConstraintLoader()
        catalog = loader.load_type()
        d = catalog.feature_dimension
        kinds = [None] * d
        values = [()] * d
        for spec in catalog.constraints:
            domain = spec.domain
            if domain is None:
                raise ValueError(f"Rule {spec.id} lacks DomainSpec")
            i = int(domain.feature_index)
            if not 0 <= i < d or kinds[i] is not None:
                raise ValueError(f"Duplicate or invalid type index: {i}")
            if spec.applicability.transformations or spec.applicability.requires_original:
                raise ValueError("Scoped/original-relative types are unsupported")
            if domain.kind not in {"continuous", "integer", "binary", "categorical"}:
                raise ValueError(f"Unknown type: {domain.kind}")
            kinds[i] = domain.kind
            values[i] = tuple(float(v) for v in domain.values)
            if domain.kind == "categorical" and not values[i]:
                raise ValueError(f"Empty categorical domain: {i}")
        if any(k is None for k in kinds):
            raise ValueError("Missing feature type domains")
        return cls(tuple(kinds), tuple(values),
                   tuple(i for i,k in enumerate(kinds) if k == 'integer'),
                   tuple(i for i,k in enumerate(kinds) if k == 'binary'),
                   tuple(i for i,k in enumerate(kinds) if k == 'categorical'))

    def project(self, candidate_raw: torch.Tensor, original_raw: torch.Tensor,
                mutable_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Return raw float64 values; optional mask restores excluded features."""
        if candidate_raw.shape != original_raw.shape or candidate_raw.ndim != 2 or candidate_raw.shape[1] != len(self.kinds):
            raise ValueError("Raw candidate and reference must be aligned [B,D]")
        if candidate_raw.dtype != torch.float64 or original_raw.dtype != torch.float64:
            raise ValueError("Use raw float64 tensors for constraint projection")
        out = candidate_raw.clone()
        if self.integer_indices:
            ix = list(self.integer_indices)
            out[:, ix] = torch.round(out[:, ix])
        if self.binary_indices:
            ix = list(self.binary_indices)
            out[:, ix] = (out[:, ix] >= 0.5).to(out.dtype)
        for j in self.categorical_indices:
            choices = torch.as_tensor(self.values[j], dtype=out.dtype, device=out.device)
            out[:, j] = choices[torch.abs(out[:, j:j+1] - choices).argmin(dim=1)]
        if mutable_mask is not None:
            if mutable_mask.shape != (1, len(self.kinds)) or mutable_mask.dtype != torch.bool:
                raise ValueError("Expected boolean [1,D] mutable mask")
            out = torch.where(mutable_mask, out, original_raw)
        return out

    def count_violations(self, raw: torch.Tensor, tolerance: float = 1e-4) -> torch.Tensor:
        """Count feature-domain violations on raw values, one count per feature."""
        if raw.ndim != 2 or raw.shape[1] != len(self.kinds):
            raise ValueError("Expected raw [B,D] feature matrix")
        counts = torch.zeros(len(raw), dtype=torch.int64, device=raw.device)
        for j, kind in enumerate(self.kinds):
            v = raw[:, j]
            if kind == 'integer':
                d = torch.abs(v - torch.round(v))
            elif kind == 'binary':
                d = torch.minimum(torch.abs(v), torch.abs(v - 1))
            elif kind == 'categorical':
                choices = torch.as_tensor(self.values[j], dtype=raw.dtype, device=raw.device)
                d = torch.abs(v[:, None] - choices[None, :]).amin(dim=1)
            elif kind == 'continuous':
                continue
            else:
                raise ValueError(f"Unknown type {kind!r}")
            counts += (d > tolerance).to(torch.int64)
        return counts


def load_type_projector(loader: Any = None) -> TypeProjector:
    return TypeProjector.from_catalog(loader)
