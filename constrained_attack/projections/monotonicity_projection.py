"""Raw feature monotonicity projection relative to the exact original.

Accepts unscoped or explicitly transformation-matched schema-v2
LessEqualConstraint expressions comparing
candidate Feature(i) with original Feature(i+D). Direction meanings:
    original <= candidate: increase-only
    candidate <= original: decrease-only

When combined with type and boundary, projects onto their coordinate-wise
INTERSECTION; never sequentially overwrites a previous discrete projection.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import math
import numpy as np
import torch


def _index(node, names, dimension):
    if type(node).__name__ != 'Feature':
        raise ValueError('Monotonicity AST operand must be Feature')
    fid = node.feature_id
    if isinstance(fid, (int, np.integer)):
        idx = int(fid)
    elif isinstance(fid, str):
        if fid in names:
            idx = names.index(fid)
        elif fid.startswith('feature_') and fid[8:].isdigit():
            idx = int(fid[8:])
        else:
            raise ValueError(f'Unknown monotonicity feature id {fid!r}')
    else:
        raise ValueError(f'Invalid feature id {fid!r}')
    if not 0 <= idx < 2 * dimension:
        raise ValueError(f'Monotonicity feature index out of range: {idx}')
    return idx


def _monotonic_rule(expr, names, d):
    if type(expr).__name__ != 'LessEqualConstraint':
        raise ValueError(f'Unsupported monotonicity expression {type(expr).__name__}')
    lhs = _index(expr.left_operand, names, d)
    rhs = _index(expr.right_operand, names, d)
    if lhs >= d and rhs == lhs - d:
        return rhs, 'increase'
    if lhs < d and rhs == lhs + d:
        return lhs, 'decrease'
    raise ValueError(f'Expected candidate/original pair with offset {d}, found ({lhs},{rhs})')


@dataclass(frozen=True)
class MonotonicityProjector:
    increase: np.ndarray
    decrease: np.ndarray
    n_rules: int
    skipped_scoped: int = 0
    transformation: str | None = None

    @classmethod
    def from_catalog(cls, loader: Any = None, *, transformation: str | None = None):
        if loader is None:
            from constraint_mining.load_constraints import ConstraintLoader
            loader = ConstraintLoader()
        catalog = loader.load_monotonicity()
        d = int(catalog.feature_dimension)
        names = tuple(catalog.feature_names)
        inc = np.zeros(d, dtype=bool)
        dec = np.zeros(d, dtype=bool)
        active_count = 0
        skipped_scoped = 0
        for rule in catalog.constraints:
            if rule.category != 'monotonicity' or rule.expression is None:
                raise ValueError(f'Invalid monotonicity rule {rule.id}')
            if not rule.applicability.requires_original:
                raise ValueError(f'Monotonicity rule must require original: {rule.id}')
            scopes = tuple(rule.applicability.transformations or ())
            if scopes and (transformation is None or transformation not in scopes):
                skipped_scoped += 1
                continue
            i, direction = _monotonic_rule(rule.expression, names, d)
            active_count += 1
            (inc if direction == 'increase' else dec)[i] = True
        if np.any(inc & dec):
            raise ValueError(f'Conflicting monotonicity directions for context {transformation!r}: {np.flatnonzero(inc & dec)[:10].tolist()}')
        if not active_count:
            raise ValueError(
                f'No applicable monotonicity rules for transformation={transformation!r}. '
                f'Catalog contains {len(catalog.constraints)} rules, {skipped_scoped} scoped rules were skipped. '
                'Inspect rule.applicability.transformations; only use an explicit context '
                'when it describes the actual applied transformation.'
            )
        return cls(inc, dec, active_count, skipped_scoped, transformation)

    def _masks(self, reference):
        if reference.ndim != 2 or reference.shape[1] != len(self.increase):
            raise ValueError('Invalid raw reference shape for monotonicity')
        inc = torch.as_tensor(self.increase, device=reference.device)[None, :]
        dec = torch.as_tensor(self.decrease, device=reference.device)[None, :]
        return inc, dec

    def count_violations(self, candidate_raw, original_raw, tolerance=1e-6):
        if candidate_raw.shape != original_raw.shape:
            raise ValueError('Original/candidate shape mismatch')
        inc, dec = self._masks(original_raw)
        return (((candidate_raw < original_raw - tolerance) & inc) |
                ((candidate_raw > original_raw + tolerance) & dec)).sum(dim=1)

    def project(self, candidate_raw, original_raw, mutable_mask=None,
                type_projector=None, boundary_projector=None):
        if candidate_raw.shape != original_raw.shape or candidate_raw.dtype != torch.float64 or original_raw.dtype != torch.float64:
            raise ValueError('Monotonicity projection expects aligned raw float64 matrices')
        inc, dec = self._masks(original_raw)
        if boundary_projector is not None:
            lo, hi = boundary_projector._bounds(original_raw)
            lo = lo.expand_as(original_raw).clone()
            hi = hi.expand_as(original_raw).clone()
        else:
            lo = torch.full_like(original_raw, -float('inf'))
            hi = torch.full_like(original_raw, float('inf'))
        lo = torch.where(inc, torch.maximum(lo, original_raw), lo)
        hi = torch.where(dec, torch.minimum(hi, original_raw), hi)
        if bool((lo > hi).any()):
            raise ValueError('Original reference incompatible with combined boundary/monotonicity domains')
        out = torch.minimum(torch.maximum(candidate_raw, lo), hi)
        if type_projector is not None:
            if len(type_projector.kinds) != candidate_raw.shape[1]:
                raise ValueError('Type and monotonicity dimensions disagree')
            for j in type_projector.integer_indices:
                low = torch.ceil(lo[:, j])
                high = torch.floor(hi[:, j])
                if bool((low > high).any()):
                    raise ValueError(f'Empty integer/monotonicity intersection at {j}')
                out[:, j] = torch.minimum(torch.maximum(torch.round(out[:, j]), low), high)
            for j in type_projector.binary_indices:
                choices = torch.as_tensor([0., 1.], device=out.device, dtype=out.dtype)
                feasible = (choices[None, :] >= lo[:, j:j+1]) & (choices[None, :] <= hi[:, j:j+1])
                if bool((~feasible.any(dim=1)).any()):
                    raise ValueError(f'Empty binary/monotonicity intersection at {j}')
                costs = (out[:, j:j+1] - choices[None, :]).abs().masked_fill(~feasible, float('inf'))
                out[:, j] = choices[costs.argmin(dim=1)]
            for j in type_projector.categorical_indices:
                choices = torch.as_tensor(type_projector.values[j], device=out.device, dtype=out.dtype)
                feasible = (choices[None, :] >= lo[:, j:j+1]) & (choices[None, :] <= hi[:, j:j+1])
                if bool((~feasible.any(dim=1)).any()):
                    raise ValueError(f'Empty categorical/monotonicity intersection at {j}')
                costs = (out[:, j:j+1] - choices[None, :]).abs().masked_fill(~feasible, float('inf'))
                out[:, j] = choices[costs.argmin(dim=1)]
        if mutable_mask is not None:
            if mutable_mask.dtype != torch.bool or mutable_mask.shape != (1, original_raw.shape[1]):
                raise ValueError('Expected mutable mask [1,D]')
            out = torch.where(mutable_mask, out, original_raw)
        return out


def load_monotonicity_projector(loader: Any = None, *, transformation: str | None = None):
    return MonotonicityProjector.from_catalog(loader, transformation=transformation)
