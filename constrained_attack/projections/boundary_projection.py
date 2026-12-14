"""Raw-domain projection onto learned per-feature boundary rules (schema v2).

Supports only native LessEqualConstraint(Feature(i), Constant(c)) and
LessEqualConstraint(Constant(c), Feature(i)). Unsupported expressions fail closed.
The optional type projector computes the nearest point in the INTERSECTION of
bounded domains and discrete type domains, rather than rounding after clamping.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import math
import os
import numpy as np
import torch


def _bound_rule(expr, names, d):
    if type(expr).__name__ != 'LessEqualConstraint':
        raise ValueError(f'Unsupported boundary rule: {type(expr).__name__}')
    left, right = expr.left_operand, expr.right_operand
    def feature(node):
        if type(node).__name__ != 'Feature': return None
        fid = node.feature_id
        if isinstance(fid, (int, np.integer)):
            index = int(fid)
        elif isinstance(fid, str) and fid in names:
            index = names.index(fid)
        else:
            raise ValueError(f'Unknown feature identifier in boundary rule: {fid!r}')
        if not 0 <= index < d:
            raise ValueError(f'Boundary feature index out of range: {index}')
        return index
    def constant(node):
        if type(node).__name__ != 'Constant': return None
        value = float(node.constant)
        if not math.isfinite(value): raise ValueError('Nonfinite boundary constant')
        return value
    li, ri = feature(left), feature(right)
    lc, rc = constant(left), constant(right)
    if li is not None and rc is not None: return li, 'upper', rc
    if lc is not None and ri is not None: return ri, 'lower', lc
    raise ValueError('Boundary rule must compare exactly one feature with one constant')


@dataclass(frozen=True)
class BoundaryProjector:
    lower: np.ndarray
    upper: np.ndarray
    n_rules: int

    @classmethod
    def from_catalog(cls, loader: Any = None, *, policy: str | None = None):
        # Backward-compatible by default. Opt in explicitly for revised RePAIR.
        # Environment variable reaches existing downstream callers without
        # modifying RTM or manual-projector interfaces.
        if policy is None:
            policy = os.environ.get("REPAIR_BOUNDARY_POLICY", "legacy")
        if policy not in ("legacy", "hard_only"):
            raise ValueError(f"Unknown boundary policy: {policy!r}")
        if loader is None:
            from constraint_mining.load_constraints import ConstraintLoader
            loader = ConstraintLoader()
        catalog = loader.load_boundary()
        d = int(catalog.feature_dimension)
        names = tuple(catalog.feature_names)
        lower = np.full(d, -np.inf, dtype=np.float64)
        upper = np.full(d, np.inf, dtype=np.float64)
        n_enforced = 0
        for spec in catalog.constraints:
            if spec.category != 'boundary' or spec.expression is None:
                raise ValueError(f'Unexpected boundary constraint {spec.id}')
            if spec.applicability.requires_original or spec.applicability.transformations:
                raise ValueError(f'Scoped boundary rule is unsupported: {spec.id}')
            # Parse/validate ALL rules, even the provisional ones we skip.
            i, direction, value = _bound_rule(spec.expression, names, d)
            status = spec.enforcement
            if status not in ('provisional', 'hard'):
                raise ValueError(f'Unrecognized boundary enforcement {status!r} in {spec.id}')
            if policy == 'hard_only' and status != 'hard':
                continue
            if direction == 'lower': lower[i] = max(lower[i], value)
            else: upper[i] = min(upper[i], value)
            n_enforced += 1
        if np.any(lower > upper):
            bad = np.flatnonzero(lower > upper)
            raise ValueError(f'Contradictory boundary catalog at indices {bad[:10].tolist()}')
        if policy == 'legacy' and (not np.isfinite(lower).all() or not np.isfinite(upper).all()):
            raise ValueError('Missing lower or upper boundary; refusing to silently omit rules')
        # In hard_only, +/-inf means 'no justified domain bound'.
        # Global L2 budget still bounds each mutable coordinate in Dykstra.
        return cls(lower, upper, n_enforced)

    def _bounds(self, x):
        if x.ndim != 2 or x.shape[1] != len(self.lower):
            raise ValueError('Expected raw feature matrix [B,D]')
        lo = torch.as_tensor(self.lower, dtype=torch.float64, device=x.device)[None, :]
        hi = torch.as_tensor(self.upper, dtype=torch.float64, device=x.device)[None, :]
        return lo, hi

    def count_violations(self, raw, tolerance=1e-6):
        lo, hi = self._bounds(raw)
        return ((raw < lo - tolerance) | (raw > hi + tolerance)).sum(dim=1)

    def project(self, candidate_raw, original_raw, mutable_mask=None, type_projector=None):
        if candidate_raw.dtype != torch.float64 or original_raw.dtype != torch.float64 or candidate_raw.shape != original_raw.shape:
            raise ValueError('Boundary projection requires aligned raw float64 matrices')
        lo, hi = self._bounds(candidate_raw)
        out = torch.minimum(torch.maximum(candidate_raw, lo), hi)
        if type_projector is not None:
            if len(type_projector.kinds) != out.shape[1]:
                raise ValueError('Boundary/type dimensional mismatch')

            # Vectorized integer-lattice intersection. Previously this looped
            # over every integer feature separately *on every backtracking
            # evaluation*, resulting in thousands of tiny CUDA kernels.
            if type_projector.integer_indices:
                ix = torch.as_tensor(type_projector.integer_indices, device=out.device, dtype=torch.long)
                min_int = torch.ceil(lo[:, ix])
                max_int = torch.floor(hi[:, ix])
                if bool((min_int > max_int).any()):
                    raise ValueError('Empty integer/boundary intersection')
                out[:, ix] = torch.round(out[:, ix]).clamp(min=min_int, max=max_int)

            # Binary features admit {0,1} intersected with their bounds.
            # The decision is vectorized across all binary coordinates.
            if type_projector.binary_indices:
                ix = torch.as_tensor(type_projector.binary_indices, device=out.device, dtype=torch.long)
                zero_ok = (lo[:, ix] <= 0) & (hi[:, ix] >= 0)
                one_ok = (lo[:, ix] <= 1) & (hi[:, ix] >= 1)
                if bool((~(zero_ok | one_ok)).any()):
                    raise ValueError('Empty binary/boundary intersection')
                out[:, ix] = torch.where(~zero_ok, 1.0,
                                       torch.where(~one_ok, 0.0,
                                                   (out[:, ix] >= 0.5).to(out.dtype)))

            # Distinct categorical domains need their own value lists.
            for j in type_projector.categorical_indices:
                vals = [v for v in type_projector.values[j]
                        if self.lower[j] <= v <= self.upper[j]]
                if not vals:
                    raise ValueError(f'Empty categorical/boundary intersection for feature {j}')
                choices = torch.as_tensor(vals, device=out.device, dtype=out.dtype)
                out[:, j] = choices[torch.abs(out[:, j:j+1] - choices).argmin(dim=1)]
        if mutable_mask is not None:
            if mutable_mask.shape != (1, candidate_raw.shape[1]) or mutable_mask.dtype != torch.bool:
                raise ValueError('Expected boolean mutable mask [1,D]')
            out = torch.where(mutable_mask, out, original_raw)
        return out


def load_boundary_projector(loader: Any = None, *, policy: str | None = None):
    return BoundaryProjector.from_catalog(loader, policy=policy)
