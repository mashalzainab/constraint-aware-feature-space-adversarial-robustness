"""Conservative weighted-L2 affine relational repair.

Compiles global feature-vs-feature/constant comparisons (<= and ==).
Unrecognized catalog rules are audited but NEVER counted as enforced.
Uses cyclic weighted half-space/hyperplane projections; no claim of globally
nearest feasible point for interacting constraints or discrete domains.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter
import math
import numpy as np
import torch


def _combine(left, right, sign=1.0):
    """Combine sparse affine expressions (coefficients, intercept)."""
    coeff = dict(left[0])
    for j, value in right[0].items():
        coeff[j] = coeff.get(j, 0.0) + sign * value
    coeff = {j: v for j, v in coeff.items() if v != 0.0}
    return coeff, left[1] + sign * right[1]


def _multiply_constant(expression, constant):
    if not math.isfinite(constant):
        raise ValueError('non-finite multiplier')
    return ({j: value * constant for j, value in expression[0].items()
             if value * constant != 0.0}, expression[1] * constant)


def _operand(node, lookup, dimension):
    """Compile TabularBench arithmetic to a sparse affine representation.

    Accepted: Feature, Constant, ManySum, and MathOperation with +, -, *, /
    provided multiplication/division uses a constant. Rejects nonlinear
    expressions, unsupported operator spellings, and non-finite coefficients.
    """
    kind = type(node).__name__
    if kind == 'Feature':
        key = node.feature_id
        if isinstance(key, (int, np.integer)):
            j = int(key)
        elif isinstance(key, str) and key in lookup:
            j = lookup[key]
        elif isinstance(key, str) and key.startswith('feature_') and key[8:].isdigit():
            j = int(key[8:])
        else:
            raise ValueError(f'unknown feature ID {key!r}')
        if j < 0 or j >= dimension:
            raise ValueError(f'feature index {j} is out of bounds')
        return {j: 1.0}, 0.0
    if kind == 'Constant':
        val = float(node.constant)
        if not math.isfinite(val):
            raise ValueError('non-finite constant')
        return {}, val
    if kind == 'ManySum':
        result = ({}, 0.0)
        for child in node.operands:
            result = _combine(result, _operand(child, lookup, dimension))
        return result
    if kind == 'MathOperation':
        left = _operand(node.left_operand, lookup, dimension)
        right = _operand(node.right_operand, lookup, dimension)
        op = str(node.operator)
        if op == '+':
            return _combine(left, right)
        if op == '-':
            return _combine(left, right, -1.0)
        if op == '*':
            if not left[0]:
                return _multiply_constant(right, left[1])
            if not right[0]:
                return _multiply_constant(left, right[1])
            raise ValueError('non-affine product of feature-dependent operands')
        if op == '/':
            if right[0] or right[1] == 0:
                raise ValueError('non-affine or zero denominator')
            return _multiply_constant(left, 1.0 / right[1])
        raise ValueError(f'unsupported arithmetic operator {op!r}')
    raise ValueError(f'unsupported affine operand {kind}')


@dataclass(frozen=True)
class AffineRule:
    id: str
    indices: tuple[int, ...]
    coefficients: tuple[float, ...]
    rhs: float
    equality: bool


@dataclass(frozen=True)
class OrRule:
    id: str
    branches: tuple[AffineRule, ...]


def _or_children(node):
    """Read common TabularBench OR AST layouts; never guess a branch value."""
    for name in ('operands', 'constraints', 'clauses', 'children'):
        obj = getattr(node, name, None)
        if isinstance(obj, (list, tuple)) and obj:
            return list(obj)
    for left, right in (
        ('left_operand', 'right_operand'),
        ('left_constraint', 'right_constraint'),
        ('left', 'right'),
        ('constraint1', 'constraint2'),
        ('constraint_1', 'constraint_2'),
    ):
        a, b = getattr(node, left, None), getattr(node, right, None)
        if a is not None and b is not None:
            return [a, b]
    # Some ASTs expose one field containing a tuple of children.
    attrs = getattr(node, '__dict__', {})
    for key, obj in attrs.items():
        if not key.startswith('_') and isinstance(obj, (list, tuple)) and obj:
            return list(obj)
    raise ValueError('unknown OrConstraint child layout')


def _compile_comparison(node, lookup, dimension, rule_id):
    kind = type(node).__name__
    if kind not in ('LessEqualConstraint', 'EqualConstraint'):
        raise ValueError(f'unsupported branch expression {kind}')
    a, ac = _operand(node.left_operand, lookup, dimension)
    b, bc = _operand(node.right_operand, lookup, dimension)
    vec, constant = _combine((a, ac), (b, bc), -1.0)
    rhs = -constant
    if not vec:
        valid = abs(constant) <= 1e-9 if kind == 'EqualConstraint' else constant <= 1e-9
        if not valid:
            raise ValueError('unsatisfiable constant comparison')
        return None  # tautology; special handling when used as an OR branch
    indices = tuple(sorted(vec))
    return AffineRule(rule_id, indices, tuple(vec[j] for j in indices), rhs,
                      kind == 'EqualConstraint')


def _compile_or(node, lookup, dimension, rule_id):
    """Flatten OR of affine comparisons; None branch means OR tautology."""
    branches = []
    def visit(n):
        if type(n).__name__ == 'OrConstraint':
            children = _or_children(n)
            if not children:
                raise ValueError('empty OR')
            for child in children:
                visit(child)
        else:
            branch = _compile_comparison(n, lookup, dimension, rule_id)
            if branch is None:
                branches.clear()
                raise _TautologicalOr()
            branches.append(branch)
    try:
        visit(node)
    except _TautologicalOr:
        return None
    if not branches:
        raise ValueError('empty OR')
    return OrRule(rule_id, tuple(branches))


class _TautologicalOr(Exception):
    pass


class AffineRelationalProjector:
    """RTM projector preserving the original TabularBench catalog.

    Rule expressions are *not changed*. The compiler obtains coefficients for
    efficient numerical corrections; the stored `spec.expression` remains the
    authority for later independent AST-based evaluation.

    Drop-in interface for L2Repair, PPGDSequenceRepair, and mutable relational
    wrappers. A projection is not claimed to be globally optimal or sufficient
    for feasibility of other PE-domain constraint families.
    """

    def __init__(self, rules, dimension, summary, or_rules=(), specs=()):
        self.rules = tuple(rules)
        self.or_rules = tuple(or_rules)
        self.dimension = int(dimension)
        self.summary = dict(summary)
        self.specs = tuple(specs)
        self.last_stats = {}

    @classmethod
    def from_catalog(cls, loader=None, *, expected_rules=None,
                     require_full_coverage=True):
        if loader is None:
            from constraint_mining.load_constraints import ConstraintLoader
            loader = ConstraintLoader()
        catalog = loader.load_relational()
        specs = tuple(catalog.constraints)
        if expected_rules is not None and len(specs) != expected_rules:
            raise ValueError(
                f'Expected {expected_rules} RTM relational rules, found {len(specs)}. '
                'Check the active ConstraintLoader catalog before running RQ2.')
        dimension = int(catalog.feature_dimension)
        names = {name: i for i, name in enumerate(catalog.feature_names)}
        rules, or_rules, skipped, errors = [], [], Counter(), []
        seen = set()
        for spec in specs:
            if spec.id in seen:
                raise ValueError(f'Duplicate relational rule ID: {spec.id}')
            seen.add(spec.id)
            try:
                app = spec.applicability
                if app.transformations or app.requires_original:
                    skipped['context_required'] += 1
                    continue
                expr = spec.expression
                if type(expr).__name__ == 'OrConstraint':
                    compiled = _compile_or(expr, names, dimension, spec.id)
                    if compiled is None:
                        skipped['tautology'] += 1
                    else:
                        or_rules.append(compiled)
                elif type(expr).__name__ in ('LessEqualConstraint', 'EqualConstraint'):
                    compiled = _compile_comparison(expr, names, dimension, spec.id)
                    if compiled is None:
                        skipped['tautology'] += 1
                    else:
                        rules.append(compiled)
                else:
                    skipped['unsupported_expression'] += 1
            except (TypeError, AttributeError, ValueError, OverflowError) as exc:
                skipped['unresolved'] += 1
                errors.append(f'{spec.id}: {exc}')
        compiled = len(rules) + len(or_rules)
        complete = compiled == len(specs) and not skipped
        summary = {
            'total': len(specs), 'compiled': compiled,
            'compiled_affine': len(rules), 'compiled_or': len(or_rules),
            'counts': dict(skipped), 'examples': errors[:12],
            'full_coverage': complete,
        }
        if require_full_coverage and not complete:
            raise NotImplementedError(
                f'RTM catalog compilation incomplete: {compiled}/{len(specs)}. '
                f'Skipped: {dict(skipped)}. Examples: {errors[:4]}')
        return cls(rules, dimension, summary, or_rules, specs)

    @staticmethod
    def _residual(raw, rule):
        ix = torch.as_tensor(rule.indices, dtype=torch.long, device=raw.device)
        a = torch.as_tensor(rule.coefficients, dtype=torch.float64, device=raw.device)
        return (raw.index_select(1, ix) * a).sum(dim=1) - rule.rhs

    @classmethod
    def _satisfied(cls, raw, rule, tolerance):
        residual = cls._residual(raw, rule)
        return residual.abs() <= tolerance if rule.equality else residual <= tolerance

    def count_violations(self, raw, original_raw=None, tolerance=1e-6):
        if raw.ndim != 2 or raw.shape[1] != self.dimension:
            raise ValueError(f'Expected [B,{self.dimension}] raw feature matrix')
        if not bool(torch.isfinite(raw).all()):
            raise ValueError('Nonfinite candidate features')
        counts = torch.zeros(len(raw), dtype=torch.int64, device=raw.device)
        for rule in self.rules:
            counts += (~self._satisfied(raw, rule, tolerance)).to(torch.int64)
        for rule in self.or_rules:
            good = torch.zeros(len(raw), dtype=torch.bool, device=raw.device)
            for branch in rule.branches:
                good |= self._satisfied(raw, branch, tolerance)
            counts += (~good).to(torch.int64)
        return counts

    @staticmethod
    def _project_affine(z, rule, movable, scale, tolerance):
        """Project violated rows onto one equality/inequality under scaled L2.

        This method is kept for compatibility with PPGDSequenceRepair.
        """
        ix = torch.as_tensor(rule.indices, dtype=torch.long, device=z.device)
        a = torch.as_tensor(rule.coefficients, dtype=torch.float64, device=z.device)
        residual = (z.index_select(1, ix) * a).sum(dim=1) - rule.rhs
        violation = residual.abs() > tolerance if rule.equality else residual > tolerance
        possible = torch.ones(len(z), dtype=torch.bool, device=z.device)
        if not bool(violation.any()):
            return z, possible
        weights = a * scale[ix].square() * movable[ix].to(torch.float64)
        denom = (a * weights).sum()
        if bool(denom <= 0):
            possible[violation] = False
            return z, possible
        out = z.clone()
        rows = violation.nonzero(as_tuple=True)[0]
        # A single pass corrects just this violated branch; rounding/coupling
        # can still require subsequent sweeps and independent final validation.
        out[rows[:, None], ix[None, :]] -= (residual[rows] / denom)[:, None] * weights
        possible[rows] = (AffineRelationalProjector._satisfied(
            out[rows], rule, tolerance))
        return out, possible

    def _repair_or(self, z, rule, movable, scale, reference, tolerance):
        good = torch.zeros(len(z), dtype=torch.bool, device=z.device)
        for branch in rule.branches:
            good |= self._satisfied(z, branch, tolerance)
        if bool(good.all()):
            return z
        best = z.clone()
        costs = torch.full((len(z),), float('inf'), dtype=z.dtype, device=z.device)
        feasible = good.clone()
        for branch in rule.branches:
            option, possible = self._project_affine(z, branch, movable, scale, tolerance)
            cost = torch.linalg.vector_norm((option - reference) / scale[None, :], dim=1)
            choose = (~good) & possible & (cost < costs)
            best = torch.where(choose[:, None], option, best)
            costs = torch.where(choose, cost, costs)
            feasible |= possible & self._satisfied(option, branch, tolerance)
        if not bool(feasible.all()):
            raise RuntimeError(f'No feasible mutable affine branch for OR {rule.id}')
        return torch.where(good[:, None], z, best)

    @torch.no_grad()
    def project(self, candidate_raw, original_raw, mutable_mask=None, *,
                scale=None, passes=8, tolerance=1e-6):
        """Violation-driven cyclic projection for the current RTM catalog.

        The caller owns budget/type/boundary/monotonicity/plausibility closure.
        Does not silently restore arbitrary values or ignore unsupported rules.
        """
        if (candidate_raw.ndim != 2 or candidate_raw.shape != original_raw.shape
                or candidate_raw.shape[1] != self.dimension
                or candidate_raw.dtype != torch.float64
                or original_raw.dtype != torch.float64):
            raise ValueError('Expected aligned float64 raw [B,D] tensors')
        if not bool(torch.isfinite(candidate_raw).all() and torch.isfinite(original_raw).all()):
            raise ValueError('Nonfinite projection input')
        if scale is None:
            raise ValueError('scale required for standardized weighted-L2 correction')
        scale = torch.as_tensor(scale, device=candidate_raw.device, dtype=torch.float64).reshape(-1)
        if scale.numel() != self.dimension or not bool(torch.isfinite(scale).all() and (scale > 0).all()):
            raise ValueError('Invalid feature scales')
        if mutable_mask is None:
            movable = torch.ones(self.dimension, device=candidate_raw.device, dtype=torch.bool)
        else:
            movable = torch.as_tensor(mutable_mask, device=candidate_raw.device, dtype=torch.bool).reshape(-1)
            if movable.numel() != self.dimension:
                raise ValueError('Mutable mask dimension mismatch')
        if passes < 1:
            raise ValueError('passes must be >=1')
        z = candidate_raw.clone()
        z[:, ~movable] = original_raw[:, ~movable]
        initial = self.count_violations(z, original_raw, tolerance=tolerance)
        corrected_count = 0
        sweeps = 0
        for sweep in range(passes):
            sweeps = sweep + 1
            if not bool((self.count_violations(z, original_raw, tolerance=tolerance) > 0).any()):
                break
            for rule in self.rules:
                bad = ~self._satisfied(z, rule, tolerance)
                if not bool(bad.any()):
                    continue
                rows = bad.nonzero(as_tuple=True)[0]
                updated, possible = self._project_affine(z[rows], rule, movable, scale, tolerance)
                if not bool(possible.all()):
                    raise RuntimeError(f'No mutable coordinate to repair relational rule {rule.id}')
                z[rows] = updated
                corrected_count += len(rows)
            for rule in self.or_rules:
                before = self.count_violations(z, original_raw, tolerance=tolerance)
                z = self._repair_or(z, rule, movable, scale, candidate_raw, tolerance)
                corrected_count += int((before > 0).sum().item())
            z[:, ~movable] = original_raw[:, ~movable]
        final = self.count_violations(z, original_raw, tolerance=tolerance)
        self.last_stats = {
            'initial_violating_rows': int((initial > 0).sum().item()),
            'initial_violations': int(initial.sum().item()),
            'remaining_violating_rows': int((final > 0).sum().item()),
            'remaining_violations': int(final.sum().item()),
            'sweeps': sweeps,
            'row_rule_corrections': corrected_count,
        }
        # Remaining violations are reported to L2Repair, which handles safe
        # feasible fallback; never claim full feasibility from this local step.
        return z


def load_affine_relational_projector(loader=None, *, expected_rules=None,
                                     require_full_coverage=True):
    return AffineRelationalProjector.from_catalog(
        loader, expected_rules=expected_rules,
        require_full_coverage=require_full_coverage)
