"""Relational Template Mining (RTM): values-only relational constraint mining.

Section 4.2.4 and Appendix F. Candidate generation uses only feature values;
feature names are opaque identifiers used to build TabularBench ASTs.

Contents:
    stats                       significance score n * KL(v_obs || v_null) in bits
    data                        MiningData container and per-column statistics
    ast_utils                   evaluation and inspection of TabularBench ASTs
    candidate                   Candidate record
    relational_templates        pairwise and additive template generation
    relational_template_selection   held-out checks and redundancy elimination
    mine                        entry point: generation followed by selection
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import pandas as pd
from tabularbench.constraints.relation_constraint import BaseRelationConstraint
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union
import sympy
from tabularbench.constraints.constraints_backend_executor import (
    ConstraintsExecutor,
)
from tabularbench.constraints.numpy_backend import NumpyBackend
from tabularbench.constraints.relation_constraint import (
    AndConstraint,
    BaseRelationConstraint,
    Constant,
    ConstraintsNode,
    Count,
    EqualConstraint,
    Feature,
    LessConstraint,
    LessEqualConstraint,
    Log,
    ManySum,
    MathOperation,
    OrConstraint,
    SafeDivision,
    Value,
)
from typing import Any, Dict, Tuple
from collections import Counter
from itertools import combinations
from tabularbench.constraints.relation_constraint import (
    Constant, EqualConstraint, Feature, LessEqualConstraint, ManySum, SafeDivision,
)


# ======================================================================
# stats
# ======================================================================

LN2 = np.log(2.0)


def kl_bernoulli(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-15, 1 - 1e-15)
    q = np.clip(q, 1e-15, 1 - 1e-15)
    return p * np.log(p / q) + (1 - p) * np.log((1 - p) / (1 - q))


def surprise_bits(n: int, v_obs, v_null) -> np.ndarray:
    v_obs = np.asarray(v_obs, dtype=float)
    v_null = np.asarray(v_null, dtype=float)
    bits = n * kl_bernoulli(v_obs, v_null) / LN2
    return np.where(v_null > v_obs, bits, 0.0)


def null_violation_le(
    left: np.ndarray, right: np.ndarray, atol: float = 0.0, m: int = 4000
) -> float:
    """P(L' > R' + atol) for independent draws L' ~ left, R' ~ right."""
    rng = np.random.default_rng(0)
    if len(left) > m:
        left = rng.choice(left, m, replace=False)
    right_sorted = np.sort(right)
    below = np.searchsorted(right_sorted, left - atol, side="left")
    return float(below.mean() / len(right_sorted))


def pair_atol(x_scale: np.ndarray, rel: float = 1e-9) -> np.ndarray:
    return rel * (1.0 + np.abs(x_scale))


# ======================================================================
# data
# ======================================================================

@dataclass
class ColumnStats:
    min: np.ndarray
    max: np.ndarray
    is_integer: np.ndarray
    is_binary: np.ndarray
    is_constant: np.ndarray
    nonzero_rate: np.ndarray
    n_unique: np.ndarray  # capped at `unique_cap`
    mode: np.ndarray
    mode_rate: np.ndarray


@dataclass
class MiningData:
    name: str
    x_train: np.ndarray
    x_test: np.ndarray
    feature_names: List[str]
    expert: List[BaseRelationConstraint] = field(default_factory=list)
    metadata: Optional[pd.DataFrame] = None
    _stats: Optional[ColumnStats] = None

    @property
    def n_features(self) -> int:
        return self.x_train.shape[1]

    @property
    def stats(self) -> ColumnStats:
        if self._stats is None:
            self._stats = compute_stats(self.x_train)
        return self._stats

    def index(self) -> Dict[str, int]:
        return {n: i for i, n in enumerate(self.feature_names)}


def compute_stats(x: np.ndarray, unique_cap: int = 64) -> ColumnStats:
    x_min = x.min(axis=0)
    x_max = x.max(axis=0)
    is_integer = np.all(np.equal(np.mod(x, 1), 0), axis=0)
    is_constant = x_min == x_max
    is_binary = is_integer & (x_min >= 0) & (x_max <= 1) & ~is_constant
    nonzero_rate = (x != 0).mean(axis=0)

    n_unique = np.zeros(x.shape[1], dtype=int)
    mode = np.zeros(x.shape[1])
    mode_rate = np.zeros(x.shape[1])
    for j in range(x.shape[1]):
        values, counts = np.unique(x[:, j], return_counts=True)
        n_unique[j] = min(len(values), unique_cap)
        k = np.argmax(counts)
        mode[j] = values[k]
        mode_rate[j] = counts[k] / x.shape[0]

    return ColumnStats(
        min=x_min,
        max=x_max,
        is_integer=is_integer,
        is_binary=is_binary,
        is_constant=is_constant,
        nonzero_rate=nonzero_rate,
        n_unique=n_unique,
        mode=mode,
        mode_rate=mode_rate,
    )


# ======================================================================
# ast_utils
# ======================================================================

Number = Union[int, float, Fraction]


# ------------------------------------------------------------------ build


def _const(c: Number) -> Constant:
    if isinstance(c, Fraction):
        c = c.numerator if c.denominator == 1 else float(c)
    elif isinstance(c, float) and c.is_integer():
        c = int(c)
    return Constant(c)


def linear_value(terms: Sequence[Tuple[Number, str]]) -> Value:
    """sum(coef * Feature(name)); coefficients are expected positive."""
    parts: List[Value] = []
    for coef, name in terms:
        f = Feature(name)
        parts.append(f if coef == 1 else _const(coef) * f)
    if len(parts) == 1:
        return parts[0]
    return ManySum(parts)


def linear_relation(
    coefs: Dict[str, Number], const: Number, kind: str
) -> BaseRelationConstraint:
    """Build sum(coefs[f] * f) + const {== | <=} 0 as `pos <op> neg`.

    Positive terms go left, negative terms right, so exported constraints
    read like hand-written ones (e.g. a + b == c, a <= b + 1).
    """
    pos = [(c, f) for f, c in coefs.items() if c > 0]
    neg = [(-c, f) for f, c in coefs.items() if c < 0]
    const = Fraction(const) if not isinstance(const, float) else const
    left: Optional[Value] = linear_value(pos) if pos else None
    right: Optional[Value] = linear_value(neg) if neg else None
    if const > 0:
        left = _const(const) if left is None else left + _const(const)
    elif const < 0:
        right = _const(-const) if right is None else right + _const(-const)
    left = Constant(0) if left is None else left
    right = Constant(0) if right is None else right
    if kind == "eq":
        return EqualConstraint(left, right)
    return LessEqualConstraint(left, right)


# --------------------------------------------------------------- evaluate


def violation(
    constraint: BaseRelationConstraint,
    x: np.ndarray,
    feature_names: Sequence[str],
) -> np.ndarray:
    """Per-row violation using tabularbench's numpy backend (0 = holds)."""
    executor = ConstraintsExecutor(
        constraint, NumpyBackend(), feature_names=tuple(feature_names)
    )
    with np.errstate(all="ignore"):
        out = np.asarray(executor.execute(x), dtype=np.float64)
    if out.ndim == 0 or out.shape[0] != x.shape[0]:
        out = np.broadcast_to(out, (x.shape[0],)).copy()
    return np.nan_to_num(out, nan=np.inf)


def violation_rate(
    constraint: BaseRelationConstraint,
    x: np.ndarray,
    feature_names: Sequence[str],
    tol: float = 0.0,
) -> float:
    return float(np.mean(violation(constraint, x, feature_names) > tol))


# ----------------------------------------------------------------- render


def _name(fid: Union[int, str], names: Optional[Sequence[str]]) -> str:
    if isinstance(fid, str) or names is None:
        return str(fid)
    return names[fid]


def to_source(
    node: ConstraintsNode, names: Optional[Sequence[str]] = None
) -> str:
    """Render as Python code in tabularbench's constraint DSL."""

    def r(n: ConstraintsNode) -> str:
        if isinstance(n, Constant):
            return f"Constant({n.constant!r})"
        if isinstance(n, Feature):
            return f'Feature("{_name(n.feature_id, names)}")'
        if isinstance(n, MathOperation):
            return f"({r(n.left_operand)} {n.operator} {r(n.right_operand)})"
        if isinstance(n, ManySum):
            if len(n.operands) > 6:
                return f"ManySum([{', '.join(r(o) for o in n.operands)}])"
            return "(" + " + ".join(r(o) for o in n.operands) + ")"
        if isinstance(n, SafeDivision):
            return (
                f"SafeDivision({r(n.dividend)}, {r(n.divisor)}, "
                f"{r(n.fill_value)})"
            )
        if isinstance(n, Log):
            if n.safe_value is None:
                return f"Log({r(n.operand)})"
            return f"Log({r(n.operand)}, safe_value={r(n.safe_value)})"
        if isinstance(n, Count):
            ops = ", ".join(r(o) for o in n.operands)
            return f"Count([{ops}], inverse={n.inverse})"
        if isinstance(n, LessEqualConstraint):
            return f"{r(n.left_operand)} <= {r(n.right_operand)}"
        if isinstance(n, LessConstraint):
            return f"{r(n.left_operand)} < {r(n.right_operand)}"
        if isinstance(n, EqualConstraint):
            if n.tolerance is None:
                return f"{r(n.left_operand)} == {r(n.right_operand)}"
            return (
                f"EqualConstraint({r(n.left_operand)}, "
                f"{r(n.right_operand)}, {r(n.tolerance)})"
            )
        if isinstance(n, OrConstraint):
            return " | ".join(f"({r(o)})" for o in n.operands)
        if isinstance(n, AndConstraint):
            return " & ".join(f"({r(o)})" for o in n.operands)
        raise NotImplementedError(type(n))

    return r(node)


def features_of(
    node: ConstraintsNode, names: Optional[Sequence[str]] = None
) -> Set[str]:
    out: Set[str] = set()

    def walk(n: object) -> None:
        if isinstance(n, Feature):
            out.add(_name(n.feature_id, names))
            return
        for attr in (
            "left_operand",
            "right_operand",
            "operand",
            "dividend",
            "divisor",
            "fill_value",
            "safe_value",
            "tolerance",
        ):
            child = getattr(n, attr, None)
            if child is not None:
                walk(child)
        for child in getattr(n, "operands", []) or []:
            walk(child)

    walk(node)
    return out


# ------------------------------------------------------------------ sympy

SafeDiv = sympy.Function("SafeDiv")
SafeLog = sympy.Function("SafeLog")
CountNe = sympy.Function("CountNe")
CountEq = sympy.Function("CountEq")

# (op, expr): the relation is `expr op 0`, op in {"le", "lt", "eq"};
# ("or" / "and", [children]) for boolean combinations.
Relation = Tuple[str, object]


def _num(c: Number) -> sympy.Expr:
    if isinstance(c, (int, Fraction)):
        return sympy.Rational(c)
    return sympy.nsimplify(c, rational=True, tolerance=1e-12)


def to_sympy(
    node: ConstraintsNode, names: Optional[Sequence[str]] = None
) -> Union[sympy.Expr, Relation]:
    def v(n: ConstraintsNode) -> sympy.Expr:
        if isinstance(n, Constant):
            return _num(n.constant)
        if isinstance(n, Feature):
            return sympy.Symbol(_name(n.feature_id, names))
        if isinstance(n, MathOperation):
            a, b = v(n.left_operand), v(n.right_operand)
            return {
                "+": lambda: a + b,
                "-": lambda: a - b,
                "*": lambda: a * b,
                "/": lambda: a / b,
                "**": lambda: a**b,
                "%": lambda: sympy.Mod(a, b),
            }[n.operator]()
        if isinstance(n, ManySum):
            return sympy.Add(*[v(o) for o in n.operands])
        if isinstance(n, SafeDivision):
            return SafeDiv(v(n.dividend), v(n.divisor), v(n.fill_value))
        if isinstance(n, Log):
            if n.safe_value is None:
                return sympy.log(v(n.operand))
            return SafeLog(v(n.operand), v(n.safe_value))
        if isinstance(n, Count):
            fn = CountNe if n.inverse else CountEq
            args = []
            for o in n.operands:
                if not isinstance(o, EqualConstraint):
                    raise NotImplementedError("Count over non-equality")
                args.append(sympy.Tuple(v(o.left_operand), v(o.right_operand)))
            return fn(*sorted(args, key=sympy.default_sort_key))
        raise NotImplementedError(type(n))

    if isinstance(node, (OrConstraint, AndConstraint)):
        op = "or" if isinstance(node, OrConstraint) else "and"
        return (op, [to_sympy(o, names) for o in node.operands])
    if isinstance(node, LessEqualConstraint):
        return ("le", v(node.left_operand) - v(node.right_operand))
    if isinstance(node, LessConstraint):
        return ("lt", v(node.left_operand) - v(node.right_operand))
    if isinstance(node, EqualConstraint):
        return ("eq", v(node.left_operand) - v(node.right_operand))
    return v(node)


# ======================================================================
# candidate
# ======================================================================

@dataclass
class Candidate:
    constraint: BaseRelationConstraint
    kind: str
    miner: str
    features: Tuple[str, ...]
    # Surprise of the constraint holding under a column-independence null,
    # in bits (higher = less likely to be accidental). inf for equalities.
    bits: float = float("inf")
    violation_rate: float = 0.0
    info: Dict[str, Any] = field(default_factory=dict)

    def source(self) -> str:
        return to_source(self.constraint)


# ======================================================================
# relational_templates
# ======================================================================

def _bad_and_null(a, b, perm, *, equality, atol):
    if equality:
        return np.abs(a - b) > atol, np.abs(a - b[perm]) > atol
    return a > b + atol, a > b[perm] + atol


def _score(bad, null, min_bits, null_min_rate, n):
    observed = float(np.mean(bad))
    null_rate = float(np.mean(null))
    if null_rate < null_min_rate or null_rate <= observed:
        return 0., observed, null_rate
    return float(surprise_bits(n, observed, null_rate)), observed, null_rate


def _numerical_neighbors(x, columns, stats, *, sample, neighbor_count, corr_min):
    """Shortlist candidates from observed co-variation and median proximity.

    This is a scalable proposal heuristic, not a proof of dependency. Features
    with different integer/continuous types are not mixed for aggregates.
    """
    n, d = x.shape
    xc = np.asarray(x[sample][:, columns], dtype=np.float64)
    median = np.median(xc, axis=0)
    spread = np.std(xc, axis=0)
    z = (xc - np.mean(xc, axis=0)) / np.maximum(spread, 1e-12)
    z = np.clip(z, -8.0, 8.0)
    z = np.asarray(z, dtype=np.float32)
    length = np.maximum(np.linalg.norm(z, axis=0), 1e-12)
    z /= length
    # Matrix size scales as d^2, independently of the number of training rows.
    corr = z.T @ z
    np.fill_diagonal(corr, 0)
    neighbors = {}
    for pos, col in enumerate(columns):
        eligible = np.flatnonzero(stats.is_integer[columns] == stats.is_integer[col])
        eligible = eligible[eligible != pos]
        if len(eligible) == 0:
            neighbors[int(col)] = []
            continue
        strengths = np.abs(corr[pos, eligible])
        valid = eligible[strengths >= corr_min]
        if len(valid):
            order = np.argsort(-np.abs(corr[pos, valid]), kind='stable')[:neighbor_count]
            selected = valid[order]
        else:
            selected = np.empty(0, dtype=int)
        # Local numerical profile similarity gives a second route to proposal,
        # including bounded orderings with modest Pearson correlation.
        medscale = np.log1p(np.abs(median[eligible]))
        distances = np.abs(medscale - np.log1p(abs(median[pos])))
        near = eligible[np.argsort(distances, kind='stable')[:max(2, neighbor_count // 2)]]
        neighbors[int(col)] = [int(columns[k]) for k in dict.fromkeys(np.r_[selected, near])]
    return neighbors


def mine_relational_templates(
    data: MiningData,
    *,
    use_names: bool = False,
    groups=None,
    max_viol: float = 0.0,
    min_bits: float = 32.0,
    atol: float = 1e-6,
    seed: int = 0,
    neighbor_count: int = 12,
    corr_min: float = 0.25,
    probe_rows: int = 128,
    score_rows: int = 2048,
    max_candidates: int = 1200,
    max_aggregate_targets: int = 1200,
    null_min_rate: float = 0.02,
    max_group_size: int = 4,
    max_group_extensions: int = 300,
    max_ratio_targets: int = 96,
    max_ratio_denominators: int = 8,
    ratio_probe_rows: int = 16,
    ratio_min_nonzero: int = 30,
    ratio_zero_max_fraction: float = 0.95,
    **unused,
):
    """Return discovery-supported candidates; held-out selection is downstream.

    All filtering uses numerical values. `use_names` is accepted for API
    compatibility but has NO effect; explicit `groups` are ignored by design.
    For unbiased assessment, reserve `data.x_test` until candidate selection.
    """
    x = np.asarray(data.x_train)
    if x.ndim != 2 or x.shape[0] < 4 or not np.isfinite(x).all():
        raise ValueError('RTM requires finite 2D discovery data')
    if not 0 <= max_viol < 1 or atol < 0 or not 0 < null_min_rate < 1:
        raise ValueError('Invalid mining thresholds')
    if not 2 <= max_group_size <= 6 or max_group_extensions < 0:
        raise ValueError('Invalid aggregate support limits')
    rng = np.random.default_rng(seed)
    n, d = x.shape
    st, names = data.stats, data.feature_names
    columns = np.flatnonzero(~st.is_constant)
    audit = Counter()
    data.rtm_audit = audit
    if len(columns) < 2:
        return []
    probe = np.sort(rng.choice(n, min(n, probe_rows), replace=False))
    score = np.sort(rng.choice(n, min(n, score_rows), replace=False))
    perm_score = rng.permutation(len(score))
    perm_full = rng.permutation(n)
    neighbors = _numerical_neighbors(x, columns, st, sample=score,
                                     neighbor_count=neighbor_count, corr_min=corr_min)
    audit['nonconstant_columns'] = len(columns)
    audit['neighbor_pairs'] = sum(len(v) for v in neighbors.values())
    candidates = []
    seen = set()

    def add(kind, features, expr, bits, rate, null_rate):
        key = (kind, tuple(features))
        if key in seen:
            return
        seen.add(key)
        candidates.append(Candidate(expr, kind=kind, miner='relational_templates',
                                    features=tuple(names[j] for j in features),
                                    bits=float(bits), violation_rate=float(rate),
                                    info={'template': kind, 'discovery_violation': float(rate),
                                          'null_violation': float(null_rate),
                                          'candidate_generation': 'values_only'}))
        audit['generated_' + kind] += 1

    def evaluate(left_probe, right_probe, left_score, right_score,
                 left_full, right_full, *, equality):
        # Strict zero-violation filtering is applied on discovery data.
        if np.mean((np.abs(left_probe-right_probe) > atol) if equality
                   else (left_probe > right_probe + atol)) > max_viol:
            audit['rejected_probe'] += 1
            return None
        bad_s, null_s = _bad_and_null(left_score, right_score, perm_score,
                                      equality=equality, atol=atol)
        bits_s, rate_s, null_rate_s = _score(bad_s, null_s, 0, null_min_rate,
                                            len(score))
        # Require non-vacuity on an independent-column shuffle before full scan.
        if rate_s > max_viol or null_rate_s < null_min_rate:
            audit['rejected_score'] += 1
            return None
        bad, null = _bad_and_null(left_full, right_full, perm_full,
                                  equality=equality, atol=atol)
        bits, rate, null_rate = _score(bad, null, min_bits, null_min_rate, n)
        if rate > max_viol or bits < min_bits:
            audit['rejected_discovery_or_null'] += 1
            return None
        return bits, rate, null_rate

    # Identify exact equalities and bounded orderings among numeric-neighbor
    # pairs. No strings, feature names, or semantic mappings are accessed.
    pairs = sorted({tuple(sorted((i, j))) for i, js in neighbors.items()
                    for j in js if i != j})
    pair_budget = max(1, max_candidates // 2)
    for i, j in pairs:
        if len(candidates) >= pair_budget:
            audit['truncated_at_max_candidates'] += 1
            break
        left, right = x[:, i], x[:, j]
        equal_result = evaluate(left[probe], right[probe], left[score], right[score],
                                left, right, equality=True)
        if equal_result is not None:
            add('template_equal', (i, j),
                EqualConstraint(Feature(names[i]), Feature(names[j]), Constant(atol)),
                *equal_result)
            continue
        for a, b in ((i, j), (j, i)):
            # Reject inequality implied by observed marginal bounds.
            if st.max[a] <= st.min[b] + atol:
                audit['bound_implied_pair'] += 1
                continue
            result = evaluate(x[probe, a], x[probe, b], x[score, a], x[score, b],
                              x[:, a], x[:, b], equality=False)
            if result is not None:
                add('template_order_le', (a, b),
                    LessEqualConstraint(Feature(names[a]), Feature(names[b])), *result)

    # Search small additive supports numerically, without column-name groups.
    # For each target, only its top correlated candidates can participate.
    # Distribute the target budget across the entire feature matrix; never
    # prefer low indices merely because of column ordering.
    aggregate_targets = columns
    if len(columns) > max_aggregate_targets:
        positions = np.linspace(0, len(columns) - 1, max_aggregate_targets, dtype=int)
        aggregate_targets = columns[np.unique(positions)]
    checked_targets = 0
    for target in aggregate_targets:
        if len(candidates) >= max_candidates:
            audit['truncated_at_max_candidates'] += 1
            break
        checked_targets += 1
        if st.min[target] < -atol:
            continue
        options = [j for j in neighbors[int(target)]
                   if j != target and st.min[j] >= -atol and not st.is_constant[j]
                   and st.is_integer[j] == st.is_integer[target]]
        if len(options) < 2:
            continue
        yprobe, yscore, y = x[probe, target], x[score, target], x[:, target]
        for a, b in combinations(options, 2):
            if len(candidates) >= max_candidates:
                break
            pa = x[probe, a] + x[probe, b]
            if np.min(pa) < -atol:
                continue
            ps = x[score, a] + x[score, b]
            # Equality then inequality. A sum of nonnegative terms below a
            # target is tested for true joint dependence via shuffled target.
            for kind, equality in (('template_sum_equal', True), ('template_sum_le', False)):
                if not equality and st.max[a] + st.max[b] <= st.min[target] + atol:
                    audit['bound_implied_aggregate'] += 1
                    continue
                if not equality and np.mean(pa > yprobe + atol) > max_viol:
                    continue
                if equality and np.mean(np.abs(pa-yprobe) > atol) > max_viol:
                    continue
                total = x[:, a] + x[:, b]
                result = evaluate(pa, yprobe, ps, yscore, total, y, equality=equality)
                if result is None:
                    continue
                expr = ManySum([Feature(names[a]), Feature(names[b])])
                ast = (EqualConstraint(expr, Feature(names[target]), Constant(atol))
                       if equality else LessEqualConstraint(expr, Feature(names[target])))
                add(kind, (a, b, int(target)), ast, *result)
        audit['aggregate_targets_checked'] += 1
    audit['aggregate_targets_sampled'] = len(aggregate_targets)

    # Grow only from independently validated two-source proposals. The
    # extension itself is tested against the discovery data and a shuffled
    # target; the parent inequality alone does not imply a larger sum.
    if max_group_size > 2 and max_group_extensions:
        seeds = [c for c in candidates if c.kind in ('template_sum_equal', 'template_sum_le')]
        attempted = set()
        frontier = [(tuple(sorted(data.index()[f] for f in c.features[:-1])),
                     data.index()[c.features[-1]]) for c in seeds]
        for size in range(3, max_group_size + 1):
            if not frontier or audit['group_extensions_checked'] >= max_group_extensions:
                break
            next_frontier = []
            for support, target in frontier:
                # Target-neighbors are only a numerical shortlist; no names.
                options = [int(j) for j in neighbors[int(target)]
                           if j not in support and j != target and st.min[j] >= -atol
                           and st.is_integer[j] == st.is_integer[target]]
                for extra in options:
                    if audit['group_extensions_checked'] >= max_group_extensions:
                        break
                    new_support = tuple(sorted((*support, extra)))
                    key = (new_support, int(target))
                    if key in attempted:
                        continue
                    attempted.add(key)
                    audit['group_extensions_checked'] += 1
                    lhs_probe = np.sum(x[probe][:, new_support], axis=1)
                    rhs_probe = x[probe, target]
                    if np.mean(lhs_probe > rhs_probe + atol) > max_viol:
                        continue
                    lhs_score = np.sum(x[score][:, new_support], axis=1)
                    lhs_full = np.sum(x[:, new_support], axis=1)
                    for kind, eq in (('template_sum_equal', True), ('template_sum_le', False)):
                        if eq and np.mean(np.abs(lhs_probe-rhs_probe) > atol) > max_viol:
                            continue
                        if not eq and sum(st.max[j] for j in new_support) <= st.min[target] + atol:
                            audit['bound_implied_aggregate'] += 1
                            continue
                        result = evaluate(lhs_probe, rhs_probe, lhs_score, x[score, target],
                                          lhs_full, x[:, target], equality=eq)
                        if result is None:
                            continue
                        lhs_ast = ManySum([Feature(names[j]) for j in new_support])
                        ast = (EqualConstraint(lhs_ast, Feature(names[target]), Constant(atol))
                               if eq else LessEqualConstraint(lhs_ast, Feature(names[target])))
                        add(kind, (*new_support, int(target)), ast, *result)
                        if (new_support, target) not in next_frontier:
                            next_frontier.append((new_support, target))
            frontier = next_frontier

    # SafeDivision target c = a / b (zero denominator -> observed constant f).
    # Probe c*b against potential numerator columns, without any name hints.
    # The denominator and target must both be non-degenerate.
    if max_ratio_targets > 0 and max_ratio_denominators > 0:
        ratio_targets = columns[~st.is_integer[columns]]
        if len(ratio_targets) > max_ratio_targets:
            ratio_targets = ratio_targets[np.unique(np.linspace(
                0, len(ratio_targets)-1, max_ratio_targets, dtype=int))]
        rp = np.sort(rng.choice(n, min(n, ratio_probe_rows), replace=False))
        pool_cols = np.asarray(columns, dtype=int)
        for c in ratio_targets:
            if len(candidates) >= max_candidates:
                audit['truncated_at_max_candidates'] += 1
                break
            # Neighbors alone may miss a denominator that has weak marginal
            # correlation with a quotient. Fill spare slots from a
            # deterministic, value-independent spread across numeric columns.
            denominators = [j for j in neighbors[int(c)] if j != c][:max_ratio_denominators]
            if len(denominators) < max_ratio_denominators:
                remaining = [int(j) for j in pool_cols if j != c and j not in denominators]
                slots = min(max_ratio_denominators-len(denominators), len(remaining))
                if slots:
                    for pos in np.unique(np.linspace(0, len(remaining)-1, slots, dtype=int)):
                        denominators.append(remaining[int(pos)])
            for b in denominators:
                if b == c:
                    continue
                denom = x[:, b]
                nonzero = denom != 0
                if np.count_nonzero(nonzero) < ratio_min_nonzero or (1 - nonzero.mean()) > ratio_zero_max_fraction:
                    audit['ratio_denominator_rejected'] += 1
                    continue
                probe_nonzero = rp[nonzero[rp]]
                if len(probe_nonzero) < 3:
                    continue
                products = x[probe_nonzero, c] * x[probe_nonzero, b]
                # Subtract before comparing to avoid precision loss for large values.
                near = np.all(np.abs(x[np.ix_(probe_nonzero, pool_cols)] - products[:, None])
                              <= atol, axis=0)
                for a in pool_cols[near]:
                    if len(candidates) >= max_candidates:
                        break
                    if a in (c, b):
                        continue
                    audit['ratio_probe_matched'] += 1
                    numerator = x[:, a]
                    ratio = np.zeros(n, dtype=np.float64)
                    np.divide(numerator, denom, out=ratio, where=nonzero)
                    if not np.all(np.isfinite(ratio)):
                        continue
                    zero_rows = ~nonzero
                    if zero_rows.any():
                        fill = float(x[np.flatnonzero(zero_rows)[0], c])
                        if np.any(np.abs(x[zero_rows, c] - fill) > atol):
                            audit['ratio_inconsistent_fill'] += 1
                            continue
                        ratio[zero_rows] = fill
                    else:
                        fill = 0.0  # unused on observed data; still deterministic AST
                    if np.count_nonzero(nonzero & (np.abs(numerator) > atol)) < ratio_min_nonzero:
                        continue
                    observed_bad = np.abs(x[:, c] - ratio) > atol
                    if np.mean(observed_bad) > max_viol:
                        audit['ratio_discovery_rejected'] += 1
                        continue
                    # Shuffle target only, holding numerator/denominator joint
                    # observations fixed. This tests dependence, not coincident
                    # relationships from marginal bounds.
                    null_bad = np.abs(x[perm_full, c] - ratio) > atol
                    bits, rate, null_rate = _score(observed_bad, null_bad,
                                                   min_bits, null_min_rate, n)
                    if bits < min_bits:
                        audit['ratio_null_rejected'] += 1
                        continue
                    expr = EqualConstraint(
                        Feature(names[c]),
                        SafeDivision(Feature(names[a]), Feature(names[b]), Constant(fill)),
                        Constant(atol),
                    )
                    add('template_ratio_equal', (int(c), int(a), int(b)), expr,
                        bits, rate, null_rate)

    audit['returned_candidates'] = len(candidates)
    return candidates


# ======================================================================
# relational_template_selection
# ======================================================================

def _coefficients(c, index):
    coef = np.zeros(len(index), dtype=float)
    if c.kind in ('template_equal', 'template_order_le'):
        coef[index[c.features[0]]] += 1
        coef[index[c.features[1]]] -= 1
        return ('eq' if c.kind == 'template_equal' else 'le'), coef
    for feat in c.features[:-1]:
        coef[index[feat]] += 1
    coef[index[c.features[-1]]] -= 1
    return ('eq' if c.kind == 'template_sum_equal' else 'le'), coef


def _box_implied(kind, a, lower, upper, tol):
    hi = float(np.where(a >= 0, a * upper, a * lower).sum())
    if kind == 'le':
        return hi <= tol
    lo = float(np.where(a >= 0, a * lower, a * upper).sum())
    return lo >= -tol and hi <= tol


def _implied_lp(kind, a, constraints, lower, upper, tol):
    """Continuous-relaxation implication: only remove when PROVEN.

    A linear-program relaxation contains all typed/discrete feasible points,
    so proving implication in it is safe; failure merely retains the rule.
    """
    try:
        from scipy.optimize import linprog
    except ImportError:
        return False
    eq = [v for k, v in constraints if k == 'eq']
    le = [v for k, v in constraints if k == 'le']
    args = dict(
        A_eq=np.asarray(eq) if eq else None,
        b_eq=np.zeros(len(eq)) if eq else None,
        A_ub=np.asarray(le) if le else None,
        b_ub=np.zeros(len(le)) if le else None,
        bounds=list(zip(lower.tolist(), upper.tolist())),
        method='highs',
    )
    res = linprog(-a, **args)
    if not res.success or -res.fun > tol:
        return False
    if kind == 'eq':
        res = linprog(a, **args)
        return bool(res.success and -res.fun <= tol)
    return True


def select_relational_templates(data, candidates, *, max_viol=0.0, atol=1e-6,
                                implication=True, max_lp_rules=40):
    """Return all candidates with a status; only accepted enter the catalog.

    LP implication for up to ``max_lp_rules`` survivor rules avoids O(r^2)
    expensive solver checks on huge catalogs. Later candidates are retained
    conservatively if the cutoff is reached.
    """
    index = data.index()
    st = data.stats
    accepted = []
    sources = set()
    for c in sorted(candidates, key=lambda z: (z.kind != 'template_equal', z.kind != 'template_sum_equal', -z.bits)):
        source = c.source()
        if source in sources:
            c.info['status'] = 'duplicate'
            continue
        sources.add(source)
        # Evaluating native AST protects against serialization/AST errors.
        try:
            train = float(np.mean(violation(c.constraint, data.x_train, data.feature_names) > 0))
            test = float(np.mean(violation(c.constraint, data.x_test, data.feature_names) > 0))
        except Exception as exc:
            c.info.update(status='evaluation_error', error=str(exc))
            continue
        c.info.update(train_violation=train, test_violation=test)
        if train > max_viol:
            c.info['status'] = 'rejected_discovery'
            continue
        if test > max_viol:
            c.info['status'] = 'rejected_heldout'
            continue
        if c.kind == 'template_ratio_equal':
            # Non-affine SafeDivision: use independent held-out evaluation,
            # but never apply an invalid affine implication test.
            c.info['status'] = 'accepted'
            continue
        kind, a = _coefficients(c, index)
        if _box_implied(kind, a, st.min, st.max, atol):
            c.info['status'] = 'bound_implied'
            continue
        if implication and accepted and len(accepted) <= max_lp_rules:
            if _implied_lp(kind, a, accepted, st.min, st.max, atol):
                c.info['status'] = 'redundant'
                continue
        c.info['status'] = 'accepted'
        accepted.append((kind, a))
    # Exact graph-theoretic pruning of transitive pairwise orderings. It is
    # independent of column names and does not require any solver. Each edge
    # is removed only when an alternative accepted path already entails it.
    edges = {}
    for c in candidates:
        if c.info.get('status') == 'accepted' and c.kind == 'template_order_le':
            edges[(c.features[0], c.features[1])] = c
    neighbors = {}
    for u, v in edges:
        neighbors.setdefault(u, set()).add(v)

    def alternative_path(start, end):
        stack = [node for node in neighbors.get(start, ()) if node != end]
        seen = {start}
        while stack:
            node = stack.pop()
            if node == end:
                return True
            if node in seen:
                continue
            seen.add(node)
            stack.extend(neighbors.get(node, ()))
        return False

    for (u, v), c in edges.items():
        if alternative_path(u, v):
            c.info['status'] = 'redundant_transitive'
    return candidates


# ======================================================================
# rtm
# ======================================================================

def mine(data: MiningData, *, max_viol: float = 0.0, margin_bits: float = 10.0):
    """Return all RTM candidates, each annotated with a selection status."""
    min_bits = 2 * np.log2(data.n_features) + margin_bits
    candidates = mine_relational_templates(
        data, use_names=False, max_viol=max_viol, min_bits=min_bits,
    )
    return select_relational_templates(data, candidates, max_viol=max_viol)
