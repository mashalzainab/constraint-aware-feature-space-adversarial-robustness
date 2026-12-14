"""Mutable-only RTM + 44 manual hard relational constraints.

This is a conservative *fixed-disjunction-mode* convex projection prototype.
Every manual relational rule is included: 42 are compiled as affine conjunctions
(with one feasible branch chosen for each disjunction); the remaining two
MZ/signature rules are immutable-only and checked by the original Python oracle.
Modes are selected from the original certified reference, NOT from attack data.
For the 44-rule claim, require an exact catalog match (fail closed).

The inner projected problem uses the existing batched sparse Dykstra engine.
Integer variables still use the engine's finite-mode heuristic, not exact MIQP.
Groups of samples with identical conditional modes are optimized together.

This file changes no existing source or baseline files.
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict, Counter
from time import perf_counter
from typing import Iterable
import numpy as np

from constrained_attack.batched_rtm_dykstra import BatchedRTMProjector
from constraint_mining.constraints import plausibility_manual_constraints_v3 as src
from constrained_attack.projections.affine_relational_projection import load_affine_relational_projector
from constrained_attack.projections.mutability_projection import load_observed_mutable_mask
from constrained_attack.projections.type_projection import load_type_projector
from constrained_attack.projections.boundary_projection import load_boundary_projector


@dataclass(frozen=True)
class LinearRule:
    id: str
    indices: tuple[int, ...]
    coefficients: tuple[float, ...]
    rhs: float
    equality: bool = False


@dataclass(frozen=True)
class Clause:
    terms: tuple[tuple[int, float], ...]  # sum(coeff * x[index]) <= rhs
    rhs: float
    strict: bool = False


@dataclass
class ManualProjectionResult:
    vectors: np.ndarray
    repaired: np.ndarray
    modes: list[str]
    statuses: list[str]
    repair_distance_scaled: np.ndarray
    budget_distance_scaled: np.ndarray
    elapsed_seconds: float
    diagnostics: dict


def _clause(terms, rhs, strict=False):
    d = defaultdict(float)
    for j, a in terms:
        d[int(j)] += float(a)
    return Clause(tuple(sorted((j, a) for j, a in d.items() if a != 0.0)), float(rhs), bool(strict))


def _neg(c):
    return _clause([(j, -a) for j, a in c.terms], -c.rhs, c.strict)


def _gap(rhs):
    # Conservative strict-inequality margin. Exact source semantics are decided
    # independently by validate_relational_constraints, not this approximation.
    return max(1e-8, 2.0 * abs(float(np.spacing(float(rhs)))))


def _value(c: Clause, x):
    return sum(a * float(x[j]) for j, a in c.terms)


def _satisfied(c, x):
    v = _value(c, x)
    return v < c.rhs if c.strict else v <= c.rhs + 1e-10


def _compiled(c, name):
    rhs = c.rhs - (_gap(c.rhs) if c.strict else 0.0)
    return LinearRule(name, tuple(j for j, _ in c.terms),
                      tuple(a for _, a in c.terms), rhs)







def _build_manual_rules():
    """Return mapping rule_code -> list of OR alternatives, each a conjunction.

    A rule without OR has one alternative containing all required inequalities.
    Branch selection later chooses a clause satisfied by the baseline x0.
    """
    I, D = src.IDX, src.DIR
    tol = float(src.RELATIONAL_TOLERANCE)
    t = float(src.HISTOGRAM_SUM_TOLERANCE)

    # Keep projected histogram sums slightly inside the validator's
    # permitted interval to avoid floating-point boundary rejections.
    hist_margin = 1e-6
    t_hist = max(0.0, t - hist_margin)

    result = {}

    def C(name):
        return int(I[name])

    def size(name):
        return int(D[name][0])

    def va(name):
        return int(D[name][1])

    def add(code, *alternatives):
        if code in result:
            raise ValueError('Duplicate manual relation ' + code)

        # Each alternative is a conjunction of clauses.
        result[code] = tuple(tuple(x) for x in alternatives)

    def le(i, j, gap=0.0):
        return _clause([(i, 1), (j, -1)], gap)

    def direct(i, op, rhs):
        if op == '<=':
            return _clause([(i, 1)], rhs)
        if op == '<':
            return _clause([(i, 1)], rhs, True)
        if op == '>=':
            return _clause([(i, -1)], -rhs)
        if op == '>':
            return _clause([(i, -1)], -rhs, True)
        raise ValueError(op)

    # ---------------------------------------------------------
    # Histogram normalization constraints
    # ---------------------------------------------------------
    # Original validator:
    #   1 - t <= sum(histogram) <= 1 + t
    #
    # Optimizer uses a slightly narrower interval:
    #   1 - t_hist <= sum(histogram) <= 1 + t_hist
    #
    # The original Python validator is NOT modified.
    # ---------------------------------------------------------

    for code, rg in (
        ('REL_BYTE_HISTOGRAM_SUM', 'HIST_RANGE'),
        ('REL_BYTEENTROPY_HISTOGRAM_SUM', 'BYTEENTROPY_RANGE'),
    ):
        r = getattr(src, rg)

        if isinstance(r, slice):
            indices = list(range(*r.indices(2568)))
        else:
            indices = list(r)

        add(
            code,
            (
                _clause(
                    [(j, 1) for j in indices],
                    1.0 + t_hist,
                ),
                _clause(
                    [(j, -1) for j in indices],
                    -(1.0 - t_hist),
                ),
            ),
        )

    # ---------------------------------------------------------
    # PE header relationships
    # ---------------------------------------------------------

    file_size = C('file_size')
    lfanew = C('header_dos_e_lfanew')

    image = C('header_sizeof_image')
    headers = C('header_sizeof_headers')
    entry = C('header_entrypoint')

    add(
        'REL_ELFANEW_OUTSIDE_FILE',
        (direct(file_size, '<=', 0),),
        (_clause(
            [(lfanew, 1), (file_size, -1)],
            0,
            True,
        ),),
    )

    add(
        'REL_IMAGE_NOT_LARGER_THAN_HEADERS',
        (direct(image, '<=', 0),),
        (direct(headers, '<=', 0),),
        (_clause(
            [(headers, 1), (image, -1)],
            -tol,
            True,
        ),),
    )

    add(
        'REL_ENTRYPOINT_OUTSIDE_IMAGE',
        (direct(image, '<=', 0),),
        (_clause(
            [(entry, 1), (image, -1)],
            0,
            True,
        ),),
    )

    # ---------------------------------------------------------
    # Section relationships
    # ---------------------------------------------------------

    hs = C('header_number_of_sections')
    ss = C('section_n_sections')

    add(
        'REL_SECTION_COUNT_MISMATCH',
        (
            le(hs, ss, tol),
            le(ss, hs, tol),
        ),
    )

    add(
        'REL_SECTION_SUBCOUNT_EXCEEDS_TOTAL',
        tuple(
            le(C(name), ss, tol)
            for name in (
                'section_n_zero_size',
                'section_n_empty_name',
                'section_n_rx',
                'section_n_w',
            )
        ),
    )

    # for code, first, second in (
    #     (
    #         'REL_SECTION_ENTROPY_MIN_MAX',
    #         'section_min_entropy',
    #         'section_max_entropy',
    #     ),
    #     (
    #         'REL_SECTION_SIZE_RATIO_MIN_MAX',
    #         'section_min_size_ratio',
    #         'section_max_size_ratio',
    #     ),
    #     (
    #         'REL_SECTION_VSIZE_RATIO_MIN_MAX',
    #         'section_min_vsize_ratio',
    #         'section_max_vsize_ratio',
    #     ),
    # ):
    #     add(
    #         code,
    #         (
    #             le(C(first), C(second), tol),
    #         ),
    #     )



    # Keep the exact manual-checker tolerance unchanged.
    # Compile a slightly stricter interior target to avoid
    # floating-point rejection at the feasibility boundary.
    ratio_margin = 1e-7

    for code, first, second in (
        (
            'REL_SECTION_ENTROPY_MIN_MAX',
            'section_min_entropy',
            'section_max_entropy',
        ),
        (
            'REL_SECTION_SIZE_RATIO_MIN_MAX',
            'section_min_size_ratio',
            'section_max_size_ratio',
        ),
        (
            'REL_SECTION_VSIZE_RATIO_MIN_MAX',
            'section_min_vsize_ratio',
            'section_max_vsize_ratio',
        ),
    ):
        internal_tol = (
            max(0.0, tol - ratio_margin)
            if code in {
                'REL_SECTION_SIZE_RATIO_MIN_MAX',
                'REL_SECTION_VSIZE_RATIO_MIN_MAX',
            }
            else tol
        )

        add(
            code,
            (
                le(C(first), C(second), internal_tol),
            ),
        )

    # ---------------------------------------------------------
    # Data directory relationships
    # ---------------------------------------------------------

    for name in src.DIR_ORDER:
        if name == 'SECURITY':
            continue

        dsize = size(name)
        dva = va(name)

        guard = (
            (direct(dsize, '<=', tol),),
            (direct(dva, '<=', tol),),
            (direct(image, '<=', tol),),
        )

        add(
            f'REL_DATADIR_{name}_OUTSIDE_IMAGE',
            *guard,
            (
                _clause(
                    [(dva, 1), (image, -1)],
                    0,
                    True,
                ),
            ),
        )

        add(
            f'REL_DATADIR_{name}_EXCEEDS_IMAGE',
            *guard,
            (
                le(image, dva, 0),
            ),
            (
                _clause(
                    [
                        (dva, 1),
                        (dsize, 1),
                        (image, -1),
                    ],
                    tol,
                ),
            ),
        )

    # ---------------------------------------------------------
    # Import relationships
    # ---------------------------------------------------------

    add(
        'REL_IMPORTS_WITHOUT_LIBRARIES',
        (
            direct(
                C('imports_num_imports'),
                '<=',
                tol,
            ),
        ),
        (
            direct(
                C('imports_num_libs'),
                '>',
                tol,
            ),
        ),
    )

    # ---------------------------------------------------------
    # Relocation relationships
    # ---------------------------------------------------------

    dyn = int(src.BLOCK['datadirectories']) + 33

    add(
        'REL_DYNAMIC_RELOCS_WITHOUT_RELOCS',
        (
            direct(dyn, '<', 0.5),
        ),
        (
            direct(
                C('datadir_has_relocs'),
                '>=',
                0.5,
            ),
        ),
    )

    # ---------------------------------------------------------
    # Immutable-only relational rules
    # ---------------------------------------------------------
    # These two rules are checked using the original Python
    # validator. They are not represented as affine constraints.
    # ---------------------------------------------------------

    immutable_only = {
        'REL_PE_FLAG_WITHOUT_MZ_START',
        'REL_MZ_START_DOS_MAGIC_DISAGREEMENT',
    }

    # ---------------------------------------------------------
    # Verify the complete 44-rule registry
    # ---------------------------------------------------------

    registered = {
        r['code']
        for r in src._rule_catalog()
        if (
            r['severity'] == 'hard'
            and r['evaluator'] == 'ember_v3_manual_relational'
        )
    }

    if (
        len(registered) != 44
        or set(result) | immutable_only != registered
    ):
        raise RuntimeError(
            f'44-rule registry mismatch: '
            f'source={len(registered)} '
            f'missing={sorted(registered - set(result) - immutable_only)} '
            f'extra={sorted(set(result) - registered)}'
        )

    return result, immutable_only




def _manual_failures(x):
    report = src.validate_relational_constraints(np.asarray(x, dtype=np.float64))
    return [str(entry['code']) for entry in report.get('hard_violations', [])]


def _mode_rules(x0, proposal, alternatives, mask):
    rules = []
    signature = []
    for code in sorted(alternatives):
        options = alternatives[code]
        eligible = [i for i, clauses in enumerate(options)
                    if all(_satisfied(c, x0) for c in clauses)]
        if not eligible:
            raise RuntimeError(f'No baseline-satisfying affine mode for {code}; '
                               'source rule and mathematical translation disagree')
        # Pick a mode retaining baseline feasibility while requiring the least
        # weighted projection of the PGD proposal (simple upper-bound heuristic).
        # For now prefer smallest violation, with deterministic ordering.
        def cost(i):
            return sum(max(0.0, _value(c, proposal)-c.rhs)**2
                       for c in options[i])
        selected = min(eligible, key=lambda i: (cost(i), i))
        signature.append(selected)
        for k, clause in enumerate(options[selected]):
            # If all involved features immutable, validation still applies.
            rules.append(_compiled(clause, f'MANUAL:{code}:mode{selected}:{k}'))
    return tuple(signature), rules


class ManualRelationalBatchedProjector:
    """Catalog-driven RTM + manual relational affine mode optimization.

    Conditional modes are selected for each sample and grouped for batching.
    No global disjunction search, no manual plausibility enforcement.
    """

    def __init__(self, scaler_scale, *, epsilon=1.0, device='cuda', sweeps=150,
                 chunk_size=128, transformation=None,
                 monotonic_increase=None, monotonic_decrease=None,
                 per_feature_epsilon_scaled=None):
        if transformation is not None:
            raise NotImplementedError('Manual relational pilot does not compile transformation monotonicity')
        self.scale = np.asarray(scaler_scale, dtype=np.float64)
        self.epsilon = float(epsilon)
        self.device = device
        self.sweeps = int(sweeps)
        self.chunk_size = int(chunk_size)
        self.mask = np.asarray(load_observed_mutable_mask(), dtype=bool)
        self.kinds = np.asarray(load_type_projector().kinds)
        bound = load_boundary_projector()
        self.lower, self.upper = np.asarray(bound.lower), np.asarray(bound.upper)
        rtm = load_affine_relational_projector(expected_rules=None, require_full_coverage=True)
        if rtm.or_rules: raise NotImplementedError('RTM OR expressions are unsupported')
        self.rtm = list(rtm.rules)
        self.manual_alternatives, self.immutable_only = _build_manual_rules()
        # Hard safety assertion: two omitted manual expressions may be omitted
        # from optimization only if all their dependencies really are immutable.
        signature_indices = [src.IDX[n] for n in (
            'general_is_pe', 'general_start_byte_0', 'general_start_byte_1',
            'header_dos_e_magic')]
        if np.any(self.mask[np.asarray(signature_indices, dtype=int)]):
            raise RuntimeError('MZ/signature rules involve mutable features; cannot omit from optimization')
        self.monotonic_increase = monotonic_increase
        self.monotonic_decrease = monotonic_decrease
        self.per_feature_epsilon_scaled = per_feature_epsilon_scaled
        self._cache = {}

    def _optimizer(self, signature, manual):
        if signature not in self._cache:
            self._cache[signature] = BatchedRTMProjector(
                self.mask, self.scale, self.kinds, self.lower.copy(), self.upper.copy(),
                self.rtm + manual, epsilon=self.epsilon,
                device=self.device, sweeps=self.sweeps, chunk_size=self.chunk_size,
                monotonic_increase=self.monotonic_increase,
                monotonic_decrease=self.monotonic_decrease,
                per_feature_epsilon_scaled=self.per_feature_epsilon_scaled)
        return self._cache[signature]

    def project(self, proposal, original):
        t0 = perf_counter()
        proposal = np.asarray(proposal, dtype=np.float64)
        original = np.asarray(original, dtype=np.float64)
        if proposal.ndim == 1: proposal = proposal[None, :]
        if original.ndim == 1: original = original[None, :]
        if proposal.shape != original.shape or proposal.ndim != 2 or proposal.shape[1] != 2568:
            raise ValueError('Expected matched raw feature matrices shaped (B, 2568)')
        if not np.isfinite(original).all() or not np.isfinite(proposal).all():
            raise ValueError('Non-finite raw feature values')
        B = len(original)
        groups = defaultdict(list)
        grouped_manual = {}
        for i in range(B):
            baseline = _manual_failures(original[i])
            if baseline:
                raise ValueError(f'Original row {i} violates manual relations: {baseline}')
            sig, rules = _mode_rules(original[i], proposal[i],
                                     self.manual_alternatives, self.mask)
            groups[sig].append(i)
            grouped_manual[sig] = rules
        out = original.copy()
        repaired = np.zeros(B, dtype=bool)
        modes = ['fallback_original']*B
        statuses = ['not_repaired']*B
        report = []
        rejected_rule_counts = Counter()
        rejected_sample_details = []
        for signature, indices in groups.items():
            idx = np.asarray(indices, dtype=int)
            opt = self._optimizer(signature, grouped_manual[signature])
            result = opt.project(proposal[idx], original[idx])
            for j, row_id in enumerate(idx):
                candidate = result.vectors[j]
                failures = _manual_failures(candidate)
                
                # Diagnose the first rejected ratio candidate in each project() call.
                ratio_names = (
                    ("section_min_size_ratio", "section_max_size_ratio"),
                    ("section_min_vsize_ratio", "section_max_vsize_ratio"),
                )

                ratio_codes = {
                    "REL_SECTION_SIZE_RATIO_MIN_MAX",
                    "REL_SECTION_VSIZE_RATIO_MIN_MAX",
                }

                if ratio_codes.intersection(failures) and not rejected_sample_details:

                    print("\n[RATIO PROJECTION DIAGNOSTIC]")
                    print("Sample:", int(row_id))
                    print("Inner repaired:", bool(result.repaired[j]))
                    print("Inner status:", result.statuses[j])
                    print("Inner mode:", result.mode[j])
                    print("Failed rules:", failures)
                    print("Manual tolerance:", src.RELATIONAL_TOLERANCE)

                    for min_name, max_name in ratio_names:
                        imin = int(src.IDX[min_name])
                        imax = int(src.IDX[max_name])

                        orig_min = float(original[row_id, imin])
                        orig_max = float(original[row_id, imax])

                        cand_min = float(candidate[imin])
                        cand_max = float(candidate[imax])

                        print(f"\n{min_name} <= {max_name}")
                        print("Indices:", imin, imax)
                        print("Mutable:", bool(self.mask[imin]), bool(self.mask[imax]))
                        print("Kinds:", self.kinds[imin], self.kinds[imax])

                        print(f"Original min: {orig_min:.17g}")
                        print(f"Original max: {orig_max:.17g}")
                        print(f"Candidate min: {cand_min:.17g}")
                        print(f"Candidate max: {cand_max:.17g}")

                        print(f"Original min-max residual: {orig_min-orig_max:.17g}")
                        print(f"Candidate min-max residual: {cand_min-cand_max:.17g}")

                    print("\nCompiled ratio clauses:")
                    for rule in grouped_manual[signature]:
                        if any(code in rule.id for code in ratio_codes):
                            print(
                                rule.id,
                                "indices=", rule.indices,
                                "coefficients=", rule.coefficients,
                                "rhs=", rule.rhs,
                            )

                    print("[END RATIO DIAGNOSTIC]\n", flush=True)
                                
                if "REL_BYTEENTROPY_HISTOGRAM_SUM" in failures:
                    r = src.BYTEENTROPY_RANGE

                    indices = (
                        np.arange(2568)[r]
                        if isinstance(r, slice)
                        else np.asarray(r, dtype=int)
                    )

                    candidate_sum = float(
                        np.sum(candidate[indices], dtype=np.float64)
                    )
                    original_sum = float(
                        np.sum(original[row_id, indices], dtype=np.float64)
                    )

                    tolerance = float(src.HISTOGRAM_SUM_TOLERANCE)

                    print(
                        f"[Histogram rejection] sample={row_id} "
                        f"original_sum={original_sum:.12f} "
                        f"candidate_sum={candidate_sum:.12f} "
                        f"lower={1.0 - tolerance:.12f} "
                        f"upper={1.0 + tolerance:.12f} "
                        f"deviation={candidate_sum - 1.0:+.12f}"
                    )
                    

                if failures:
                    rejected_rule_counts.update(failures)
                    rejected_sample_details.append({
                        "sample_index": int(row_id),
                        "failed_rules": failures,
                        "inner_repaired": bool(result.repaired[j]),
                        "inner_status": str(result.statuses[j]),
                        "inner_mode": str(result.mode[j]),
                    })
                if result.repaired[j] and not failures:
                    out[row_id] = candidate
                    repaired[row_id] = True
                    modes[row_id] = result.mode[j]
                    statuses[row_id] = result.statuses[j]
                else:
                    out[row_id] = original[row_id]
                    modes[row_id] = 'fallback_manual' if failures else 'fallback_optimizer'
                    statuses[row_id] = 'manual_rejected' if failures else 'optimizer_failed'
            report.append({'mode_signature': signature,
                           'rows': int(len(idx)),
                           'optimized_rules': len(opt.rules),
                           'rtm_rules': len(self.rtm),
                           'manual_affine_clauses': len(grouped_manual[signature]),
                           'inner_seconds': result.elapsed_seconds,
                           'repaired_before_manual_check': int(result.repaired.sum()),})
        # Final exact Python oracle, including the two immutable-only MZ rules.
        remaining = [_manual_failures(row) for row in out]
        if any(remaining):
            raise RuntimeError(f'Final manual checker rejected output: {remaining[:5]}')
        budget = np.linalg.norm((out[:, self.mask] - original[:, self.mask]) /
                                self.scale[self.mask], axis=1)
        repair_dist = np.linalg.norm((out[:, self.mask] - proposal[:, self.mask]) /
                                     self.scale[self.mask], axis=1)
        return ManualProjectionResult(out, repaired, modes, statuses, repair_dist,
                                      budget, perf_counter()-t0,
                                      {'num_samples':B, 'manual_hard_relational_rules':44,
                                       'manual_rules_affine_mode_compiled':42,
                                       'manual_immutable_only_python_checked':2,
                                       'rtm_rules':len(self.rtm),
                                       'groups':report, 'mode_groups':len(groups),
                                       'scope':'RTM + manual hard relational + types + boundaries + immutability + L2; '
                                               'no manual plausibility, no unscoped monotonicity',
                                       'limitation':'Fixed feasible OR branches; integer heuristic; exact Python oracle controls acceptance', 
                                       'rejected_rule_counts':dict(rejected_rule_counts),
                                       'rejected_sample_details':rejected_sample_details})
