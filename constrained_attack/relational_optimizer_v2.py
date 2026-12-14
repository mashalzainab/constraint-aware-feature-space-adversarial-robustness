"""EMBER-v2 mutable-only RTM + manual hard relational projector.

The v2 analogue of constrained_attack.manual_relational_optimizer
(ManualRelationalBatchedProjector), for the 2381-dim EMBER-v2 feature space.

The exact v2 relational validator
(constraint_mining.constraints.plausibility_manual_constraints_v2
.validate_relational_constraints) emits nine HARD relational codes:

  affine-compilable (6):
    REL_BYTE_HISTOGRAM_SUM            sum(byte histogram) ~ 1
    REL_BYTEENTROPY_HISTOGRAM_SUM     sum(byte-entropy histogram) ~ 1
    REL_PRINTABLE_DISTRIBUTION_SUM    sum(printable dist) ~ 1 (or ~0), conditional
    REL_STRING_MINIMUM_LENGTH         printables >= 5*numstrings, conditional
    REL_NONPOSITIVE_FILE_SIZE         file_size > 0
    REL_SECTION_SUBCOUNT_EXCEEDS_TOTAL   sub-counts <= section count

  non-affine (3), handled by freezing the scalar features they hinge on:
    REL_STRING_AVERAGE_LENGTH         avlength == printables / numstrings (ratio)
    REL_IMPORT_COUNT_WITHOUT_HASHES   import_count>0 => some import hash bin != 0
    REL_EXPORT_COUNT_WITHOUT_HASHES   export_count>0 => some export hash bin != 0

The six affine rules are compiled into OR-mode affine clauses; for each sample
the branch satisfied by the certified baseline x0 is selected (exactly the v3
mechanism). The three non-affine rules are neutralized by freezing
{numstrings, printables, avlength, general_num_imports, general_num_exports}
at their baseline values (per_feature_epsilon_scaled = 0), so a feasible
baseline keeps satisfying them regardless of how the mutable features move.

Acceptance is decided by the EXACT v2 Python validator, never by the affine
approximation: a repaired vector is accepted only if the inner projector
certified it AND the v2 validator reports no hard relational violation, else
the row falls back to its original. The projector therefore never emits an
infeasible vector; a coarse affine compilation only lowers repair success.

LIMITATION: the import/export count-without-hashes rules are preserved only
through freezing the counts; if a baseline already has count>0 the required
"some hash bin stays nonzero" is left to the exact validator (the projection
does not pin a bin). Such rows simply fall back when the validator rejects.

Interface: matches ManualRelationalBatchedProjector — exposes `.mask` and a
`.project(proposal, original)` returning an object with
`.vectors/.repaired/.statuses/.modes/.diagnostics`, so it drops into
rq_experiments.pgd.gradient_pgd unchanged.
"""
from __future__ import annotations

from collections import defaultdict, Counter
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from constrained_attack.batched_rtm_dykstra import BatchedRTMProjector

from features.v2_constants import (
    DIM as DIM_V2,
    IDX,
    SUBRANGES,
    HIST_RANGE,
    BYTEENTROPY_RANGE,
)

from constraint_mining.constraints.plausibility_manual_constraints_v2 import (
    RELATIONAL_TOLERANCE,
    HISTOGRAM_SUM_TOLERANCE,
    validate_relational_constraints as _v2_validate_relational,
)


# ---------------------------------------------------------------------------
# Generic affine-clause machinery (self-contained; mirrors the v3 helpers)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LinearRule:
    id: str
    indices: tuple
    coefficients: tuple
    rhs: float
    equality: bool = False


@dataclass(frozen=True)
class Clause:
    terms: tuple          # ((index, coeff), ...): sum(coeff * x[index]) <= rhs
    rhs: float
    strict: bool = False


@dataclass
class ManualProjectionResultV2:
    vectors: np.ndarray
    repaired: np.ndarray
    modes: list
    statuses: list
    repair_distance_scaled: np.ndarray
    budget_distance_scaled: np.ndarray
    elapsed_seconds: float
    diagnostics: dict


def _clause(terms, rhs, strict=False):
    d = defaultdict(float)
    for j, a in terms:
        d[int(j)] += float(a)
    packed = tuple(sorted((j, a) for j, a in d.items() if a != 0.0))
    return Clause(packed, float(rhs), bool(strict))


def _gap(rhs):
    return max(1e-8, 2.0 * abs(float(np.spacing(float(rhs)))))


def _value(c, x):
    return sum(a * float(x[j]) for j, a in c.terms)


def _satisfied(c, x):
    v = _value(c, x)
    return v < c.rhs if c.strict else v <= c.rhs + 1e-10


def _compiled(c, name):
    rhs = c.rhs - (_gap(c.rhs) if c.strict else 0.0)
    return LinearRule(
        name,
        tuple(j for j, _ in c.terms),
        tuple(a for _, a in c.terms),
        rhs,
    )


def _mode_rules(x0, proposal, alternatives):
    """Pick, per code, the baseline-satisfied OR branch of least proposal cost."""
    rules = []
    signature = []
    for code in sorted(alternatives):
        options = alternatives[code]
        eligible = [
            i for i, clauses in enumerate(options)
            if all(_satisfied(c, x0) for c in clauses)
        ]
        if not eligible:
            raise RuntimeError(
                f"No baseline-satisfying affine mode for {code}; source rule "
                "and affine translation disagree"
            )

        def cost(i):
            return sum(
                max(0.0, _value(c, proposal) - c.rhs) ** 2
                for c in options[i]
            )

        selected = min(eligible, key=lambda i: (cost(i), i))
        signature.append(selected)
        for k, clause in enumerate(options[selected]):
            rules.append(_compiled(clause, f"MANUAL_V2:{code}:mode{selected}:{k}"))
    return tuple(signature), rules


# ---------------------------------------------------------------------------
# v2 rule catalog
# ---------------------------------------------------------------------------

def _slice_indices(r, dim):
    if isinstance(r, slice):
        return list(range(*r.indices(dim)))
    if isinstance(r, tuple):
        return list(range(*r))
    return list(r)


def _frozen_scalar_indices():
    """Scalar features frozen to neutralize the three non-affine hard rules."""
    return sorted({
        int(SUBRANGES["strings"]["numstrings"][0]),
        int(SUBRANGES["strings"]["printables"][0]),
        int(SUBRANGES["strings"]["avlength"][0]),
        int(IDX["general_num_imports"]),
        int(IDX["general_num_exports"]),
    })


def _build_manual_rules_v2():
    """Compile the six affine hard relational rules into OR-mode clauses."""
    tol = float(RELATIONAL_TOLERANCE)
    t = float(HISTOGRAM_SUM_TOLERANCE)
    # Project slightly inside the validator interval to dodge float boundary
    # rejections, exactly as the v3 compiler does.
    t_hist = max(0.0, t - 1e-6)

    result = {}

    def add(code, *alternatives):
        if code in result:
            raise ValueError("Duplicate manual relation " + code)
        result[code] = tuple(tuple(x) for x in alternatives)

    def direct(i, op, rhs):
        if op == "<=":
            return _clause([(i, 1.0)], rhs)
        if op == "<":
            return _clause([(i, 1.0)], rhs, True)
        if op == ">=":
            return _clause([(i, -1.0)], -rhs)
        if op == ">":
            return _clause([(i, -1.0)], -rhs, True)
        raise ValueError(op)

    hist_idx = _slice_indices(HIST_RANGE, DIM_V2)
    be_idx = _slice_indices(BYTEENTROPY_RANGE, DIM_V2)
    pd_idx = _slice_indices(SUBRANGES["strings"]["printabledist"], DIM_V2)

    printables = int(SUBRANGES["strings"]["printables"][0])
    numstrings = int(SUBRANGES["strings"]["numstrings"][0])
    file_size = int(IDX["file_size"])
    section_count = int(IDX["section_n_sections"])

    # 1. byte histogram sums to ~1
    add(
        "REL_BYTE_HISTOGRAM_SUM",
        (
            _clause([(j, 1.0) for j in hist_idx], 1.0 + t_hist),
            _clause([(j, -1.0) for j in hist_idx], -(1.0 - t_hist)),
        ),
    )

    # 2. byte-entropy histogram sums to ~1
    add(
        "REL_BYTEENTROPY_HISTOGRAM_SUM",
        (
            _clause([(j, 1.0) for j in be_idx], 1.0 + t_hist),
            _clause([(j, -1.0) for j in be_idx], -(1.0 - t_hist)),
        ),
    )

    # 3. printable distribution sums to ~1 if printables present, else ~0
    add(
        "REL_PRINTABLE_DISTRIBUTION_SUM",
        (
            direct(printables, ">", tol),
            _clause([(j, 1.0) for j in pd_idx], 1.0 + t_hist),
            _clause([(j, -1.0) for j in pd_idx], -(1.0 - t_hist)),
        ),
        (
            direct(printables, "<=", tol),
            _clause([(j, 1.0) for j in pd_idx], t_hist),
            _clause([(j, -1.0) for j in pd_idx], t_hist),
        ),
    )

    # 5. printables >= 5 * numstrings when strings exist
    add(
        "REL_STRING_MINIMUM_LENGTH",
        (direct(numstrings, "<=", tol),),
        (_clause([(numstrings, 5.0), (printables, -1.0)], tol),),
    )

    # 6. positive physical file size
    add(
        "REL_NONPOSITIVE_FILE_SIZE",
        (direct(file_size, ">", tol),),
    )

    # 7. section sub-counts cannot exceed total section count
    add(
        "REL_SECTION_SUBCOUNT_EXCEEDS_TOTAL",
        tuple(
            _clause([(int(IDX[name]), 1.0), (section_count, -1.0)], tol)
            for name in (
                "section_n_zero_size",
                "section_n_empty_name",
                "section_n_rx",
                "section_n_w",
            )
        ),
    )

    return result


def _manual_failures_v2(x):
    """v2 manual hard relational failure codes for one raw feature vector."""
    report = _v2_validate_relational(np.asarray(x, dtype=np.float64))
    return [str(entry["code"]) for entry in report.get("hard_violations", [])]


# ---------------------------------------------------------------------------
# Projector
# ---------------------------------------------------------------------------

class ManualRelationalBatchedProjectorV2:
    """RTM + manual-relational affine-mode projector for EMBER-v2.

    Built from a ConstraintBackendV2 so it shares the exact v2 metadata
    (mask, distance scale, kinds, bounds, 8 affine RTM rules) used by selection
    and certification.
    """

    def __init__(self, backend, *, epsilon=1.0, device="cuda",
                 sweeps=150, chunk_size=128):
        self.scale = np.asarray(backend.scale, dtype=np.float64)
        self.epsilon = float(epsilon)
        self.device = device
        self.sweeps = int(sweeps)
        self.chunk_size = int(chunk_size)

        self.mask = np.asarray(backend.mask, dtype=bool)
        self.kinds = np.asarray(backend.kinds)
        self.lower = np.asarray(backend.lower, dtype=np.float64)
        self.upper = np.asarray(backend.upper, dtype=np.float64)
        self.rtm = list(backend.rtm.rules)

        self.dim = int(self.scale.size)
        if self.dim != int(DIM_V2):
            raise ValueError(
                f"Expected EMBER-v2 dimension {DIM_V2}, got {self.dim}"
            )

        self.manual_alternatives = _build_manual_rules_v2()

        # Freeze the scalar features behind the three non-affine hard rules.
        # Non-frozen cap = epsilon is never binding (the L2 ball already caps
        # any single scaled coordinate at epsilon), so it adds no restriction.
        self.frozen_idx = np.asarray(_frozen_scalar_indices(), dtype=int)
        self.per_feature_epsilon_scaled = np.full(
            self.dim, self.epsilon, dtype=np.float64
        )
        self.per_feature_epsilon_scaled[self.frozen_idx] = 0.0

        self._cache = {}

    def _optimizer(self, signature, manual):
        if signature not in self._cache:
            self._cache[signature] = BatchedRTMProjector(
                self.mask,
                self.scale,
                self.kinds,
                self.lower.copy(),
                self.upper.copy(),
                self.rtm + manual,
                epsilon=self.epsilon,
                device=self.device,
                sweeps=self.sweeps,
                chunk_size=self.chunk_size,
                per_feature_epsilon_scaled=self.per_feature_epsilon_scaled,
            )
        return self._cache[signature]

    def project(self, proposal, original):
        t0 = perf_counter()

        proposal = np.asarray(proposal, dtype=np.float64)
        original = np.asarray(original, dtype=np.float64)
        if proposal.ndim == 1:
            proposal = proposal[None, :]
        if original.ndim == 1:
            original = original[None, :]

        if (
            proposal.shape != original.shape
            or proposal.ndim != 2
            or proposal.shape[1] != self.dim
        ):
            raise ValueError(
                f"Expected matched raw feature matrices shaped (B, {self.dim})"
            )
        if not np.isfinite(original).all() or not np.isfinite(proposal).all():
            raise ValueError("Non-finite raw feature values")

        B = len(original)

        groups = defaultdict(list)
        grouped_manual = {}
        for i in range(B):
            baseline = _manual_failures_v2(original[i])
            if baseline:
                raise ValueError(
                    f"Original row {i} violates v2 manual relations: {baseline}"
                )
            sig, rules = _mode_rules(
                original[i], proposal[i], self.manual_alternatives
            )
            groups[sig].append(i)
            grouped_manual[sig] = rules

        out = original.copy()
        repaired = np.zeros(B, dtype=bool)
        modes = ["fallback_original"] * B
        statuses = ["not_repaired"] * B

        report = []
        rejected_rule_counts = Counter()
        rejected_sample_details = []

        for signature, indices in groups.items():
            idx = np.asarray(indices, dtype=int)
            opt = self._optimizer(signature, grouped_manual[signature])
            result = opt.project(proposal[idx], original[idx])

            for j, row_id in enumerate(idx):
                candidate = result.vectors[j]
                failures = _manual_failures_v2(candidate)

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
                    modes[row_id] = (
                        "fallback_manual" if failures else "fallback_optimizer"
                    )
                    statuses[row_id] = (
                        "manual_rejected" if failures else "optimizer_failed"
                    )

            report.append({
                "mode_signature": signature,
                "rows": int(len(idx)),
                "optimized_rules": len(opt.rules),
                "rtm_rules": len(self.rtm),
                "manual_affine_clauses": len(grouped_manual[signature]),
                "inner_seconds": result.elapsed_seconds,
                "repaired_before_manual_check": int(result.repaired.sum()),
            })

        # Final exact v2 oracle over every emitted row.
        remaining = [_manual_failures_v2(row) for row in out]
        if any(remaining):
            raise RuntimeError(
                f"Final v2 manual checker rejected output: {remaining[:5]}"
            )

        budget = np.linalg.norm(
            (out[:, self.mask] - original[:, self.mask]) / self.scale[self.mask],
            axis=1,
        )
        repair_dist = np.linalg.norm(
            (out[:, self.mask] - proposal[:, self.mask]) / self.scale[self.mask],
            axis=1,
        )

        return ManualProjectionResultV2(
            vectors=out,
            repaired=repaired,
            modes=modes,
            statuses=statuses,
            repair_distance_scaled=repair_dist,
            budget_distance_scaled=budget,
            elapsed_seconds=perf_counter() - t0,
            diagnostics={
                "num_samples": B,
                "feature_dimension": self.dim,
                "manual_hard_relational_rules_total": 9,
                "manual_rules_affine_mode_compiled": 6,
                "manual_rules_frozen_scalar_guard": 3,
                "frozen_feature_indices": self.frozen_idx.tolist(),
                "rtm_rules": len(self.rtm),
                "groups": report,
                "mode_groups": len(groups),
                "scope": (
                    "RTM + 6 affine manual hard relational + frozen scalars for "
                    "3 non-affine rules + types + boundaries + immutability + L2; "
                    "no manual plausibility"
                ),
                "limitation": (
                    "Non-affine ratio/nnz rules guarded by freezing counts and "
                    "string stats; exact v2 Python oracle controls acceptance"
                ),
                "rejected_rule_counts": dict(rejected_rule_counts),
                "rejected_sample_details": rejected_sample_details,
            },
        )
