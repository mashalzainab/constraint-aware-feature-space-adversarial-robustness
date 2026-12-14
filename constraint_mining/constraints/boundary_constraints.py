"""Population-stratified boundary mining without extractor knowledge.

Fits observed extrema and central quantile intervals on discovery samples only.
Reports exceedances on validation (and optionally test) separately for benign,
malware and transformed populations. All bounds are empirical, provisional.

The primary catalog contains two observed-extrema constraints per feature.
Quantile intervals are stored as candidates in metadata, rather than being
silently treated as feasibility constraints.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from constraint_mining.io import read_config, read_features
from constraint_mining.schema import (
    Applicability,
    ConstraintCatalog,
    ConstraintSpec,
    Tolerance,
    make_constraint_id,
)
from constraint_mining.constraints.type_constraints import load_feature_names



POSITIVES = ("benign", "malware", "transformed")
SPLITS = ("discovery", "validation", "test")
DEFAULT_TAIL_ALPHA = 0.001


def _manifest_rows(path, include_test=False):
    rows = defaultdict(list)
    seen = defaultdict(set)
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"population", "split", "source_row"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest missing {sorted(required - set(reader.fieldnames or []))}")
        for record in reader:
            pop, split = record["population"], record["split"]
            if pop not in (*POSITIVES, "nonfunctional") or split not in SPLITS:
                raise ValueError(f"Unexpected population/split {pop}/{split}")
            if pop not in POSITIVES or (split == "test" and not include_test):
                continue
            i = int(record["source_row"])
            if i < 0 or i in seen[(pop, split)]:
                raise ValueError(f"Invalid or duplicate row {i} for {pop}/{split}")
            seen[(pop, split)].add(i)
            rows[(pop, split)].append(i)
    return {k: np.array(sorted(v), dtype=np.int64) for k, v in rows.items()}


def _finite_scalar(v):
    v = float(v)
    return v if np.isfinite(v) else None


def _load_selection(arr, ids, batch_size):
    """Gather only sampled rows, not the full training dataset."""
    blocks = []
    for k in range(0, len(ids), batch_size):
        blocks.append(np.array(arr[ids[k:k + batch_size]], dtype=np.float32, copy=True))
    if not blocks:
        return np.empty((0, arr.shape[1]), dtype=np.float32)
    return np.concatenate(blocks, axis=0)


def _bounds_from_discovery(pop_arrays, dimension, alpha):
    """Compute exact pooled extrema and quantiles with per-feature finite masking."""
    lower = np.full(dimension, np.inf)
    upper = np.full(dimension, -np.inf)
    qlower = np.full(dimension, np.nan)
    qupper = np.full(dimension, np.nan)
    finite_counts = np.zeros(dimension, dtype=np.int64)
    nonfinite_counts = np.zeros(dimension, dtype=np.int64)

    # One feature at a time to avoid allocating a second full pooled matrix.
    for j in range(dimension):
        parts = []
        for pop in POSITIVES:
            values = pop_arrays[pop][:, j]
            finite = values[np.isfinite(values)]
            finite_counts[j] += len(finite)
            nonfinite_counts[j] += len(values) - len(finite)
            if len(finite):
                parts.append(finite)
        if not parts:
            continue
        values = np.concatenate(parts).astype(np.float64, copy=False)
        lower[j] = np.min(values)
        upper[j] = np.max(values)
        qlower[j], qupper[j] = np.quantile(values, [alpha, 1.0 - alpha])
    return lower, upper, qlower, qupper, finite_counts, nonfinite_counts


def _population_stats(matrix, lower, upper, qlower, qupper, atol, rtol):
    """Per-feature diagnostics on a sampled population/split."""
    dimension = matrix.shape[1]
    finite_count = np.zeros(dimension, dtype=np.int64)
    nonfinite_count = np.zeros(dimension, dtype=np.int64)
    minimum = np.full(dimension, np.inf)
    maximum = np.full(dimension, -np.inf)
    counts = {name: np.zeros(dimension, dtype=np.int64) for name in (
        "below_extrema", "above_extrema", "outside_extrema",
        "below_quantile", "above_quantile", "outside_quantile",
    )}

    for j in range(dimension):
        x = matrix[:, j].astype(np.float64, copy=False)
        x = x[np.isfinite(x)]
        finite_count[j] = len(x)
        nonfinite_count[j] = len(matrix) - len(x)
        if len(x) == 0:
            continue
        minimum[j], maximum[j] = np.min(x), np.max(x)
        if not np.isfinite(lower[j]) or not np.isfinite(upper[j]):
            continue
        lo_err = atol + rtol * np.maximum(np.abs(x), abs(lower[j]))
        hi_err = atol + rtol * np.maximum(np.abs(x), abs(upper[j]))
        lo = x < lower[j] - lo_err
        hi = x > upper[j] + hi_err
        counts["below_extrema"][j] = np.count_nonzero(lo)
        counts["above_extrema"][j] = np.count_nonzero(hi)
        counts["outside_extrema"][j] = np.count_nonzero(lo | hi)
        qlo_err = atol + rtol * np.maximum(np.abs(x), abs(qlower[j]))
        qhi_err = atol + rtol * np.maximum(np.abs(x), abs(qupper[j]))
        qlo = x < qlower[j] - qlo_err
        qhi = x > qupper[j] + qhi_err
        counts["below_quantile"][j] = np.count_nonzero(qlo)
        counts["above_quantile"][j] = np.count_nonzero(qhi)
        counts["outside_quantile"][j] = np.count_nonzero(qlo | qhi)

    return {"rows": int(len(matrix)), "finite": finite_count,
            "nonfinite": nonfinite_count, "min": minimum, "max": maximum,
            **counts}


def _feature_split(stats, j, discovery=False):
    n = int(stats["finite"][j])
    item = {
        "rows": int(stats["rows"]), "finite": n,
        "nonfinite": int(stats["nonfinite"][j]),
        "observed_min": _finite_scalar(stats["min"][j]),
        "observed_max": _finite_scalar(stats["max"][j]),
    }
    if not discovery:
        for kind in ("extrema", "quantile"):
            for side in ("below", "above", "outside"):
                key = f"{side}_{kind}"
                item[key] = int(stats[key][j])
            item[f"outside_{kind}_rate"] = (
                float(stats[f"outside_{kind}"][j] / n) if n else None
            )
    return item


def run(*, config, manifest, output_dir, batch_size=8192,
        tail_alpha=DEFAULT_TAIL_ALPHA, atol=1e-6, rtol=0.0,
        include_test=False, **kwargs):
    """Pipeline stage: returns observed-extrema AST constraints."""
    _ = kwargs
    if not 0 < tail_alpha < 0.5:
        raise ValueError("tail_alpha must be strictly between 0 and 0.5")
    if batch_size < 1 or not all(np.isfinite(v) and v >= 0 for v in (atol, rtol)):
        raise ValueError("Invalid batch size or numerical tolerance")
    if rtol != 0.0:
        raise ValueError(
            "Schema-v2 TabularBench evaluator currently supports absolute tolerance "
            "only; set rtol=0 until relative tolerance semantics are implemented."
        )

    cfg = read_config(config)
    dimension = int(cfg["dimension"])
    names = load_feature_names(cfg.get("feature_names"), dimension)
    schema_payload = json.dumps(names, ensure_ascii=False, separators=(",", ":"))
    feature_schema_id = "ordered_names_sha256:" + hashlib.sha256(
        schema_payload.encode("utf-8")
    ).hexdigest()
    # Lazy import: the statistics-only helper code remains importable without TabularBench.
    from tabularbench.constraints import relation_constraint as tb
    selections = _manifest_rows(manifest, include_test=include_test)
    arrays = {p: read_features(cfg["populations"][p], dimension) for p in POSITIVES}
    for (pop, split), ids in selections.items():
        if len(ids) and ids[-1] >= len(arrays[pop]):
            raise ValueError(f"Index outside {pop} feature matrix in {split}")

    discovery = {}
    for pop in POSITIVES:
        ids = selections.get((pop, "discovery"), np.empty(0, dtype=np.int64))
        if len(ids) == 0:
            raise ValueError(f"Missing discovery samples for {pop}")
        discovery[pop] = _load_selection(arrays[pop], ids, batch_size)
        print(f"[boundary] {pop} discovery: {len(ids):,} rows")

    lows, highs, qlows, qhighs, finite_n, nonfinite_n = _bounds_from_discovery(
        discovery, dimension, float(tail_alpha)
    )
    print(f"[boundary] fitted bounds for {np.isfinite(lows).sum():,}/{dimension:,} features")

    profiles_by_split = {}
    for pop in POSITIVES:
        profiles_by_split[(pop, "discovery")] = _population_stats(
            discovery[pop], lows, highs, qlows, qhighs, atol, rtol
        )
    del discovery

    for pop in POSITIVES:
        for split in ("validation", "test") if include_test else ("validation",):
            ids = selections.get((pop, split), np.empty(0, dtype=np.int64))
            if len(ids) == 0:
                raise ValueError(f"Missing {pop}/{split} rows")
            matrix = _load_selection(arrays[pop], ids, batch_size)
            profiles_by_split[(pop, split)] = _population_stats(
                matrix, lows, highs, qlows, qhighs, atol, rtol
            )
            print(f"[boundary] evaluated {pop}/{split}: {len(ids):,} rows")
            del matrix

    provenance_hash = hashlib.sha256(Path(manifest).read_bytes()).hexdigest()
    feature_profiles = []
    constraints = []
    validated_splits = ("validation", "test") if include_test else ("validation",)
    valid_feature_count = 0

    for j in range(dimension):
        by_pop = {
            f"{p}_{s}": _feature_split(data, j, discovery=(s == "discovery"))
            for (p, s), data in profiles_by_split.items()
        }
        evidence = {
            "feature_index": j,
            "discovery_finite": int(finite_n[j]),
            "discovery_nonfinite": int(nonfinite_n[j]),
            "observed_lower": _finite_scalar(lows[j]),
            "observed_upper": _finite_scalar(highs[j]),
            "quantile_lower": _finite_scalar(qlows[j]),
            "quantile_upper": _finite_scalar(qhighs[j]),
            "tail_alpha": float(tail_alpha),
            "by_population_split": by_pop,
            "semantic_guarantee": False,
        }
        feature_profiles.append(evidence)
        if not np.isfinite(lows[j]) or not np.isfinite(highs[j]):
            continue
        valid_feature_count += 1
        for side, bound in (("lower", float(lows[j])), ("upper", float(highs[j]))):
            feature = tb.Feature(names[j])
            constant = tb.Constant(bound)
            # Direct TabularBench relation AST; do not reconstruct the old Expr language.
            expression = (
                tb.LessEqualConstraint(constant, feature)
                if side == "lower"
                else tb.LessEqualConstraint(feature, constant)
            )
            constraints.append(
                ConstraintSpec(
                    id=make_constraint_id(
                        "boundary",
                        {
                            "feature_index": j,
                            "side": side,
                            "bound_kind": "observed_extrema",
                            "bound": bound,
                            "absolute_tolerance": float(atol),
                            "relative_tolerance": 0.0,
                            "representation": "raw",
                        },
                    ),
                    category="boundary",
                    method="population_stratified_extrema_quantiles_v2",
                    expression=expression,
                    applicability=Applicability(),
                    tolerance=Tolerance(absolute=float(atol), relative=0.0),
                    enforcement="provisional",
                    evidence={**evidence, "side": side, "bound_kind": "observed_extrema"},
                    provenance={
                        "feature_index": j,
                        "feature_name": names[j],
                        "manifest_sha256": provenance_hash,
                        "feature_space": "raw",
                        "population_scope": list(POSITIVES),
                    },
                )
            )

    # Counts and rates are per population; transformed samples may be correlated
    # and are not necessarily verified functional. They do not prove validity.
    metadata = {
        "algorithm": "population_stratified_extrema_quantiles_v2",
        "dimension": dimension, "populations": list(POSITIVES),
        "discovery_only_fit": True, "holdout_splits_scored": list(validated_splits),
        "tail_alpha": float(tail_alpha), "nominal_central_coverage": float(1 - 2 * tail_alpha),
        "quantile_intervals_are_candidates_only": True,
        "saved_constraint_kind": "observed_extrema",
        "manifest_sha256": provenance_hash, "config_path": str(config),
        "atol": float(atol), "rtol": float(rtol),
        "candidate_count": len(constraints), "features_with_bounds": valid_feature_count,
        "feature_profiles": feature_profiles,
        "limitations": [
            "Observed extrema and quantiles are not proven feature-domain boundaries.",
            "Quantile-tail observations are not invalid by definition.",
            "Transformed samples may not be functionality-verified.",
            "Population sample rates do not imply naturally occurring prevalence.",
            "Manifest row splits do not automatically ensure source-disjoint populations.",
            "Validation and test values never alter discovery-fitted bounds.",
        ],
    }
    output_file = Path(output_dir) / "boundary_constraints.json"
    catalog = ConstraintCatalog(
        feature_dimension=dimension,
        feature_schema_id=feature_schema_id,
        feature_names=tuple(names),
        representation="raw",
        constraints=constraints,
        metadata=metadata,
    )
    catalog.save(output_file)
    print(f"[boundary] saved {len(constraints)} provisional observed-extrema constraints")
    print(f"[boundary] saved {dimension} feature profiles with quantile candidates")
    print(f"[boundary] output: {output_file} (plus .expressions.pkl sidecar)")
    return constraints


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--tail-alpha", type=float, default=DEFAULT_TAIL_ALPHA)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=0.0)
    parser.add_argument("--include-test", action="store_true")
    a = parser.parse_args()
    run(config=a.config, manifest=a.manifest, output_dir=a.out,
        batch_size=a.batch_size, tail_alpha=a.tail_alpha,
        atol=a.atol, rtol=a.rtol, include_test=a.include_test)
