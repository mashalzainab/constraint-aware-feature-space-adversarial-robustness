"""Extractor-independent monotonicity constraint extraction (schema v2).

Extracts two types of empirical directional properties:

1. Strict observed monotonicity:
   No opposite-direction changes observed in discovery or validation.

2. Predominant directional monotonicity:
   The Wilson lower confidence bound supports a direction probability
   of at least DIRECTION_THRESHOLD, conditional on a feature changing.

Properties are extracted separately for each transformation family.

Both types remain provisional. Neither guarantees that a feature is
mathematically monotonic under all possible modifications.

The feature extractor is not used by this module.

Pipeline entry point:
    run(config=..., manifest=..., output_dir=...)
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from constraint_mining.schema import (
    Applicability,
    ConstraintCatalog,
    ConstraintSpec,
    Tolerance,
    make_constraint_id,
)
from .type_constraints import load_feature_names


# ============================================================
# Configuration
# ============================================================

METHOD_STRICT = "source_disjoint_strict_direction_v2"
METHOD_PREDOMINANT = "source_disjoint_wilson_direction_v2"

ATOL = 1e-6

CONFIDENCE_LEVEL = 0.95
WILSON_Z = 1.959963984540054

DIRECTION_THRESHOLD = 0.90

MIN_CHANGED_PER_SPLIT = 30
MIN_SOURCES_PER_SPLIT = 100

DISCOVERY_FRACTION = 0.60
VALIDATION_FRACTION = 0.20

DIRECTIONS = (
    "non_decreasing",
    "non_increasing",
)

MODES = (
    "strict",
    "predominant",
)


# ============================================================
# Data loading
# ============================================================

def _first(mapping, names, description):
    for name in names:
        value = mapping.get(name)

        if value is not None:
            return value

    raise KeyError(
        f"Missing {description}. "
        f"Expected one of: {names}. "
        f"Available: {list(mapping)}"
    )


def _find_column(frame, candidates, description):
    lookup = {
        str(col).lower(): col
        for col in frame.columns
    }

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    raise ValueError(
        f"Cannot identify {description}. "
        f"Expected one of {candidates}. "
        f"Available columns: {list(frame.columns)}"
    )


def _resolve_path(value, config_path):
    path = Path(value).expanduser()

    if path.is_absolute() or path.exists():
        return path

    candidate = config_path.parent / path

    if candidate.exists():
        return candidate

    return path


def load_paired_data(config_path):
    """Load aligned paired feature matrices and pair metadata."""

    config_path = Path(config_path)

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    paired = config["paired_features"]

    x_path = _resolve_path(
        _first(
            paired,
            (
                "original_features",
                "original",
                "original_path",
                "original_features_path",
                "x_path",
            ),
            "first feature matrix",
        ),
        config_path,
    )

    z_path = _resolve_path(
        _first(
            paired,
            (
                "transformed_features",
                "transformed",
                "transformed_path",
                "transformed_features_path",
                "z_path",
            ),
            "second feature matrix",
        ),
        config_path,
    )

    pairs_path = _resolve_path(
        _first(
            paired,
            (
                "pair_manifest",
                "manifest",
                "pair_manifest_path",
                "manifest_path",
            ),
            "pair manifest",
        ),
        config_path,
    )

    X = np.load(x_path, mmap_mode="r")
    Z = np.load(z_path, mmap_mode="r")

    pairs = pd.read_csv(
        pairs_path,
        dtype=str,
        keep_default_na=False,
    )

    if X.ndim != 2 or Z.ndim != 2:
        raise ValueError("Feature matrices must be two-dimensional")

    if X.shape != Z.shape:
        raise ValueError(
            f"Paired feature shapes differ: {X.shape} vs {Z.shape}"
        )

    if len(pairs) != X.shape[0]:
        raise ValueError(
            "Pair manifest and feature matrices have different "
            f"numbers of rows: {len(pairs)} vs {X.shape[0]}"
        )

    if "dimension" in config:
        expected = int(config["dimension"])

        if X.shape[1] != expected:
            raise ValueError(
                f"Expected {expected} features; found {X.shape[1]}"
            )

    source_col = _find_column(
        pairs,
        (
            "original_sha256",
            "original_sha",
            "source_sha256",
            "source_sha",
            "sha256_original",
            "original_hash",
            "source_hash",
            "parent_sha256",
        ),
        "source identity",
    )

    transform_col = _find_column(
        pairs,
        (
            "transformation",
            "transformation_type",
            "transformation_family",
            "attack",
            "attack_type",
            "method",
            "operation",
            "perturbation_type",
        ),
        "transformation family",
    )

    sources = (
        pairs[source_col]
        .str.strip()
        .str.lower()
        .to_numpy(dtype=str)
    )

    transforms = (
        pairs[transform_col]
        .str.strip()
        .str.lower()
        .to_numpy(dtype=str)
    )

    if np.any(sources == ""):
        raise ValueError("Missing source identifiers in pair manifest")

    if np.any(transforms == ""):
        raise ValueError("Missing transformation labels")

    return X, Z, sources, transforms, str(pairs_path)


# ============================================================
# Source-disjoint partitioning
# ============================================================

def source_partition(source):
    """Assign each source to a deterministic 60/20/20 partition."""

    digest = hashlib.sha256(
        source.encode("utf-8")
    ).digest()

    number = int.from_bytes(
        digest[:8],
        byteorder="big",
    ) / (2**64)

    if number < DISCOVERY_FRACTION:
        return "discovery"

    if number < DISCOVERY_FRACTION + VALIDATION_FRACTION:
        return "validation"

    return "test"


def prepare_source_disjoint_pairs(sources, transforms):
    """Select at most one pair per source and transformation.

    A source may appear under several transformations, but is always
    assigned to the same partition.

    Within each (source, transformation) group, the first row in the
    manifest is selected. This avoids treating many variants of one
    executable as independent observations.
    """

    grouped = defaultdict(dict)

    for index, (source, transform) in enumerate(
        zip(sources, transforms)
    ):
        if source not in grouped[transform]:
            grouped[transform][source] = index

    result = {}

    for transform in sorted(grouped):
        result[transform] = {
            "discovery": [],
            "validation": [],
            "test": [],
        }

        for source, index in sorted(grouped[transform].items()):
            split = source_partition(source)

            result[transform][split].append(index)

        for split in result[transform]:
            result[transform][split] = np.asarray(
                result[transform][split],
                dtype=np.int64,
            )

    return result


# ============================================================
# Statistical functions
# ============================================================

def wilson_interval(k, n, z=WILSON_Z):
    """Two-sided Wilson confidence interval."""

    if n == 0:
        return 0.0, 1.0

    p = k / n
    z2 = z * z

    denominator = 1.0 + z2 / n

    center = (
        p + z2 / (2.0 * n)
    ) / denominator

    margin = (
        z / denominator
        * math.sqrt(
            p * (1.0 - p) / n
            + z2 / (4.0 * n * n)
        )
    )

    return (
        float(max(0.0, center - margin)),
        float(min(1.0, center + margin)),
    )


def directional_statistics(X, Z, row_ids, feature_index):
    """Compute signed-change statistics for one feature."""

    before = np.asarray(
        X[row_ids, feature_index],
        dtype=np.float64,
    )

    after = np.asarray(
        Z[row_ids, feature_index],
        dtype=np.float64,
    )

    valid = np.isfinite(before) & np.isfinite(after)

    # Subtract only finite values to avoid non-finite arithmetic.
    delta = after[valid] - before[valid]

    # A subtraction can overflow even when both operands are finite.
    delta = delta[np.isfinite(delta)]

    n_positive = int(
        np.count_nonzero(delta > ATOL)
    )

    n_negative = int(
        np.count_nonzero(delta < -ATOL)
    )

    n_unchanged = int(
        np.count_nonzero(np.abs(delta) <= ATOL)
    )

    n_changed = n_positive + n_negative
    n_valid = len(delta)

    positive_ci = wilson_interval(
        n_positive,
        n_changed,
    )

    negative_ci = wilson_interval(
        n_negative,
        n_changed,
    )

    return {
        "n_sources": int(len(row_ids)),
        "n_valid": int(n_valid),
        "n_changed": int(n_changed),
        "n_positive": int(n_positive),
        "n_negative": int(n_negative),
        "n_unchanged": int(n_unchanged),

        "change_rate": (
            float(n_changed / n_valid)
            if n_valid else None
        ),

        "positive_rate": (
            float(n_positive / n_changed)
            if n_changed else None
        ),

        "negative_rate": (
            float(n_negative / n_changed)
            if n_changed else None
        ),

        "positive_ci_lower": positive_ci[0],
        "positive_ci_upper": positive_ci[1],

        "negative_ci_lower": negative_ci[0],
        "negative_ci_upper": negative_ci[1],
    }


def sufficient_evidence(stats):
    """Check minimum source and changed-observation counts."""

    return (
        stats["n_valid"] >= MIN_SOURCES_PER_SPLIT
        and stats["n_changed"] >= MIN_CHANGED_PER_SPLIT
    )


# ============================================================
# Strict observed monotonicity
# ============================================================

def classify_strict(stats):
    """Classify direction when no contrary changes are observed.

    This is empirical zero-violation monotonicity, not a
    mathematical guarantee.
    """

    if not sufficient_evidence(stats):
        return "unresolved"

    positive = stats["n_positive"]
    negative = stats["n_negative"]

    if positive > 0 and negative == 0:
        return "non_decreasing"

    if negative > 0 and positive == 0:
        return "non_increasing"

    if positive > 0 and negative > 0:
        return "bidirectional"

    return "unresolved"


# ============================================================
# Predominant statistical monotonicity
# ============================================================

def classify_predominant(stats):
    """Classify statistically supported predominant direction.

    Threshold applies to the probability of direction conditional
    on a feature changing.
    """

    if not sufficient_evidence(stats):
        return "unresolved"

    if (
        stats["positive_ci_lower"]
        >= DIRECTION_THRESHOLD
    ):
        return "non_decreasing"

    if (
        stats["negative_ci_lower"]
        >= DIRECTION_THRESHOLD
    ):
        return "non_increasing"

    # Evidence for material change probabilities in both directions.
    if (
        stats["positive_ci_lower"]
        > 1.0 - DIRECTION_THRESHOLD
        and stats["negative_ci_lower"]
        > 1.0 - DIRECTION_THRESHOLD
    ):
        return "bidirectional"

    return "unresolved"


def confirm_classification(discovery_status, validation_status):
    """Accept a classification only when discovery and validation agree."""

    if (
        discovery_status == validation_status
        and discovery_status != "unresolved"
    ):
        return discovery_status

    return "unresolved"


# ============================================================
# Transformation-level extraction
# ============================================================

def extract_feature_transformation(
    X,
    Z,
    feature_index,
    split_indices,
):
    """Extract both monotonicity modes for a feature/transformation."""

    discovery = directional_statistics(
        X,
        Z,
        split_indices["discovery"],
        feature_index,
    )

    validation = directional_statistics(
        X,
        Z,
        split_indices["validation"],
        feature_index,
    )

    # Held-out test data are deliberately not inspected here.
    strict_discovery = classify_strict(discovery)
    strict_validation = classify_strict(validation)

    predominant_discovery = classify_predominant(discovery)
    predominant_validation = classify_predominant(validation)

    strict_status = confirm_classification(
        strict_discovery,
        strict_validation,
    )

    predominant_status = confirm_classification(
        predominant_discovery,
        predominant_validation,
    )

    return {
        "strict": {
            "status": strict_status,
            "discovery_status": strict_discovery,
            "validation_status": strict_validation,
        },

        "predominant": {
            "status": predominant_status,
            "discovery_status": predominant_discovery,
            "validation_status": predominant_validation,
        },

        "discovery": discovery,
        "validation": validation,

        "test_n_sources": int(
            len(split_indices["test"])
        ),
    }


# ============================================================
# Global profile summaries
# ============================================================

def summarize_global_status(by_transformation, mode):
    """Summarize directions across transformation families.

    This is a descriptive summary, not a globally valid constraint.
    """

    statuses = {
        evidence[mode]["status"]
        for evidence in by_transformation.values()
    }

    supported = statuses - {"unresolved"}

    if not supported:
        return "insufficient_evidence"

    if supported == {"non_decreasing"}:
        if "unresolved" in statuses:
            return "partial_non_decreasing"

        return "consistent_non_decreasing"

    if supported == {"non_increasing"}:
        if "unresolved" in statuses:
            return "partial_non_increasing"

        return "consistent_non_increasing"

    return "mixed_directionality"


# ============================================================
# Constraint creation
# ============================================================

def create_directional_constraint(
    feature_index,
    transformation,
    mode,
    direction,
    evidence,
    *,
    dimension,
    feature_names,
    feature_schema_id,
):
    """Emit a provisional, native TabularBench paired-feature inequality.

    The validator builds [candidate | original]. These expressions use the
    same names as its augmented matrix: feature_names[i] and original_i.
    """
    if mode not in MODES:
        raise ValueError(f"Unsupported monotonicity mode: {mode}")
    if direction not in DIRECTIONS:
        raise ValueError(f"Unsupported monotonicity direction: {direction}")
    if not 0 <= feature_index < dimension or len(feature_names) != dimension:
        raise ValueError("Invalid feature index or feature-name dimension")

    from tabularbench.constraints import relation_constraint as tb

    candidate = tb.Feature(feature_names[feature_index])
    original = tb.Feature(f"original_{feature_index}")
    if direction == "non_decreasing":
        expression = tb.LessEqualConstraint(original, candidate)
    else:
        expression = tb.LessEqualConstraint(candidate, original)

    method = METHOD_STRICT if mode == "strict" else METHOD_PREDOMINANT
    return ConstraintSpec(
        id=make_constraint_id(
            "monotonicity",
            {
                "feature_index": int(feature_index),
                "direction": direction,
                "mode": mode,
                "transformation": transformation,
                "absolute_tolerance": ATOL,
                "feature_schema_id": feature_schema_id,
            },
        ),
        category="monotonicity",
        method=method,
        expression=expression,
        applicability=Applicability(
            transformations=(transformation,),
            requires_original=True,
        ),
        tolerance=Tolerance(absolute=ATOL, relative=0.0),
        enforcement="provisional",
        evidence={
            "classification": direction,
            "mode": mode,
            "confidence_level": CONFIDENCE_LEVEL,
            "direction_threshold": (
                DIRECTION_THRESHOLD if mode == "predominant" else None
            ),
            "min_changed_per_split": MIN_CHANGED_PER_SPLIT,
            "min_sources_per_split": MIN_SOURCES_PER_SPLIT,
            "discovery": evidence["discovery"],
            "validation": evidence["validation"],
            "universal_monotonicity_proven": False,
        },
        provenance={
            "feature_index": int(feature_index),
            "feature_name": feature_names[feature_index],
            "method": "paired_observation",
            "transformation": transformation,
            "mode": mode,
            "feature_space": "raw",
        },
    )


# ============================================================
# Main extraction
# ============================================================

def mine(config):
    """Discover strict and predominant monotonicity properties."""

    X, Z, sources, transforms, pair_manifest_path = (
        load_paired_data(config)
    )

    selected = prepare_source_disjoint_pairs(
        sources,
        transforms,
    )

    dimension = X.shape[1]
    with open(config, "r", encoding="utf-8") as f:
        config_data = json.load(f)
    feature_names = load_feature_names(config_data.get("feature_names"), dimension)
    schema_payload = json.dumps(feature_names, ensure_ascii=False, separators=(",", ":"))
    feature_schema_id = "ordered_names_sha256:" + hashlib.sha256(
        schema_payload.encode("utf-8")
    ).hexdigest()
    transformations = sorted(selected)

    constraints = []
    profiles = []

    counts = {
        transformation: {
            mode: Counter()
            for mode in MODES
        }
        for transformation in transformations
    }

    global_counts = {
        mode: Counter()
        for mode in MODES
    }

    print(
        f"[monotonicity] pairs={len(X)}, "
        f"unique_sources={len(set(sources))}, "
        f"features={dimension}"
    )

    print(
        f"[monotonicity] transformations={transformations}"
    )

    print(
        "[monotonicity] extracting strict observed and "
        "predominant directional properties"
    )

    for j in range(dimension):

        by_transformation = {}

        for transformation in transformations:

            evidence = extract_feature_transformation(
                X=X,
                Z=Z,
                feature_index=j,
                split_indices=selected[transformation],
            )

            by_transformation[transformation] = evidence

            for mode in MODES:

                status = evidence[mode]["status"]

                counts[transformation][mode][status] += 1

                # Save transformation-specific supported direction.
                if status in DIRECTIONS:

                    constraints.append(
                        create_directional_constraint(
                            feature_index=j,
                            transformation=transformation,
                            mode=mode,
                            direction=status,
                            evidence=evidence,
                            dimension=dimension,
                            feature_names=feature_names,
                            feature_schema_id=feature_schema_id,
                        )
                    )

        global_strict = summarize_global_status(
            by_transformation,
            "strict",
        )

        global_predominant = summarize_global_status(
            by_transformation,
            "predominant",
        )

        global_counts["strict"][global_strict] += 1

        global_counts["predominant"][global_predominant] += 1

        profiles.append(
            {
                "feature_index": int(j),

                "global_summary": {
                    "strict": global_strict,
                    "predominant": global_predominant,
                },

                "by_transformation": by_transformation,
            }
        )

    # ========================================================
    # Reporting
    # ========================================================

    print("\n" + "=" * 65)
    print("TRANSFORMATION-SPECIFIC MONOTONICITY")
    print("=" * 65)

    for transformation in transformations:

        print(f"\n[monotonicity] {transformation}")

        for mode in MODES:

            print(
                f"  {mode:12s}: "
                f"{dict(counts[transformation][mode])}"
            )

    print("\n" + "=" * 65)
    print("GLOBAL DIRECTIONAL SUMMARIES")
    print("=" * 65)

    for mode in MODES:

        print(f"\n[monotonicity] {mode}")

        for status, count in sorted(
            global_counts[mode].items()
        ):
            print(
                f"  {status:30s}: {count:5d}"
            )

    strict_constraints = sum(
        c.evidence["mode"] == "strict"
        for c in constraints
    )

    predominant_constraints = sum(
        c.evidence["mode"] == "predominant"
        for c in constraints
    )

    print("\n" + "=" * 65)
    print("SAVED DIRECTIONAL PROPERTIES")
    print("=" * 65)

    print(f"Strict records       : {strict_constraints}")
    print(f"Predominant records  : {predominant_constraints}")
    print(f"Total records        : {len(constraints)}")

    # ========================================================
    # Catalog metadata
    # ========================================================

    metadata = {
        "method": "paired_source_disjoint_monotonicity_v2",

        "feature_dimension": int(dimension),
        "feature_schema_id": feature_schema_id,
        "feature_names": feature_names,

        "n_input_pairs": int(len(X)),

        "n_unique_sources": int(
            len(set(sources))
        ),

        "pair_manifest": pair_manifest_path,

        "source_partition": (
            "Deterministic 60/20/20 partition "
            "by source SHA-256"
        ),

        "pair_selection": (
            "First manifest row per "
            "(source, transformation)"
        ),

        "confidence_level": CONFIDENCE_LEVEL,

        "direction_threshold": DIRECTION_THRESHOLD,

        "min_changed_per_split": MIN_CHANGED_PER_SPLIT,

        "min_sources_per_split": MIN_SOURCES_PER_SPLIT,

        "atol": ATOL,

        "strict_definition": (
            "No observed contrary changes in either "
            "discovery or validation, subject to minimum "
            "sample requirements"
        ),

        "predominant_definition": (
            "Wilson lower bound supports the selected "
            "direction among changed observations"
        ),

        "test_partition_used_for_selection": False,

        "transformation_counts": {
            transformation: {
                mode: dict(
                    counts[transformation][mode]
                )
                for mode in MODES
            }
            for transformation in transformations
        },

        "global_summary_counts": {
            mode: dict(global_counts[mode])
            for mode in MODES
        },

        "saved_constraint_counts": {
            "strict": int(strict_constraints),
            "predominant": int(predominant_constraints),
            "total": int(len(constraints)),
        },

        "feature_profiles": profiles,

        "interpretation": (
            "All results are empirical and provisional. "
            "Directionality is transformation-specific. "
            "The catalog does not guarantee PE validity "
            "or universal monotonicity."
        ),
    }

    return constraints, metadata


# ============================================================
# Pipeline interface
# ============================================================

def run(
    *,
    config: str,
    manifest: str | None = None,
    output_dir: str,
    **kwargs,
):
    """Entry point used by constraint_mining.pipeline."""

    # This extractor uses the aligned pair manifest defined in
    # config["paired_features"], not the population manifest.
    _ = (manifest, kwargs)

    output = Path(output_dir)
    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        output / "monotonicity_constraints.json"
    )

    constraints, metadata = mine(config)

    catalog = ConstraintCatalog(
        feature_dimension=int(metadata["feature_dimension"]),
        feature_schema_id=metadata["feature_schema_id"],
        feature_names=tuple(metadata["feature_names"]),
        representation="raw",
        constraints=constraints,
        metadata={k: v for k, v in metadata.items() if k not in {
            "feature_dimension", "feature_schema_id", "feature_names"
        }},
    )
    catalog.save(output_file)

    print(
        f"\n[monotonicity] saved {len(constraints)} "
        "provisional directional records"
    )

    print(
        f"[monotonicity] saved {len(metadata['feature_profiles'])} "
        "feature profiles"
    )

    print(
        f"[monotonicity] output: {output_file}"
    )

    return constraints
