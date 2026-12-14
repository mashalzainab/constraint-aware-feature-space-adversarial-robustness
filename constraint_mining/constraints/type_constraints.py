
"""Data-driven feature type constraint extraction.

Infer empirical feature types from:
    - benign
    - malware
    - transformed

Exclude:
    - nonfunctional / unsuccessful

Discovery determines the type.
Validation independently checks the inferred type.
Test data remains untouched.

Output:
    type_constraints.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..io import read_config, read_features
from constraint_mining.schema import (
    Applicability,
    ConstraintCatalog,
    ConstraintSpec,
    DomainSpec,
    Tolerance,
    make_constraint_id,
)


POPULATIONS = ("benign", "malware", "transformed")
SPLITS = ("discovery", "validation")


# ------------------------------------------------------------
# Statistics collector
# ------------------------------------------------------------

class TypeStatistics:

    def __init__(self, dimension):
        self.dimension = dimension
        self.n_rows = 0

        self.n_finite = np.zeros(dimension, dtype=np.int64)
        self.n_nonfinite = np.zeros(dimension, dtype=np.int64)

        self.n_binary = np.zeros(dimension, dtype=np.int64)
        self.n_integer = np.zeros(dimension, dtype=np.int64)

        self.n_zero = np.zeros(dimension, dtype=np.int64)
        self.n_one = np.zeros(dimension, dtype=np.int64)

        self.minimum = np.full(dimension, np.inf)
        self.maximum = np.full(dimension, -np.inf)

    def update(self, X, atol=1e-6):
        X = np.asarray(X, dtype=np.float64)

        if X.ndim != 2 or X.shape[1] != self.dimension:
            raise ValueError("Invalid feature matrix shape")

        if len(X) == 0:
            return

        self.n_rows += len(X)

        finite = np.isfinite(X)
        values = np.where(finite, X, 0.0)

        is_zero = finite & (np.abs(values) <= atol)
        is_one = finite & (np.abs(values - 1.0) <= atol)

        is_binary = is_zero | is_one

        is_integer = (
            finite
            & (np.abs(values - np.rint(values)) <= atol)
        )

        self.n_finite += finite.sum(axis=0)
        self.n_nonfinite += (~finite).sum(axis=0)

        self.n_binary += is_binary.sum(axis=0)
        self.n_integer += is_integer.sum(axis=0)

        self.n_zero += is_zero.sum(axis=0)
        self.n_one += is_one.sum(axis=0)

        self.minimum = np.minimum(
            self.minimum,
            np.min(np.where(finite, X, np.inf), axis=0),
        )

        self.maximum = np.maximum(
            self.maximum,
            np.max(np.where(finite, X, -np.inf), axis=0),
        )

    def summary(self, index):
        n = int(self.n_finite[index])

        minimum = (
            float(self.minimum[index]) if n > 0 else None
        )
        maximum = (
            float(self.maximum[index]) if n > 0 else None
        )

        return {
            "n_rows": int(self.n_rows),
            "n_finite": n,
            "n_nonfinite": int(self.n_nonfinite[index]),
            "n_binary": int(self.n_binary[index]),
            "n_integer": int(self.n_integer[index]),
            "n_zero": int(self.n_zero[index]),
            "n_one": int(self.n_one[index]),
            "binary_rate": (
                float(self.n_binary[index] / n) if n else None
            ),
            "integer_rate": (
                float(self.n_integer[index] / n) if n else None
            ),
            "observed_min": minimum,
            "observed_max": maximum,
            "constant_observed": (
                bool(minimum == maximum) if n else None
            ),
            "distinct_binary_values_observed": (
                int(self.n_zero[index] > 0)
                + int(self.n_one[index] > 0)
            ),
        }


# ------------------------------------------------------------
# Empirical type inference
# ------------------------------------------------------------

def infer_type(stats, index):
    """Infer type from all finite discovery observations.

    Strict hierarchy:
        binary -> integer -> continuous.

    A type cannot be inferred when finite values are missing
    or nonfinite observations are present.
    """

    n = int(stats.n_finite[index])

    if n == 0:
        return "unknown"

    if stats.n_nonfinite[index] > 0:
        return "unknown"

    if stats.n_binary[index] == n:
        return "binary"

    if stats.n_integer[index] == n:
        return "integer"

    return "continuous"


def validate_type(stats, index, inferred_type):
    """Evaluate whether validation observations support the type.

    Continuous is the broadest numeric classification here.
    We cannot prove semantic continuity from finite observations.
    """

    n = int(stats.n_finite[index])

    if n == 0 or stats.n_nonfinite[index] > 0:
        return {
            "status": "insufficient_or_nonfinite",
            "violations": None,
            "violation_rate": None,
        }

    if inferred_type == "binary":
        violations = n - int(stats.n_binary[index])

    elif inferred_type == "integer":
        violations = n - int(stats.n_integer[index])

    elif inferred_type == "continuous":
        violations = 0

    else:
        return {
            "status": "unknown_type",
            "violations": None,
            "violation_rate": None,
        }

    rate = violations / n

    return {
        "status": (
            "supported"
            if violations == 0
            else "contradicted"
        ),
        "violations": int(violations),
        "violation_rate": float(rate),
    }


# ------------------------------------------------------------
# Feature names
# ------------------------------------------------------------

def load_feature_names(path, dimension):
    if not path:
        return [f"feature_{j}" for j in range(dimension)]

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        names = data

    elif isinstance(data, dict):
        if "feature_names" in data:
            names = data["feature_names"]

        elif all(str(k).isdigit() for k in data):
            names = [
                data[str(j)]
                for j in range(dimension)
            ]

        elif all(
            isinstance(v, int)
            and not isinstance(v, bool)
            for v in data.values()
        ):
            names = [None] * dimension

            for name, index in data.items():
                if not 0 <= index < dimension:
                    raise ValueError(
                        f"Invalid feature-name index: {index}"
                    )
                if names[index] is not None:
                    raise ValueError(
                        f"Duplicate feature-name index: {index}"
                    )
                names[index] = name

        else:
            raise ValueError("Unsupported feature-name format")

    else:
        raise ValueError("Unsupported feature-name format")

    if len(names) != dimension:
        raise ValueError(
            f"Expected {dimension} feature names, "
            f"received {len(names)}"
        )

    if not all(isinstance(name, str) for name in names):
        raise ValueError("Invalid or missing feature names")

    return names


# ------------------------------------------------------------
# Dataset processing
# ------------------------------------------------------------

def load_selected_rows(manifest_path):
    df = pd.read_csv(
        manifest_path,
        usecols=["population", "split", "source_row"],
    )

    df = df[df["population"].isin(POPULATIONS)]
    df = df[df["split"].isin(SPLITS)]

    selected = {}

    for population in POPULATIONS:
        for split in SPLITS:
            rows = df.loc[
                (df["population"] == population)
                & (df["split"] == split),
                "source_row",
            ].to_numpy(dtype=np.int64)

            if len(rows) != len(np.unique(rows)):
                raise ValueError(
                    f"Duplicate source rows: {population}/{split}"
                )

            selected[(population, split)] = rows

        discovery = selected[(population, "discovery")]
        validation = selected[(population, "validation")]

        if np.intersect1d(discovery, validation).size:
            raise ValueError(
                f"Overlapping discovery/validation rows: "
                f"{population}"
            )

    return selected


def collect_statistics(
    X,
    indices,
    dimension,
    batch_size,
    atol,
):
    stats = TypeStatistics(dimension)

    if len(indices):
        if np.min(indices) < 0 or np.max(indices) >= len(X):
            raise ValueError("Manifest indices outside feature matrix")

    # Sort for more predictable access to memmapped arrays.
    indices = np.sort(indices)

    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start:start + batch_size]

        batch = np.asarray(
            X[batch_indices],
            dtype=np.float64,
        )

        stats.update(batch, atol=atol)

    return stats


def merge_statistics(statistics, dimension):
    """Combine population statistics without loading raw data."""

    result = TypeStatistics(dimension)

    for stats in statistics:
        result.n_rows += stats.n_rows

        for attr in (
            "n_finite",
            "n_nonfinite",
            "n_binary",
            "n_integer",
            "n_zero",
            "n_one",
        ):
            setattr(
                result,
                attr,
                getattr(result, attr) + getattr(stats, attr),
            )

        result.minimum = np.minimum(
            result.minimum,
            stats.minimum,
        )

        result.maximum = np.maximum(
            result.maximum,
            stats.maximum,
        )

    return result


# ------------------------------------------------------------
# Extraction
# ------------------------------------------------------------

def extract(
    *,
    config,
    manifest,
    batch_size=8192,
    atol=1e-6,
):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    if atol < 0:
        raise ValueError("atol must be nonnegative")

    cfg = read_config(config)

    dimension = int(cfg["dimension"])

    names = load_feature_names(
        cfg.get("feature_names"),
        dimension,
    )

    selected = load_selected_rows(manifest)

    population_stats = {}

    for population in POPULATIONS:

        X = read_features(
            cfg["populations"][population],
            dimension,
        )

        for split in SPLITS:
            indices = selected[(population, split)]

            stats = collect_statistics(
                X=X,
                indices=indices,
                dimension=dimension,
                batch_size=batch_size,
                atol=atol,
            )

            population_stats[(population, split)] = stats

            print(
                f"[type] {population}/{split}: "
                f"{len(indices):,} samples",
                flush=True,
            )

    discovery = merge_statistics(
        [
            population_stats[(p, "discovery")]
            for p in POPULATIONS
        ],
        dimension,
    )

    validation = merge_statistics(
        [
            population_stats[(p, "validation")]
            for p in POPULATIONS
        ],
        dimension,
    )

    constraints = []

    counts = {
        "binary": 0,
        "integer": 0,
        "continuous": 0,
        "unknown": 0,
    }

    validation_counts = {
        "supported": 0,
        "contradicted": 0,
        "insufficient_or_nonfinite": 0,
        "unknown_type": 0,
    }

    for j in range(dimension):

        inferred_type = infer_type(discovery, j)

        counts[inferred_type] += 1

        validation_result = validate_type(
            validation,
            j,
            inferred_type,
        )

        validation_counts[
            validation_result["status"]
        ] += 1

        discovery_summary = discovery.summary(j)
        validation_summary = validation.summary(j)

        constant_observed = discovery_summary[
            "constant_observed"
        ]

        # A constant feature classified as binary/integer
        # has weaker evidence about its actual domain.
        underdetermined = (
            constant_observed is True
            and inferred_type in ("binary", "integer")
        )

        # Unknown is not a learned domain. Preserve the classification as
        # evidence, but do not emit a vacuous continuous-domain rule.
        if inferred_type == "unknown":
            continue

        constraint = ConstraintSpec(
            id=make_constraint_id(
                "type",
                {
                    "feature_index": j,
                    "kind": inferred_type,
                    "absolute_tolerance": atol,
                    "relative_tolerance": 0.0,
                    "representation": "raw",
                },
            ),
            category="type",
            method="empirical_value_type_inference_v2",
            domain=DomainSpec(
                feature_index=j,
                kind=inferred_type,
            ),
            applicability=Applicability(),
            tolerance=Tolerance(absolute=atol, relative=0.0),
            enforcement="provisional",
            evidence={
                "classification": inferred_type,
                "classification_source": "observed_values",
                "discovery": discovery_summary,
                "validation": validation_summary,
                "validation_result": validation_result,
                "per_population": {
                    p: {
                        "discovery": population_stats[
                            (p, "discovery")
                        ].summary(j),
                        "validation": population_stats[
                            (p, "validation")
                        ].summary(j),
                    }
                    for p in POPULATIONS
                },
                "constant_observed": constant_observed,
                "type_underdetermined": bool(
                    underdetermined
                ),
                "semantic_type_verified": False,
            },
            provenance={
                "feature_index": j,
                "feature_name": names[j],
                "method": "data_driven",
                "populations": list(POPULATIONS),
            },
        )

        constraints.append(constraint)

    metadata = {
        "method": "empirical_value_type_inference_v2",
        "dimension": dimension,
        "populations": list(POPULATIONS),
        "excluded_populations": ["nonfunctional"],
        "discovery_rows": discovery.n_rows,
        "validation_rows": validation.n_rows,
        "test_rows_used": 0,
        "absolute_tolerance": atol,
        "type_distribution": counts,
        "emitted_rules": len(constraints),
        "skipped_unknown_features": counts["unknown"],
        "validation_distribution": validation_counts,
        "note": (
            "Types are inferred from observed values. "
            "Binary/integer compatibility is empirical, "
            "not a semantic guarantee."
        ),
    }

    return constraints, metadata


# ------------------------------------------------------------
# Pipeline interface
# ------------------------------------------------------------

def run(
    *,
    config,
    manifest,
    output_dir,
    batch_size=8192,
    atol=1e-6,
    **kwargs,
):
    constraints, metadata = extract(
        config=config,
        manifest=manifest,
        batch_size=batch_size,
        atol=atol,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "type_constraints.json"

    cfg = read_config(config)
    dimension = int(cfg["dimension"])
    names = load_feature_names(cfg.get("feature_names"), dimension)

    # A schema identifier is bound to the actual ordered feature names.
    # Avoid tying the generic catalog to the PE extractor name or path.
    import hashlib
    schema_payload = json.dumps(names, ensure_ascii=False, separators=(",", ":"))
    schema_id = "ordered_names_sha256:" + hashlib.sha256(
        schema_payload.encode("utf-8")
    ).hexdigest()

    catalog = ConstraintCatalog(
        feature_dimension=dimension,
        feature_schema_id=schema_id,
        feature_names=tuple(names),
        representation="raw",
        constraints=constraints,
        metadata=metadata,
    )
    catalog.save(output_path)

    print("\n[type] Distribution:")
    for kind, n in metadata["type_distribution"].items():
        print(f"  {kind:12s}: {n:,}")

    print("\n[type] Validation:")
    for status, n in metadata[
        "validation_distribution"
    ].items():
        print(f"  {status:25s}: {n:,}")

    print(
        f"\n[type] saved {len(constraints)} constraints to {output_path} "
        f"(schema v2.0; native expressions sidecar)"
    )

    return constraints
