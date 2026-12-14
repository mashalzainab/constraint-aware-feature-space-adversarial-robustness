
"""Confidence-based, extractor-independent mutability mining.

Inputs:
    original_features.npy
    transformed_features.npy
    pair_manifest.csv

Method:
    - Split by original SHA-256 (60/20/20)
    - One deterministic pair per original and transformation
    - Compute transformation-specific change probabilities
    - Wilson 95% confidence intervals
    - Apply an operational change threshold of 1%
    - Require discovery and validation agreement

Global statuses:
    observed_mutable
    supported_low_mutability
    unresolved

Only supported-low-mutability candidates are emitted as
provisional equality rules. All feature classifications
and transformation-specific statistics are saved as metadata.

These rules are NOT universal immutability guarantees.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


import json
from constraint_mining.schema import (
    Applicability,
    ConstraintCatalog,
    ConstraintSpec,
    Tolerance,
    make_constraint_id,
)
from .type_constraints import load_feature_names


TAU = 0.01
ATOL = 1e-6
CONFIDENCE_Z = 1.959963984540054
MIN_SOURCES = 100
BATCH_SIZE = 2048

SPLITS = ("discovery", "validation")
ALL_PARTITIONS = ("discovery", "validation", "test")


def source_split(sha: str) -> str:
    """Deterministic source-disjoint 60/20/20 split."""
    digest = hashlib.sha256(
        sha.encode("utf-8")
    ).digest()

    value = int.from_bytes(digest[:8], "big") / 2**64

    if value < 0.60:
        return "discovery"
    if value < 0.80:
        return "validation"
    return "test"


def wilson_interval(k, n, z=CONFIDENCE_Z):
    """Vectorized Wilson score confidence interval."""
    k = np.asarray(k, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)

    lower = np.zeros_like(n)
    upper = np.ones_like(n)

    valid = n > 0

    p = np.zeros_like(n)
    p[valid] = k[valid] / n[valid]

    denominator = np.ones_like(n)
    denominator[valid] = 1 + z**2 / n[valid]

    center = np.zeros_like(n)
    margin = np.zeros_like(n)

    center[valid] = (
        p[valid] + z**2 / (2 * n[valid])
    ) / denominator[valid]

    margin[valid] = (
        z
        * np.sqrt(
            p[valid] * (1 - p[valid]) / n[valid]
            + z**2 / (4 * n[valid] ** 2)
        )
        / denominator[valid]
    )

    lower[valid] = np.maximum(
        0, center[valid] - margin[valid]
    )

    upper[valid] = np.minimum(
        1, center[valid] + margin[valid]
    )

    return lower, upper


def prepare_pairs(manifest_path, total_rows):
    """Select one pair per source and transformation."""

    df = pd.read_csv(manifest_path)

    required = {
        "original_sha256",
        "transformation",
    }

    if not required.issubset(df.columns):
        raise ValueError(
            f"Manifest must contain {sorted(required)}"
        )

    if len(df) != total_rows:
        raise ValueError(
            "Pair manifest and feature arrays are not aligned"
        )

    df = df.copy()

    if df["original_sha256"].isna().any():
        raise ValueError("Missing original SHA-256")

    if df["transformation"].isna().any():
        raise ValueError("Missing transformation labels")

    df["original_sha256"] = (
        df["original_sha256"].astype(str).str.lower()
    )

    df["row_index"] = np.arange(
        len(df), dtype=np.int64
    )

    # Stable representative selection independently of
    # the original CSV ordering where SHA is available.
    sort_columns = [
        "original_sha256",
        "transformation",
    ]

    if "variant_sha256" in df.columns:
        sort_columns.append("variant_sha256")

    sort_columns.append("row_index")

    df = df.sort_values(sort_columns, kind="stable")

    df = df.drop_duplicates(
        ["original_sha256", "transformation"],
        keep="first",
    ).copy()

    df["split"] = df["original_sha256"].map(
        source_split
    )

    return df


def collect_changes(X, Z, indices, atol):
    """Count changed feature values over selected pairs."""

    dimension = X.shape[1]

    changed_counts = np.zeros(
        dimension, dtype=np.int64
    )

    valid_counts = np.zeros(
        dimension, dtype=np.int64
    )

    indices = np.asarray(
        indices, dtype=np.int64
    )

    for start in range(
        0, len(indices), BATCH_SIZE
    ):
        batch = indices[start:start + BATCH_SIZE]

        a = np.asarray(
            X[batch], dtype=np.float64
        )
        b = np.asarray(
            Z[batch], dtype=np.float64
        )

        valid = np.isfinite(a) & np.isfinite(b)

        changed = (
            valid
            & (np.abs(b - a) > atol)
        )

        changed_counts += changed.sum(axis=0)
        valid_counts += valid.sum(axis=0)

    lower, upper = wilson_interval(
        changed_counts, valid_counts
    )

    rates = np.divide(
        changed_counts,
        valid_counts,
        out=np.zeros(dimension, dtype=np.float64),
        where=valid_counts > 0,
    )

    return {
        "n_changed": changed_counts,
        "n_valid": valid_counts,
        "rate": rates,
        "lower": lower,
        "upper": upper,
    }


def classify(stats, tau, min_sources):
    """Classify per-feature, per-transformation evidence."""

    result = np.full(
        len(stats["rate"]),
        "unresolved",
        dtype=object,
    )

    sufficient = (
        stats["n_valid"] >= min_sources
    )

    result[
        sufficient & (stats["lower"] >= tau)
    ] = "mutable"

    result[
        sufficient & (stats["upper"] < tau)
    ] = "low_mutability"

    return result


def combined_status(discovery, validation):
    """Require independent discovery/validation agreement."""

    result = np.full(
        len(discovery),
        "unresolved",
        dtype=object,
    )

    mutable = (
        (discovery == "mutable")
        & (validation == "mutable")
    )

    low = (
        (discovery == "low_mutability")
        & (validation == "low_mutability")
    )

    result[mutable] = "mutable"
    result[low] = "low_mutability"

    return result


def mine(
    *,
    original_path,
    transformed_path,
    manifest_path,
    tau=TAU,
    atol=ATOL,
    min_sources=MIN_SOURCES,
    feature_names=None,
    feature_schema_id=None,
):
    if not 0 < tau < 1:
        raise ValueError("tau must lie between 0 and 1")

    if atol < 0 or min_sources <= 0:
        raise ValueError("Invalid tolerance or source minimum")

    X = np.load(
        original_path, mmap_mode="r"
    )
    Z = np.load(
        transformed_path, mmap_mode="r"
    )

    if X.shape != Z.shape or X.ndim != 2:
        raise ValueError("Invalid paired feature arrays")

    dimension = X.shape[1]
    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(dimension)]
    if len(feature_names) != dimension or len(set(feature_names)) != dimension:
        raise ValueError("feature_names must be unique and match feature dimension")
    if feature_schema_id is None:
        schema_payload = json.dumps(feature_names, ensure_ascii=False, separators=(",", ":"))
        feature_schema_id = "ordered_names_sha256:" + hashlib.sha256(schema_payload.encode("utf-8")).hexdigest()
    # The second half of [candidate | original] is addressed by original_<index>
    # when catalogs are evaluated. Prevent name collisions in the augmented matrix.
    original_names = {f"original_{i}" for i in range(dimension)}
    if original_names.intersection(feature_names):
        raise ValueError("feature names collide with reserved original_<index> names")

    from tabularbench.constraints import relation_constraint as tb

    pairs = prepare_pairs(
        manifest_path, len(X)
    )

    transformations = sorted(
        pairs["transformation"].unique()
    )
    if not transformations:
        raise ValueError("No paired transformations available for mutability mining")

    statuses = {}
    evidence = {}

    for transformation in transformations:
        evidence[transformation] = {}

        split_statuses = {}

        for split in SPLITS:
            subset = pairs[
                (pairs["transformation"] == transformation)
                & (pairs["split"] == split)
            ]

            stats = collect_changes(
                X,
                Z,
                subset["row_index"].to_numpy(),
                atol,
            )

            status = classify(
                stats, tau, min_sources
            )

            evidence[transformation][split] = stats
            split_statuses[split] = status

        statuses[transformation] = combined_status(
            split_statuses["discovery"],
            split_statuses["validation"],
        )

        print(
            f"[mutability] {transformation}: "
            f"{dict(Counter(statuses[transformation]))}",
            flush=True,
        )

    profiles = []
    constraints = []

    for j in range(dimension):
        by_transformation = {
            t: str(statuses[t][j])
            for t in transformations
        }

        if any(
            value == "mutable"
            for value in by_transformation.values()
        ):
            global_status = "observed_mutable"

        elif all(
            value == "low_mutability"
            for value in by_transformation.values()
        ):
            global_status = "supported_low_mutability"

        else:
            global_status = "unresolved"

        feature_evidence = {}

        for transformation in transformations:
            feature_evidence[transformation] = {}

            for split in SPLITS:
                s = evidence[transformation][split]

                feature_evidence[transformation][split] = {
                    "n_valid": int(s["n_valid"][j]),
                    "n_changed": int(s["n_changed"][j]),
                    "change_rate": float(s["rate"][j]),
                    "ci_lower": float(s["lower"][j]),
                    "ci_upper": float(s["upper"][j]),
                }

            feature_evidence[transformation][
                "status"
            ] = by_transformation[transformation]

        profile = {
            "feature_index": j,
            "status": global_status,
            "by_transformation": feature_evidence,
        }

        profiles.append(profile)

        # Global low-mutability means low changes on EACH observed
        # transformation family, not universal immutability. Emit a
        # provisional, transformation-scoped equality on aligned pairs.
        if global_status == "supported_low_mutability":
            expression = tb.EqualConstraint(
                tb.Feature(feature_names[j]),
                tb.Feature(f"original_{j}"),
            )
            constraints.append(
                ConstraintSpec(
                    id=make_constraint_id(
                        "mutability",
                        {
                            "feature_index": j,
                            "comparison": "candidate_eq_original",
                            "transformations": transformations,
                            "absolute_tolerance": float(atol),
                            "feature_schema_id": feature_schema_id,
                        },
                    ),
                    category="mutability",
                    method="source_disjoint_wilson_v2",
                    expression=expression,
                    applicability=Applicability(
                        transformations=tuple(transformations),
                        requires_original=True,
                    ),
                    tolerance=Tolerance(absolute=float(atol), relative=0.0),
                    enforcement="provisional",
                    evidence={
                        "classification": global_status,
                        "threshold": float(tau),
                        "confidence_level": 0.95,
                        "transformation_statistics": feature_evidence,
                        "universal_immutability_proven": False,
                    },
                    provenance={
                        "feature_index": j,
                        "feature_name": feature_names[j],
                        "method": "paired_observation",
                        "feature_space": "raw",
                    },
                )
            )


    counts = dict(Counter(
        p["status"] for p in profiles
    ))

    return constraints, profiles, counts, {
        "n_original_pairs": int(len(X)),
        "n_unique_sources": int(
            pairs["original_sha256"].nunique()
        ),
        "n_representative_pairs": int(len(pairs)),
        "transformations": transformations,
        "source_split": "sha256_hash_60_20_20",
        "representative_policy": (
            "one_pair_per_original_per_transformation"
        ),
    }


def run(
    *,
    config,
    manifest,
    output_dir,
    tau=TAU,
    atol=ATOL,
    min_sources=MIN_SOURCES,
    **kwargs,
):
    """Pipeline-compatible entry point.

    The paired feature paths are read from config.paths.json.
    The prepared population manifest is not used here:
    paired observations have their own pair_manifest.csv.
    """

    with open(config, encoding="utf-8") as f:
        cfg = json.load(f)

    paired = cfg["paired_features"]
    dimension = int(cfg["dimension"])
    names = load_feature_names(cfg.get("feature_names"), dimension)
    schema_payload = json.dumps(names, ensure_ascii=False, separators=(",", ":"))
    feature_schema_id = "ordered_names_sha256:" + hashlib.sha256(
        schema_payload.encode("utf-8")
    ).hexdigest()

    constraints, profiles, counts, info = mine(
        original_path=paired["original_features"],
        transformed_path=paired["transformed_features"],
        manifest_path=paired["pair_manifest"],
        tau=tau,
        atol=atol,
        min_sources=min_sources,
        feature_names=names,
        feature_schema_id=feature_schema_id,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    output_path = (
        output_dir / "mutability_constraints.json"
    )

    catalog = ConstraintCatalog(
        feature_dimension=dimension,
        feature_schema_id=feature_schema_id,
        feature_names=tuple(names),
        representation="raw",
        constraints=constraints,
        metadata={
            "category": "mutability",
            "method": "source_disjoint_wilson_v2",
            "tau": float(tau),
            "atol": float(atol),
            "confidence_level": 0.95,
            "min_sources_per_transformation": min_sources,
            "classification_counts": counts,
            "dataset": info,
            "feature_profiles": profiles,
            "test_split_used": False,
            "warning": (
                "Low mutability is not universal immutability. "
                "Candidate equality rules apply only to the "
                "observed transformation families with original pairs."
            ),
        },
    )
    catalog.save(output_path)

    print("\n[mutability] Global classification:")
    for status in (
        "observed_mutable",
        "supported_low_mutability",
        "unresolved",
    ):
        print(
            f"  {status:28s}: "
            f"{counts.get(status, 0):5d}"
        )
    print(f"\n[mutability] saved {len(constraints)} provisional low-mutability rules")

    return constraints
