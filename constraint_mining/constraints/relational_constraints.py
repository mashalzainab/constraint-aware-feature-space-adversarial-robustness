
"""Relational constraint extraction with Relational Template Mining (RTM).

Uses:
    constraint_mining.rtm.MiningData
    constraint_mining.rtm.mine            (candidate generation + selection)
    constraint_mining.rtm.features_of

Constraints remain native TabularBench AST objects.

Outputs (unified schema v2):
    relational_constraints.json              - catalog metadata and evidence
    relational_constraints.expressions.pkl   - native TabularBench AST sidecar

The pickle file must only be loaded from trusted local outputs.

This module does not use feature-extractor knowledge.
"""

from __future__ import annotations

import json
import logging
import copy
import hashlib
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from constraint_mining.rtm import MiningData, features_of
from constraint_mining import rtm
from constraint_mining.schema import (
    Applicability, ConstraintCatalog, ConstraintSpec, Tolerance, make_constraint_id,
)
from constraint_mining.constraints.type_constraints import load_feature_names


from tabularbench.constraints.relation_constraint import (
    Constant,
    Feature,
    MathOperation,
    SafeDivision,
    ManySum,
    Log,
    OrConstraint,
    AndConstraint,
    LessEqualConstraint,
    LessConstraint,
    EqualConstraint,
    Count,
)


logger = logging.getLogger(__name__)


# ============================================================
# Configuration
# ============================================================

# Values-only track: miners see opaque feature identifiers, never EMBER names.
TRACKS = ("values",)

# Zero violations on discovery and validation data (Appendix F, Eq. 29).
MAX_VIOL = 0.0
# Significance threshold: 2 * log2(d) + MARGIN_BITS bits.
MARGIN_BITS = 10.0

# Use opaque feature identifiers.
# No EMBER feature names enter the values-track miners.
FEATURE_PREFIX = "feature_"

# Relational constraints must depend on >= 2 distinct features.
MIN_RELATIONAL_FEATURES = 2

# Keep all selected candidates in the diagnostic report.
SAVE_REJECTED = True


# ============================================================
# JSON-compatible conversion
# ============================================================

def json_safe(value):
    """Convert NumPy scalars and containers to JSON-safe values."""

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, dict):
        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [
            json_safe(v)
            for v in value
        ]

    if isinstance(value, (str, int, float, bool)):
        return value

    if value is None:
        return None

    return str(value)


# ============================================================
# TabularBench AST to readable text
# ============================================================

def constraint_to_string(node):
    """Readable rendering; native AST remains unchanged."""

    if isinstance(node, Feature):
        return str(node.feature_id)

    if isinstance(node, Constant):
        return str(node.constant)

    if isinstance(node, MathOperation):
        left = constraint_to_string(node.left_operand)
        right = constraint_to_string(node.right_operand)

        return f"({left} {node.operator} {right})"

    if isinstance(node, ManySum):
        return "(" + " + ".join(
            constraint_to_string(x)
            for x in node.operands
        ) + ")"

    if isinstance(node, SafeDivision):
        dividend = constraint_to_string(node.dividend)
        divisor = constraint_to_string(node.divisor)
        fill = constraint_to_string(node.fill_value)

        return (
            f"SafeDivision({dividend}, "
            f"{divisor}, {fill})"
        )

    if isinstance(node, Log):
        value = constraint_to_string(node.operand)

        if node.safe_value is None:
            return f"Log({value})"

        return (
            f"Log({value}, "
            f"safe={constraint_to_string(node.safe_value)})"
        )

    if isinstance(node, Count):
        expressions = ", ".join(
            constraint_to_string(x)
            for x in node.operands
        )

        return (
            f"Count([{expressions}], "
            f"inverse={node.inverse})"
        )

    if isinstance(node, EqualConstraint):
        left = constraint_to_string(node.left_operand)
        right = constraint_to_string(node.right_operand)

        if node.tolerance is not None:
            tolerance = constraint_to_string(node.tolerance)

            return (
                f"Equal({left}, {right}, "
                f"tolerance={tolerance})"
            )

        return f"({left} == {right})"

    if isinstance(node, LessEqualConstraint):
        return (
            f"({constraint_to_string(node.left_operand)} "
            f"<= {constraint_to_string(node.right_operand)})"
        )

    if isinstance(node, LessConstraint):
        return (
            f"({constraint_to_string(node.left_operand)} "
            f"< {constraint_to_string(node.right_operand)})"
        )

    if isinstance(node, OrConstraint):
        return "(" + " OR ".join(
            constraint_to_string(x)
            for x in node.operands
        ) + ")"

    if isinstance(node, AndConstraint):
        return "(" + " AND ".join(
            constraint_to_string(x)
            for x in node.operands
        ) + ")"

    raise TypeError(
        f"Unsupported TabularBench AST node: "
        f"{type(node).__name__}"
    )


# ============================================================
# Manifest loading
# ============================================================

def find_column(frame, candidates, label, required=True):
    lookup = {
        str(col).lower(): col
        for col in frame.columns
    }

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    if required:
        raise ValueError(
            f"Cannot identify {label} in manifest. "
            f"Expected one of {candidates}; "
            f"available: {list(frame.columns)}"
        )

    return None


def resolve_path(value, base_dir):
    path = Path(str(value)).expanduser()

    if path.is_absolute():
        return path

    if path.exists():
        return path

    return base_dir / path


def load_prepared_populations(manifest_path, dimension):
    """Load discovery and validation matrices from a row-level manifest.

    Expected row-level columns:
        population, split, feature_path, row_index

    Supported alternative names are detected below.

    The feature_path should identify a .npy matrix and row_index its
    zero-based row index. Multiple rows may reference the same matrix.

    This loader is intentionally isolated from the mining logic so it
    can be replaced with constraint_mining.io when needed.
    """

    manifest_path = Path(manifest_path)

    frame = pd.read_csv(manifest_path)

    population_col = find_column(
        frame,
        ("population", "dataset", "source_population"),
        "population",
    )

    split_col = find_column(
        frame,
        ("split", "partition", "subset"),
        "split",
    )
    path_col = find_column(
        frame,
        (
            "source_features",
            "feature_path",
            "features_path",
            "npy_path",
            "matrix_path",
            "source_path",
        ),
        "feature matrix path",
    )

    row_col = find_column(
        frame,
        (
            "row_index",
            "feature_row",
            "source_row",
            "matrix_row",
            "index",
        ),
        "feature matrix row index",
    )

    frame[population_col] = (
        frame[population_col]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    frame[split_col] = (
        frame[split_col]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    aliases = {
        "training": "discovery",
        "train": "discovery",
        "val": "validation",
    }

    frame[split_col] = frame[split_col].replace(aliases)

    populations = ("benign", "malware", "transformed")

    selected = frame.loc[
        frame[population_col].isin(populations)
        & frame[split_col].isin(
            ("discovery", "validation")
        )
    ].copy()

    if selected.empty:
        raise ValueError(
            "No discovery/validation rows found in manifest"
        )

    # Load each matrix once; preserve manifest row order.
    matrices = {}

    for raw_path in selected[path_col].unique():

        path = resolve_path(
            raw_path,
            manifest_path.parent,
        )

        if not path.exists():
            raise FileNotFoundError(path)

        if path.suffix == ".npy":
            matrix = np.load(
                path,
                mmap_mode="r",
                allow_pickle=False,
            )

        elif path.suffix == ".dat":
            dtype = np.dtype(np.float32)

            file_size = path.stat().st_size
            row_size = dimension * dtype.itemsize

            if file_size % row_size != 0:
                raise ValueError(
                    f"Invalid EMBER feature matrix size: {path}\n"
                    f"File size: {file_size} bytes\n"
                    f"Expected row size: {row_size} bytes"
                )

            n_rows = file_size // row_size

            matrix = np.memmap(
                path,
                dtype=dtype,
                mode="r",
                shape=(n_rows, dimension),
            )

        else:
            raise ValueError(
                f"Unsupported feature file format: {path}"
            )

        if matrix.ndim != 2 or matrix.shape[1] != dimension:
            raise ValueError(
                f"Unexpected matrix shape for {path}: "
                f"{matrix.shape}"
            )

        matrices[raw_path] = matrix

    result = {}
    population_counts = {}

    for split in ("discovery", "validation"):

        chunks = []
        population_counts[split] = {}

        for population in populations:

            subset = selected.loc[
                (selected[split_col] == split)
                & (selected[population_col] == population)
            ]

            population_counts[split][population] = len(subset)

            if subset.empty:
                raise ValueError(
                    f"Missing {population}/{split} observations"
                )

            # Group matrix reads for efficiency.
            blocks = []

            for raw_path, group in subset.groupby(
                path_col,
                sort=False,
            ):
                indices = group[row_col].to_numpy(
                    dtype=np.int64
                )

                matrix = matrices[raw_path]

                if np.any(indices < 0) or np.any(
                    indices >= len(matrix)
                ):
                    raise IndexError(
                        f"Out-of-range feature row in {raw_path}"
                    )

                blocks.append(
                    np.asarray(
                        matrix[indices],
                        dtype=np.float64,
                    )
                )

            chunks.extend(blocks)

        result[split] = np.concatenate(
            chunks,
            axis=0,
        )

        if not np.isfinite(result[split]).all():
            raise ValueError(
                f"{split} contains non-finite values"
            )

    return (
        result["discovery"],
        result["validation"],
        population_counts,
    )


# ============================================================
# Mining data
# ============================================================

def create_mining_data(
    X_discovery,
    X_validation,
    *,
    track,
    feature_names,
):
    """Create mining data for either values or names track."""

    if track not in TRACKS:
        raise ValueError(f"Unsupported track: {track}")

    if X_discovery.shape[1] != X_validation.shape[1]:
        raise ValueError("Discovery and validation dimensions differ")

    dimension = X_discovery.shape[1]

    if len(feature_names) != dimension:
        raise ValueError("Feature-name count does not match dimension")

    if track == "values":
        mining_names = [
            f"{FEATURE_PREFIX}{i}"
            for i in range(dimension)
        ]
    else:
        mining_names = [str(name) for name in feature_names]

    if len(set(mining_names)) != dimension:
        raise ValueError(
            f"{track}: feature names must be unique"
        )

    return MiningData(
        name=f"ember24_relational_{track}",
        x_train=X_discovery,
        x_test=X_validation,
        feature_names=mining_names,
        expert=[],
        metadata=None,
    )


# ============================================================
# Candidate filtering
# ============================================================

def feature_indices(constraint, index_map):
    """Get integer feature positions from a TabularBench AST."""

    names = features_of(constraint)

    missing = set(names) - set(index_map)

    if missing:
        raise ValueError(
            f"Unknown feature identifiers: {sorted(missing)[:10]}"
        )

    return sorted(
        index_map[name]
        for name in names
    )


def candidate_record(candidate, index_map):
    """Build diagnostic JSON while keeping native AST intact."""

    return {
        "miner": candidate.miner,
        "kind": candidate.kind,
        "constraint": constraint_to_string(
            candidate.constraint
        ),
        "features": feature_indices(
            candidate.constraint,
            index_map,
        ),
        "info": json_safe(candidate.info),
    }


def is_relational(candidate, index_map):
    """Require at least two distinct feature dependencies."""

    indices = feature_indices(
        candidate.constraint,
        index_map,
    )

    return len(indices) >= MIN_RELATIONAL_FEATURES


# ============================================================
# Extraction
# ============================================================

def mine_relational(
    X_discovery,
    X_validation,
    feature_names,
):
    """Mine relational constraints using values and names tracks."""

    merged = {}
    track_results = {}
    all_candidates = []

    canonical_index = {
        f"{FEATURE_PREFIX}{i}": i
        for i in range(len(feature_names))
    }

    total_start = time.perf_counter()

    for track in TRACKS:
        print(f"\n{'=' * 70}")
        print(f"[relational] TRACK: {track}")
        print(f"{'=' * 70}")

        data = create_mining_data(
            X_discovery,
            X_validation,
            track=track,
            feature_names=feature_names,
        )

        print(f"[relational] discovery: {data.x_train.shape}")
        print(f"[relational] validation: {data.x_test.shape}")
        print(f"[relational] max_viol={MAX_VIOL}, margin_bits={MARGIN_BITS}")

        start = time.perf_counter()
        candidates = rtm.mine(data, max_viol=MAX_VIOL, margin_bits=MARGIN_BITS)
        elapsed = time.perf_counter() - start

        if hasattr(data, "rtm_audit"):
            print("[relational] RTM numerical candidate audit:")
            for key, value in sorted(data.rtm_audit.items()):
                print(f"  {key}: {value}")
        index_map = data.index()

        accepted = [
            candidate
            for candidate in candidates
            if candidate.info.get("status") == "accepted"
        ]

        accepted_relational = [
            candidate
            for candidate in accepted
            if is_relational(candidate, index_map)
        ]

        track_results[track] = {
            "evaluated_candidates": len(candidates),
            "accepted_candidates": len(accepted),
            "accepted_relational": len(accepted_relational),
            "counts_by_kind": dict(
                Counter(c.kind for c in accepted_relational)
            ),
            "candidate_status_counts": dict(
                Counter(
                    c.info.get("status", "unknown")
                    for c in candidates
                )
            ),
                        "runtime_seconds": elapsed,
        }

        print(
            f"[relational] {track}: "
            f"{len(accepted_relational)} accepted relational"
        )

        # Convert this track's names to stable feature_0...feature_N
        # identifiers, so expressions can be compared across tracks.
        to_canonical = {
            data.feature_names[i]: f"{FEATURE_PREFIX}{i}"
            for i in range(data.n_features)
        }

        for candidate in accepted_relational:
            canonical_expr = _rebind_feature_names(
                candidate.constraint,
                to_canonical,
            )

            canonical_text = constraint_to_string(canonical_expr)

            # Include kind to avoid conflating differently typed rules.
            key = (str(candidate.kind), canonical_text)

            if key not in merged:
                merged[key] = {
                    "kind": str(candidate.kind),
                    "expression": canonical_expr,
                    "canonical_text": canonical_text,
                    "source_tracks": [],
                    "source_methods": [],
                    "selection_by_track": {},
                }

            item = merged[key]

            if track not in item["source_tracks"]:
                item["source_tracks"].append(track)

            method = str(candidate.miner)
            if method not in item["source_methods"]:
                item["source_methods"].append(method)

            item["selection_by_track"][track] = json_safe(
                candidate.info
            )

        all_candidates.extend(candidates)

    elapsed_total = time.perf_counter() - total_start

    merged_rules = list(merged.values())

    source_counts = Counter()

    for item in merged_rules:
        sources = tuple(sorted(item["source_tracks"]))
        source_counts["+".join(sources)] += 1

    counts_by_kind = Counter(
        item["kind"]
        for item in merged_rules
    )

    print(f"\n{'=' * 70}")
    print("[relational] COMBINED RESULTS")
    print(f"{'=' * 70}")
    print(f"[relational] unique rules: {len(merged_rules)}")
    print(f"[relational] source overlap: {dict(source_counts)}")
    print(f"[relational] by kind: {dict(counts_by_kind)}")
    print(f"[relational] runtime: {elapsed_total:.2f} seconds")

    metadata = {
        "method": "relational_template_mining",
        "tracks": list(TRACKS),
        "max_viol": MAX_VIOL,
        "margin_bits": MARGIN_BITS,
        "feature_dimension": len(feature_names),
        "discovery_rows": len(X_discovery),
        "validation_rows": len(X_validation),
        "track_results": track_results,
        "unique_merged_rules": len(merged_rules),
        "overlap_by_source": dict(source_counts),
        "counts_by_kind": dict(counts_by_kind),
        "total_runtime_seconds": elapsed_total,
        "representation": "native_tabularbench_ast",
        "test_partition_used": False,
        "note": (
            "RTM values-only mining uses the discovery and validation "
            "populations. Selected rules are empirical and provisional."
        ),
    }

    return (
        all_candidates,
        merged_rules,
        canonical_index,
        metadata,
    )

# ============================================================
# Serialization
# ============================================================

def _rebind_feature_names(expression, name_map):
    """Copy native TabularBench AST and map opaque miner feature IDs to schema names.

    Mining remains fully names-independent. This step is only catalog packaging.
    Fail closed when a feature is unknown or when conversion is incomplete.
    """
    cloned = copy.deepcopy(expression)
    visited = set()

    def visit(node):
        if id(node) in visited:
            return
        visited.add(id(node))
        if isinstance(node, Feature):
            old = node.feature_id
            if old not in name_map:
                raise ValueError(f"Unknown mined feature name: {old!r}")
            node.feature_id = name_map[old]
            return
        if isinstance(node, (str, bytes, int, float, bool, type(None))):
            return
        if isinstance(node, (tuple, list, set)):
            for item in node:
                visit(item)
            return
        if isinstance(node, dict):
            for item in node.values():
                visit(item)
            return
        if hasattr(node, '__dict__'):
            for item in vars(node).values():
                visit(item)

    visit(cloned)
    remaining = set(features_of(cloned)) - set(name_map.values())
    if remaining:
        raise ValueError(f"Unconverted AST feature references: {sorted(remaining)[:5]}")
    return cloned


def save_results(
    output_dir,
    candidates,
    accepted,
    index_map,
    metadata,
    *,
    feature_names,
    feature_schema_id,
    absolute_tolerance=1e-6,
):
    """Save merged values/names rules in schema-v2 format."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not (
        np.isfinite(absolute_tolerance)
        and absolute_tolerance >= 0
    ):
        raise ValueError(
            "absolute_tolerance must be finite and nonnegative"
        )

    if len(feature_names) != len(index_map):
        raise ValueError("Feature schema dimension mismatch")

    # Canonical names -> actual schema names.
    name_map = {
        f"{FEATURE_PREFIX}{i}": feature_names[i]
        for i in range(len(feature_names))
    }

    if set(name_map) != set(index_map):
        raise ValueError("Unexpected canonical feature identifiers")

    rules = []
    ids_seen = set()
    deduplicated = 0

    for item in accepted:
        source_text = item["canonical_text"]

        used_indices = feature_indices(
            item["expression"],
            index_map,
        )

        semantic = {
            "kind": item["kind"],
            "expression": source_text,
            "features": used_indices,
            "feature_schema_id": feature_schema_id,
            "tolerance": float(absolute_tolerance),
        }

        cid = make_constraint_id(
            "relational",
            semantic,
        )

        if cid in ids_seen:
            deduplicated += 1
            continue

        ids_seen.add(cid)

        expression = _rebind_feature_names(
            item["expression"],
            name_map,
        )

        if len(set(features_of(expression))) < MIN_RELATIONAL_FEATURES:
            raise ValueError(
                f"Rebound constraint lost relational features: {cid}"
            )

        source_tracks = sorted(item["source_tracks"])
        source_methods = sorted(item["source_methods"])

        rules.append(
            ConstraintSpec(
                id=cid,
                category="relational",
                method=(
                    source_methods[0]
                    if len(source_methods) == 1
                    else "combined"
                ),
                expression=expression,
                applicability=Applicability(),
                tolerance=Tolerance(
                    absolute=float(absolute_tolerance),
                    relative=0.0,
                ),
                enforcement="provisional",
                evidence={
                    "mined_kind": item["kind"],
                    "selection_by_track": item["selection_by_track"],
                },
                provenance={
                    "source": "constraint_mining",
                    "source_tracks": source_tracks,
                    "source_methods": source_methods,
                    "feature_indices": used_indices,
                    "opaque_expression": source_text,
                },
            )
        )

    metadata = {
        **metadata,
        "feature_schema_id": feature_schema_id,
        "unique_rules_saved": len(rules),
        "duplicate_candidate_records_removed": deduplicated,
        "absolute_tolerance": float(absolute_tolerance),
        "feature_identifiers": "semantic_catalog_names",
    }

    if SAVE_REJECTED:
        metadata["candidate_status_counts"] = dict(
            Counter(
                candidate.info.get("status", "unknown")
                for candidate in candidates
            )
        )

    catalog = ConstraintCatalog(
        feature_dimension=len(feature_names),
        feature_schema_id=feature_schema_id,
        feature_names=tuple(feature_names),
        representation="raw",
        constraints=rules,
        metadata=metadata,
    )

    json_path = output_dir / "relational_constraints.json"

    catalog.save(json_path)

    return (
        catalog,
        json_path,
        json_path.with_suffix(".expressions.pkl"),
    )
    

# ============================================================
# Integration with constraint_mining.pipeline
# ============================================================

def run(
    *,
    config: str,
    manifest: str,
    output_dir: str,
    absolute_tolerance: float = 1e-6,
    **kwargs,
):
    """Schema-v2 entry point for combined relational mining."""

    _ = kwargs

    with open(config, "r", encoding="utf-8") as f:
        settings = json.load(f)

    dimension = int(settings["dimension"])

    feature_names = load_feature_names(
        settings.get("feature_names"),
        dimension,
    )

    if len(set(feature_names)) != dimension:
        raise ValueError(
            "Semantic feature names must be unique"
        )

    schema_payload = json.dumps(
        feature_names,
        ensure_ascii=False,
        separators=(",", ":"),
    )

    feature_schema_id = (
        "ordered_names_sha256:"
        + hashlib.sha256(
            schema_payload.encode("utf-8")
        ).hexdigest()
    )

    X_discovery, X_validation, populations = (
        load_prepared_populations(
            manifest_path=manifest,
            dimension=dimension,
        )
    )

    candidates, accepted, index_map, metadata = mine_relational(
        X_discovery,
        X_validation,
        feature_names,
    )

    metadata["population_counts"] = populations

    catalog, json_path, native_path = save_results(
        output_dir=output_dir,
        candidates=candidates,
        accepted=accepted,
        index_map=index_map,
        metadata=metadata,
        feature_names=feature_names,
        feature_schema_id=feature_schema_id,
        absolute_tolerance=absolute_tolerance,
    )

    print(
        f"[relational] saved "
        f"{len(catalog.constraints)} schema-v2 constraints"
    )
    print(f"[relational] catalog: {json_path}")
    print(f"[relational] native expressions: {native_path}")

    return catalog.constraints
