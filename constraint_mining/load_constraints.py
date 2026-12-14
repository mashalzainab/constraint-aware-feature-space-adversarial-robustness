"""Load schema-v2 constraint catalogs produced by constraint_mining.pipeline.

Only use trusted locally generated catalogs: ConstraintCatalog.load unpickles the
verified .expressions.pkl sidecar.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from constraint_mining.schema import ConstraintCatalog, ConstraintSpec


CATEGORIES = (
    "type", "boundary", "mutability", "monotonicity", "relational", "plausibility"
)

# Catalogs written by scripts/mine_constraints.sh ember_v3.
DEFAULT_DIRECTORY = Path(__file__).resolve().parents[1] / "catalogs" / "ember_v3"


class ConstraintLoader:
    """Read and validate generated constraint catalogs without modifying them."""

    def __init__(self, directory: str | Path = DEFAULT_DIRECTORY):
        self.directory = Path(directory).expanduser()

    def load(self, category: str) -> ConstraintCatalog:
        """Return complete catalog, including native ASTs and metadata."""
        if category not in CATEGORIES:
            raise ValueError(f"Unknown category {category!r}; expected one of {CATEGORIES}")
        path = self.directory / f"{category}_constraints.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing constraint catalog: {path}")
        catalog = ConstraintCatalog.load(path)
        if any(rule.category != category for rule in catalog.constraints):
            raise ValueError(f"{path}: contains rules from another category")
        return catalog

    def load_type(self) -> ConstraintCatalog:
        return self.load("type")

    def load_types(self) -> ConstraintCatalog:
        return self.load_type()

    def load_boundary(self) -> ConstraintCatalog:
        return self.load("boundary")

    def load_mutability(self) -> ConstraintCatalog:
        return self.load("mutability")

    def load_monotonicity(self) -> ConstraintCatalog:
        return self.load("monotonicity")

    def load_relational(self) -> ConstraintCatalog:
        return self.load("relational")

    def load_plausibility(self) -> ConstraintCatalog:
        return self.load("plausibility")

    def load_all(self) -> dict[str, ConstraintCatalog]:
        """Read all six catalogs; reject incompatible feature schemas or rule IDs."""
        catalogs = {category: self.load(category) for category in CATEGORIES}
        signatures = {
            (c.feature_dimension, c.feature_schema_id, c.feature_names, c.representation)
            for c in catalogs.values()
        }
        if len(signatures) != 1:
            raise ValueError("Catalogs have inconsistent feature schemas")
        ids = [rule.id for catalog in catalogs.values() for rule in catalog.constraints]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate constraint IDs across catalogs")
        return catalogs

    def load_rules(self, category: str) -> list[ConstraintSpec]:
        """Convenience method to return rules instead of the full catalog."""
        return self.load(category).constraints

    def mutability_statuses(self) -> dict[int, str]:
        """Read per-feature classifications stored in mutability catalog metadata.

        These are *observations*, not formal guarantees of immutability.
        """
        catalog = self.load_mutability()
        profiles = catalog.metadata.get("feature_profiles")
        if not isinstance(profiles, list):
            raise ValueError("Mutability catalog lacks metadata.feature_profiles")
        statuses: dict[int, str] = {}
        allowed = {"observed_mutable", "supported_low_mutability", "unresolved"}
        for profile in profiles:
            idx = int(profile["feature_index"])
            status = profile["status"]
            if not 0 <= idx < catalog.feature_dimension or status not in allowed:
                raise ValueError(f"Invalid mutability profile: {profile}")
            if idx in statuses:
                raise ValueError(f"Duplicate mutability profile for feature {idx}")
            statuses[idx] = status
        if len(statuses) != catalog.feature_dimension:
            raise ValueError(
                f"Expected {catalog.feature_dimension} mutability profiles, got {len(statuses)}"
            )
        return statuses

    def observed_mutable_mask(self) -> np.ndarray:
        """Boolean vector: True only where mining observed mutable behavior.

        Unresolved and low-mutability features are False. This is a conservative
        attack-support policy, not proof that False features are immutable.
        """
        statuses = self.mutability_statuses()
        mask = np.zeros(len(statuses), dtype=bool)
        for idx, status in statuses.items():
            mask[idx] = (status == "observed_mutable")
        return mask


if __name__ == "__main__":
    loader = ConstraintLoader()
    catalogs = loader.load_all()
    for name, catalog in catalogs.items():
        print(f"{name:14s}: {len(catalog.constraints):6d} constraints")
    statuses = loader.mutability_statuses()
    for status in ("observed_mutable", "supported_low_mutability", "unresolved"):
        print(f"{status:26s}: {sum(s == status for s in statuses.values()):6d} features")
