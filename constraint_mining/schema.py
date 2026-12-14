"""Extractor-independent schema for learned feature constraints (v2).

Math expressions are native TabularBench AST objects and are stored in a trusted
pickle sidecar. Feature domains are represented as DomainSpec because membership
and integer/binary domains are not all TabularBench relation AST primitives.

Feature indices in expressions:
  0 .. d-1       candidate features
  d .. 2*d-1     original features (only when requires_original=True)

This module defines storage and metadata; evaluation is a separate concern.
Only load pickle artifacts from trusted sources.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
from pathlib import Path
import pickle
from typing import Any, Literal, Mapping, Sequence

SCHEMA_VERSION = "2.0"
CATEGORIES = frozenset({"type", "boundary", "mutability", "monotonicity", "relational", "plausibility"})
ENFORCEMENTS = frozenset({"hard", "soft", "provisional"})
DOMAIN_KINDS = frozenset({"binary", "integer", "continuous", "categorical"})


def _safe_json(value: Any) -> Any:
    """Ensure metadata contains only finite, JSON-serializable values."""
    return json.loads(json.dumps(value, allow_nan=False, sort_keys=True))


def make_constraint_id(category: str, semantics: Mapping[str, Any]) -> str:
    """Stable ID from a caller-provided *semantic* descriptor, not evidence.

    Supply feature indices, comparison direction/bounds, transformation scope,
    and any tolerances affecting semantics. Do not include sampling statistics.
    """
    if category not in CATEGORIES:
        raise ValueError(f"Unknown category: {category}")
    encoded = json.dumps(_safe_json(dict(semantics)), sort_keys=True, separators=(",", ":"))
    return f"{category}_{sha256(encoded.encode('utf-8')).hexdigest()[:20]}"


@dataclass(frozen=True)
class DomainSpec:
    feature_index: int
    kind: Literal["binary", "integer", "continuous", "categorical"]
    values: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if type(self.feature_index) is not int or self.feature_index < 0:
            raise ValueError("Domain feature_index must be a nonnegative integer")
        if self.kind not in DOMAIN_KINDS:
            raise ValueError(f"Unknown domain kind: {self.kind}")
        if self.kind == "categorical" and not self.values:
            raise ValueError("Categorical domain requires allowed values")
        if self.kind != "categorical" and self.values:
            raise ValueError("Only categorical domains support explicit values")
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in self.values):
            raise ValueError("Domain values must be finite numbers")

    def to_dict(self) -> dict[str, Any]:
        return {"feature_index": self.feature_index, "kind": self.kind, "values": list(self.values)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "DomainSpec":
        return cls(feature_index=d["feature_index"], kind=d["kind"], values=tuple(d.get("values", [])))


@dataclass(frozen=True)
class PredicateSpec:
    """Serializable identifier for a trusted, explicitly registered evaluator.

    This is NOT an arbitrary Python callable and is NOT a TabularBench AST.
    Evaluation dispatches through a separate allowlisted registry.
    """
    evaluator: str
    rule_code: str
    parameters: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.evaluator, str) or not self.evaluator.strip():
            raise ValueError("Predicate evaluator identifier is required")
        if not isinstance(self.rule_code, str) or not self.rule_code.strip():
            raise ValueError("Predicate rule code is required")
        object.__setattr__(self, "parameters", _safe_json(self.parameters))

    def to_dict(self) -> dict[str, Any]:
        return {"evaluator": self.evaluator, "rule_code": self.rule_code,
                "parameters": self.parameters}

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> "PredicateSpec":
        return cls(evaluator=record["evaluator"], rule_code=record["rule_code"],
                   parameters=dict(record.get("parameters", {})))


@dataclass(frozen=True)
class Applicability:
    """Selection context, not part of the expression itself.

    Empty transformations means no transformation-family restriction.
    `requires_original` means evaluate with [candidate | aligned original].
    Extra preconditions can be introduced in a future schema version rather
    than silently interpreted as unconditional rules.
    """
    transformations: tuple[str, ...] = ()
    requires_original: bool = False

    def __post_init__(self) -> None:
        if type(self.requires_original) is not bool:
            raise TypeError("requires_original must be bool")
        if any(not isinstance(t, str) or not t.strip() for t in self.transformations):
            raise ValueError("Transformations must be nonempty strings")
        if len(set(self.transformations)) != len(self.transformations):
            raise ValueError("Duplicate transformation labels")

    def to_dict(self) -> dict[str, Any]:
        return {"transformations": list(self.transformations), "requires_original": self.requires_original}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Applicability":
        return cls(transformations=tuple(d.get("transformations", [])),
                   requires_original=d.get("requires_original", False))


@dataclass(frozen=True)
class Tolerance:
    absolute: float = 1e-6
    relative: float = 0.0

    def __post_init__(self) -> None:
        for v in (self.absolute, self.relative):
            if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
                raise ValueError("Tolerances must be finite, nonnegative numbers")

    def to_dict(self) -> dict[str, float]:
        return {"absolute": self.absolute, "relative": self.relative}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Tolerance":
        return cls(absolute=d.get("absolute", 1e-6), relative=d.get("relative", 0.0))


@dataclass
class ConstraintSpec:
    id: str
    category: str
    method: str
    # Exactly one: native TabularBench AST, typed domain, or registered predicate.
    expression: Any | None = None
    domain: DomainSpec | None = None
    predicate: PredicateSpec | None = None
    applicability: Applicability = field(default_factory=Applicability)
    tolerance: Tolerance = field(default_factory=Tolerance)
    enforcement: str = "provisional"
    evidence: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("Nonempty constraint ID required")
        if self.category not in CATEGORIES:
            raise ValueError(f"Unknown category: {self.category}")
        if not isinstance(self.method, str) or not self.method.strip():
            raise ValueError("Nonempty extraction method required")
        if sum(v is not None for v in (self.expression, self.domain, self.predicate)) != 1:
            raise ValueError("Specify exactly one of expression, domain, or predicate")
        if self.predicate is not None and self.category != "plausibility":
            raise ValueError("Registered predicates currently require plausibility category")
        if self.domain is not None and self.category != "type":
            raise ValueError("DomainSpec is reserved for type constraints")
        if self.domain is not None and self.applicability.requires_original:
            raise ValueError("Type domains cannot refer to original features")
        if self.enforcement not in ENFORCEMENTS:
            raise ValueError(f"Invalid enforcement: {self.enforcement}")
        self.evidence = _safe_json(self.evidence)
        self.provenance = _safe_json(self.provenance)

    @property
    def representation(self) -> str:
        return "domain" if self.domain is not None else ("predicate" if self.predicate is not None else "tabularbench")

    def to_metadata(self) -> dict[str, Any]:
        return {
            "id": self.id, "category": self.category, "method": self.method,
            "representation": self.representation,
            "domain": self.domain.to_dict() if self.domain else None,
            "predicate": self.predicate.to_dict() if self.predicate else None,
            "applicability": self.applicability.to_dict(),
            "tolerance": self.tolerance.to_dict(),
            "enforcement": self.enforcement,
            "evidence": self.evidence, "provenance": self.provenance,
        }

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, Any], expression: Any | None = None) -> "ConstraintSpec":
        kind = metadata["representation"]
        if kind not in {"domain", "tabularbench", "predicate"}:
            raise ValueError(f"Unknown representation: {kind}")
        if kind == "predicate" and not isinstance(metadata.get("predicate"), Mapping):
            raise ValueError("Predicate record lacks predicate definition")
        if kind == "tabularbench" and expression is None:
            raise ValueError("Missing native expression")
        if kind != "tabularbench" and expression is not None:
            raise ValueError("Only TabularBench records may contain native expressions")
        return cls(
            id=metadata["id"], category=metadata["category"], method=metadata["method"],
            expression=expression if kind == "tabularbench" else None,
            domain=DomainSpec.from_dict(metadata["domain"]) if kind == "domain" else None,
            predicate=PredicateSpec.from_dict(metadata["predicate"]) if kind == "predicate" else None,
            applicability=Applicability.from_dict(metadata.get("applicability", {})),
            tolerance=Tolerance.from_dict(metadata.get("tolerance", {})),
            enforcement=metadata.get("enforcement", "provisional"),
            evidence=metadata.get("evidence", {}), provenance=metadata.get("provenance", {}),
        )


@dataclass
class ConstraintCatalog:
    feature_dimension: int
    feature_schema_id: str
    constraints: list[ConstraintSpec]
    feature_names: tuple[str, ...] = ()
    representation: str = "raw"
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"Schema version must be {SCHEMA_VERSION}")
        if type(self.feature_dimension) is not int or self.feature_dimension <= 0:
            raise ValueError("feature_dimension must be a positive integer")
        if not self.feature_schema_id:
            raise ValueError("feature_schema_id must be provided")
        if self.feature_names and len(self.feature_names) != self.feature_dimension:
            raise ValueError("feature_names length must match feature_dimension")
        if self.feature_names and len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("feature_names must be unique")
        if not self.representation:
            raise ValueError("representation must be nonempty")
        ids = [r.id for r in self.constraints]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate constraint IDs in catalog")
        for r in self.constraints:
            if r.domain is not None and r.domain.feature_index >= self.feature_dimension:
                raise ValueError(f"Domain index out of bounds: {r.id}")
        self.metadata = _safe_json(self.metadata)

    def save(self, path: str | Path) -> None:
        """Write JSON metadata plus a trusted pickle sidecar for native ASTs.

        `path` is the catalog JSON filename. Both files are required for load().
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sidecar = path.with_suffix(".expressions.pkl")
        exprs = {r.id: r.expression for r in self.constraints if r.expression is not None}
        # Serialize first; write metadata only after successful expression serialization.
        blob = pickle.dumps(exprs, protocol=pickle.HIGHEST_PROTOCOL)
        expression_hash = sha256(blob).hexdigest()
        payload = {
            "schema_version": self.schema_version,
            "feature_dimension": self.feature_dimension,
            "feature_schema_id": self.feature_schema_id,
            "feature_names": list(self.feature_names),
            "representation": self.representation,
            "metadata": self.metadata,
            "expressions_file": sidecar.name,
            "expressions_sha256": expression_hash,
            "constraints": [r.to_metadata() for r in self.constraints],
        }
        sidecar.write_bytes(blob)
        path.write_text(json.dumps(_safe_json(payload), indent=2, allow_nan=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ConstraintCatalog":
        """Load a catalog and its *trusted* TabularBench pickle sidecar."""
        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported constraint catalog schema version")
        sidecar_name = payload["expressions_file"]
        if Path(sidecar_name).name != sidecar_name:
            raise ValueError("Expression sidecar must be next to catalog JSON")
        blob = path.with_name(sidecar_name).read_bytes()
        if sha256(blob).hexdigest() != payload["expressions_sha256"]:
            raise ValueError("Expression sidecar SHA-256 mismatch")
        # Only unpickle trusted locally created artifacts.
        exprs = pickle.loads(blob)
        rows = payload["constraints"]
        ids = {r["id"] for r in rows if r["representation"] == "tabularbench"}
        if set(exprs) != ids:
            raise ValueError("Expressions and metadata IDs differ")
        return cls(
            feature_dimension=payload["feature_dimension"],
            feature_schema_id=payload["feature_schema_id"],
            feature_names=tuple(payload.get("feature_names", [])),
            representation=payload.get("representation", "raw"),
            metadata=payload.get("metadata", {}),
            constraints=[ConstraintSpec.from_metadata(r, exprs.get(r["id"])) for r in rows],
        )
