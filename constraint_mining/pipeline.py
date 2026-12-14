"""Orchestrate six schema-v2 stages, including registered manual plausibility.
All stages save ConstraintCatalog JSON and expression sidecars.
Manual plausibility rules use PredicateSpec, not TabularBench expressions.
"""
from __future__ import annotations

import argparse
import json
import math
from importlib import import_module
from inspect import Parameter, signature
from pathlib import Path
from typing import Any, Mapping, Sequence

from constraint_mining.schema import ConstraintCatalog, SCHEMA_VERSION


STAGE_ORDER = (
    "type", "boundary", "mutability", "monotonicity", "relational", "plausibility"
)
DEFERRED_STAGES: tuple[str, ...] = ()

# Stages whose implementation depends on the EMBER version.
VERSIONED_STAGES = {"plausibility": "plausibility_manual_constraints_v{version}"}
FEATURE_DIMENSIONS = {2: 2381, 3: 2568}

PAIRED_STAGES = frozenset({"mutability", "monotonicity"})
MANUAL_STAGES = frozenset({"plausibility"})


def stage_module(stage: str, feature_version: int | float) -> str:
    version = int(feature_version)
    if version not in FEATURE_DIMENSIONS:
        raise ValueError(
            f"Unsupported feature_version {feature_version}; "
            f"allowed: {sorted(FEATURE_DIMENSIONS)}"
        )
    if stage in VERSIONED_STAGES:
        name = VERSIONED_STAGES[stage].format(version=version)
    else:
        name = f"{stage}_constraints"
    return f"constraint_mining.constraints.{name}"





def resolve_stages(stages: Sequence[str] | None) -> tuple[str, ...]:
    """Select stages in stable order; 'all' means all six stages."""
    requested = list(STAGE_ORDER) if stages is None or "all" in stages else list(stages)
    if not requested:
        raise ValueError("At least one stage is required")
    unknown = sorted(set(requested) - set(STAGE_ORDER))
    if unknown:
        raise ValueError(f"Unknown stages: {unknown}; allowed: {STAGE_ORDER}")
    return tuple(stage for stage in STAGE_ORDER if stage in requested)


def _config_dict(config: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(config, Mapping):
        return dict(config)
    path = Path(config)
    if not path.is_file():
        raise FileNotFoundError(f"Missing configuration: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Configuration must be a JSON object")
    return data


def _validate_inputs(cfg: Mapping[str, Any], manifest: str | Path,
                     stages: Sequence[str]) -> None:
    # Manual plausibility is an expert-rule inventory, not a dataset miner.
    if any(stage not in PAIRED_STAGES | MANUAL_STAGES for stage in stages):
        if not Path(manifest).is_file():
            raise FileNotFoundError(f"Missing prepared manifest: {manifest}")
    if any(stage in PAIRED_STAGES for stage in stages):
        paired = cfg.get("paired_features", {})
        required = ("original_features", "transformed_features", "pair_manifest")
        missing = [key for key in required if not paired.get(key)]
        if missing:
            raise ValueError("Missing config.paired_features entries: " + ", ".join(missing))
        nonexistent = [str(paired[key]) for key in required if not Path(paired[key]).is_file()]
        if nonexistent:
            raise FileNotFoundError("Missing paired inputs: " + ", ".join(nonexistent))


def _runner(stage: str, feature_version: int | float):
    return import_module(stage_module(stage, feature_version)).run



def run_pipeline(
    *,
    config: str | Path,
    manifest: str | Path,
    output_dir: str | Path,
    stages: Sequence[str] | None = None,
    batch_size: int = 8192,
    atol: float = 1e-6,
    rtol: float = 0.0,
    dry_run: bool = False,
    feature_version: float = 3,
) -> dict[str, dict[str, Any]]:
    """Run six stages and verify common schema-v2 catalog roundtrips."""
    if batch_size < 1 or not all(math.isfinite(v) and v >= 0 for v in (atol, rtol)):
        raise ValueError("Invalid batch size or tolerance")
    ordered = resolve_stages(stages)
    cfg = _config_dict(config)
    expected_dim = FEATURE_DIMENSIONS.get(int(feature_version))
    if expected_dim is None:
        raise ValueError(f"Unsupported feature_version {feature_version}")
    if cfg.get("dimension") is not None and int(cfg["dimension"]) != expected_dim:
        raise ValueError(
            f"feature_version={int(feature_version)} expects dimension "
            f"{expected_dim}, but config has {cfg['dimension']}"
        )
        
    if not dry_run:
        _validate_inputs(cfg, manifest, ordered)
    output = Path(output_dir)
    if not dry_run:
        output.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, Any]] = {}
    schema_signature = None
    seen_rule_ids: set[str] = set()
    for stage in ordered:
        target = output / f"{stage}_constraints.json"
        sidecar = target.with_suffix(".expressions.pkl")
        if dry_run:
            results[stage] = {
                "status": "planned", "catalog": str(target),
                "sidecar": str(sidecar),
                "format": "schema_v2",
            }
            continue

                
        runner = _runner(stage, feature_version)
        declared = signature(runner).parameters

        kwargs: dict[str, Any] = {
            "config": str(config),
            "manifest": str(manifest),
            "output_dir": output,
        }

        # Shared parameters
        for key, value in (
            ("batch_size", batch_size),
            ("atol", atol),
            ("rtol", rtol),
        ):
            if key in declared:
                kwargs[key] = value

        if stage == "relational":
            kwargs["absolute_tolerance"] = atol

        # Stage-specific settings from constraint_pipeline.json
        stage_config = cfg.get(stage, {})

        if not isinstance(stage_config, dict):
            raise TypeError(
                f"Configuration for '{stage}' must be a dictionary."
            )

        # Only accept explicitly declared runner parameters
        allowed = {
            name
            for name, param in declared.items()
            if param.kind not in (
                Parameter.VAR_KEYWORD,
                Parameter.VAR_POSITIONAL,
            )
        }

        reserved = {"config", "manifest", "output_dir"}

        invalid = set(stage_config) - allowed
        if invalid:
            raise ValueError(
                f"Unsupported configuration for '{stage}': "
                f"{sorted(invalid)}"
            )

        if set(stage_config) & reserved:
            raise ValueError(
                f"Stage '{stage}' cannot override input/output paths."
            )

        kwargs.update(stage_config)

        print(f"[{stage}] extracting -> {target}", flush=True)
        produced = runner(**kwargs)


        if not target.is_file() or not sidecar.is_file():
            raise RuntimeError(f"{stage} did not save both v2 catalog files")
        catalog = ConstraintCatalog.load(target)
        if len(produced) != len(catalog.constraints):
            raise RuntimeError(
                f"{stage} returned {len(produced)} rules but saved {len(catalog.constraints)}"
            )
        if any(rule.category != stage for rule in catalog.constraints):
            raise RuntimeError(f"{stage} saved rules belonging to a different category")
        returned_ids = [rule.id for rule in produced]
        saved_ids = [rule.id for rule in catalog.constraints]
        if returned_ids != saved_ids:
            raise RuntimeError(f"{stage} returned different rule IDs/order than those saved")
        signature_now = (
            catalog.feature_dimension, catalog.feature_schema_id,
            catalog.feature_names, catalog.representation,
        )
        if schema_signature is None:
            schema_signature = signature_now
        elif schema_signature != signature_now:
            raise RuntimeError(f"{stage} feature schema does not match prior catalogs")
        duplicated = set(saved_ids) & seen_rule_ids
        if duplicated:
            raise RuntimeError(f"Duplicate rule IDs across stages: {sorted(duplicated)[:5]}")
        seen_rule_ids.update(saved_ids)
        results[stage] = {
            "status": "completed", "constraints": len(catalog.constraints),
            "catalog": str(target), "sidecar": str(sidecar),
            "feature_schema_id": catalog.feature_schema_id,
            "schema_version": catalog.schema_version,
            "format": "schema_v2",
        }
        print(f"[{stage}] verified {len(catalog.constraints)} schema-v2 constraints", flush=True)
    return results


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--stages", nargs="+", default=["all"],
                        choices=["all", *STAGE_ORDER])
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=0.0)
    parser.add_argument("--feature-version", type=int, default=3,
                        choices=sorted(FEATURE_DIMENSIONS))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    results = run_pipeline(
        config=args.config, manifest=args.manifest, output_dir=args.out,
        stages=args.stages, batch_size=args.batch_size, atol=args.atol,
        rtol=args.rtol, dry_run=args.dry_run, 
        feature_version=args.feature_version
        
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
