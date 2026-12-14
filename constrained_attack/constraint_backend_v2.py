"""EMBER-v2 constraint metadata and independent feasibility validation."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import torch

from constraint_mining.load_constraints import ConstraintLoader

from constrained_attack.projections.mutability_projection import (
    load_observed_mutable_mask,
)

from constrained_attack.projections.type_projection import (
    load_type_projector,
)

from constrained_attack.projections.boundary_projection import (
    load_boundary_projector,
)

from constrained_attack.projections.affine_relational_projection import (
    load_affine_relational_projector,
)

from constraint_mining.constraints.plausibility_manual_constraints_v2 import (
    validate_relational_constraints,
    validate_plausibility_constraints,
)


DIM = 2381

# Catalogs written by scripts/mine_constraints.sh ember_v2.
DEFAULT_CATALOG_DIR = Path("catalogs/ember_v2")

# Only used with --projector-metric distance (not the paper's default).
DEFAULT_SCALER_PATH = Path("data/ember_v2/distance_standard_scaler.pkl")


class ConstraintBackendV2:

    def __init__(
        self,
        catalog_dir=DEFAULT_CATALOG_DIR,
        scaler_path=DEFAULT_SCALER_PATH,
        device="cpu",
    ):

        self.device = torch.device(device)

        # -------------------------------------------------
        # Constraint catalogs
        # -------------------------------------------------

        self.loader = ConstraintLoader(
            directory=catalog_dir
        )

        self.catalogs = self.loader.load_all()

        self.mask = load_observed_mutable_mask(
            self.loader
        )

        self.types = load_type_projector(
            self.loader
        )

        self.bounds = load_boundary_projector(
            self.loader
        )

        self.rtm = load_affine_relational_projector(
            self.loader,
            expected_rules=None,
            require_full_coverage=True,
        )

        self.kinds = np.asarray(
            self.types.kinds
        )

        self.lower = np.asarray(
            self.bounds.lower,
            dtype=np.float64,
        )

        self.upper = np.asarray(
            self.bounds.upper,
            dtype=np.float64,
        )

        # -------------------------------------------------
        # Independent distance normalization
        # -------------------------------------------------

        self.distance_scaler = joblib.load(
            scaler_path
        )

        self.mean = np.asarray(
            self.distance_scaler.mean_,
            dtype=np.float64,
        )

        self.scale = np.asarray(
            self.distance_scaler.scale_,
            dtype=np.float64,
        )

        self._validate_metadata()

    # =====================================================
    # Metadata validation
    # =====================================================

    def _validate_metadata(self):

        for category, catalog in self.catalogs.items():

            if catalog.feature_dimension != DIM:
                raise ValueError(
                    f"{category}: incompatible dimension"
                )

        for name, array in (
            ("mask", self.mask),
            ("kinds", self.kinds),
            ("lower", self.lower),
            ("upper", self.upper),
            ("mean", self.mean),
            ("scale", self.scale),
        ):

            if array.shape != (DIM,):
                raise ValueError(
                    f"{name}: invalid shape {array.shape}"
                )

        if not np.isfinite(self.mean).all():
            raise ValueError("Invalid scaler means")

        if not np.isfinite(self.scale).all():
            raise ValueError("Invalid scaler scales")

        if np.any(self.scale <= 0):
            raise ValueError("Nonpositive scaler scales")

        if self.rtm.dimension != DIM:
            raise ValueError("RTM dimension mismatch")

        if self.rtm.or_rules:
            raise NotImplementedError(
                "Unexpected disjunctive RTM rules"
            )

        if not self.rtm.summary["full_coverage"]:
            raise RuntimeError(
                "Incomplete RTM compilation"
            )

    # =====================================================
    # Summary
    # =====================================================

    def summary(self):

        return {
            "dimension": DIM,
            "mutable_features": int(self.mask.sum()),
            "restricted_features": int(
                (~self.mask).sum()
            ),
            "binary_features": int(
                (self.kinds == "binary").sum()
            ),
            "integer_features": int(
                (self.kinds == "integer").sum()
            ),
            "continuous_features": int(
                (self.kinds == "continuous").sum()
            ),
            "rtm_rules": len(self.rtm.rules),
            "rtm_full_coverage": bool(
                self.rtm.summary["full_coverage"]
            ),
            "distance_metric": "standard_scaler_l2",
            "minimum_scale": float(self.scale.min()),
            "maximum_scale": float(self.scale.max()),
        }

    # =====================================================
    # Input validation
    # =====================================================

    @staticmethod
    def _as_batch(values):

        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().numpy()

        values = np.asarray(
            values,
            dtype=np.float64,
        )

        if values.ndim == 1:
            values = values[None, :]

        if values.ndim != 2 or values.shape[1] != DIM:
            raise ValueError(
                f"Expected feature matrix (N, {DIM}), "
                f"got {values.shape}"
            )

        return values

    # =====================================================
    # StandardScaler-normalized distance
    # =====================================================

    def distance(self, original, candidate):

        original = self._as_batch(original)
        candidate = self._as_batch(candidate)

        if original.shape != candidate.shape:
            raise ValueError("Feature shape mismatch")

        return np.linalg.norm(
            (candidate - original) / self.scale,
            axis=1,
        )

    # =====================================================
    # Manual predicate validation
    # =====================================================

    def validate_manual(self, vector):

        vector = np.asarray(
            vector,
            dtype=np.float64,
        )

        if vector.shape != (DIM,):
            raise ValueError(
                "Invalid EMBER-v2 feature vector"
            )

        if not np.isfinite(vector).all():
            raise ValueError(
                "Nonfinite feature values"
            )

        relational = validate_relational_constraints(
            vector
        )

        plausibility = validate_plausibility_constraints(
            vector
        )

        return {
            "manual_relational_valid": not bool(
                relational["hard_violations"]
            ),
            "manual_plausibility_valid": not bool(
                plausibility["hard_violations"]
            ),
            "relational_report": relational,
            "plausibility_report": plausibility,
        }

    # =====================================================
    # Clean-population validation
    # =====================================================

    @torch.no_grad()
    def validate_originals(
        self,
        originals,
        type_tolerance=1e-4,
        relational_tolerance=1e-6,
        batch_size=512,
        require_manual_plausibility=False,
    ):

        originals = self._as_batch(originals)

        n = len(originals)

        finite = np.isfinite(originals).all(axis=1)

        type_valid = np.zeros(n, dtype=bool)
        boundary_valid = np.zeros(n, dtype=bool)
        rtm_valid = np.zeros(n, dtype=bool)

        manual_relational_valid = np.zeros(
            n, dtype=bool
        )

        manual_plausibility_valid = np.zeros(
            n, dtype=bool
        )

        for start in range(0, n, batch_size):

            end = min(start + batch_size, n)

            indices = np.flatnonzero(
                finite[start:end]
            ) + start

            if len(indices) == 0:
                continue

            raw = torch.as_tensor(
                originals[indices],
                dtype=torch.float64,
                device=self.device,
            )

            # Type constraints.

            type_valid[indices] = (
                self.types.count_violations(
                    raw,
                    tolerance=type_tolerance,
                ) == 0
            ).cpu().numpy()

            # Boundary constraints.

            boundary_valid[indices] = (
                self.bounds.count_violations(
                    raw
                ) == 0
            ).cpu().numpy()

            # Compiled RTM numerical audit.

            valid = torch.ones(
                len(raw),
                dtype=torch.bool,
                device=self.device,
            )

            for rule in self.rtm.rules:

                ix = torch.as_tensor(
                    rule.indices,
                    dtype=torch.long,
                    device=self.device,
                )

                coefficients = torch.as_tensor(
                    rule.coefficients,
                    dtype=torch.float64,
                    device=self.device,
                )

                residual = (
                    raw.index_select(1, ix)
                    * coefficients
                ).sum(dim=1) - rule.rhs

                if rule.equality:

                    valid &= (
                        residual.abs()
                        <= relational_tolerance
                    )

                else:

                    valid &= (
                        residual
                        <= relational_tolerance
                    )

            rtm_valid[indices] = (
                valid.cpu().numpy()
            )

            # Existing manual predicates.

            for i in indices:

                report = self.validate_manual(
                    originals[i]
                )

                manual_relational_valid[i] = (
                    report["manual_relational_valid"]
                )

                manual_plausibility_valid[i] = (
                    report["manual_plausibility_valid"]
                )

        combined_valid = (
            finite
            & type_valid
            & boundary_valid
            & rtm_valid
            & manual_relational_valid
        )

        if require_manual_plausibility:

            combined_valid &= (
                manual_plausibility_valid
            )

        return {
            "finite": finite,
            "type_valid": type_valid,
            "boundary_valid": boundary_valid,
            "rtm_valid": rtm_valid,
            "manual_relational_valid":
                manual_relational_valid,
            "manual_plausibility_valid":
                manual_plausibility_valid,
            "combined_valid": combined_valid,
        }