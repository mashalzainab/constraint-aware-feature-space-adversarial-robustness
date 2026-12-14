"""Fast single-pass RePAIR projector for EMBER-v2 (2381 features).

Drop-in for constrained_attack.manual_relational_optimizer_v2.ManualRelationalBatchedProjectorV2:
same constraints (backend RTM rules + the 6 affine v2 hard relational rules as OR-mode clauses
+ frozen scalars for the 3 non-affine rules + types + bounds + immutability), same per-row mode
choice and the same exact v2 Python validator gating acceptance -- but all rows and modes are
solved in one union Dykstra pass (the engine of fast_manual_projector.py), as for v3.

Additions (all optional, all only add constraints or replace catalog values with bundle values):
  mutable_mask_override, lower_override, upper_override, drop_rtm_rule_ids,
  monotonic_increase / monotonic_decrease, per_feature_epsilon_scaled.
The v2 frozen scalars (non-affine guards) always stay frozen.

make_backend_v2() builds ConstraintBackendV2 for any catalog directory (the backend itself
hard-codes 8 mined RTM rules).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from time import perf_counter

import numpy as np

from constrained_attack import manual_relational_optimizer_v2 as mrv2
from constrained_attack.batched_rtm_dykstra import BatchedRTMProjector
from constrained_attack.fast_manual_projector_v3 import _UnionEngine

DIM_V2 = int(mrv2.DIM_V2)
BUNDLE_PARTS = ("mask", "caps", "direction", "bounds", "relations")


def _immutable_v2():
    try:
        from features.v2_constants import IMMUTABLE_IDXS
        return np.asarray(sorted(IMMUTABLE_IDXS), dtype=int)
    except ImportError:
        return np.zeros(0, dtype=int)


def make_backend_v2(catalog_dir=None, scaler_path=None, expected_rtm_rules=None, device="cpu"):
    """ConstraintBackendV2 for any catalog directory / mined-rule count."""
    from constrained_attack import constraint_backend_v2 as cbv2
    kwargs = {"device": device}
    if catalog_dir is not None:
        kwargs["catalog_dir"] = catalog_dir
    if scaler_path is not None:
        kwargs["scaler_path"] = scaler_path
    if expected_rtm_rules is None:
        return cbv2.ConstraintBackendV2(**kwargs)
    original = cbv2.load_affine_relational_projector

    def patched(*args, **kw):
        kw["expected_rules"] = int(expected_rtm_rules)
        return original(*args, **kw)

    cbv2.load_affine_relational_projector = patched
    try:
        return cbv2.ConstraintBackendV2(**kwargs)
    finally:
        cbv2.load_affine_relational_projector = original


def fix_avlength(x, triplet):
    """avlength = printables / numstrings (0 if no strings), exactly as the v2 validator defines it."""
    if triplet is None:
        return x
    ns, pr, av = triplet
    x = np.array(x, dtype=np.float64, copy=True)
    n = x[:, ns]
    x[:, av] = np.where(n > float(mrv2.RELATIONAL_TOLERANCE), x[:, pr] / np.where(n > 0, n, 1.0), 0.0)
    return x


class FastManualRelationalProjectorV2(mrv2.ManualRelationalBatchedProjectorV2):

    def __init__(self, backend, *, epsilon=1.0, device="cuda", sweeps=150, chunk_size=128,
                 block_mode="ordered", mutable_mask_override=None, lower_override=None,
                 upper_override=None, drop_rtm_rule_ids=(), monotonic_increase=None,
                 monotonic_decrease=None, per_feature_epsilon_scaled=None, scale_override=None,
                 unfreeze_string_counts=False):
        super().__init__(backend, epsilon=epsilon, device=device, sweeps=sweeps, chunk_size=chunk_size)
        self.avlength_triplet = None
        if unfreeze_string_counts:
            # numstrings / printables may change (their rules are linear: printables >= 5*numstrings,
            # plus mined relations); avlength is DERIVED (= printables / numstrings) and is recomputed
            # exactly after every projection by the attack. Import/export counts stay frozen.
            from features.v2_constants import SUBRANGES
            ns = int(SUBRANGES["strings"]["numstrings"][0])
            pr = int(SUBRANGES["strings"]["printables"][0])
            av = int(SUBRANGES["strings"]["avlength"][0])
            self.frozen_idx = np.asarray([i for i in self.frozen_idx if i not in (ns, pr, av)], dtype=int)
            self.per_feature_epsilon_scaled[[ns, pr, av]] = self.epsilon
            self.avlength_triplet = (ns, pr, av)
        if scale_override is not None:
            # Raw-space metric used to pick the nearest feasible point. The v2 distance StandardScaler
            # spans ~12 orders of magnitude (scales down to ~1e-8), which makes any finite L2 radius
            # bind on near-constant features; see repair_v2_attack.projector_scale().
            sc = np.asarray(scale_override, dtype=np.float64).reshape(-1)
            if sc.shape != (self.dim,) or not np.all(np.isfinite(sc)) or np.any(sc <= 0):
                raise ValueError("scale_override must be finite positive with one value per feature")
            self.scale = sc
        if mutable_mask_override is not None:
            override = np.asarray(mutable_mask_override, dtype=bool).reshape(-1)
            if override.shape != self.mask.shape:
                raise ValueError(f"mutable_mask_override must have shape ({self.dim},)")
            imm = _immutable_v2()
            if imm.size and np.any(override[imm]):
                raise RuntimeError("v2 immutable features cannot become mutable")
            self.mask = override
        if lower_override is not None:
            self.lower = np.asarray(lower_override, dtype=np.float64).copy()
        if upper_override is not None:
            self.upper = np.asarray(upper_override, dtype=np.float64).copy()
        if drop_rtm_rule_ids:
            drop = {str(r) for r in drop_rtm_rule_ids}
            self.rtm = [r for r in self.rtm if str(r.id) not in drop]
        self.monotonic_increase = None if monotonic_increase is None else np.asarray(monotonic_increase, bool)
        self.monotonic_decrease = None if monotonic_decrease is None else np.asarray(monotonic_decrease, bool)
        if per_feature_epsilon_scaled is not None:
            caps = np.asarray(per_feature_epsilon_scaled, dtype=np.float64).copy()
            if caps.shape != (self.dim,):
                raise ValueError(f"per_feature_epsilon_scaled must have shape ({self.dim},)")
            self.per_feature_epsilon_scaled = caps
        self.per_feature_epsilon_scaled[self.frozen_idx] = 0.0     # non-affine guards stay frozen
        self._build_engine(block_mode)

    # ------------------------------------------------------------------ engine
    def _build_engine(self, block_mode="ordered"):
        self._manual_all, self._clause_pos = [], {}
        for code in sorted(self.manual_alternatives):
            for i, clauses in enumerate(self.manual_alternatives[code]):
                for k, clause in enumerate(clauses):
                    name = f"MANUAL_V2:{code}:mode{i}:{k}"
                    self._clause_pos[name] = len(self.rtm) + len(self._manual_all)
                    self._manual_all.append(mrv2._compiled(clause, name))
        self.engine = _UnionEngine(
            self.mask, self.scale, self.kinds, self.lower.copy(), self.upper.copy(),
            self.rtm + self._manual_all, epsilon=self.epsilon, device=self.device,
            sweeps=self.sweeps, chunk_size=self.chunk_size,
            monotonic_increase=self.monotonic_increase,
            monotonic_decrease=self.monotonic_decrease,
            per_feature_epsilon_scaled=self.per_feature_epsilon_scaled,
            block_mode=block_mode)
        self._codes = sorted(self.manual_alternatives)
        self._mode_pos = {}
        for code in self._codes:
            for i, clauses in enumerate(self.manual_alternatives[code]):
                self._mode_pos[(code, i)] = [self._clause_pos[f"MANUAL_V2:{code}:mode{i}:{k}"]
                                             for k in range(len(clauses))]
        self._orig_cache = {}

    def _original_info(self, row):
        key = row.tobytes()
        hit = self._orig_cache.get(key)
        if hit is None:
            if len(self._orig_cache) > 100_000:
                self._orig_cache.clear()
            failures = mrv2._manual_failures_v2(row)
            eligible = None
            if not failures:
                eligible = []
                for code in self._codes:
                    e = [i for i, clauses in enumerate(self.manual_alternatives[code])
                         if all(mrv2._satisfied(c, row) for c in clauses)]
                    if not e:
                        raise RuntimeError(f"No baseline-satisfying affine mode for {code}")
                    eligible.append(e)
            hit = self._orig_cache[key] = (failures, eligible)
        return hit

    def _select_modes(self, eligible, proposal_row):
        """Same choice as mrv2._mode_rules: min over eligible of (cost, index)."""
        signature, positions = [], []
        for code, e in zip(self._codes, eligible):
            if len(e) == 1:
                selected = e[0]
            else:
                options = self.manual_alternatives[code]
                selected = min(e, key=lambda i: (sum(max(0.0, mrv2._value(c, proposal_row) - c.rhs) ** 2
                                                     for c in options[i]), i))
            signature.append(selected)
            positions.extend(self._mode_pos[(code, selected)])
        return tuple(signature), positions

    # ------------------------------------------------------------------ project
    def project(self, proposal, original, row_low_raw=None, row_high_raw=None):
        """row_low_raw / row_high_raw: optional (B, D) per-row raw limits (only tighten)."""
        t0 = perf_counter()
        proposal = np.asarray(proposal, dtype=np.float64)
        original = np.asarray(original, dtype=np.float64)
        if proposal.ndim == 1:
            proposal = proposal[None, :]
        if original.ndim == 1:
            original = original[None, :]
        if proposal.shape != original.shape or proposal.ndim != 2 or proposal.shape[1] != self.dim:
            raise ValueError(f"Expected matched raw feature matrices shaped (B, {self.dim})")
        if not np.isfinite(original).all() or not np.isfinite(proposal).all():
            raise ValueError("Non-finite raw feature values")
        B = len(original)
        n_rules = len(self.rtm) + len(self._manual_all)
        active_all = np.zeros((B, n_rules), dtype=bool)
        active_all[:, :len(self.rtm)] = True
        groups = defaultdict(list)
        for i in range(B):
            baseline, eligible = self._original_info(original[i])
            if baseline:
                raise ValueError(f"Original row {i} violates v2 manual relations: {baseline}")
            sig, positions = self._select_modes(eligible, proposal[i])
            groups[sig].append(i)
            active_all[i, positions] = True
        group_unit = np.zeros(B, dtype=np.int64)
        n_units = 0
        for sig, idx in groups.items():
            for start in range(0, len(idx), self.chunk_size):
                group_unit[idx[start:start + self.chunk_size]] = n_units
                n_units += 1
        cand, inner_ok, inner_modes, inner_status, _ = self.engine.process_rows(
            proposal, original, active_all, group_unit, n_units,
            row_low_raw=row_low_raw, row_high_raw=row_high_raw)
        if self.avlength_triplet is not None:
            cand = fix_avlength(cand, self.avlength_triplet)
            av = self.avlength_triplet[2]
            inner_ok = np.asarray(inner_ok, dtype=bool) & (cand[:, av] >= self.lower[av] - 1e-9) \
                & (cand[:, av] <= self.upper[av] + 1e-9)

        out = original.copy()
        repaired = np.zeros(B, dtype=bool)
        modes = ["fallback_original"] * B
        statuses = ["not_repaired"] * B
        rejected_rule_counts = Counter()
        rejected_sample_details = []
        for i in range(B):
            failures = mrv2._manual_failures_v2(cand[i]) if inner_ok[i] else []
            if failures:
                rejected_rule_counts.update(failures)
                rejected_sample_details.append({
                    "sample_index": i, "failed_rules": failures, "inner_repaired": bool(inner_ok[i]),
                    "inner_status": str(inner_status[i]), "inner_mode": str(inner_modes[i])})
            if inner_ok[i] and not failures:
                out[i] = cand[i]
                repaired[i] = True
                modes[i] = inner_modes[i]
                statuses[i] = inner_status[i]
            else:
                modes[i] = "fallback_manual" if failures else "fallback_optimizer"
                statuses[i] = "manual_rejected" if failures else "optimizer_failed"
        budget = np.linalg.norm((out[:, self.mask] - original[:, self.mask]) / self.scale[self.mask], axis=1)
        repair_dist = np.linalg.norm((out[:, self.mask] - proposal[:, self.mask]) / self.scale[self.mask], axis=1)
        return mrv2.ManualProjectionResultV2(
            vectors=out, repaired=repaired, modes=modes, statuses=statuses,
            repair_distance_scaled=repair_dist, budget_distance_scaled=budget,
            elapsed_seconds=perf_counter() - t0,
            diagnostics={"num_samples": B, "feature_dimension": self.dim,
                         "manual_hard_relational_rules_total": 9, "mode_groups": len(groups),
                         "units": n_units, "engine_rules": n_rules,
                         "frozen_feature_indices": self.frozen_idx.tolist(),
                         "rejected_rule_counts": dict(rejected_rule_counts),
                         "rejected_sample_details": rejected_sample_details})


def bundle_kwargs_v2(path, parts=BUNDLE_PARTS):
    """Projector kwargs from a v2 bundle. Caps are NOT passed to the projector: for v2 they are
    signed-log caps, enforced by the attack (see repair_v2_attack.py)."""
    if not path:
        return {}, None
    unknown = set(parts) - set(BUNDLE_PARTS)
    if unknown:
        raise ValueError(f"unknown bundle parts: {sorted(unknown)}")
    data = np.load(path)
    kw = {}
    if "mask" in parts:
        kw["mutable_mask_override"] = data["mask"].astype(bool)
    if "direction" in parts:
        kw["monotonic_increase"] = data["increase"].astype(bool)
        kw["monotonic_decrease"] = data["decrease"].astype(bool)
    if "bounds" in parts:
        kw["lower_override"] = data["lower"].astype(np.float64)
        kw["upper_override"] = data["upper"].astype(np.float64)
    if "relations" in parts:
        kw["drop_rtm_rule_ids"] = [r for r in str(data["drop_rules"]).split(",") if r]
    caps = data["per_feature_epsilon_scaled"].astype(np.float64) if "caps" in parts else None
    return kw, caps


def make_validator_v2(projector, chunk_size=128):
    """Independent check of the projector's base constraints (mask, types, bounds, directions,
    frozen scalars, mined RTM rules) in raw space; manual rules are checked by the exact oracle."""
    return BatchedRTMProjector(
        projector.mask, projector.scale, projector.kinds, projector.lower.copy(), projector.upper.copy(),
        list(projector.rtm), epsilon=projector.epsilon, device=projector.device, sweeps=1,
        chunk_size=chunk_size, monotonic_increase=projector.monotonic_increase,
        monotonic_decrease=projector.monotonic_decrease,
        per_feature_epsilon_scaled=projector.per_feature_epsilon_scaled)
