"""Batched, mutable-only, sparse-Dykstra projection for EMBER-2024 v3.

Enforced: affine RTM (all catalog rules checked), observed immutability, type,
         boundary and StandardScaler-L2 budget. Scoped monotonicity OPTIONAL.
NOT enforced: manual PE relational/plausibility predicates, categorical types,
              any uncompiled non-affine catalog rules.
Discrete features use a finite mode heuristic; NOT an exact mixed-integer QP.
No full-size per-affine-rule Dykstra correction matrices are created.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from time import perf_counter
from typing import Callable
import numpy as np
import torch


@dataclass(frozen=True)
class SparseRule:
    id: str
    indices: tuple[int, ...]    # positions in MUTABLE subspace
    coefficients: tuple[float, ...]  # standardized-space coefficients
    equality: bool
    full_indices: tuple[int, ...]  # indices in original 2568-vector
    full_coefficients: tuple[float, ...]
    rhs: float


@dataclass
class BatchResult:
    vectors: np.ndarray              # shape (B, 2568), safe fallback where repair failed
    repaired: np.ndarray             # true for independently certified repair
    statuses: list[str]
    mode: list[str]
    repair_distance_scaled: np.ndarray
    budget_distance_scaled: np.ndarray
    iterations: list[int]
    elapsed_seconds: float
    diagnostics: dict = field(default_factory=dict)


class BatchedRTMProjector:
    """Compiled once, reused across all PGD steps. x0, proposal supplied per batch."""

    def __init__(self, mask, scale, kinds, lower, upper, rules, *,
                 epsilon=1.0, device=None, dtype=torch.float64,
                 monotonic_increase=None, monotonic_decrease=None,
                 per_feature_epsilon_scaled=None,
                 feasibility_tol=1e-6, convergence_tol=1e-8, sweeps=150,
                 chunk_size=128):
        mask = np.asarray(mask, dtype=bool)
        scale = np.asarray(scale, dtype=np.float64)
        kinds = np.asarray(kinds)
        lower = np.asarray(lower, dtype=np.float64)
        upper = np.asarray(upper, dtype=np.float64)
        self.dim = scale.size
        if any(v.shape != (self.dim,) for v in (mask, kinds, lower, upper)):
            raise ValueError('Constraint metadata shape mismatch')
        if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
            raise ValueError('Invalid StandardScaler scales')
        if set(kinds[mask].tolist()) - {'continuous', 'integer', 'binary'}:
            raise NotImplementedError('Only continuous, integer and binary kinds supported')
        if epsilon <= 0 or sweeps < 1 or chunk_size < 1:
            raise ValueError('Invalid optimization options')
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.dtype = dtype
        self.epsilon = float(epsilon)
        self.feasibility_tol = float(feasibility_tol)
        self.convergence_tol = float(convergence_tol)
        self.sweeps = int(sweeps)
        self.chunk_size = int(chunk_size)
        self.mask_np = mask.copy()
        self.idx_np = np.flatnonzero(mask)
        self.scale_np = scale.copy()
        self.kinds_np = kinds.copy()
        self.lower_np = lower.copy()
        self.upper_np = upper.copy()
        self.mutable_count = self.idx_np.size
        self.discrete_np = np.isin(kinds[self.idx_np], ['integer', 'binary'])
        self.all_discrete_np = np.isin(kinds, ['integer', 'binary'])
        self.inc_np = np.zeros(self.dim, dtype=bool) if monotonic_increase is None else np.asarray(monotonic_increase, bool)
        self.dec_np = np.zeros(self.dim, dtype=bool) if monotonic_decrease is None else np.asarray(monotonic_decrease, bool)
        # Feature-specific cap is in StandardScaler coordinates, just like L2.
        # None disables this refinement; a zero cap freezes the coordinate.
        self.feature_eps_np = None
        if per_feature_epsilon_scaled is not None:
            e = np.asarray(per_feature_epsilon_scaled, dtype=np.float64)
            if e.shape != (self.dim,) or not np.isfinite(e).all() or np.any(e < 0):
                raise ValueError('per_feature_epsilon_scaled must be finite nonnegative (DIM,)')
            self.feature_eps_np = e.copy()
        if self.inc_np.shape != (self.dim,) or self.dec_np.shape != (self.dim,):
            raise ValueError('Monotonicity mask shape mismatch')
        if np.any(self.inc_np & self.dec_np & mask):
            # Both directions mean equality to x0, can be enforced as box equality.
            pass
        self.lower_np[kinds == 'binary'] = np.maximum(self.lower_np[kinds == 'binary'], 0)
        self.upper_np[kinds == 'binary'] = np.minimum(self.upper_np[kinds == 'binary'], 1)
        if np.any(self.lower_np[mask] > self.upper_np[mask]):
            raise ValueError('Empty feature domain')
        self.scale_m = torch.as_tensor(scale[self.idx_np], device=self.device, dtype=dtype)
        self.idx_t = torch.as_tensor(self.idx_np, device=self.device, dtype=torch.long)
        self.lo_static = torch.as_tensor(self.lower_np[self.idx_np], device=self.device, dtype=dtype)
        self.hi_static = torch.as_tensor(self.upper_np[self.idx_np], device=self.device, dtype=dtype)
        self.inc_m = torch.as_tensor(self.inc_np[self.idx_np], device=self.device)
        self.dec_m = torch.as_tensor(self.dec_np[self.idx_np], device=self.device)
        self.feature_eps_m = (None if self.feature_eps_np is None else
                              torch.as_tensor(self.feature_eps_np[self.idx_np],
                                              device=self.device, dtype=dtype))
        self.discrete_t = torch.as_tensor(self.discrete_np, device=self.device)
        pos = np.full(self.dim, -1, dtype=int)
        pos[self.idx_np] = np.arange(self.mutable_count)
        self.rules: list[SparseRule] = []
        self.rule_data = []
        self.fixed_rules = []
        active_discrete = np.zeros(self.mutable_count, dtype=bool)
        for r in rules:
            fullidx = np.asarray(r.indices, dtype=int)
            a = np.asarray(r.coefficients, dtype=float)
            if np.any((fullidx < 0) | (fullidx >= self.dim)) or fullidx.size != a.size:
                raise ValueError(f'Bad affine rule {r.id}')
            if not np.isfinite(a).all() or not np.isfinite(float(r.rhs)):
                raise ValueError(f'Nonfinite RTM rule {r.id}')
            # Combine repeated indices before applying the sparse projection.
            grouped = {}
            for j, coeff in zip(fullidx, a):
                grouped[int(j)] = grouped.get(int(j), 0.) + float(coeff)
            fullidx = np.array(sorted(j for j in grouped if grouped[j] != 0), dtype=int)
            a = np.array([grouped[int(j)] for j in fullidx], dtype=float)
            selected = mask[fullidx]
            if not np.any(selected):
                self.fixed_rules.append(str(r.id))
                continue
            subidx = pos[fullidx[selected]]
            scaled_a = a[selected] * scale[fullidx[selected]]
            if not np.any(scaled_a):
                raise ValueError(f'Degenerate mutable rule {r.id}')
            active_discrete[subidx] = self.discrete_np[subidx]
            rule = SparseRule(str(r.id), tuple(map(int, subidx)), tuple(map(float, scaled_a)),
                              bool(r.equality), tuple(map(int, fullidx)),
                              tuple(map(float, a)), float(r.rhs))
            self.rules.append(rule)
            t_idx = torch.tensor(rule.indices, device=self.device, dtype=torch.long)
            t_a = torch.tensor(rule.coefficients, device=self.device, dtype=dtype)
            t_fullidx = torch.tensor(rule.full_indices, device=self.device, dtype=torch.long)
            t_fulla = torch.tensor(rule.full_coefficients, device=self.device, dtype=dtype)
            normsq = torch.dot(t_a, t_a)
            if not torch.isfinite(normsq) or normsq <= 0:
                raise ValueError(f'Degenerate scaled rule {r.id}')
            self.rule_data.append((rule, t_idx, t_a, t_fullidx, t_fulla, normsq))
        self.all_rules = list(rules)
        self.active_discrete_np = active_discrete

    @classmethod
    def from_project(cls, scale, *, epsilon=1.0, device=None, sweeps=150,
                     transformation=None, **kwargs):
        """Load existing project metadata. Monotonicity requires explicit scope."""
        from constrained_attack.projections.affine_relational_projection import load_affine_relational_projector
        from constrained_attack.projections.mutability_projection import load_observed_mutable_mask
        from constrained_attack.projections.type_projection import load_type_projector
        from constrained_attack.projections.boundary_projection import load_boundary_projector
        compiled = load_affine_relational_projector(expected_rules=None, require_full_coverage=True)
        if compiled.or_rules:
            raise NotImplementedError('RTM OR rules not supported by convex Dykstra')
        mask = load_observed_mutable_mask()
        kinds = load_type_projector().kinds
        bound = load_boundary_projector()
        inc = dec = None
        if transformation is not None:
            from constrained_attack.projections.monotonicity_projection import load_monotonicity_projector
            mono = load_monotonicity_projector(transformation=transformation)
            inc, dec = mono.increase, mono.decrease
        return cls(mask, scale, kinds, bound.lower, bound.upper, compiled.rules,
                   epsilon=epsilon, device=device, sweeps=sweeps,
                   monotonic_increase=inc, monotonic_decrease=dec, **kwargs)

    def _as_numpy_batch(self, a, name):
        if isinstance(a, torch.Tensor):
            a = a.detach().cpu().numpy()
        a = np.asarray(a, dtype=np.float64)
        if a.ndim == 1:
            a = a[None, :]
        if a.ndim != 2 or a.shape[1] != self.dim or not np.isfinite(a).all():
            raise ValueError(f'{name} must have shape (B,{self.dim}) with finite values')
        return a

    @torch.no_grad()
    def _continuous(self, q, x0, low, high):
        """Dykstra in normalized mutable coords u=(x_M-x0_M)/scale_M.

        Corrections are sparse for each affine rule; full corrections used only
        for the box and budget ball. Coordinates are independent across rows.
        """
        B, n = q.shape
        x = q.clone()
        corr_rule = [torch.zeros(B, len(r.indices), device=self.device, dtype=self.dtype)
                     for r in self.rules]
        corr_box = torch.zeros_like(x)
        corr_ball = torch.zeros_like(x)
        # RHS of each rule for u: a_m*scale_m*u <= rhs - a_full*x0_full.
        rhs = [r.rhs - (x0.index_select(1, fullidx) * a_full).sum(dim=1)
               for r, _, _, fullidx, a_full, _ in self.rule_data]
        iterations = self.sweeps
        status = 'max_sweeps'
        for it in range(1, self.sweeps + 1):
            prev = x.clone()
            for k, (rule, idx, a, _, _, normsq) in enumerate(self.rule_data):
                local = x.index_select(1, idx)
                y = local + corr_rule[k]
                residual = (y * a).sum(dim=1) - rhs[k]
                step = residual / normsq if rule.equality else residual.clamp_min(0) / normsq
                z = y - step[:, None] * a
                corr_rule[k] = y - z
                x[:, idx] = z
            y = x + corr_box
            z = torch.maximum(torch.minimum(y, high), low)
            corr_box = y - z
            x = z
            y = x + corr_ball
            norm = torch.linalg.vector_norm(y, dim=1).clamp_min(1e-30)
            z = y * (self.epsilon / norm).clamp(max=1)[:, None]
            corr_ball = y - z
            x = z
            if it == 1 or it % 5 == 0:
                max_viol = torch.maximum((low - x).clamp_min(0).amax(dim=1),
                                         (x - high).clamp_min(0).amax(dim=1))
                max_viol = torch.maximum(max_viol, (torch.linalg.vector_norm(x, dim=1) - self.epsilon).clamp_min(0))
                for k, (rule, idx, a, _, _, _) in enumerate(self.rule_data):
                    v = (x.index_select(1, idx) * a).sum(dim=1) - rhs[k]
                    v = v.abs() if rule.equality else v.clamp_min(0)
                    # Normalize residual to avoid scale-dependent stopping errors.
                    max_viol = torch.maximum(max_viol, v / torch.linalg.vector_norm(a))
                movement = torch.linalg.vector_norm(x - prev, dim=1)
                if bool(((max_viol <= self.feasibility_tol) &
                         (movement <= self.convergence_tol)).all()):
                    iterations = it
                    status = 'converged'
                    break
        return x, iterations, status

    def _validate(self, out, x0):
        """Independent raw-domain affine evaluator, plus domains/budget."""
        B = len(out)
        tol = self.feasibility_tol
        valid = np.isfinite(out).all(axis=1)
        valid &= np.all(out[:, ~self.mask_np] == x0[:, ~self.mask_np], axis=1)
        valid &= np.all((out >= self.lower_np[None, :] - tol) &
                        (out <= self.upper_np[None, :] + tol), axis=1)
        if self.all_discrete_np.any():
            valid &= np.all(np.abs(out[:, self.all_discrete_np] -
                                   np.rint(out[:, self.all_discrete_np])) <= tol, axis=1)
        if np.any(self.inc_np):
            valid &= np.all(out[:, self.inc_np] >= x0[:, self.inc_np] - tol, axis=1)
        if np.any(self.dec_np):
            valid &= np.all(out[:, self.dec_np] <= x0[:, self.dec_np] + tol, axis=1)
        budget = np.linalg.norm((out[:, self.idx_np] - x0[:, self.idx_np]) /
                                self.scale_np[self.idx_np][None, :], axis=1)
        valid &= budget <= self.epsilon + tol
        if self.feature_eps_np is not None:
            change_scaled = np.abs((out[:, self.idx_np] - x0[:, self.idx_np]) /
                                   self.scale_np[self.idx_np][None, :])
            valid &= np.all(change_scaled <= self.feature_eps_np[self.idx_np][None, :] + tol, axis=1)
        worst = np.zeros(B)
        for rule in self.all_rules:
            fi = np.asarray(rule.indices, dtype=int)
            a = np.asarray(rule.coefficients, dtype=float)
            res = out[:, fi] @ a - float(rule.rhs)
            viol = np.abs(res) if rule.equality else np.maximum(res, 0)
            worst = np.maximum(worst, viol)
        valid &= worst <= tol
        return valid, budget, worst

    def _process_chunk(self, proposal, original):
        B = len(proposal)
        p = torch.as_tensor(proposal, device=self.device, dtype=self.dtype)
        x0 = torch.as_tensor(original, device=self.device, dtype=self.dtype)
        pm = p.index_select(1, self.idx_t)
        om = x0.index_select(1, self.idx_t)
        q = (pm - om) / self.scale_m
        low_raw = self.lo_static[None, :].expand(B, -1).clone()
        high_raw = self.hi_static[None, :].expand(B, -1).clone()
        low_raw[:, self.inc_m] = torch.maximum(low_raw[:, self.inc_m], om[:, self.inc_m])
        high_raw[:, self.dec_m] = torch.minimum(high_raw[:, self.dec_m], om[:, self.dec_m])
        if self.feature_eps_m is not None:
            # Convert scaled cap to RAW extent; intersect with domain and direction.
            raw_extent = self.feature_eps_m[None, :] * self.scale_m[None, :]
            low_raw = torch.maximum(low_raw, om - raw_extent)
            high_raw = torch.minimum(high_raw, om + raw_extent)
        low = torch.maximum((low_raw - om) / self.scale_m, torch.full_like(q, -self.epsilon))
        high = torch.minimum((high_raw - om) / self.scale_m, torch.full_like(q, self.epsilon))
        if bool((low > high + self.feasibility_tol).any()):
            raise ValueError('Infeasible box/monotonicity limits at original')
        # Original must be a valid reference; no unsupported fallback.
        original_ok, _, original_worst = self._validate(original, original)
        if not original_ok.all():
            raise ValueError(f'Original contains non-feasible rows: {np.flatnonzero(~original_ok).tolist()[:10]}; '
                             f'max RTM violation={float(original_worst.max()):g}')

        # Baseline proposal projection onto integer grid; each strategy fixes
        # ALL discrete features, then jointly optimizes every continuous feature.
        nearest = torch.round(pm)
        # An infeasible integer choice must not be silently snapped into a
        # nonintegral interval. The last certifier remains authoritative.
        discrete_grid_lo = torch.ceil(low_raw)
        discrete_grid_hi = torch.floor(high_raw)
        nearest = torch.minimum(torch.maximum(nearest, discrete_grid_lo), discrete_grid_hi)
        strategies = [
            ('proposal_rounded', torch.zeros(self.mutable_count, device=self.device, dtype=torch.bool)),
            ('restore_rtm_discrete', torch.as_tensor(self.active_discrete_np, device=self.device)),
            ('restore_all_discrete', self.discrete_t),
        ]
        best = original.copy()
        best_score = np.full(B, np.inf)
        repaired = np.zeros(B, dtype=bool)
        modes = ['fallback_original'] * B
        statuses = ['uncertified'] * B
        iters = [0] * B
        info = []
        for name, restore in strategies:
            chosen = nearest.clone()
            chosen[:, restore] = om[:, restore]
            pinned = self.discrete_t
            fixed = (chosen[:, pinned] - om[:, pinned]) / self.scale_m[pinned]
            l = low.clone(); h = high.clone()
            l[:, pinned] = fixed; h[:, pinned] = fixed
            pre_ok = ((l <= h + self.feasibility_tol).all(dim=1) &
                      (torch.linalg.vector_norm(fixed, dim=1) <= self.epsilon + self.feasibility_tol))
            # Invalid assignments are still processed, but never certified.
            u, rounds, status = self._continuous(q, x0, l, h)
            full = original.copy()
            raw_m = (om + u * self.scale_m).cpu().numpy()
            full[:, self.idx_np] = raw_m
            full[:, self.idx_np[self.discrete_np]] = chosen[:, pinned].cpu().numpy()
            valid, budget, worst = self._validate(full, original)
            valid &= pre_ok.cpu().numpy()
            score = np.linalg.norm((full[:, self.idx_np] - proposal[:, self.idx_np]) /
                                   self.scale_np[self.idx_np][None, :], axis=1)
            improved = valid & (score < best_score)
            best[improved] = full[improved]
            best_score[improved] = score[improved]
            repaired[improved] = True
            for i in np.flatnonzero(improved):
                modes[i] = name; statuses[i] = status; iters[i] = rounds
            info.append({'mode': name, 'valid_rows': int(valid.sum()),
                         'iterations': rounds, 'status': status,
                         'max_rtm_violation': float(worst.max(initial=0))})
        budget = np.linalg.norm((best[:, self.idx_np] - original[:, self.idx_np]) /
                                self.scale_np[self.idx_np], axis=1)
        dist = np.linalg.norm((best[:, self.idx_np] - proposal[:, self.idx_np]) /
                              self.scale_np[self.idx_np], axis=1)
        return best, repaired, modes, statuses, iters, dist, budget, info

    @torch.no_grad()
    def project(self, proposal, original, *, additional_certifier: Callable | None = None):
        """Return safe per-row fallback and explicit repaired flags.

        `additional_certifier(full_numpy_batch)` -> boolean vector. This can
        only REJECT solutions; no unsupported predicate is ever claimed to
        be optimized. The fallback must also satisfy any additional checks.
        """
        started = perf_counter()
        proposal = self._as_numpy_batch(proposal, 'proposal')
        original = self._as_numpy_batch(original, 'original')
        if proposal.shape != original.shape:
            raise ValueError('Proposal and original shape mismatch')
        pieces = []
        all_flag = []; all_modes = []; all_status = []; all_it = []; all_dist = []; all_budget = []
        mode_diagnostics = []
        for start in range(0, len(proposal), self.chunk_size):
            stop = min(start + self.chunk_size, len(proposal))
            p, x0 = proposal[start:stop], original[start:stop]
            result = self._process_chunk(p, x0)
            b, ok, modes, statuses, iters, dist, budget, diag = result
            if additional_certifier is not None:
                baseline = np.asarray(additional_certifier(x0), dtype=bool).reshape(-1)
                if baseline.shape != (len(x0),) or not baseline.all():
                    raise ValueError('Baseline fails additional certifier')
                ext_ok = np.asarray(additional_certifier(b), dtype=bool).reshape(-1)
                if ext_ok.shape != (len(x0),):
                    raise ValueError('Additional certifier should return a boolean per row')
                bad = ~ext_ok
                b[bad] = x0[bad]
                ok[bad] = False
                for i in np.flatnonzero(bad):
                    modes[i] = 'fallback_external_certification'
                    statuses[i] = 'external_certification_failed'
                dist = np.linalg.norm((b[:, self.idx_np] - p[:, self.idx_np]) /
                                      self.scale_np[self.idx_np], axis=1)
                budget = np.linalg.norm((b[:, self.idx_np] - x0[:, self.idx_np]) /
                                        self.scale_np[self.idx_np], axis=1)
            pieces.append(b); all_flag.append(ok)
            all_modes.extend(modes); all_status.extend(statuses); all_it.extend(iters)
            all_dist.append(dist); all_budget.append(budget)
            mode_diagnostics.extend(diag)
        if not pieces:
            raise ValueError('Empty batch')
        vectors = np.concatenate(pieces, axis=0)
        # Last independent mandatory validation after all fallback substitutions.
        final_ok, _, _ = self._validate(vectors, original)
        if not final_ok.all():
            raise RuntimeError('Internal error: emitted vector violates base constraints')
        return BatchResult(vectors, np.concatenate(all_flag), all_status, all_modes,
                           np.concatenate(all_dist), np.concatenate(all_budget), all_it,
                           perf_counter() - started,
                           {'mutable_count': int(self.mutable_count),
                            'mutable_discrete_count': int(self.discrete_np.sum()),
                            'mutable_rtm_rules': len(self.rules),
                            'immutable_only_rtm_rules': len(self.fixed_rules),
                            'device': str(self.device), 'chunk_size': self.chunk_size,
                            'modes': mode_diagnostics,
                            'scope': 'RTM + observed immutability + type + boundary + L2; '
                                     'monotonicity only if explicitly scoped; manual predicates excluded'})







    def diagnose_validity(self, out, x0):
        """Report per-family validation results without changing acceptance."""

        out = np.asarray(out, dtype=np.float64)
        x0 = np.asarray(x0, dtype=np.float64)

        tol = self.feasibility_tol
        B = len(out)

        checks = {}

        checks["finite"] = np.isfinite(out).all(axis=1)

        checks["immutability"] = np.all(
            out[:, ~self.mask_np] == x0[:, ~self.mask_np],
            axis=1,
        )

        checks["boundaries"] = np.all(
            (out >= self.lower_np[None, :] - tol)
            & (out <= self.upper_np[None, :] + tol),
            axis=1,
        )

        checks["discrete_types"] = np.ones(B, dtype=bool)

        if self.all_discrete_np.any():
            values = out[:, self.all_discrete_np]
            checks["discrete_types"] = np.all(
                np.abs(values - np.rint(values)) <= tol,
                axis=1,
            )

        checks["monotonic_increase"] = np.ones(B, dtype=bool)

        if np.any(self.inc_np):
            checks["monotonic_increase"] = np.all(
                out[:, self.inc_np] >= x0[:, self.inc_np] - tol,
                axis=1,
            )

        checks["monotonic_decrease"] = np.ones(B, dtype=bool)

        if np.any(self.dec_np):
            checks["monotonic_decrease"] = np.all(
                out[:, self.dec_np] <= x0[:, self.dec_np] + tol,
                axis=1,
            )

        budget = np.linalg.norm(
            (out[:, self.idx_np] - x0[:, self.idx_np])
            / self.scale_np[self.idx_np][None, :],
            axis=1,
        )

        checks["budget"] = budget <= self.epsilon + tol
        checks["per_feature_epsilon"] = np.ones(B, dtype=bool)
        if self.feature_eps_np is not None:
            d = np.abs((out[:, self.idx_np] - x0[:, self.idx_np]) /
                       self.scale_np[self.idx_np][None, :])
            checks["per_feature_epsilon"] = np.all(
                d <= self.feature_eps_np[self.idx_np][None, :] + tol, axis=1)

        worst = np.zeros(B, dtype=np.float64)

        for rule in self.all_rules:
            fi = np.asarray(rule.indices, dtype=int)
            a = np.asarray(rule.coefficients, dtype=np.float64)

            residual = out[:, fi] @ a - float(rule.rhs)

            violation = (
                np.abs(residual)
                if rule.equality
                else np.maximum(residual, 0.0)
            )

            worst = np.maximum(worst, violation)

        checks["rtm"] = worst <= tol

        print("\n=== Constraint validity breakdown ===")
        print(f"Samples: {B}")
        print(f"Tolerance: {tol}")
        print(f"Increase-mask features: {int(self.inc_np.sum())}")
        print(f"Decrease-mask features: {int(self.dec_np.sum())}")

        for name, passed in checks.items():
            print(
                f"{name:24s}: "
                f"{int(passed.sum()):4d}/{B} passed, "
                f"{int((~passed).sum()):4d} failed"
            )

        all_valid = np.logical_and.reduce(list(checks.values()))

        print(
            f"{'all_constraints':24s}: "
            f"{int(all_valid.sum()):4d}/{B} passed"
        )

        return checks
