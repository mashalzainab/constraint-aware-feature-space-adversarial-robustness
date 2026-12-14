"""Single-pass replacement for ManualRelationalBatchedProjector (same results).

The original projector splits every batch into one group per manual-rule mode
signature (about 20 groups for 32 samples). It then runs a separate Dykstra
solve per group and per rounding strategy, each covering 1-2 rows. On GPU,
every solve costs about the same regardless of the number of rows, so roughly
60 solves per PGD step make up almost all of the attack time.

This class runs ONE vectorized Dykstra solve per project() call:

* All possible compiled manual clauses (every mode of every rule) are compiled
  once into a single union engine together with the RTM rules.
* Each row activates the RTM rules plus the clauses of its own selected modes.
  Inactive clauses get rhs = +inf, so their projection is an exact no-op.
  Rule order inside the engine equals the original order (RTM, then manual
  codes sorted, clauses in order), so every row sees exactly its own sequence.
* The three rounding strategies are stacked as 3*B rows.
* Stopping rule: the original stops a (strategy, mode group, chunk) unit when
  all of its rows converge. Units are tracked explicitly and rows are frozen
  at that iteration, so results and iteration counts match the original.
* Rules with disjoint supports are applied simultaneously ("ordered" blocks:
  original order kept, identical iterates).

Everything that decides acceptance is unchanged: per-row validation of the
row's own rules (including immutable-only ones), the per-strategy selection,
the exact Python manual oracle, and the fail-closed final checks.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from time import perf_counter

import numpy as np
import torch

from constrained_attack import manual_relational_optimizer as mro
from constrained_attack.batched_rtm_dykstra import BatchedRTMProjector


def _blocks(rule_data, mode, device, dtype):
    supports = [set(int(i) for i in e[1].tolist()) for e in rule_data]
    groups = []
    if mode == "ordered":
        cur, sup = [], set()
        for k, s in enumerate(supports):
            if cur and (s & sup):
                groups.append(cur)
                cur, sup = [], set()
            cur.append(k)
            sup |= s
        if cur:
            groups.append(cur)
    elif mode == "colored":
        colors = []
        for k, s in enumerate(supports):
            for members, csup in colors:
                if not (s & csup):
                    members.append(k)
                    csup |= s
                    break
            else:
                colors.append(([k], set(s)))
        groups = [m for m, _ in colors]
    else:
        raise ValueError(mode)
    out = []
    for members in groups:
        # Padded (R, L) layout: per-rule sums become a plain .sum(-1) (deterministic,
        # no atomics). Padding uses coefficient 0, so padded slots never move.
        R = len(members)
        L = max(len(rule_data[k][1]) for k in members)
        Fpad = torch.zeros(R, L, dtype=torch.long, device=device)
        Apad = torch.zeros(R, L, dtype=dtype, device=device)
        real = torch.zeros(R, L, dtype=torch.bool, device=device)
        for j, k in enumerate(members):
            n = len(rule_data[k][1])
            Fpad[j, :n] = rule_data[k][1]
            Apad[j, :n] = rule_data[k][2].to(dtype)
            real[j, :n] = True
        real_pos = torch.nonzero(real.reshape(-1)).reshape(-1)
        normsq = torch.stack([rule_data[k][5] for k in members]).to(device=device, dtype=dtype)
        out.append({
            "members": torch.tensor(members, dtype=torch.long, device=device),
            "Fflat": Fpad.reshape(-1), "Aflat": Apad.reshape(-1), "Apad": Apad,
            "real_pos": real_pos, "F": Fpad.reshape(-1)[real_pos],
            "normsq": normsq, "anorm": normsq.sqrt(),
            "eq": torch.tensor([bool(rule_data[k][0].equality) for k in members], device=device),
            "R": R, "L": L,
        })
    return out


class _UnionEngine(BatchedRTMProjector):
    """BatchedRTMProjector over RTM + every possible manual clause, with per-row activity."""

    def __init__(self, *args, block_mode="ordered", **kwargs):
        super().__init__(*args, **kwargs)
        dev, dt = self.device, self.dtype
        self._block_list = _blocks(self.rule_data, block_mode, dev, dt)
        self.block_mode = block_mode
        # position of every input rule (all_rules order) in rule_data, or -1 if immutable-only
        mutable_ids = {e[0].id: k for k, e in enumerate(self.rule_data)}
        self.rule_pos = np.array([mutable_ids.get(str(r.id), -1) for r in self.all_rules])
        self.n_mut_rules = len(self.rule_data)
        self.use_cuda_graphs = (self.device.type == "cuda")
        self._graphs = {}
        # discrete mutable coordinates touched by each mutable rule (for restore_rtm_discrete)
        touch = torch.zeros(self.n_mut_rules, self.mutable_count, dtype=dt, device=dev)
        for k, e in enumerate(self.rule_data):
            touch[k, e[1]] = 1.0
        self._touch = touch * self.discrete_t.to(dt)[None, :]
        # numpy validation data for all rules
        self._val_rules = [(np.asarray(r.indices, dtype=int), np.asarray(r.coefficients, dtype=float),
                            float(r.rhs), bool(r.equality)) for r in self.all_rules]

    # ---- per-row validation (row's own rules only) --------------------------
    def _validate_rows(self, out, x0, active_all):
        """active_all: (B, len(all_rules)) bool. Mirrors BatchedRTMProjector._validate."""
        tol = self.feasibility_tol
        valid = np.isfinite(out).all(axis=1)
        valid &= np.all(out[:, ~self.mask_np] == x0[:, ~self.mask_np], axis=1)
        valid &= np.all((out >= self.lower_np[None, :] - tol) & (out <= self.upper_np[None, :] + tol), axis=1)
        if self.all_discrete_np.any():
            valid &= np.all(np.abs(out[:, self.all_discrete_np] - np.rint(out[:, self.all_discrete_np])) <= tol, axis=1)
        if np.any(self.inc_np):
            valid &= np.all(out[:, self.inc_np] >= x0[:, self.inc_np] - tol, axis=1)
        if np.any(self.dec_np):
            valid &= np.all(out[:, self.dec_np] <= x0[:, self.dec_np] + tol, axis=1)
        budget = np.linalg.norm((out[:, self.idx_np] - x0[:, self.idx_np]) /
                                self.scale_np[self.idx_np][None, :], axis=1)
        valid &= budget <= self.epsilon + tol
        if self.feature_eps_np is not None:
            ch = np.abs((out[:, self.idx_np] - x0[:, self.idx_np]) / self.scale_np[self.idx_np][None, :])
            valid &= np.all(ch <= self.feature_eps_np[self.idx_np][None, :] + tol, axis=1)
        worst = np.zeros(len(out))
        for j, (fi, a, rhs, eq) in enumerate(self._val_rules):
            act = active_all[:, j]
            if not act.any():
                continue
            res = out[:, fi] @ a - rhs
            viol = np.abs(res) if eq else np.maximum(res, 0)
            worst = np.maximum(worst, np.where(act, viol, 0.0))
        valid &= worst <= tol
        return valid, budget, worst

    # ---- Dykstra over many units at once -----------------------------------
    def _sweep(self, st):
        """One Dykstra sweep, fully in place on the state dict `st` (graph-capturable)."""
        x = st["x"]
        st["prev"].copy_(x)
        B = x.shape[0]
        for j, b in enumerate(self._block_list):
            y = x.index_select(1, b["Fflat"]) + st["corr"][j]
            res = (y * b["Aflat"]).view(B, b["R"], b["L"]).sum(-1) - st["rhs"][j]
            res = torch.where(b["eq"][None, :], res, res.clamp_min(0))
            z = y - ((res / b["normsq"])[:, :, None] * b["Apad"][None]).view(B, -1)
            st["corr"][j].copy_(y - z)
            x[:, b["F"]] = z.index_select(1, b["real_pos"])
        y = x + st["corr_box"]
        z = torch.maximum(torch.minimum(y, st["high"]), st["low"])
        st["corr_box"].copy_(y - z)
        y = z + st["corr_ball"]
        norm = torch.linalg.vector_norm(y, dim=1).clamp_min(1e-30)
        z = y * (self.epsilon / norm).clamp(max=1)[:, None]
        st["corr_ball"].copy_(y - z)
        x.copy_(torch.where(st["frozen"][:, None], st["x_frozen"], z))

    def _row_ok(self, st):
        x, B = st["x"], st["x"].shape[0]
        low, high = st["low"], st["high"]
        max_viol = torch.maximum((low - x).clamp_min(0).amax(dim=1), (x - high).clamp_min(0).amax(dim=1))
        max_viol = torch.maximum(max_viol, (torch.linalg.vector_norm(x, dim=1) - self.epsilon).clamp_min(0))
        for j, b in enumerate(self._block_list):
            v = (x.index_select(1, b["Fflat"]) * b["Aflat"]).view(B, b["R"], b["L"]).sum(-1) - st["rhs"][j]
            v = torch.where(b["eq"][None, :], v.abs(), v.clamp_min(0))
            max_viol = torch.maximum(max_viol, (v / b["anorm"]).amax(dim=1))
        movement = torch.linalg.vector_norm(x - st["prev"], dim=1)
        return ((max_viol <= self.feasibility_tol) & (movement <= self.convergence_tol)).to(torch.int8)

    def _init_state(self, q, x0, low, high, active_mut):
        B = q.shape[0]
        dev, dt = self.device, self.dtype
        # Per-rule right-hand sides, computed exactly as in BatchedRTMProjector._continuous.
        cols = [e[0].rhs - (x0.index_select(1, e[3]) * e[4]).sum(dim=1) for e in self.rule_data]
        rhs_all = torch.stack(cols, dim=1) if cols else torch.zeros(B, 0, device=dev, dtype=dt)
        rhs_all = torch.where(active_mut, rhs_all, torch.full_like(rhs_all, float("inf")))
        return {
            "x": q.clone(), "prev": q.clone(), "low": low.contiguous(), "high": high.contiguous(),
            "rhs": [rhs_all.index_select(1, b["members"]).contiguous() for b in self._block_list],
            "corr": [torch.zeros(B, b["R"] * b["L"], device=dev, dtype=dt) for b in self._block_list],
            "corr_box": torch.zeros_like(q), "corr_ball": torch.zeros_like(q),
            "frozen": torch.zeros(B, dtype=torch.bool, device=dev), "x_frozen": q.clone(),
        }

    def _get_graph(self, st):
        """Capture one sweep as a CUDA graph on static buffers (cached per batch size)."""
        B = st["x"].shape[0]
        g = self._graphs.get(B)
        if g is None:
            static = {k: ([t.clone() for t in v] if isinstance(v, list) else v.clone()) for k, v in st.items()}
            backup = {k: ([t.clone() for t in v] if isinstance(v, list) else v.clone()) for k, v in st.items()}
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    self._sweep(static)            # warm-up (allocator, kernels)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._sweep(static)
            self._copy_state(static, backup)
            g = self._graphs[B] = (graph, static)
        return g

    @staticmethod
    def _copy_state(dst, src):
        for k, v in src.items():
            if isinstance(v, list):
                for a, b in zip(dst[k], v):
                    a.copy_(b)
            else:
                dst[k].copy_(v)

    def _run(self, st, unit, n_units, graph=None):
        dev = self.device
        unit_done = torch.zeros(n_units, dtype=torch.bool, device=dev)
        iters = torch.full((n_units,), self.sweeps, dtype=torch.long, device=dev)
        for it in range(1, self.sweeps + 1):
            if graph is not None:
                graph.replay()
            else:
                self._sweep(st)
            if it == 1 or it % 5 == 0:
                row_ok = self._row_ok(st)
                unit_ok = torch.ones(n_units, dtype=torch.int8, device=dev)
                unit_ok.scatter_reduce_(0, unit, row_ok, reduce="amin")
                newly = unit_ok.bool() & ~unit_done
                if bool(newly.any()):
                    iters[newly] = it
                    unit_done |= newly
                    rows = newly[unit] & ~st["frozen"]
                    st["x_frozen"].copy_(torch.where(rows[:, None], st["x"], st["x_frozen"]))
                    st["frozen"] |= rows
                if bool(unit_done.all()):
                    break
        x = torch.where(st["frozen"][:, None], st["x_frozen"], st["x"])
        return x, iters.cpu().numpy(), unit_done.cpu().numpy()

    @torch.no_grad()
    def _continuous_units(self, q, x0, low, high, active_mut, unit, n_units):
        st = self._init_state(q, x0, low, high, active_mut)
        if not self.use_cuda_graphs:
            return self._run(st, unit, n_units)
        try:
            first = q.shape[0] not in self._graphs
            graph, static = self._get_graph(st)
            self._copy_state(static, st)
            if first:
                # one-time self-check against the eager path for this batch size
                ref_state = {k: ([t.clone() for t in v] if isinstance(v, list) else v.clone()) for k, v in st.items()}
                out_g = self._run(static, unit, n_units, graph)
                out_e = self._run(ref_state, unit, n_units)
                ok = (torch.allclose(out_g[0], out_e[0], rtol=0, atol=1e-10)
                      and np.array_equal(out_g[1], out_e[1]) and np.array_equal(out_g[2], out_e[2]))
                if not ok:
                    print("[fast projector] CUDA-graph self-check failed; using eager Dykstra", flush=True)
                    self.use_cuda_graphs = False
                    return out_e
                return out_g
            return self._run(static, unit, n_units, graph)
        except Exception as exc:  # any capture problem -> safe eager fallback
            print(f"[fast projector] CUDA graph unavailable ({type(exc).__name__}: {exc}); using eager Dykstra", flush=True)
            self.use_cuda_graphs = False
            return self._run(self._init_state(q, x0, low, high, active_mut), unit, n_units)

    # ---- one pass over all rows (replaces per-group _process_chunk) --------
    def process_rows(self, proposal, original, active_all, group_unit, n_group_units,
                     row_low_raw=None, row_high_raw=None):
        B = len(proposal)
        dev, dt = self.device, self.dtype
        tol = self.feasibility_tol
        p = torch.as_tensor(proposal, device=dev, dtype=dt)
        x0 = torch.as_tensor(original, device=dev, dtype=dt)
        pm = p.index_select(1, self.idx_t)
        om = x0.index_select(1, self.idx_t)
        q = (pm - om) / self.scale_m
        low_raw = self.lo_static[None, :].expand(B, -1).clone()
        high_raw = self.hi_static[None, :].expand(B, -1).clone()
        low_raw[:, self.inc_m] = torch.maximum(low_raw[:, self.inc_m], om[:, self.inc_m])
        high_raw[:, self.dec_m] = torch.minimum(high_raw[:, self.dec_m], om[:, self.dec_m])
        if self.feature_eps_m is not None:
            ext = self.feature_eps_m[None, :] * self.scale_m[None, :]
            low_raw = torch.maximum(low_raw, om - ext)
            high_raw = torch.minimum(high_raw, om + ext)
        if row_low_raw is not None:       # optional per-row raw box (e.g. signed-log caps, EMBER-v2)
            low_raw = torch.maximum(low_raw, torch.as_tensor(row_low_raw, device=dev, dtype=dt).index_select(1, self.idx_t))
        if row_high_raw is not None:
            high_raw = torch.minimum(high_raw, torch.as_tensor(row_high_raw, device=dev, dtype=dt).index_select(1, self.idx_t))
        low = torch.maximum((low_raw - om) / self.scale_m, torch.full_like(q, -self.epsilon))
        high = torch.minimum((high_raw - om) / self.scale_m, torch.full_like(q, self.epsilon))
        if bool((low > high + tol).any()):
            raise ValueError('Infeasible box/monotonicity limits at original')
        ok, _, worst = self._validate_rows(original, original, active_all)
        if not ok.all():
            raise ValueError(f'Original contains non-feasible rows: {np.flatnonzero(~ok).tolist()[:10]}; '
                             f'max RTM violation={float(worst.max()):g}')

        mut_cols = self.rule_pos >= 0
        active_mut_np = np.zeros((B, self.n_mut_rules), dtype=bool)
        active_mut_np[:, self.rule_pos[mut_cols]] = active_all[:, mut_cols]
        active_mut = torch.as_tensor(active_mut_np, device=dev)
        act_disc = (active_mut.to(dt) @ self._touch) > 0          # per-row active_discrete

        nearest = torch.round(pm)
        nearest = torch.minimum(torch.maximum(nearest, torch.ceil(low_raw)), torch.floor(high_raw))
        pinned = self.discrete_t
        restores = [
            ("proposal_rounded", torch.zeros_like(act_disc)),
            ("restore_rtm_discrete", act_disc),
            ("restore_all_discrete", pinned[None, :].expand(B, -1)),
        ]
        L, H, PRE, CHOSEN = [], [], [], []
        for _, restore in restores:
            chosen = torch.where(restore, om, nearest)
            fixed = (chosen[:, pinned] - om[:, pinned]) / self.scale_m[pinned]
            l = low.clone(); h = high.clone()
            l[:, pinned] = fixed; h[:, pinned] = fixed
            PRE.append(((l <= h + tol).all(dim=1) &
                        (torch.linalg.vector_norm(fixed, dim=1) <= self.epsilon + tol)).cpu().numpy())
            L.append(l); H.append(h); CHOSEN.append(chosen)
        S = len(restores)
        unit_t = torch.as_tensor(group_unit, device=dev, dtype=torch.long)
        units = torch.cat([unit_t + s * n_group_units for s in range(S)])
        u_all, iters, done = self._continuous_units(
            q.repeat(S, 1), x0.repeat(S, 1), torch.cat(L), torch.cat(H),
            active_mut.repeat(S, 1), units, S * n_group_units)

        best = original.copy()
        best_score = np.full(B, np.inf)
        repaired = np.zeros(B, dtype=bool)
        modes = ['fallback_original'] * B
        statuses = ['uncertified'] * B
        rounds_row = [0] * B
        for s, (name, _) in enumerate(restores):
            u = u_all[s * B:(s + 1) * B]
            full = original.copy()
            full[:, self.idx_np] = (om + u * self.scale_m).cpu().numpy()
            full[:, self.idx_np[self.discrete_np]] = CHOSEN[s][:, pinned].cpu().numpy()
            valid, _, _ = self._validate_rows(full, original, active_all)
            valid &= PRE[s]
            score = np.linalg.norm((full[:, self.idx_np] - proposal[:, self.idx_np]) /
                                   self.scale_np[self.idx_np][None, :], axis=1)
            improved = valid & (score < best_score)
            best[improved] = full[improved]
            best_score[improved] = score[improved]
            repaired[improved] = True
            uid = np.asarray(group_unit) + s * n_group_units
            for i in np.flatnonzero(improved):
                modes[i] = name
                statuses[i] = 'converged' if done[uid[i]] else 'max_sweeps'
                rounds_row[i] = int(iters[uid[i]])
        final_ok, _, _ = self._validate_rows(best, original, active_all)
        if not final_ok.all():
            raise RuntimeError('Internal error: emitted vector violates base constraints')
        return best, repaired, modes, statuses, rounds_row


class FastManualRelationalProjector(mro.ManualRelationalBatchedProjector):
    """Drop-in for ManualRelationalBatchedProjector: same constraints, one solve per call."""

    def __init__(self, *args, block_mode="ordered", mutable_mask_restriction=None,
                 mutable_mask_override=None, lower_override=None, upper_override=None,
                 drop_rtm_rule_ids=(), **kwargs):
        super().__init__(*args, **kwargs)
        if mutable_mask_override is not None:
            override = np.asarray(mutable_mask_override, dtype=bool).reshape(-1)
            if override.shape != self.mask.shape:
                raise ValueError("mutable_mask_override must have shape (2568,)")
            if np.any(override[np.asarray([2, 3, 4, 753])]):
                raise RuntimeError("PE signature features cannot be mutable")
            self.mask = override
        if lower_override is not None:
            self.lower = np.asarray(lower_override, dtype=np.float64).copy()
        if upper_override is not None:
            self.upper = np.asarray(upper_override, dtype=np.float64).copy()
        if drop_rtm_rule_ids:
            drop = {str(r) for r in drop_rtm_rule_ids}
            self.rtm = [r for r in self.rtm if str(r.id) not in drop]
        if mutable_mask_restriction is not None:
            # Only ever SHRINK the mined mutable set (intersection), so every
            # emitted sample stays valid under RePAIR's own constraints.
            restriction = np.asarray(mutable_mask_restriction, dtype=bool).reshape(-1)
            if restriction.shape != self.mask.shape:
                raise ValueError("mutable_mask_restriction must have shape (2568,)")
            self.mask = self.mask & restriction
            if not self.mask.any():
                raise ValueError("Restricted mutable mask is empty")
        self._build_engine(block_mode)

    def _build_engine(self, block_mode="ordered"):
        # every compiled clause of every mode, in the original per-row order
        self._manual_all, self._clause_pos = [], {}
        for code in sorted(self.manual_alternatives):
            for i, clauses in enumerate(self.manual_alternatives[code]):
                for k, clause in enumerate(clauses):
                    name = f'MANUAL:{code}:mode{i}:{k}'
                    self._clause_pos[name] = len(self.rtm) + len(self._manual_all)
                    self._manual_all.append(mro._compiled(clause, name))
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
                self._mode_pos[(code, i)] = [self._clause_pos[f'MANUAL:{code}:mode{i}:{k}']
                                             for k in range(len(clauses))]
        self._orig_cache = {}

    def _original_info(self, row):
        """(manual failures, eligible modes per code) for an original row, cached.

        Originals do not change across the PGD steps of one attack, so this work
        (identical to the checks in _mode_rules) is done once per original.
        """
        key = row.tobytes()
        hit = self._orig_cache.get(key)
        if hit is None:
            if len(self._orig_cache) > 100_000:
                self._orig_cache.clear()
            failures = mro._manual_failures(row)
            eligible = None
            if not failures:
                eligible = []
                for code in self._codes:
                    options = self.manual_alternatives[code]
                    e = [i for i, clauses in enumerate(options)
                         if all(mro._satisfied(c, row) for c in clauses)]
                    if not e:
                        raise RuntimeError(f'No baseline-satisfying affine mode for {code}; '
                                           'source rule and mathematical translation disagree')
                    eligible.append(e)
            hit = self._orig_cache[key] = (failures, eligible)
        return hit

    def _select_modes(self, eligible, proposal_row):
        """Same choice as mro._mode_rules: min over eligible of (cost, index)."""
        signature, positions = [], []
        for code, e in zip(self._codes, eligible):
            if len(e) == 1:
                selected = e[0]
            else:
                options = self.manual_alternatives[code]
                selected = min(e, key=lambda i: (sum(max(0.0, mro._value(c, proposal_row) - c.rhs) ** 2
                                                     for c in options[i]), i))
            signature.append(selected)
            positions.extend(self._mode_pos[(code, selected)])
        return tuple(signature), positions

    def project(self, proposal, original):
        t0 = perf_counter()
        proposal = np.asarray(proposal, dtype=np.float64)
        original = np.asarray(original, dtype=np.float64)
        if proposal.ndim == 1: proposal = proposal[None, :]
        if original.ndim == 1: original = original[None, :]
        if proposal.shape != original.shape or proposal.ndim != 2 or proposal.shape[1] != 2568:
            raise ValueError('Expected matched raw feature matrices shaped (B, 2568)')
        if not np.isfinite(original).all() or not np.isfinite(proposal).all():
            raise ValueError('Non-finite raw feature values')
        B = len(original)
        n_rules = len(self.rtm) + len(self._manual_all)
        active_all = np.zeros((B, n_rules), dtype=bool)
        active_all[:, :len(self.rtm)] = True
        groups = defaultdict(list)
        for i in range(B):
            baseline, eligible = self._original_info(original[i])
            if baseline:
                raise ValueError(f'Original row {i} violates manual relations: {baseline}')
            sig, positions = self._select_modes(eligible, proposal[i])
            groups[sig].append(i)
            active_all[i, positions] = True
        # unit = (mode group, chunk inside the group), exactly as the original
        group_unit = np.zeros(B, dtype=np.int64)
        n_units = 0
        for sig, idx in groups.items():
            for start in range(0, len(idx), self.chunk_size):
                group_unit[idx[start:start + self.chunk_size]] = n_units
                n_units += 1
        cand, inner_ok, inner_modes, inner_status, _ = self.engine.process_rows(
            proposal, original, active_all, group_unit, n_units)

        out = original.copy()
        repaired = np.zeros(B, dtype=bool)
        modes = ['fallback_original'] * B
        statuses = ['not_repaired'] * B
        rejected_rule_counts = Counter()
        rejected_sample_details = []
        for i in range(B):
            failures = mro._manual_failures(cand[i])
            if failures:
                rejected_rule_counts.update(failures)
                rejected_sample_details.append({
                    "sample_index": i, "failed_rules": failures,
                    "inner_repaired": bool(inner_ok[i]),
                    "inner_status": str(inner_status[i]), "inner_mode": str(inner_modes[i])})
            if inner_ok[i] and not failures:
                out[i] = cand[i]
                repaired[i] = True
                modes[i] = inner_modes[i]
                statuses[i] = inner_status[i]
            else:
                modes[i] = 'fallback_manual' if failures else 'fallback_optimizer'
                statuses[i] = 'manual_rejected' if failures else 'optimizer_failed'
        # Final oracle: every accepted row was just checked (no failures) and every
        # fallback row is its original, which passed the same check. Re-running the
        # deterministic oracle would give identical results, so it is not repeated.
        if not all(repaired[i] or np.array_equal(out[i], original[i]) for i in range(B)):
            raise RuntimeError('Final manual checker invariant violated')
        budget = np.linalg.norm((out[:, self.mask] - original[:, self.mask]) / self.scale[self.mask], axis=1)
        repair_dist = np.linalg.norm((out[:, self.mask] - proposal[:, self.mask]) / self.scale[self.mask], axis=1)
        return mro.ManualProjectionResult(
            out, repaired, modes, statuses, repair_dist, budget, perf_counter() - t0,
            {'num_samples': B, 'manual_hard_relational_rules': 44,
             'mode_groups': len(groups), 'units': n_units,
             'engine_rules': n_rules, 'engine_mutable_rules': self.engine.n_mut_rules,
             'engine_blocks': len(self.engine._block_list), 'block_mode': self.engine.block_mode,
             'cuda_graphs': bool(self.engine.use_cuda_graphs),
             'rejected_rule_counts': dict(rejected_rule_counts),
             'rejected_sample_details': rejected_sample_details})


# ---------------------------------------------------------------------------
# Constraint bundle (build_repair_constraints_v2.py) and a matching validator
# ---------------------------------------------------------------------------

BUNDLE_PARTS = ("mask", "caps", "direction", "bounds", "relations")


def bundle_kwargs(path, parts=BUNDLE_PARTS):
    """Projector kwargs for the selected parts of a v2 constraint bundle."""
    if not path:
        return {}
    unknown = set(parts) - set(BUNDLE_PARTS)
    if unknown:
        raise ValueError(f"unknown bundle parts: {sorted(unknown)}")
    data = np.load(path)
    kw = {}
    if "mask" in parts:
        kw["mutable_mask_override"] = data["mask"].astype(bool)
    if "caps" in parts:
        kw["per_feature_epsilon_scaled"] = data["per_feature_epsilon_scaled"].astype(np.float64)
    if "direction" in parts:
        kw["monotonic_increase"] = data["increase"].astype(bool)
        kw["monotonic_decrease"] = data["decrease"].astype(bool)
    if "bounds" in parts:
        kw["lower_override"] = data["lower"].astype(np.float64)
        kw["upper_override"] = data["upper"].astype(np.float64)
    if "relations" in parts:
        kw["drop_rtm_rule_ids"] = [r for r in str(data["drop_rules"]).split(",") if r]
    return kw


def make_validator(projector, scale, epsilon, device, chunk_size=128):
    """BatchedRTMProjector validator with exactly the projector's base constraints."""
    return BatchedRTMProjector(
        projector.mask, scale, projector.kinds, projector.lower.copy(), projector.upper.copy(),
        list(projector.rtm), epsilon=epsilon, device=device, sweeps=1, chunk_size=chunk_size,
        monotonic_increase=projector.monotonic_increase,
        monotonic_decrease=projector.monotonic_decrease,
        per_feature_epsilon_scaled=projector.per_feature_epsilon_scaled)
