"""RePAIR attack for EMBER-v2 with the budget measured in the detector's signed-log space.

Same algorithm as constrained_attack.repair_v3_attack.gradient_pgd (used for v3 RePAIR-AT):
  10 L2 gradient steps of size alpha on the malware logit, no random start, mutable features only,
  RePAIR projection after EVERY step, failed steps keep the last accepted feasible iterate,
  the output is the exact raw projected vector.

What differs for v2: the detector sees u = sign(x) * log1p(|x|) (PENetwork input), and the budget
epsilon and the per-feature caps are measured in u-space (as for PPGD-v2 and the v2 detector):

  1. gradient step in u-space, mutable features only; delta clipped to the per-feature caps and
     to the L2 ball of radius epsilon (exactly like PGD in u-space);
  2. raw proposal = inverse(u0 + delta); immutable features reset to the original;
  3. RePAIR projection in raw space (relations, bounds, types, directions, frozen scalars), with
     the signed-log caps passed as an exact per-row raw box;
  4. budget step: the projected change is shrunk toward the original, x0 + t (x_p - x0), with the
     largest t in [0, 1] whose u-space L2 <= epsilon and |u-change_j| <= cap_j. Along this segment
     every linear relation, bound, direction and OR-branch that holds at both ends holds
     throughout, and u-distance grows monotonically with t, so t is found by bisection;
  5. integer/binary features are rounded toward the original (never past it), and every candidate
     is checked by the independent raw validator + the exact v2 manual oracle + the u-space budget
     and caps. If t < 1 and the rounded point fails, t/2 is tried; otherwise the step falls back.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import torch

from constrained_attack import manual_relational_optimizer_v2 as mrv2
from constrained_attack.fast_manual_projector_v2 import fix_avlength


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def islog(z):
    return np.sign(z) * np.expm1(np.abs(z))


def projector_scale(x_sample):
    """Raw-space metric for the RePAIR-v2 projector, matched to the signed-log space:
    d u / d x = 1 / (1 + |x|), so a raw change scaled by (1 + typical |x|) is close to the
    signed-log change. Median over a sample of training rows."""
    x = np.abs(np.asarray(x_sample, dtype=np.float64))
    return 1.0 + np.nanmedian(x, axis=0)


def malware_logits(model, u):
    out = model(u)
    if isinstance(out, dict):
        out = out["malware"]
    out = out.reshape(-1)
    if not bool(torch.isfinite(out).all()):
        raise ValueError("non-finite logits")
    return out


class LogSpaceChecker:
    """Validity of v2 RePAIR samples: raw constraints + exact manual oracle + u-space budget/caps."""

    def __init__(self, validator, mask, epsilon, caps=None, tol=1e-6):
        self.validator = validator
        self.mask = np.asarray(mask, dtype=bool)
        self.epsilon = float(epsilon)
        self.caps = None if caps is None else np.asarray(caps, dtype=np.float64)
        self.tol = float(tol)

    def u_change(self, x, x0):
        return (slog(x) - slog(x0))[:, self.mask]

    def budget_ok(self, x, x0):
        du = self.u_change(x, x0)
        ok = np.linalg.norm(du, axis=1) <= self.epsilon * (1 + 1e-9) + self.tol
        if self.caps is not None:
            ok &= np.all(np.abs(du) <= self.caps[self.mask][None, :] + self.tol, axis=1)
        return ok

    def check(self, x, x0, manual=True):
        ok = self.validator._validate(x, x0)[0] & self.budget_ok(x, x0)
        if manual:
            for i in np.flatnonzero(ok):
                if mrv2._manual_failures_v2(x[i]):
                    ok[i] = False
        return ok

    def originals_ok(self, rows):
        ok = self.validator._validate(rows, rows)[0]
        for i in np.flatnonzero(ok):
            if mrv2._manual_failures_v2(rows[i]):
                ok[i] = False
        return ok


def shrink_factor(xp, x0, mask, epsilon, caps=None, iters=40):
    """Largest t in [0,1] with u-L2(x0 + t (xp-x0)) <= epsilon and per-feature caps (vectorised)."""
    t = np.ones(len(xp))
    du = slog(xp)[:, mask] - slog(x0)[:, mask]
    f = np.linalg.norm(du, axis=1) / epsilon
    if caps is not None:
        c = caps[mask][None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(c > 0, np.abs(du) / c, np.where(np.abs(du) > 0, np.inf, 0.0))
        f = np.maximum(f, r.max(axis=1))
    over = f > 1.0 + 1e-12
    if over.any():
        lo, hi = np.zeros(over.sum()), np.ones(over.sum())
        sub_xp, sub_x0 = xp[over], x0[over]
        d_sub = sub_xp - sub_x0
        u0_sub = slog(sub_x0)[:, mask]
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            du = slog(sub_x0 + mid[:, None] * d_sub)[:, mask] - u0_sub
            f = np.linalg.norm(du, axis=1) / epsilon
            if caps is not None:
                c = caps[mask][None, :]
                with np.errstate(divide="ignore", invalid="ignore"):
                    r = np.where(c > 0, np.abs(du) / c, np.where(np.abs(du) > 0, np.inf, 0.0))
                f = np.maximum(f, r.max(axis=1))
            ok = f <= 1.0
            lo = np.where(ok, mid, lo)
            hi = np.where(ok, hi, mid)
        t[over] = lo
    return t


def toward_original(x, x0, discrete):
    """Round discrete features toward the original value (never past it)."""
    out = x.copy()
    if discrete.any():
        dd = x[:, discrete] - x0[:, discrete]
        out[:, discrete] = x0[:, discrete] + np.trunc(dd + np.sign(dd) * 1e-9)
    return out


def gradient_pgd_signed_log(model, x0_raw, epsilon, steps, alpha, device, projector, checker,
                            caps=None, verbose=True, carry_latent=True):
    """Returns final_raw, fallback_counts, manual_rejection_counts, stats.

    carry_latent: integer/binary features keep their unrounded (latent) signed-log change from step
    to step, so sub-unit gradient progress accumulates until it amounts to a whole count (as in
    PPGD, whose iterate is not rounded back each step). Continuous features restart from the last
    accepted point as before. Only the proposal is affected: every returned vector is still the
    last accepted, fully checked one."""
    x0 = np.asarray(x0_raw, dtype=np.float64)
    mask_np = np.asarray(projector.mask, dtype=bool)
    triplet = getattr(projector, "avlength_triplet", None)
    discrete = np.isin(np.asarray(projector.kinds), ["integer", "binary"]) & mask_np
    u0_np = slog(x0)
    u0 = torch.as_tensor(u0_np, dtype=torch.float32, device=device)
    mask = torch.as_tensor(mask_np, dtype=torch.float32, device=device).view(1, -1)
    caps_t = None
    if caps is not None:
        caps = np.asarray(caps, dtype=np.float64)
        caps_t = torch.as_tensor(np.where(mask_np, caps, 0.0), dtype=torch.float32, device=device).view(1, -1)
    # Exact signed-log caps as a per-row raw box for the projector: |u - u0| <= cap  <=>
    # x in [inverse(u0 - cap), inverse(u0 + cap)] (monotone), so the projector itself respects the
    # caps and the budget step only has to handle the L2 radius.
    row_lo = row_hi = None
    if caps is not None:
        cm = np.where(mask_np, caps, np.inf)[None, :]
        row_lo = np.where(np.isfinite(cm), islog(u0_np - np.where(np.isfinite(cm), cm, 0.0)), -np.inf)
        row_hi = np.where(np.isfinite(cm), islog(u0_np + np.where(np.isfinite(cm), cm, 0.0)), np.inf)
        zero = (cm == 0.0) & mask_np[None, :]
        row_lo = np.where(zero, x0, row_lo)
        row_hi = np.where(zero, x0, row_hi)
    delta = torch.zeros_like(u0)
    fallback = np.zeros(len(x0), dtype=np.int64)
    rejected = np.zeros(len(x0), dtype=np.int64)
    stats = Counter()
    modes, statuses, rules = Counter(), Counter(), Counter()
    accepted = x0.copy()

    for _ in range(steps):
        delta = delta.detach().requires_grad_(True)
        logits = malware_logits(model, u0 + delta)
        grad = torch.autograd.grad(logits.sum(), delta)[0].detach() * mask
        gnorm = torch.linalg.vector_norm(grad, dim=1, keepdim=True).clamp_min(1e-12)
        with torch.no_grad():
            delta = (delta - alpha * grad / gnorm) * mask
            if caps_t is not None:
                delta = torch.maximum(torch.minimum(delta, caps_t), -caps_t)
            radius = torch.linalg.vector_norm(delta, dim=1, keepdim=True).clamp_min(epsilon)
            delta = delta * (epsilon / radius)

        delta_np = delta.detach().cpu().numpy().astype(np.float64)
        proposal = islog(u0_np + delta_np)
        proposal[:, ~mask_np] = x0[:, ~mask_np]
        proj = projector.project(proposal, x0, row_low_raw=row_lo, row_high_raw=row_hi)
        modes.update(str(m) for m in proj.modes)
        statuses.update(str(s) for s in proj.statuses)
        rules.update(proj.diagnostics.get("rejected_rule_counts", {}))
        rep = np.asarray(proj.repaired, dtype=bool)
        rejected += (np.asarray(proj.statuses) == "manual_rejected").astype(np.int64)
        xp = fix_avlength(np.asarray(proj.vectors, dtype=np.float64), triplet)

        new = accepted.copy()
        ok_rows = np.zeros(len(x0), dtype=bool)
        idx = np.flatnonzero(rep)
        if idx.size:
            t = shrink_factor(xp[idx], x0[idx], mask_np, epsilon, caps)
            stats["shrunk"] += int(np.sum(t < 1.0))
            exact = t >= 1.0
            cand = fix_avlength(np.where(exact[:, None], xp[idx], toward_original(
                x0[idx] + t[:, None] * (xp[idx] - x0[idx]), x0[idx], discrete)), triplet)
            good = checker.check(cand, x0[idx])
            retry = ~good & ~exact
            if retry.any():
                r_idx = np.flatnonzero(retry)
                cand2 = fix_avlength(toward_original(
                    x0[idx][r_idx] + 0.5 * t[r_idx, None] * (xp[idx][r_idx] - x0[idx][r_idx]),
                    x0[idx][r_idx], discrete), triplet)
                good2 = checker.check(cand2, x0[idx][r_idx])
                cand[r_idx[good2]] = cand2[good2]
                good[r_idx[good2]] = True
                stats["half_step_rescued"] += int(good2.sum())
            stats["budget_rejected"] += int((~good).sum())
            new[idx[good]] = cand[good]
            ok_rows[idx[good]] = True
        fallback += (~ok_rows).astype(np.int64)
        accepted = new
        d_next = slog(accepted) - u0_np
        if carry_latent and discrete.any():
            d_next[:, discrete] = delta_np[:, discrete]
        delta = torch.as_tensor(d_next, dtype=torch.float32, device=device)

    final = accepted.copy()
    final[:, ~mask_np] = x0[:, ~mask_np]
    ul2 = np.linalg.norm((slog(final) - u0_np)[:, mask_np], axis=1)
    stats.update({"samples": len(x0), "projection_attempts": len(x0) * steps,
                  "fallback_events": int(fallback.sum()), "manual_rejection_events": int(rejected.sum()),
                  "unchanged": int(np.count_nonzero(ul2 <= 1e-12))})
    if verbose:
        print("\n[RePAIR-v2 projection diagnostics]")
        for k in ("samples", "projection_attempts", "fallback_events", "manual_rejection_events",
                  "shrunk", "half_step_rescued", "budget_rejected", "unchanged"):
            print(f"{k}: {stats.get(k, 0)}")
        print("projection modes:", dict(modes))
        print("projection statuses:", dict(statuses))
        if rules:
            print("rejected manual rules:", dict(rules.most_common(10)))
    return final, fallback, rejected, dict(stats)
