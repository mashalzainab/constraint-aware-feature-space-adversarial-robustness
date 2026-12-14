"""RePAIR attack for EMBER-v3 (MLP-v3): L2 gradient steps with constraint repair.

The EMBER-v3 counterpart of repair_v2_attack.py (Section 4.4, Algorithm 2).
Budgets are measured in the detector's StandardScaler coordinates.

    gradient_pgd          10 L2 steps of size epsilon/10, each followed by the
                          RePAIR projection, with fallback to the last feasible iterate
    evaluate_constraints  certifies adversarial vectors against the validator
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import torch

from constrained_attack.relational_optimizer_v3 import _manual_failures


def model_logits(model, x):
    result = model(x)
    if result.shape == (len(x), 1):
        result = result[:, 0]
    if result.shape != (len(x),) or not bool(torch.isfinite(result).all()):
        raise ValueError(f'Expected finite logits [B], got {tuple(result.shape)}')
    return result


def gradient_pgd(
    model,
    x0_raw,
    mean,
    scale,
    epsilon,
    steps,
    alpha,
    device,
    projector=None,
):
    """
    Gradient-based L2 PGD attack.

    Unconstrained PGD:
        - Updates all standardized features.
        - Enforces the standardized L2 budget.

    RePAIR:
        - Updates observed mutable features only.
        - Applies constraint projection after EVERY PGD step.
        - Preserves exact raw-space outputs from the projector.
        - Uses float32 standardized values only for gradient computation.
        - Returns the final raw projected vector without reconstruction.

    Returns:
        final_raw, fallback_counts, manual_rejection_counts
    """

    x0 = np.asarray(x0_raw, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)

    # Original standardized input.
    u0 = torch.as_tensor(
        (x0 - mean) / scale,
        dtype=torch.float32,
        device=device,
    )

    delta = torch.zeros_like(u0)

    fallback = np.zeros(len(x0), dtype=np.int64)
    rejected = np.zeros(len(x0), dtype=np.int64)
    
    from collections import Counter

    manual_rule_counts = Counter()
    projection_mode_counts = Counter()
    projection_status_counts = Counter()
    inner_status_counts = Counter()

    mask = None

    if projector is not None:
        mask = torch.as_tensor(
            projector.mask,
            dtype=torch.float32,
            device=device,
        ).view(1, -1)

    # Holds the exact accepted raw features.
    # This is updated after every RePAIR projection.
    accepted_raw = x0.copy()

    for step in range(steps):

        # --------------------------------------------------
        # 1. Compute gradient in standardized feature space
        # --------------------------------------------------

        delta = delta.detach().requires_grad_(True)

        logits = model_logits(
            model,
            u0 + delta,
        ).reshape(-1)

        grad = torch.autograd.grad(
            logits.sum(),
            delta,
        )[0].detach()

        if mask is not None:
            grad = grad * mask

        grad_norm = torch.linalg.vector_norm(
            grad,
            dim=1,
            keepdim=True,
        ).clamp_min(1e-12)

        # --------------------------------------------------
        # 2. Take an L2 PGD step
        # --------------------------------------------------

        with torch.no_grad():
            delta = delta - alpha * (grad / grad_norm)

            if mask is not None:
                delta = delta * mask

            radius = torch.linalg.vector_norm(
                delta,
                dim=1,
                keepdim=True,
            ).clamp_min(epsilon)

            delta = delta * (epsilon / radius)

        # --------------------------------------------------
        # 3. RePAIR projection
        # --------------------------------------------------

        if projector is not None:

            # Convert PGD proposal into raw feature space.
            proposal = (
                x0
                + delta.detach()
                .cpu()
                .numpy()
                .astype(np.float64) * scale
            )

            # Immutable features must not change.
            proposal[:, ~projector.mask] = x0[:, ~projector.mask]

            # Apply the optimization-based projector.
            projected = projector.project(
                proposal,
                x0,
            )
            # ---------------------------------------------
            # Diagnostic: projection outcomes and failures
            # ---------------------------------------------

            projection_mode_counts.update(str(mode) for mode in projected.modes)

            projection_status_counts.update(str(status) for status in projected.statuses)

            diagnostics = projected.diagnostics

            manual_rule_counts.update(diagnostics.get("rejected_rule_counts", {}))

            for detail in diagnostics.get("rejected_sample_details", []):
                inner_status_counts.update([str(detail.get("inner_status", "unknown"))])

            # Record failed or fallback projections.
            fallback += (
                ~np.asarray(
                    projected.repaired,
                    dtype=bool,
                )
            ).astype(np.int64)

            rejected += (
                np.asarray(projected.statuses)
                == "manual_rejected"
            ).astype(np.int64)

            # IMPORTANT:
            # Preserve the raw projected vector exactly.
            # Do not reconstruct it from float32 delta.
            # accepted_raw = np.asarray(
            #     projected.vectors,
            #     dtype=np.float64,
            # ).copy()
            # A failed projection may return the original vector.
            # Preserve the last accepted feasible iterate instead.
            success = np.asarray(
                projected.repaired,
                dtype=bool,
            )

            new_raw = np.asarray(
                projected.vectors,
                dtype=np.float64,
            )

            accepted_raw[success] = new_raw[success]

            # Rows where success is False retain their previous accepted_raw.

            # Only the next gradient step uses float32.
            delta = torch.as_tensor(
                (accepted_raw - x0) / scale,
                dtype=torch.float32,
                device=device,
            )

    # --------------------------------------------------
    # 4. Final adversarial output
    # --------------------------------------------------

    if projector is not None:

        # Return EXACT raw-space projected vector.
        final = accepted_raw.copy()

        # Preserve immutable features exactly.
        final[:, ~projector.mask] = x0[:, ~projector.mask]

    else:

        # Ordinary unconstrained PGD output.
        final = (
            x0
            + delta.detach()
            .cpu()
            .numpy()
            .astype(np.float64) * scale
        )
        
    if projector is not None:

        final_l2 = np.linalg.norm(
            (final - x0) / scale,
            axis=1,
        )

        print("\n[RePAIR projection diagnostics]")
        print("Samples:", len(x0))
        print("PGD steps:", steps)
        print("Projection attempts:", len(x0) * steps)

        print("Fallback events:", int(fallback.sum()))
        print("Manual rejection events:", int(rejected.sum()))

        print(
            "Final unchanged samples:",
            int(np.count_nonzero(final_l2 <= 1e-8)),
        )

        print(
            "Final nonzero perturbations:",
            int(np.count_nonzero(final_l2 > 1e-8)),
        )

        print("\nProjection modes:")
        for key, count in projection_mode_counts.most_common():
            print(f"  {key}: {count}")

        print("\nProjection statuses:")
        for key, count in projection_status_counts.most_common():
            print(f"  {key}: {count}")

        print("\nInner optimizer statuses for manual rejections:")
        for key, count in inner_status_counts.most_common():
            print(f"  {key}: {count}")

        print("\nTop 20 rejected manual constraints:")
        for rule, count in manual_rule_counts.most_common(20):
            print(f"  {rule}: {count}")

        print()

    return final, fallback, rejected


def evaluate_constraints(x,x0,rtm_validator):
    base,_,worst=rtm_validator._validate(x,x0)
    manual=[_manual_failures(r) for r in x]
    full=base & np.asarray([len(v)==0 for v in manual],dtype=bool)
    return full,base,manual,worst
