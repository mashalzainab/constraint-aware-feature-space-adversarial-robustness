"""Leave-one-family-out RePAIR-v3 adversarial training (constraint ablation).

Trains exactly like constrained_training.train_repair_v3 (same arguments, same attack, same
certification) but with ONE of the six constraint families of the paper removed, from the attack
(projector) AND from the validity check (validator / manual oracle), so no sample is rejected for
breaking the family that is switched off:

  type          T_type   all features treated as continuous (no integer / binary rounding)
  boundary      T_bound  no lower/upper bounds (replaced by -/+1e15; binary features keep [0, 1]
                         through their type) 
  mutability    T_mut    every feature may change except the PE signature features (2,3,4,753),
                         which the v3 code refuses to unfreeze; features that had no mined cap are
                         limited only by the epsilon budget
  monotonicity  T_mono   no increase-only / decrease-only directions
  relational    T_rel    no mined relational (RTM) rules
  plausibility  T_plaus  no hand-written (domain-knowledge) v3 rules: they are neither projected
                         nor checked by the manual oracle

Kept in every run: the epsilon budget (the threat model). The per-feature caps belong to the
boundary family (they bound each feature's change) and are kept in every other run.

    python -u -m constrained_training.train_repair_ablation_v3 --drop-constraint relational \
        <all usual train_repair_v3 arguments>
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

FAMILIES = ("type", "boundary", "mutability", "monotonicity", "relational", "plausibility")
PE_SIGNATURE = (2, 3, 4, 753)
SUPPORTED_KINDS = ("continuous", "integer", "binary")
BIG = 1e15


def _no_manual_rules():
    """Switch the v3 hand-written rules off everywhere they are evaluated."""
    import constrained_attack.relational_optimizer_v3 as mro
    patched = []
    for name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if hasattr(mod, "_manual_failures") and callable(getattr(mod, "_manual_failures")):
            setattr(mod, "_manual_failures", lambda x: [])
            patched.append(f"{name}._manual_failures")
        if hasattr(mod, "validate_relational_constraints") and callable(getattr(mod, "validate_relational_constraints")):
            setattr(mod, "validate_relational_constraints", lambda x, *a, **k: {"hard_violations": []})
            patched.append(f"{name}.validate_relational_constraints")
    if not any(p.startswith("constrained_attack.manual_relational_optimizer.") for p in patched):
        raise RuntimeError("could not switch off the manual oracle in manual_relational_optimizer")
    _ = mro
    return patched


def _apply(proj, drop):
    """Edit the projector's constraint attributes before its engine is built."""
    d = proj.mask.shape[0]
    if drop == "type":
        n = int(np.isin(proj.kinds, ("integer", "binary")).sum())
        proj.kinds = np.asarray(["continuous"] * d, dtype=proj.kinds.dtype if proj.kinds.dtype.kind == "U" else object)
        return f"{n} integer/binary features now continuous"
    if drop == "boundary":
        n_caps = 0 if caps is None else int(np.sum(np.asarray(caps)[proj.mask] < proj.epsilon))
        proj.lower = np.full(d, -BIG)
        proj.upper = np.full(d, BIG)
        return f"bounds removed (-/+{BIG:g}); {n_caps} per-feature caps tighter than epsilon removed"
    if drop == "mutability":
        old = proj.mask.copy()
        new = np.isin(np.asarray(proj.kinds), SUPPORTED_KINDS)
        new[list(PE_SIGNATURE)] = False
        new &= proj.lower <= proj.upper
        proj.mask = new
        if caps is not None:
            caps = np.asarray(caps, dtype=np.float64).copy()
            caps[new & ~old] = proj.epsilon          # no mined cap -> only the budget limits it
        for attr in ("monotonic_increase", "monotonic_decrease"):
            v = getattr(proj, attr)
            if v is not None:
                v = np.asarray(v, dtype=bool).copy()
                v[~old] = False
                setattr(proj, attr, v)
        return f"mutable {int(old.sum())} -> {int(new.sum())} (PE signature kept immutable)"
    if drop == "monotonicity":
        n = sum(int(np.asarray(v).sum()) for v in (proj.monotonic_increase, proj.monotonic_decrease) if v is not None)
        proj.monotonic_increase = None
        proj.monotonic_decrease = None
        return f"{n} direction constraints removed"
    if drop == "relational":
        n = len(proj.rtm)
        proj.rtm = []
        return f"{n} mined relational rules removed"
    if drop == "plausibility":
        n = sum(len(v) for v in proj.manual_alternatives.values())
        proj.manual_alternatives = {}
        patched = _no_manual_rules()
        return f"{n} hand-written rule modes removed; oracle off in {len(patched)} places"
    raise ValueError(drop)


def install(drop):
    import constrained_attack.fast_manual_projector_v3 as fmp
    import constrained_training.train_repair_v3 as T
    try:
        import constrained_attack  # noqa: F401  (so its oracle is patched too)
    except Exception:
        pass

    base = fmp.FastManualRelationalProjector

    class AblatedProjector(base):
        def _build_engine(self, block_mode="ordered"):
            if not getattr(self, "_ablation_applied", False):
                msg = _apply(self, drop)
                self._ablation_applied = True
                print(f"[ablation] dropped {drop}: {msg}", flush=True)
            super()._build_engine(block_mode)

    T.FastManualRelationalProjector = AblatedProjector
    return T


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--drop-constraint", choices=FAMILIES, required=True)
    a, rest = p.parse_known_args()
    if "--projector" in rest and rest[rest.index("--projector") + 1] != "fast":
        raise SystemExit("the ablation needs --projector fast")
    if "--constraint-bundle" not in rest:
        raise SystemExit("pass --constraint-bundle (the same bundle as the full model)")
    if "--out" not in rest:
        raise SystemExit("pass --out so the dropped family can be recorded in its config.json")
    out = rest[rest.index("--out") + 1]
    T = install(a.drop_constraint)
    sys.argv = [sys.argv[0]] + rest
    T.main()
    # Record which family was dropped next to the training arguments.
    import json
    from pathlib import Path
    cfg_path = Path(out) / "config.json"
    cfg = json.loads(cfg_path.read_text())
    cfg["drop_constraint"] = a.drop_constraint
    cfg_path.write_text(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    main()
