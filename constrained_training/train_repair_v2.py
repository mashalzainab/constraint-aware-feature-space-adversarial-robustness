"""RePAIR adversarial training for EMBER-v2 / SOREL (PENetwork), same algorithm as the v3 runs.

Run from the repository root, e.g.:
  python -u -m constrained_training.train_repair_v2 --mode repair --epsilon 10 \
      --constraint-bundle bundles/ember_v2.npz --epochs 10 --steps-per-epoch 1000 \
      --batch-size 1536 --lr 1e-4 --weight-decay 1e-5 --seed 123 --out runs/ember_v2/repair_eps10

Identical to constrained_training/train_repair_v3.py (v3) in everything that defines the
method: batch = 1/3 benign + 1/3 clean malware + 1/3 RePAIR malware, 10 L2 gradient steps of size
epsilon/10 without random start, RePAIR projection after every step with fallback to the last
feasible iterate, explicit certification of every adversarial vector before it is used, AdamW,
BCE, clean-only threshold calibration at --target-fpr, checkpoints per epoch.

v2-specific parts only:
  data     SOREL raw EMBER-v2 features via src.data.v2_sorel_data_loader.prepare_shared_data
  model    SOREL PENetwork (malware head), input = sign(x) * log1p(|x|)
  budget   epsilon and the per-feature caps are measured in that signed-log space
           (constrained_attack.repair_v2_attack.gradient_pgd_signed_log)
  rules    v2 catalogs + the 9 v2 hard relational rules, exact v2 Python oracle
           (constrained_attack.fast_manual_projector_v2.FastManualRelationalProjectorV2)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
import sys
from pathlib import Path

# --eval-each-epoch uses src.models.ffnn_v2_helpers, which imports src.*:
# make the folder above the project importable (as train_ppgd_v2.py does).
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
from torch import nn

from data.v2_sorel_data_loader import prepare_shared_data
from models.v2_ffnn import PENetwork
from constrained_attack import manual_relational_optimizer_v2 as mrv2
from constrained_attack.fast_manual_projector_v2 import (
    BUNDLE_PARTS, FastManualRelationalProjectorV2, bundle_kwargs_v2, make_backend_v2, make_validator_v2,
)
from constrained_attack.repair_v2_attack import LogSpaceChecker, gradient_pgd_signed_log, projector_scale, slog

DIM = 2381


def _atomic_save(obj, path):
    import os
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _load_resume(spec, device):
    import re
    spec = Path(spec)
    cands = [spec] if spec.is_file() else sorted(
        spec.glob("epoch_*.pt"), key=lambda f: int(re.findall(r"\d+", f.stem)[0]), reverse=True)
    for f in cands:
        try:
            ck = torch.load(f, map_location=device, weights_only=False)
            if isinstance(ck, dict) and "model_state_dict" in ck and "epoch" in ck:
                return ck, f
        except Exception as e:
            print(f"[resume] skipping unreadable {f.name}: {type(e).__name__}", flush=True)
    raise FileNotFoundError(f"no readable epoch_*.pt under {spec}")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rows_of(store, idx):
    idx = np.asarray(idx, dtype=np.int64)
    order = np.argsort(idx)
    out = np.empty((len(idx), DIM), dtype=np.float64)
    out[order] = np.asarray(store[idx[order]], dtype=np.float64)
    return out


def choose_valid_malware(store, pool, n, rng, originals_ok):
    selected, checked = [], 0
    while len(selected) < n and checked < n * 100:
        k = min(2 * (n - len(selected)) + 8, n * 100 - checked)
        cand = rng.choice(pool, size=k)
        checked += k
        rows = rows_of(store, cand)
        ok = np.isfinite(rows).all(axis=1)
        if ok.any():
            ok[ok] = originals_ok(rows[ok])
        for j in np.flatnonzero(ok):
            if len(selected) == n:
                break
            selected.append(int(cand[j]))
    if len(selected) != n:
        raise RuntimeError(f"Could not sample {n} constraint-valid malware after {checked} attempts")
    return np.asarray(selected, dtype=np.int64)


def predict_probs(model, x_raw, device, batch_size=2048):
    was = model.training
    model.eval()
    parts = []
    with torch.no_grad():
        for s in range(0, len(x_raw), batch_size):
            u = torch.as_tensor(slog(np.asarray(x_raw[s:s + batch_size], dtype=np.float64)),
                                dtype=torch.float32, device=device)
            parts.append(torch.sigmoid(model(u)["malware"].reshape(-1)).cpu().numpy())
    model.train(was)
    return np.concatenate(parts)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=("clean", "repair"), required=True)
    p.add_argument("--epsilon", type=float, default=15.0, help="L2 budget in signed-log space")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--steps-per-epoch", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=1536)
    p.add_argument("--pgd-steps", type=int, default=10)
    p.add_argument("--projection-sweeps", type=int, default=150)
    p.add_argument("--projection-chunk-size", type=int, default=32)
    p.add_argument("--projector-epsilon", type=float, default=1e6,
                   help="raw-space L2 radius inside the projector; large = the signed-log budget step decides")
    p.add_argument("--block-mode", choices=("ordered", "colored"), default="ordered")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--val-split", choices=("ppgd_v2", "own"), default="ppgd_v2",
                   help="ppgd_v2 = same validation partition as train_ppgd_v2.py (5%% per class, max 20000)")
    p.add_argument("--val-per-class", type=int, default=20000)
    p.add_argument("--target-fpr", type=float, default=0.001)
    p.add_argument("--constraint-bundle", default=None, help="v2 bundle (build_repair_constraints_v2.py --feature-version 2)")
    p.add_argument("--bundle-parts", default=",".join(BUNDLE_PARTS))
    p.add_argument("--catalog-dir", default=None, help="v2 catalogs (default: bundle metadata, else backend default)")
    p.add_argument("--expected-rtm-rules", type=int, default=None)
    p.add_argument("--distance-scaler", default=None,
                   help="v2 distance StandardScaler loaded by the backend (not used as the projector metric "
                        "unless --projector-metric distance)")
    p.add_argument("--projector-metric", choices=("median_abs", "distance"), default="median_abs",
                   help="median_abs = 1 + median |x| over training rows (matches signed-log space); "
                        "distance = the backend's distance StandardScaler")
    p.add_argument("--metric-rows", type=int, default=20000)
    p.add_argument("--unfreeze-string-counts", action="store_true",
                   help="let numstrings/printables change (linear rules) and recompute avlength exactly; "
                        "default keeps the original v2 design (all three frozen)")
    p.add_argument("--no-carry-latent", action="store_true",
                   help="old behaviour: integer features restart from the rounded accepted point every step "
                        "(sub-unit progress on counts is lost)")
    p.add_argument("--init-checkpoint", default=None)
    p.add_argument("--resume", default=None,
                   help="continue a stopped run: its --out directory (latest readable epoch_N.pt) or an epoch_N.pt")
    p.add_argument("--eval-each-epoch", action="store_true",
                   help="also log SOREL-test and real-attack detection each epoch (monitoring only)")
    p.add_argument("--out", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.batch_size % 3:
        p.error("--batch-size must be divisible by 3")

    meta = {}
    if args.constraint_bundle:
        meta = json.loads(str(np.load(args.constraint_bundle)["meta"]))
        if meta.get("feature_version", 2) != 2 or meta.get("feature_space", "signed_log") != "signed_log":
            raise SystemExit(f"{args.constraint_bundle} is not a v2 signed-log bundle: {meta.get('feature_version')}, "
                             f"{meta.get('feature_space')}")
        if args.catalog_dir and meta.get("catalog_dir") and Path(args.catalog_dir).resolve() != Path(meta["catalog_dir"]).resolve():
            raise SystemExit(f"bundle built from {meta['catalog_dir']}, not {args.catalog_dir}")
    catalog_dir = args.catalog_dir or meta.get("catalog_dir")
    n_rules = args.expected_rtm_rules if args.expected_rtm_rules is not None else meta.get("expected_rtm_rules")

    seed_all(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    out = Path(args.out or f"runs/ember_v2/{args.mode}_eps{args.epsilon:g}_seed{args.seed}")
    out.mkdir(parents=True, exist_ok=True)

    shared = prepare_shared_data(eval_max_samples_per_class=20000)
    X = shared.X_train
    if args.val_split == "ppgd_v2":
        split_rng = np.random.default_rng(args.seed)
        b_all = split_rng.permutation(np.asarray(shared.train_benign_idx, dtype=np.int64))
        m_all = split_rng.permutation(np.asarray(shared.train_malware_idx, dtype=np.int64))
        nb = min(int(len(b_all) * 0.05), 20000)
        nm = min(int(len(m_all) * 0.05), 20000)
        val_b, train_b = b_all[:nb], b_all[nb:]
        val_m, train_m = m_all[:nm], m_all[nm:]
    else:
        b_all = rng.permutation(np.asarray(shared.train_benign_idx, dtype=np.int64))
        m_all = rng.permutation(np.asarray(shared.train_malware_idx, dtype=np.int64))
        nb = nm = args.val_per_class
        val_b, train_b, val_m, train_m = b_all[:nb], b_all[nb:], m_all[:nm], m_all[nm:]
    val_xb, val_xm = rows_of(X, np.sort(val_b)), rows_of(X, np.sort(val_m))

    model = PENetwork(use_malware=True, use_counts=False, use_tags=False, n_tags=None,
                      feature_dimension=DIM).to(device)
    if args.init_checkpoint:
        ck = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ck.get("model_state_dict", ck) if isinstance(ck, dict) else ck, strict=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * args.steps_per_epoch)
             if args.lr_schedule == "cosine" else None)
    loss_fn = nn.BCEWithLogitsLoss()

    projector = checker = caps = None
    if args.mode == "repair":
        backend = make_backend_v2(catalog_dir, args.distance_scaler, n_rules, device="cpu")
        parts = [x for x in args.bundle_parts.split(",") if x]
        native, caps = bundle_kwargs_v2(args.constraint_bundle, parts)
        if args.projector_metric == "median_abs":
            pool = np.concatenate([train_b, train_m])
            sample = rows_of(X, np.sort(np.random.default_rng(args.seed + 7).choice(
                pool, size=min(args.metric_rows, len(pool)), replace=False)))
            native["scale_override"] = projector_scale(sample)
            print(f"[projector metric] 1 + median|x| over {len(sample)} training rows | "
                  f"range {native['scale_override'].min():.3g} .. {native['scale_override'].max():.3g}", flush=True)
        projector = FastManualRelationalProjectorV2(
            backend, epsilon=args.projector_epsilon, device=str(device), sweeps=args.projection_sweeps,
            chunk_size=args.projection_chunk_size, block_mode=args.block_mode,
            unfreeze_string_counts=args.unfreeze_string_counts, **native)
        if projector.avlength_triplet is not None and caps is not None:
            caps = caps.copy()
            caps[projector.avlength_triplet[2]] = np.inf      # avlength is derived, not capped
        checker = LogSpaceChecker(make_validator_v2(projector, args.projection_chunk_size),
                                  projector.mask, args.epsilon, caps)
        print(f"[catalogs] {catalog_dir or 'backend default'} | mined RTM rules {len(projector.rtm)}", flush=True)
        print(f"[RePAIR-v2 projector] bundle={args.constraint_bundle} parts={parts if args.constraint_bundle else []} "
              f"mutable={int(projector.mask.sum())} frozen={projector.frozen_idx.tolist()} "
              f"caps={'signed-log' if caps is not None else 'none'} epsilon(signed-log)={args.epsilon}", flush=True)

    print(f"Training mode: {args.mode} epsilon: {args.epsilon} device: {device}", flush=True)
    print(f"Train benign / malware: {len(train_b)} {len(train_m)} | validation {nb}/{nm} ({args.val_split})", flush=True)
    history, n_each, t_start = [], args.batch_size // 3, time.perf_counter()
    start_epoch = 1
    if args.resume:
        ck, ck_path = _load_resume(args.resume, device)
        model.load_state_dict(ck["model_state_dict"], strict=True)
        start_epoch = int(ck["epoch"]) + 1
        st_file = out / "resume_state.pt"
        st = torch.load(st_file, map_location=device, weights_only=False) if st_file.exists() else None
        if st is not None and int(st.get("epoch", -1)) == int(ck["epoch"]):
            opt.load_state_dict(st["optimizer_state_dict"])
            if sched is not None and st.get("scheduler_state_dict"):
                sched.load_state_dict(st["scheduler_state_dict"])
            rng.bit_generator.state = st["numpy_rng"]
            torch.set_rng_state(st["torch_rng"].cpu())
            if torch.cuda.is_available() and st.get("cuda_rng") is not None:
                torch.cuda.set_rng_state_all([x.cpu() for x in st["cuda_rng"]])
            how = "optimizer + RNG state restored exactly"
        else:
            rng = np.random.default_rng([args.seed, start_epoch])
            torch.manual_seed(args.seed + start_epoch)
            if sched is not None:
                for _ in range((start_epoch - 1) * args.steps_per_epoch):
                    sched.step()
            how = "weights only (fresh AdamW moments, sampling re-seeded)"
        if (out / "history.csv").exists():
            with (out / "history.csv").open() as f:
                for r in csv.DictReader(f):
                    if int(float(r["epoch"])) < start_epoch:
                        history.append({k: (v if k == "mode" else float(v)) for k, v in r.items() if v != ""})
        print(f"[resume] {ck_path} -> continuing at epoch {start_epoch}/{args.epochs} | {how} | "
              f"history rows {len(history)}", flush=True)
        if start_epoch > args.epochs:
            raise SystemExit("nothing left to train")
    for epoch in range(start_epoch, args.epochs + 1):
        losses, achieved, fallbacks, num_adv, unchanged_total, secs = [], [], 0, 0, 0, []
        for step in range(1, args.steps_per_epoch + 1):
            t0 = time.perf_counter()
            xb = rows_of(X, rng.choice(train_b, size=n_each, replace=True))
            if projector is not None:
                midx = choose_valid_malware(X, train_m, n_each, rng, checker.originals_ok)
            else:
                midx = rng.choice(train_m, size=n_each, replace=True)
            xm = rows_of(X, midx)
            if projector is not None:
                was = model.training
                model.eval()
                with torch.enable_grad():
                    xadv, fb, rej, st = gradient_pgd_signed_log(
                        model, xm, args.epsilon, args.pgd_steps, args.epsilon / args.pgd_steps, device,
                        projector, checker, caps=caps, verbose=(step == 1),
                        carry_latent=not args.no_carry_latent)
                model.train(was)
                ul2 = np.linalg.norm((slog(xadv) - slog(xm))[:, projector.mask], axis=1)
                if np.any(ul2 > args.epsilon + max(2e-4, args.epsilon * 2e-3)):
                    raise RuntimeError(f"signed-log budget violation: {ul2.max():.6f}")
                ok = checker.check(xadv, xm)
                if not ok.all():
                    raise RuntimeError(f"{int((~ok).sum())} invalid adversarial vectors; refusing to train")
                unchanged = int(np.count_nonzero(ul2 <= 1e-12))
                unchanged_total += unchanged
                fallbacks += int(np.sum(fb > 0))
                achieved.extend(ul2.tolist())
                num_adv += len(xadv)
                if step == 1 or step % 25 == 0:
                    print(f"[generation] unchanged={unchanged}/{len(ul2)} mean_l2={ul2.mean():.4f} "
                          f"median_l2={np.median(ul2):.4f} fallback_any={int(np.sum(fb > 0))}/{len(ul2)} "
                          f"fallback_events={int(fb.sum())} manual_rejection_events={int(rej.sum())}", flush=True)
            else:
                xadv = xm.copy()
            u = torch.as_tensor(slog(np.concatenate((xb, xm, xadv))), dtype=torch.float32, device=device)
            y = torch.as_tensor(np.concatenate((np.zeros(n_each), np.ones(2 * n_each))), dtype=torch.float32,
                                device=device)
            perm = torch.randperm(len(u), device=device)
            model.train()
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(u[perm])["malware"].reshape(-1), y[perm])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite detector loss")
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            losses.append(float(loss.detach().cpu()))
            secs.append(time.perf_counter() - t0)
            if step == 1 or step % 25 == 0 or step == args.steps_per_epoch:
                print(f"[{args.mode}-v2] epoch {epoch}/{args.epochs} step {step}/{args.steps_per_epoch} "
                      f"loss={losses[-1]:.5f} sec/update={np.mean(secs[-25:]):.2f}", flush=True)

        pb, pm = predict_probs(model, val_xb, device), predict_probs(model, val_xm, device)
        sorted_b = np.sort(pb)[::-1]
        allowed = int(np.floor(args.target_fpr * len(pb)))
        threshold = float(np.nextafter(sorted_b[allowed], np.float32(np.inf)))
        row = dict(epoch=epoch, mode=args.mode, epsilon=args.epsilon, loss=float(np.mean(losses)),
                   threshold=threshold, val_fpr=float(np.mean(pb >= threshold)),
                   val_clean_tpr=float(np.mean(pm >= threshold)),
                   mean_achieved_l2=float(np.mean(achieved)) if achieved else 0.0,
                   median_achieved_l2=float(np.median(achieved)) if achieved else 0.0,
                   adversarial_count=num_adv, fallback_sample_count=fallbacks,
                   unchanged_adv_fraction=(unchanged_total / num_adv) if num_adv else float("nan"),
                   seconds_per_update=float(np.mean(secs)), elapsed_seconds=float(time.perf_counter() - t_start))
        if args.eval_each_epoch:
            from src.models.ffnn_v2_helpers import evaluate_model
            from src.models.v2_scaler import TorchSignedLogScaler
            for s in evaluate_model(model=model, shared=shared, threshold=threshold, include_attacks=True,
                                    scaler=TorchSignedLogScaler()):
                key = s["name"].lower().replace(" ", "_")
                row[f"{key}_detection"] = float(s.get("detection_rate", float("nan")))
                if "false_positive_rate" in s:
                    row[f"{key}_fpr"] = float(s["false_positive_rate"])
            model.train()
        history.append(row)
        print("Validation:", json.dumps(row), flush=True)
        ckpt = {"model_state_dict": model.state_dict(), "epoch": epoch, "threshold": threshold,
                "config": vars(args), "metrics": row, "feature_dimension": DIM, "use_malware": True,
                "use_counts": False, "use_tags": False, "preprocessing": "signed_log1p",
                "constraint_bundle_meta": meta}
        _atomic_save(ckpt, out / f"epoch_{epoch}.pt")
        _atomic_save({"epoch": epoch, "optimizer_state_dict": opt.state_dict(),
                      "scheduler_state_dict": sched.state_dict() if sched is not None else None,
                      "numpy_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                      "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
                     out / "resume_state.pt")
        with (out / "history.csv").open("w", newline="") as f:
            keys = sorted({k for r in history for k in r}, key=lambda k: list(history[-1]).index(k)
                          if k in history[-1] else 999)
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(history)
    ckpt["history"] = history
    _atomic_save(ckpt, out / "checkpoint.pt")
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    print("Saved:", out / "checkpoint.pt", flush=True)


if __name__ == "__main__":
    main()
