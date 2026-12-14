"""RePAIR adversarial training for EMBER2024 (EMBER-v3 features, MLP-v3).

Run from the repository root, e.g. (settings used in the paper, epsilon in {10, 25, 50}):
  python -u -m constrained_training.train_repair_v3 --mode repair --epsilon 10 \
      --epochs 10 --steps-per-epoch 1000 --batch-size 1536 --lr 1e-4 --weight-decay 1e-5 \
      --seed 123 --val-per-class 20000 --val-split eval_script \
      --constraint-bundle bundles/ember_v3.npz --scaler data/ember_v3/ember_nn_v3_scaler.pkl \
      --out runs/ember_v3/repair_eps10

Each batch holds 1/3 benign, 1/3 clean malware and 1/3 RePAIR adversarial malware
(Section 4.5). --mode clean trains the same detector without adversarial examples.
Real attack datasets are never used for calibration, training or model selection.
"""
from __future__ import annotations

import functools
import importlib
import argparse
import csv
import json
import random
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn



from data.v3_shared_data import prepare_shared_data
from models.v3_mlp import EmberNNTorch
from constrained_attack.repair_v3_attack import gradient_pgd, evaluate_constraints
from constrained_attack.relational_optimizer_v3 import (
    ManualRelationalBatchedProjector,
    _manual_failures,
)
from constrained_attack.batched_rtm_dykstra import BatchedRTMProjector
from constrained_attack.fast_manual_projector_v3 import (
    FastManualRelationalProjector, bundle_kwargs, make_validator, BUNDLE_PARTS,
)



def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_valid_malware(x, pool, n, rng, reference_ok=None):
    """Fail closed for manual-hard-invalid originals; no problem-space data.

    reference_ok(rows) -> bool array additionally rejects rows the projector
    cannot use as originals (outside the boundary box / violating RTM rules).
    Without it a sample can pass the manual check and later crash the projector
    with 'Infeasible box/monotonicity limits at original'. Candidates are drawn
    and checked in small batches; the checks themselves are unchanged.
    """
    selected = []
    checked = 0
    while len(selected) < n and checked < n * 100:
        k = min(2 * (n - len(selected)) + 8, n * 100 - checked)
        cand = rng.choice(pool, size=k)
        checked += k
        order = np.argsort(cand)
        rows = np.asarray(x[cand[order]], dtype=np.float64)
        ok = np.isfinite(rows).all(axis=1)
        if reference_ok is not None and ok.any():
            ok[ok] = reference_ok(rows[ok])
        for j in np.flatnonzero(ok):
            if len(selected) == n:
                break
            if _manual_failures(rows[j]):
                continue
            selected.append(int(cand[order][j]))
    if len(selected) != n:
        raise RuntimeError(f"Could not sample {n} manual-valid malware after {checked} attempts")
    return np.asarray(selected, dtype=np.int64)


def predict_probs(model, x_raw, mean, scale, device, batch_size=512):
    was_training = model.training
    model.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, len(x_raw), batch_size):
            batch = (np.asarray(x_raw[start:start+batch_size], dtype=np.float64) - mean) / scale
            xt = torch.as_tensor(batch, dtype=torch.float32, device=device)
            p = torch.sigmoid(model(xt).reshape(-1))
            parts.append(p.cpu().numpy())
    model.train(was_training)
    return np.concatenate(parts)



def _atomic_save(obj, path):
    import os
    tmp = Path(str(path) + '.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _load_resume(spec, out, device):
    """Latest readable epoch_N.pt in `spec` (a directory or a file). Returns (ckpt, path)."""
    import re
    spec = Path(spec)
    if spec.is_file():
        cands = [spec]
    else:
        cands = sorted(spec.glob('epoch_*.pt'), key=lambda f: int(re.findall(r'\d+', f.stem)[0]), reverse=True)
    for f in cands:
        try:
            ck = torch.load(f, map_location=device, weights_only=False)
            if isinstance(ck, dict) and 'model_state_dict' in ck and 'epoch' in ck:
                return ck, f
        except Exception as e:
            print(f'[resume] skipping unreadable {f.name}: {type(e).__name__}', flush=True)
    raise FileNotFoundError(f'no readable epoch_*.pt under {spec}')




def use_catalog_dir(directory, expected_rtm_rules=None):
    global _ACTIVE
    directory = Path(directory).expanduser()
    for cat in ("type", "boundary", "mutability", "monotonicity", "relational"):
        if not (directory / f"{cat}_constraints.json").is_file():
            raise FileNotFoundError(f"{directory} has no {cat}_constraints.json")

    lc = importlib.import_module("constraint_mining.load_constraints")
    init = lc.ConstraintLoader.__init__
    if init.__defaults__:
        init.__defaults__ = (directory,) + tuple(init.__defaults__[1:])
    if hasattr(lc, "DEFAULT_DIRECTORY"):
        lc.DEFAULT_DIRECTORY = directory
    try:
        schema = importlib.import_module("constraint_mining.schema")
        if hasattr(schema, "DEFAULT_DIRECTORY"):
            schema.DEFAULT_DIRECTORY = directory
    except ImportError:
        pass

    if expected_rtm_rules is not None:
        arp = importlib.import_module("constrained_attack.projections.affine_relational_projection")
        original = getattr(arp.load_affine_relational_projector, "__wrapped_original__",
                           arp.load_affine_relational_projector)

        @functools.wraps(original)
        def patched(*args, **kwargs):
            kwargs["expected_rules"] = int(expected_rtm_rules)
            return original(*args, **kwargs)

        patched.__wrapped_original__ = original
        arp.load_affine_relational_projector = patched
        for mod in ("constrained_attack.manual_relational_optimizer", "constrained_attack.batched_rtm_dykstra"):
            try:
                m = importlib.import_module(mod)
            except ImportError:
                continue
            if hasattr(m, "load_affine_relational_projector"):
                m.load_affine_relational_projector = patched

    check = lc.ConstraintLoader()
    if Path(check.directory).resolve() != directory.resolve():
        raise RuntimeError(f"ConstraintLoader still points at {check.directory}")
    _ACTIVE = (str(directory), expected_rtm_rules)
    print(f"[catalogs] using {directory}" +
          (f" (expected mined RTM rules: {expected_rtm_rules})" if expected_rtm_rules is not None else ""))
    return directory



def add_arguments(parser):
    parser.add_argument("--catalog-dir", default=None,
                        help="catalog directory for all RePAIR loaders (default: taken from the constraint "
                             "bundle's metadata, else catalogs/ember_v3)")
    parser.add_argument("--expected-rtm-rules", type=int, default=None,
                        help="number of mined RTM rules in --catalog-dir (default: from the bundle metadata)")


def apply(args):
    """Use --catalog-dir, or the catalog directory recorded in --constraint-bundle's metadata."""
    directory, count = getattr(args, "catalog_dir", None), getattr(args, "expected_rtm_rules", None)
    bundle = getattr(args, "constraint_bundle", None)
    if bundle:
        meta = json.loads(str(np.load(bundle)["meta"]))
        b_dir, b_cnt = meta.get("catalog_dir"), meta.get("expected_rtm_rules")
        if directory is None and b_dir:
            directory = b_dir
        if count is None and b_cnt is not None:
            count = b_cnt
        if b_dir and directory and Path(b_dir).resolve() != Path(directory).resolve():
            raise SystemExit(f"bundle {bundle} was built from catalogs {b_dir}, not {directory}")
    if directory is None:
        return None
    return use_catalog_dir(directory, count)




def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('clean','repair'), required=True)
    p.add_argument('--epsilon', type=float, default=25.0)
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--steps-per-epoch', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=96)
    p.add_argument('--pgd-steps', type=int, default=10)
    p.add_argument('--projection-sweeps', type=int, default=150)
    p.add_argument('--projection-chunk-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--val-per-class', type=int, default=10000)
    p.add_argument('--target-fpr', type=float, default=0.001)
    p.add_argument('--scaler', default='assets/models/ember_nn_v3_scaler.pkl')
    p.add_argument('--out', default=None)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--projector', choices=('fast', 'original'), default='fast',
                   help='fast = single-pass FastManualRelationalProjector (same results, one solve per PGD step)')
    p.add_argument('--block-mode', choices=('ordered', 'colored'), default='ordered')
    p.add_argument('--val-split', choices=('own', 'eval_script'), default='own',
                   help='eval_script = same validation partition as eval_model_ps_samples.py, excluded from training')
    p.add_argument('--init-checkpoint', default=None, help='optional starting weights (default: random init)')
    p.add_argument('--resume', default=None,
                   help='continue a crashed run: its --out directory (latest readable epoch_N.pt) or an epoch_N.pt')
    p.add_argument('--lr-schedule', choices=('constant', 'cosine'), default='constant')
    p.add_argument('--constraint-bundle', default=None,
                   help='repair_constraints_v2.npz from build_repair_constraints_v2.py (RePAIR data only)')
    p.add_argument('--bundle-parts', default=','.join(BUNDLE_PARTS),
                   help='comma list of bundle parts to apply: ' + ','.join(BUNDLE_PARTS))
    add_arguments(p)
    args = p.parse_args()
    apply(args)
    if args.batch_size % 3 or args.batch_size < 3:
        p.error('--batch-size must be positive and divisible by 3')
    if args.pgd_steps <= 0 or args.epsilon <= 0:
        p.error('PGD steps and epsilon must be positive')
    if args.steps_per_epoch <= 0 or args.epochs <= 0:
        p.error('Epochs and updates must be positive')

    seed_all(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    out = Path(args.out or f'runs/ember_v3/{args.mode}_eps{args.epsilon:g}_seed{args.seed}')
    out.mkdir(parents=True, exist_ok=True)
    # if (out / 'checkpoint.pt').exists(): 
    #     raise FileExistsError(f'Output checkpoint already exists: {out / "checkpoint.pt"}')

    # Same source loader used in the user's previous PPGD training pipeline.
    shared = prepare_shared_data()
    train_x = shared.X_train
    scaler = joblib.load(args.scaler)
    mean = np.asarray(scaler.mean_, dtype=np.float64)
    scale = np.asarray(scaler.scale_, dtype=np.float64)
    if mean.shape != (2568,) or scale.shape != (2568,) or np.any(scale <= 0):
        raise ValueError('Expected EMBER v3 StandardScaler with 2568 positive scales')
    if args.val_split == 'eval_script':
        # Exact copy of the partition in eval_model_ps_samples.py (SEED=42 there).
        split_rng = np.random.default_rng(42 + 123)
        b_all = split_rng.permutation(np.asarray(shared.train_benign_idx, dtype=np.int64))
        m_all = split_rng.permutation(np.asarray(shared.train_malware_idx, dtype=np.int64))
        n_valid = lambda n: min(max(1, int(round(0.05 * n))), 20_000)
        nb, nm = n_valid(len(b_all)), n_valid(len(m_all))
        val_benign, train_benign = b_all[:nb], b_all[nb:]
        val_malware, train_malware = m_all[:nm], m_all[nm:]
        nv = f'{nb}/{nm} (eval_script split)'
    else:
        benign = rng.permutation(np.asarray(shared.train_benign_idx, dtype=np.int64))
        malware = rng.permutation(np.asarray(shared.train_malware_idx, dtype=np.int64))
        nv = args.val_per_class
        if len(benign) <= nv or len(malware) <= nv:
            raise ValueError('Insufficient clean training data for disjoint validation pools')
        val_benign, train_benign = benign[:nv], benign[nv:]
        val_malware, train_malware = malware[:nv], malware[nv:]
    val_x_b = np.asarray(train_x[np.sort(val_benign)], dtype=np.float32)
    val_x_m = np.asarray(train_x[np.sort(val_malware)], dtype=np.float32)

    # All modes start with EXACTLY the same weights, seed, and data split.
    model = EmberNNTorch(n_features=2568).to(device)
    if args.init_checkpoint:
        ckpt = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
            ckpt = ckpt['model_state_dict']
        model.load_state_dict(ckpt, strict=True)
        print('Initialized from', args.init_checkpoint, flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * args.steps_per_epoch)
                 if args.lr_schedule == 'cosine' else None)
    loss_fn = nn.BCEWithLogitsLoss()
    start_epoch, history = 1, []
    if args.resume:
        ck, ck_path = _load_resume(args.resume, out, device)
        model.load_state_dict(ck['model_state_dict'], strict=True)
        start_epoch = int(ck['epoch']) + 1
        state_file = out / 'resume_state.pt'
        st = torch.load(state_file, map_location=device, weights_only=False) if state_file.exists() else None
        if st is not None and int(st.get('epoch', -1)) == int(ck['epoch']):
            optimizer.load_state_dict(st['optimizer_state_dict'])
            if scheduler is not None and st.get('scheduler_state_dict'):
                scheduler.load_state_dict(st['scheduler_state_dict'])
            rng.bit_generator.state = st['numpy_rng']
            torch.set_rng_state(st['torch_rng'].cpu())
            if torch.cuda.is_available() and st.get('cuda_rng') is not None:
                torch.cuda.set_rng_state_all([s.cpu() for s in st['cuda_rng']])
            how = 'optimizer + RNG state restored exactly'
        else:
            rng = np.random.default_rng([args.seed, start_epoch])
            torch.manual_seed(args.seed + start_epoch)
            if scheduler is not None:
                for _ in range((start_epoch - 1) * args.steps_per_epoch):
                    scheduler.step()
            how = 'weights only (fresh AdamW moments, sampling re-seeded)'
        hist_file = out / 'history.csv'
        if hist_file.exists():
            with hist_file.open() as f:
                for r in csv.DictReader(f):
                    if int(r['epoch']) < start_epoch:
                        history.append({k: (v if k == 'mode' else float(v)) for k, v in r.items()})
        print(f'[resume] {ck_path} -> continuing at epoch {start_epoch}/{args.epochs} | {how} | '
              f'history rows {len(history)}', flush=True)
        if start_epoch > args.epochs:
            raise SystemExit('nothing left to train')
    projector = None
    validator = None
    if args.mode == 'repair':
        if args.projector == 'fast':
            parts = [x for x in args.bundle_parts.split(',') if x]
            native = bundle_kwargs(args.constraint_bundle, parts)
            projector = FastManualRelationalProjector(
                scale, epsilon=args.epsilon, device=str(device),
                sweeps=args.projection_sweeps,
                chunk_size=args.projection_chunk_size,
                block_mode=args.block_mode,
                **native,
            )
            print(f'[RePAIR projector] bundle={args.constraint_bundle} parts={parts if args.constraint_bundle else []} '
                  f'mutable={int(np.sum(projector.mask))} rtm_rules={len(projector.rtm)}', flush=True)
        else:
            projector = ManualRelationalBatchedProjector(
                scale, epsilon=args.epsilon, device=str(device),
                sweeps=args.projection_sweeps,
                chunk_size=args.projection_chunk_size,
            )
        if args.projector == 'fast' and args.constraint_bundle:
            # validator must enforce exactly the bundle's base constraints
            validator = make_validator(projector, scale, args.epsilon, str(device),
                                       chunk_size=args.projection_chunk_size)
        else:
            validator = BatchedRTMProjector.from_project(
                scale, epsilon=args.epsilon, device=str(device), sweeps=1,
                chunk_size=args.projection_chunk_size,
            )

    reference_ok = None
    if validator is not None:
        def reference_ok(rows):
            return validator._validate(rows, rows)[0]

    print('Training mode:', args.mode, 'epsilon:', args.epsilon,
          'device:', device, 'projector:', type(projector).__name__ if projector else 'none', flush=True)
    print('Train benign / malware:', len(train_benign), len(train_malware),
          'validation per class:', nv, flush=True)
    pass  # history set up before (resume aware)
    n_each = args.batch_size // 3
    start_time = time.perf_counter()
    for epoch in range(start_epoch, args.epochs+1):
        epoch_loss, achieved, fallbacks, violations, num_adv = [], [], 0, 0, 0
        step_seconds, unchanged_total = [], 0
        for step in range(1, args.steps_per_epoch+1):
            step_start = time.perf_counter()
            bidx = np.sort(rng.choice(train_benign, size=n_each, replace=True))
            midx = np.sort(choose_valid_malware(train_x, train_malware, n_each, rng, reference_ok))
            xb_raw = np.asarray(train_x[bidx], dtype=np.float64)
            xm_raw = np.asarray(train_x[midx], dtype=np.float64)
            if projector:
                was_training = model.training
                model.eval()
                with torch.enable_grad():
                    xadv, fallback, rejected = gradient_pgd(
                        model, xm_raw, mean, scale,
                        args.epsilon, args.pgd_steps,
                        args.epsilon / args.pgd_steps, device,
                        projector=projector,
                    )

                model.train(was_training)
                xadv = np.asarray(xadv, dtype=np.float64)
                if not np.isfinite(xadv).all():
                    raise RuntimeError('Non-finite projected adversarial vectors')
                l2 = np.linalg.norm((xadv-xm_raw)/scale, axis=1)
                
                                    
                unchanged = np.count_nonzero(l2 <= 1e-8)
                unchanged_total += int(unchanged)
                nonzero = np.count_nonzero(l2 > 1e-8)

                print(
                    f"[generation] "
                    f"nonzero={nonzero}/{len(l2)} "
                    f"unchanged={unchanged}/{len(l2)} "
                    f"mean_l2={np.mean(l2):.4f} "
                    f"median_l2={np.median(l2):.4f} "
                    f"fallback_any={np.count_nonzero(fallback > 0)}/{len(l2)} "
                    f"fallback_events={np.sum(fallback)} "
                    f"manual_rejection_events={np.sum(rejected)}",
                    flush=True,
                )
                
                if np.any(l2 > args.epsilon + max(2e-4, args.epsilon*2e-3)):
                    raise RuntimeError(f'L2 budget violation: maximum observed {l2.max():.6f}')
                # Explicitly certify projected vectors before using them in training.
                cv, *_ = evaluate_constraints(xadv, xm_raw, validator)
                if not np.all(cv):
                    violations += int((~cv).sum())
                    raise RuntimeError(f'Projection yielded {int((~cv).sum())} invalid vectors; refusing to train')
                fallbacks += int(np.sum(fallback > 0))
                achieved.extend(l2.tolist())
                num_adv += len(xadv)
            else:
                # Preserve the 1:2 benign/malware batch ratio of RePAIR-AT:
                # repeat the same malware batch as a clean control.
                xadv = xm_raw.copy()

            xb = (xb_raw-mean)/scale
            xm = (xm_raw-mean)/scale
            xa = (xadv-mean)/scale
            x = torch.as_tensor(np.concatenate((xb,xm,xa)), device=device, dtype=torch.float32)
            y = torch.as_tensor(np.concatenate((np.zeros(n_each),np.ones(2*n_each))), device=device, dtype=torch.float32)
            perm = torch.randperm(len(x), device=device)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[perm]).reshape(-1), y[perm])
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite detector loss')
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            epoch_loss.append(float(loss.detach().cpu()))
            step_seconds.append(time.perf_counter() - step_start)
            if step == 1 or step % 25 == 0 or step == args.steps_per_epoch:
                print(f'[{args.mode}] epoch {epoch}/{args.epochs} step {step}/{args.steps_per_epoch} '
                      f'loss={epoch_loss[-1]:.5f} sec/update={np.mean(step_seconds[-25:]):.2f}', flush=True)

        # Clean-only validation: do not use real attack corpora during training.
        pb = predict_probs(model, val_x_b, mean, scale, device)
        pm = predict_probs(model, val_x_m, mean, scale, device)
        # Highest threshold that gives at most the target FPR; ties may be conservative.
        sorted_b = np.sort(pb)[::-1]
        allowed_fp = int(np.floor(args.target_fpr * len(pb)))
        if allowed_fp >= len(pb):
            raise ValueError('Target FPR must be < 1')
        threshold = float(np.nextafter(sorted_b[allowed_fp], np.float32(np.inf)))
        fpr = float(np.mean(pb >= threshold))
        tpr = float(np.mean(pm >= threshold))
        row = dict(epoch=epoch, mode=args.mode, epsilon=args.epsilon,
                   loss=float(np.mean(epoch_loss)), threshold=threshold,
                   val_fpr=fpr, val_clean_tpr=tpr,
                   mean_achieved_l2=float(np.mean(achieved)) if achieved else 0.0,
                   median_achieved_l2=float(np.median(achieved)) if achieved else 0.0,
                   adversarial_count=num_adv, fallback_sample_count=fallbacks,
                   invalid_count=violations,
                   unchanged_adv_fraction=(unchanged_total / num_adv) if num_adv else float('nan'),
                   seconds_per_update=float(np.mean(step_seconds)),
                   elapsed_seconds=float(time.perf_counter()-start_time))
        history.append(row)
        print('Validation:', json.dumps(row), flush=True)
        _atomic_save({'model_state_dict':model.state_dict(), 'epoch':epoch,
                      'threshold':threshold, 'config':vars(args), 'metrics':row,
                      'scaler_path':str(args.scaler)}, out/f'epoch_{epoch}.pt')
        _atomic_save({'epoch': epoch, 'optimizer_state_dict': optimizer.state_dict(),
                      'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
                      'numpy_rng': rng.bit_generator.state, 'torch_rng': torch.get_rng_state(),
                      'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
                     out/'resume_state.pt')
        with (out/'history.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader(); writer.writerows(history)

    _atomic_save({'model_state_dict':model.state_dict(),
                'threshold':history[-1]['threshold'],
                'config':vars(args),'history':history,
                'scaler_path':str(args.scaler)}, out/'checkpoint.pt')
    (out/'config.json').write_text(json.dumps(vars(args), indent=2))
    print('Saved:', out/'checkpoint.pt', flush=True)

if __name__=='__main__':
    main()
