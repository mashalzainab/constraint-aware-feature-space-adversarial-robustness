# constraint-aware-feature-space-adversarial-robustness

This repository contains the implementation of RePAIR, a four-stage framework for
mining PE feature-space constraints and enforcing them during adversarial
generation and adversarial training.

| Stage | Code |
|---|---|
| I. Constraint mining | `constraint_mining/` |
| II. Constraint validation and representation | `constraint_mining` |
| III. Constraint-aware adversarial generation | `constrained_attack/` |
| IV. Constraint-aware adversarial training | `constrained_training/` |

## Setup

TabularBench requires Python 3.10.

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run all commands from the repository root.

### Input data

Feature matrices are not redistributed. Place them under `data/` as listed in
`configs/mining/ember_v2.json` and `configs/mining/ember_v3.json`:

### Running

```bash
scripts/mine_constraints.sh ember_v2
scripts/mine_constraints.sh ember_v3
```

This builds the population manifest (discovery/validation/test = 60/20/20)
and runs all six miners. Catalogs are written to `catalogs/<feature set>/`,
one `<family>_constraints.json` per family. To run selected families only:

```bash
python -m constraint_mining.pipeline --config configs/mining/ember_v2.json \
  --manifest data/ember_v2/population_manifest.csv --out catalogs/ember_v2 \
  --feature-version 2 --stages type boundary
```


## Constraint-aware adversarial generation

The RePAIR attack alternates a gradient step with an optimization-based
constraint repair that projects the candidate back into the
constraint-feasible region.


### Constraint bundle

The attack reads the mined catalogs through a constraint bundle (`.npz`) that
collects, per feature, the mutability mask, monotonic directions and bounds. 

## Constraint-aware adversarial training

Each training batch holds 1/3 benign samples, 1/3 clean malware and 1/3
RePAIR adversarial malware generated online against the current detector. Every adversarial vector is checked against the constraints
before it is used. The decision threshold is calibrated at 0.1% FPR on clean
validation data only. 

| Detector | Features | Script |
|---|---|---|
| FFNN-v2 (SOREL-20M PENetwork) | EMBER-v2 | `constrained_training/train_repair_v2.py` |
| MLP-v3 | EMBER-v3 (EMBER2024) | `constrained_training/train_repair_v3.py` |
| Leave-one-family-out ablation | EMBER-v3 | `constrained_training/train_repair_ablation_v3.py` |

The perturbation budget `--epsilon` is an L2 norm measured in the detector's
input space: signed-log space `sign(x) * log1p(|x|)` for FFNN-v2 and
standardized space for MLP-v3.

### Settings used in the paper

```bash
# MLP-v3, epsilon in {10, 25, 50}
python -u -m constrained_training.train_repair_v3 --mode repair --epsilon 10 \
  --epochs 100 --steps-per-epoch 1000 --batch-size 1536 --lr 1e-4 --weight-decay 1e-5 \
  --seed 123 --val-per-class 20000 --val-split eval_script \
  --constraint-bundle bundles/ember_v3.npz --scaler data/ember_v3/ember_nn_v3_scaler.pkl \
  --out runs/ember_v3/repair_eps10
```

```bash
# FFNN-v2, epsilon in {10, 25, 50}
python -u -m constrained_training.train_repair_v2 --mode repair --epsilon 10 \
  --epochs 100 --steps-per-epoch 1000 --batch-size 1536 --lr 1e-4 --weight-decay 1e-5 \
  --seed 123 --constraint-bundle bundles/ember_v2.npz --out runs/ember_v2/repair_eps10
```
