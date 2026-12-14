# constraint-aware-feature-space-adversarial-robustness

# RePAIR: Constraint-Aware Feature-Space Adversarial Training for Windows Malware Detection

This repository contains the implementation of RePAIR, a four-stage framework for
mining PE feature-space constraints and enforcing them during adversarial
generation and adversarial training.

| Stage | Paper | Code |
|---|---|---|
| I. Constraint mining | Section 4.2, Appendices C–G | `constraint_mining/` |
| II. Constraint validation and representation | Section 4.3 | `constraint_mining/schema.py`, `constraint_mining/evaluator.py` |
| III. Constraint-aware adversarial generation | Section 4.4, Algorithm 2 | `constrained_attack/` |
| IV. Constraint-aware adversarial training | Section 4.5 | `constrained_training/` |

## Setup

TabularBench requires Python 3.10.

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run all commands from the repository root.

## Stage I: Constraint mining

Each constraint family has its own miner. All miners write a catalog in a
common schema (`constraint_mining/schema.py`).

| Family | Paper | Module |
|---|---|---|
| Type | Section 4.2.2, Appendix D | `constraint_mining/constraints/type_constraints.py` |
| Boundary | Section 4.2.2, Appendix D | `constraint_mining/constraints/boundary_constraints.py` |
| Mutability | Section 4.2.3, Appendix E | `constraint_mining/constraints/mutability_constraints.py` |
| Monotonicity | Section 4.2.3, Appendix E | `constraint_mining/constraints/monotonicity_constraints.py` |
| Relational (RTM) | Section 4.2.4, Appendix F | `constraint_mining/constraints/relational_constraints.py`, `constraint_mining/` |
| Plausibility | Section 4.2.5, Appendix G | `constraint_mining/constraints/plausibility_manual_constraints_v{2,3}.py` |

### Input data

Feature matrices are not redistributed. Place them under `data/` as listed in
`configs/mining/ember_v2.json` and `configs/mining/ember_v3.json`:

```
data/ember_v2/
├── feature_names.json                       # ordered EMBER v2 feature names
├── populations/
│   ├── train_benign_features.npy            # SOREL-20M benign sample (float32)
│   ├── train_malware_features.npy           # SOREL-20M malware sample
│   ├── transformed_k1_variants_features.npy # transformed executables
│   └── missing_unsuccessful_features.npy    # nonfunctional variants (excluded from mining)
└── paired_features/
    ├── original_features.npy                # aligned original/transformed pairs
    ├── transformed_features.npy
    └── pair_manifest.csv                    # original_sha256, transformation, variant_sha256
data/ember_v3/                               # same layout; benign and malware are read
                                             # from EMBER2024 X_train.dat / y_train.dat
```

The transformed executables are generated with the gym-malware transformations
(Appendix C). Only variants that parse and execute in the sandbox are included.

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

### Catalog format

Each catalog stores, per constraint, its family, expression, tolerance, scope
(e.g., the transformations a mutability rule applies to) and the evidence it
was accepted on. Relational, boundary, mutability and monotonicity expressions
are stored as TabularBench ASTs in a `.expressions.pkl` sidecar next to the
JSON file. **Only load sidecars you generated yourself**: pickle files can
execute code when loaded.

## Stage III: Constraint-aware adversarial generation

The RePAIR attack alternates a gradient step with an optimization-based
constraint repair that projects the candidate back into the
constraint-feasible region (Section 4.4, Algorithm 2).

| Component | Module |
|---|---|
| Repair / projection, EMBER-v3 | `constrained_attack/fast_manual_projector.py` |
| Repair / projection, EMBER-v2 | `constrained_attack/fast_manual_projector_v2.py`, `constrained_attack/repair_v2_attack.py` |
| Projections per constraint family | `constrained_attack/projections/` |
| Batched Dykstra projection for relational rules | `constrained_attack/batched_rtm_dykstra.py` |
| Hand-written PE rules used during repair | `constrained_attack/manual_relational_optimizer{,_v2}.py` |

### Constraint bundle

The attack reads the mined catalogs through a constraint bundle (`.npz`) that
collects, per feature, the mutability mask, per-feature change caps,
monotonic directions and bounds. Build it from the catalogs with:

```bash
# (bundle builder script: to be added)
```

## Stage IV: Constraint-aware adversarial training

Each training batch holds 1/3 benign samples, 1/3 clean malware and 1/3
RePAIR adversarial malware generated online against the current detector
(Section 4.5). Every adversarial vector is checked against the constraints
before it is used. The decision threshold is calibrated at 0.1% FPR on clean
validation data only.

| Detector | Features | Script |
|---|---|---|
| FFNN-v2 (SOREL-20M PENetwork) | EMBER-v2 | `constrained_training/train_repair_v2.py` |
| MLP-v3 | EMBER-v3 (EMBER2024) | `constrained_training/train_repair_v3.py` |
| Leave-one-family-out ablation (Table 6) | EMBER-v3 | `constrained_training/train_repair_ablation_v3.py` |

The perturbation budget `--epsilon` is an L2 norm measured in the detector's
input space: signed-log space `sign(x) * log1p(|x|)` for FFNN-v2 and
standardized space for MLP-v3.

### Settings used in the paper

```bash
# MLP-v3, epsilon in {10, 25, 50}
python -u -m constrained_training.train_repair_v3 --mode repair --epsilon 10 \
  --epochs 10 --steps-per-epoch 1000 --batch-size 1536 --lr 1e-4 --weight-decay 1e-5 \
  --seed 123 --val-per-class 20000 --val-split eval_script \
  --constraint-bundle bundles/ember_v3.npz --scaler data/ember_v3/ember_nn_v3_scaler.pkl \
  --out runs/ember_v3/repair_eps10

# FFNN-v2, epsilon in {10, 25, 50}
python -u -m constrained_training.train_repair_v2 --mode repair --epsilon 10 \
  --epochs 10 --steps-per-epoch 1000 --batch-size 1536 --lr 1e-4 --weight-decay 1e-5 \
  --seed 123 --constraint-bundle bundles/ember_v2.npz --out runs/ember_v2/repair_eps10

# Ablation: drop one family (type, boundary, mutability, monotonicity, relational, plausibility)
python -u -m constrained_training.train_repair_ablation_v3 --drop-constraint relational \
  --mode repair --epsilon 10 <same arguments as the MLP-v3 run> --out runs/ember_v3/ablation_no_relational
```

`--mode clean` trains the same detector without adversarial examples. Each
run writes `epoch_N.pt`, `checkpoint.pt`, `history.csv` and `config.json`
(the exact arguments) to its `--out` folder.

### Additional input data

```
data/
├── sorel20m/                    # SOREL-20M meta.db and ember_features LMDB
├── ember_v3/ember2024/          # EMBER2024 X_train.dat, y_train.dat, X_test.dat, y_test.dat
├── ember_v3/ember_nn_v3_scaler.pkl   # StandardScaler of the MLP-v3 detector
└── validity_set/{v2,v3}/        # optional: real attack feature vectors (evaluation only)
```

Set `REPAIR_DATA` to use a data folder outside the repository
(`src/settings.py`).

## Data and safety

We do not redistribute malware binaries, including original samples and
adversarially modified variants. The repository contains code, configurations,
constraint catalogs and aggregate results only.
