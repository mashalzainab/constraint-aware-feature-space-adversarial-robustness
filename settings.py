

"""Shared settings and data locations.

All data paths are relative to one data root, which defaults to ``data/`` in
the repository and can be changed with the REPAIR_DATA environment variable:

    export REPAIR_DATA=/path/to/data
"""
from __future__ import annotations

import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("REPAIR_DATA", "data"))

DIM_V2 = 2381          # EMBER feature version 2 (SOREL-20M)
DIM_V3 = 2568          # EMBER feature version 3 (EMBER2024)
SEED = 123

EVAL_MAX_SAMPLES_PER_CLASS = 20_000
EVAL_BATCH_SIZE = 2048

# SOREL-20M: meta.db and the ember_features LMDB (EMBER-v2 features).
SOREL_DB_PATH = DATA_ROOT / "sorel20m"

# EMBER2024 (EMBER-v3 features) as released by the dataset authors.
EMBER2024_DIR = DATA_ROOT / "ember_v3" / "ember2024"
EMBER_TRAIN_X = EMBER2024_DIR / "X_train.dat"
EMBER_TRAIN_Y = EMBER2024_DIR / "y_train.dat"
EMBER_TEST_X = EMBER2024_DIR / "X_test.dat"
EMBER_TEST_Y = EMBER2024_DIR / "y_test.dat"

# StandardScaler of the MLP-v3 detector (fitted on the EMBER2024 training set).
DETECTOR_V3_SCALER_PATH = DATA_ROOT / "ember_v3" / "ember_nn_v3_scaler.pkl"


THRESHOLD_V3 = 0.99
THRESHOLD_V2 = 0.99

