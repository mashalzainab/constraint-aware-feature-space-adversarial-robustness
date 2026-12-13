
from pathlib import Path

BASE_OUT_DIR_PGD_V2 = Path("/home/mzainab/Desktop/constraint_learning/outputs/v2/pgd/")
BASE_OUT_DIR_PGD_V3 = Path("/home/mzainab/Desktop/constraint_learning/outputs/v3/pgd/")
BASE_OUT_DIR_PPGD_V2 = Path("/home/mzainab/Desktop/constraint_learning/outputs/v2/ppgd/")
BASE_OUT_DIR_PPGD_V3 = Path("/home/mzainab/Desktop/constraint_learning/outputs/v3/ppgd/")
BASE_OUT_DIR_TRAIN_PPGD_V2 = Path("/home/mzainab/Desktop/constraint_learning/outputs/v2/ppgd_train") 
BASE_OUT_DIR_TRAIN_PPGD_V3 = Path("/home/mzainab/Desktop/constraint_learning/outputs/v3/ppgd_train") 


DIM_V3 = 2568
DIM_V2 = 2381

THRESHOLD_V3 = 0.996
THRESHOLD_V2 = 0.902346 



PPGD_EPSILON_LIST = [
    10.0,
    12.5,
    15.0, 
    20.0
]


# {0.1,0.5,1.0}


PGD_EPSILON_LIST = [
    0.01,
    0.025,
    0.05, 
    0.075, 
    0.1,
    0.25,
    0.5,
    0.75,
    1.0, 
    # 1.5, 
    # 2.0, 
    # 5.0, 

    
]

# PGD_EPSILON_LIST = [
#     # 1,
#     # 2.5,
#     # 5,
#     # 10
#     # 15
# ]


# PGD_BATCH_SIZE = 8
PGD_BATCH_SIZE = 256
BATCH_SIZE = 1536

SEED = 123
NORM = "L2"



EPOCHS = 20
STEPS_PER_EPOCH = 1000


LR = 1e-4
WEIGHT_DECAY = 1e-5
PPGD_RANDOM_START = False
# PPGD_RANDOM_START = True


PPGD_NUM_STEPS = 10
VALIDATION_FRACTION = 0.05
PPGD_NUM_RESTARTS = 1
PPGD_STEP_FRACTION = (
    1.0
    / PPGD_NUM_STEPS
)
PPGD_PROJECTION_PASSES = 3
EPS_MARGIN = 0.05
ADVERSARIAL_EXAMPLE_RATE = 1.0 / 3.0 
N_EACH = BATCH_SIZE // 3 


TARGET_FPR = 0.001


ALPHA = 0.25

STEPS = 20
RANDOM_START = True


EVAL_MAX_SAMPLES_PER_CLASS = 20000
EVAL_BATCH_SIZE = 2048



COMPILE_RELATIONS = True


TYPE_TOLERANCE = 1e-3
CHANGE_TOLERANCE = 1e-4
RELATION_TOLERANCE = 1e-3
BUDGET_TOLERANCE = 1e-4


# TYPE_TOLERANCE = 1e-6
# CHANGE_TOLERANCE = 1e-6
# RELATION_TOLERANCE = 1e-6
# BUDGET_TOLERANCE = 1e-5




MIN_POSITIVE_SIZE = 1.0
MAX_PE_ENTROPY = 8.0
MIN_DIRECTORY_SIZE = 8.0
PROJECTION_EPS = 1e-8



# --- Shared configuration ---
INIT_START = True
BEST_RESTART = True
VERBOSE = False

N_GEN = 100
N_POP = 203
N_OFFSPRINGS = 100
N_JOBS = 1
N_CLASSES = 2
SAVE_HISTORY = None


# --- CAPGD config ---
LOSS = "ce"            # "ce" or "dlr"
EOT_ITER = 1
RHO = 0.75
ADAPTIVE_EPS = True



CHECKPOINT_V3_PATH = Path(
    "/home/mzainab/Desktop/constraint_learning/assets/models/ember_nn_v3.pt"
)

# CHECKPOINT_V2_PATH = Path(
#     "/home/mzainab/Desktop/aml_baseline/assets/pre-trained-models/ffnn/ffnn_sorel/seed3/epoch_10.pt"
# )

CHECKPOINT_V2_PATH = Path(
    "/home/mzainab/Desktop/constraint_learning/outputs/models/train_sorel_output/vanilla_sorel_label_only/vanilla_sorel_best.pt"
)


# CHECKPOINT_PATH =  Path("/home/mzainab/Desktop/constraint_learning/outputs/models/train_thrember_output/vanilla_embernn_detector/ember_nn_vanilla.pt")



DETECTOR_V3_SCALER_PATH = Path(
    "/home/mzainab/Desktop/constraint_learning/assets/models/"
    "ember_nn_v3_scaler.pkl"
)


SCHEMA_V3_PATH = Path(
    "/home/mzainab/Desktop/constraint_learning/constrained_gan/outputs/constraints/problem_space_gamma_padding/ember2024_feature_domain_schema_gamma_padding_problem_space.json"
)


# SCHEMA_V3_PATH = Path(
#     "/home/mzainab/Desktop/constraint_learning/constrained_gan/outputs/constraints/all_train/v3/ember_v3_feature_domain_schema.json"
# )


SCHEMA_V2_PATH = Path(
    "/home/mzainab/Desktop/constraint_learning/constrained_gan/outputs/constraints/all_train/v2/problem_space/gamma_padding/ember_v2_feature_domain_schema_gamma_padding_problem_space.json"
)

# SCHEMA_V2_PATH = Path(
# "/home/mzainab/Desktop/constraint_learning/constrained_gan/outputs/constraints/all_train/v2/problem_space/mab_malware/ember_v2_feature_domain_schema_mab_malware_problem_space.json"
# ) 



FEATURES_V2_PATH = Path(
    "/media/mzainab/Extreme SSD1/constraint_learning_dataset/"
    "validity_set/features_v2/unpacked_exe_features.npy"
)

FEATURES_V3_PATH = Path(
    "/media/mzainab/Extreme SSD1/constraint_learning_dataset/"
    "validity_set/features/unpacked_exe_features.npy"
)





    
    
TAGS = ["adware", "flooder", "ransomware", "dropper", "spyware", "packed", "crypto_miner", "file_infector", "installer", "worm", "downloader"]
###################################################################################################################################################
# for v2 

# USE_MALWARE = True
# USE_COUNTS = True
# USE_TAGS = True 
# N_TAGS = len(TAGS)

USE_MALWARE = True
USE_COUNTS = False 
USE_TAGS = False 
N_TAGS = None 



# SOREL V2 DATASET PATHS 

SOREL_DB_PATH = Path("/home/mzainab/Desktop/aml_baseline/datasets/SoReL20M")

SOREL_META_DB_PATH = (
    SOREL_DB_PATH
    / "meta.db"
)

SOREL_EMBER_FEATURES_PATH = (
    SOREL_DB_PATH
    / "ember_features"
)


# Official SOREL temporal split boundaries.
SOREL_TRAIN_VALIDATION_SPLIT = 1543542570.0
SOREL_VALIDATION_TEST_SPLIT = 1547279640.0


# Cache only SHA256 keys + malware labels.
#
# We intentionally DO NOT cache the 2381-dimensional feature matrix.
INDEX_CACHE_DIR = (
    SOREL_DB_PATH
    / "ppgd_index_cache"
)


# =========================================================
# Real problem-space attack evaluation sets
# =========================================================

PAIR_ROOT = Path(
    "/media/mzainab/Extreme SSD1/constraint_learning_dataset/validity_set/FOR_FINDING_EPSILON"
)

REAL_ATTACK_NAMES = (
    "mab_malware",
    "gamma_padding",
    "gamma_shift_evasion",
    "minimal",
)


# EMBER 2024 DATASET PATHS 

V3_EMBER_TRAIN_X = "/home/mzainab/Desktop/aml_baseline/datasets/ember/ember2024/train/X_train.dat"
V3_EMBER_TRAIN_Y = "/home/mzainab/Desktop/aml_baseline/datasets/ember/ember2024/train/y_train.dat"

V3_EMBER_TEST_X = "/home/mzainab/Desktop/aml_baseline/datasets/ember/ember2024/test/X_test.dat"
V3_EMBER_TEST_Y = "/home/mzainab/Desktop/aml_baseline/datasets/ember/ember2024/test/y_test.dat"


