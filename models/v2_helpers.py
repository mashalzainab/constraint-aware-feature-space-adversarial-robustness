from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix,roc_auc_score

import settings

from models.v2_ffnn import PENetwork
from models.v2_scaler import TorchSignedLogScaler
from data.v2_sorel_data_loader import SharedData



DIM_V2 = int(settings.DIM_V2)
EVAL_BATCH_SIZE = int(settings.EVAL_BATCH_SIZE)
USE_MALWARE = settings.USE_MALWARE
USE_COUNTS = settings.USE_COUNTS 
USE_TAGS = settings.USE_TAGS 
N_TAGS = settings.N_TAGS 
THRESHOLD_V2 = settings.THRESHOLD_V2

# ---------------------------------------------------------------------
# Evaluate one model
# ---------------------------------------------------------------------

def evaluate_model(
    model: nn.Module,
    shared: SharedData,
    include_attacks: bool,
    threshold: float,
    scaler: Optional[TorchSignedLogScaler] = None,
) -> List[Dict[str, Any]]:
    """
    Evaluate the SOREL PENetwork on:

        1. SOREL test benign samples
        2. SOREL test clean malware samples
        3. matched clean malware for each real attack
        4. corresponding real problem-space attacked malware

    All feature sources supplied here are RAW EMBER-v2 features.

    predict_probs() applies the signed-log transformation exactly once
    before passing features to PENetwork.
    """

    if scaler is None:
        scaler = TorchSignedLogScaler()

    # =========================================================
    # SOREL test benign
    # =========================================================

    probs_benign = predict_probs(
        model=model,
        X_raw=shared.X_test,
        device=shared.device,
        batch_size=EVAL_BATCH_SIZE,
        scaler=scaler,
        indices=shared.test_benign_idx,
    )

    # =========================================================
    # SOREL test clean malware
    # =========================================================

    probs_clean = predict_probs(
        model=model,
        X_raw=shared.X_test,
        device=shared.device,
        batch_size=EVAL_BATCH_SIZE,
        scaler=scaler,
        indices=shared.test_malware_idx,
    )

    summaries = [
        summarize(
            name="EMBER test benign",
            probs=probs_benign,
            threshold=threshold,
            positive_label=False,
        ),

        summarize(
            name="EMBER test clean malware",
            probs=probs_clean,
            threshold=threshold,
            positive_label=True,
        ),
    ]

    # =========================================================
    # Real problem-space attacks
    # =========================================================

    if include_attacks:

        for attack_name, pools in (
            shared.attack_eval_pools.items()
        ):

            if "clean_raw" not in pools:
                raise KeyError(
                    f"{attack_name}: attack evaluation pool "
                    "does not contain 'clean_raw'."
                )

            if "attack_raw" not in pools:
                raise KeyError(
                    f"{attack_name}: attack evaluation pool "
                    "does not contain 'attack_raw'."
                )

            clean_raw = pools[
                "clean_raw"
            ]

            attack_raw = pools[
                "attack_raw"
            ]

            if len(clean_raw) != len(attack_raw):
                raise ValueError(
                    f"{attack_name}: matched clean and attack "
                    f"row counts differ: "
                    f"{len(clean_raw)} vs {len(attack_raw)}."
                )

            # -------------------------------------------------
            # Matched clean malware
            # -------------------------------------------------

            probs_attack_clean = predict_probs(
                model=model,
                X_raw=clean_raw,
                device=shared.device,
                batch_size=EVAL_BATCH_SIZE,
                scaler=scaler,
            )

            # -------------------------------------------------
            # Corresponding problem-space attack
            # -------------------------------------------------

            probs_real_attack = predict_probs(
                model=model,
                X_raw=attack_raw,
                device=shared.device,
                batch_size=EVAL_BATCH_SIZE,
                scaler=scaler,
            )

            summaries.extend(
                [
                    summarize(
                        name=(
                            f"{attack_name}-matched "
                            f"clean malware"
                        ),
                        probs=probs_attack_clean,
                        threshold=threshold,
                        positive_label=True,
                    ),

                    summarize(
                        name=(
                            f"Real {attack_name} malware"
                        ),
                        probs=probs_real_attack,
                        threshold=threshold,
                        positive_label=True,
                        clean_probs=probs_attack_clean,
                    ),
                ]
            )

    return summaries


# ---------------------------------------------------------------------
# Prediction helper
# ---------------------------------------------------------------------

@torch.no_grad()
def predict_probs(
    model: nn.Module,
    X_raw,
    device: torch.device,
    batch_size: int = EVAL_BATCH_SIZE,
    scaler: Optional[TorchSignedLogScaler] = None,
    indices: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Predict malware probabilities from RAW EMBER-v2 features.

    Parameters
    ----------
    model:
        SOREL PENetwork.

    X_raw:
        Raw EMBER-v2 feature source.

        May be:
            - np.ndarray
            - np.memmap
            - SorelRawFeatureStore

    device:
        Torch device.

    batch_size:
        Inference batch size.

    scaler:
        Signed-log scaler. If None, a TorchSignedLogScaler is created.

    indices:
        Optional row indices into X_raw.

        This is useful for the lazy SOREL feature store because it avoids
        materializing the full test matrix.

    Returns
    -------
    np.ndarray
        Malware probabilities with shape (N,).
    """

    if scaler is None:
        scaler = TorchSignedLogScaler()

    if batch_size <= 0:
        raise ValueError(
            "batch_size must be greater than zero."
        )

    model.eval()

    # =========================================================
    # Determine evaluated sample count
    # =========================================================

    if indices is None:

        num_samples = len(
            X_raw
        )

    else:

        indices = np.asarray(
            indices,
            dtype=np.int64,
        ).reshape(-1)

        num_samples = len(
            indices
        )

    if num_samples == 0:
        return np.empty(
            0,
            dtype=np.float32,
        )

    outputs: List[np.ndarray] = []

    # =========================================================
    # Batched inference
    # =========================================================

    for start in range(
        0,
        num_samples,
        batch_size,
    ):

        end = min(
            start + batch_size,
            num_samples,
        )

        # -----------------------------------------------------
        # Read raw feature batch
        # -----------------------------------------------------

        if indices is None:

            batch_raw_np = np.asarray(
                X_raw[
                    start:end
                ],
                dtype=np.float32,
            )

        else:

            batch_indices = indices[
                start:end
            ]

            batch_raw_np = np.asarray(
                X_raw[
                    batch_indices
                ],
                dtype=np.float32,
            )

        # -----------------------------------------------------
        # Validate feature shape
        # -----------------------------------------------------

        if batch_raw_np.ndim == 1:
            batch_raw_np = (
                batch_raw_np.reshape(
                    1,
                    -1,
                )
            )

        if batch_raw_np.ndim != 2:
            raise ValueError(
                "Expected a 2D raw feature batch, "
                f"received shape {batch_raw_np.shape}."
            )

        if batch_raw_np.shape[1] != DIM_V2:
            raise ValueError(
                f"Expected {DIM_V2} EMBER-v2 features, "
                f"received shape {batch_raw_np.shape}."
            )

        if not np.isfinite(
            batch_raw_np
        ).all():
            raise ValueError(
                "Raw evaluation batch contains "
                "non-finite feature values."
            )

        # -----------------------------------------------------
        # NumPy raw -> Torch raw
        # -----------------------------------------------------

        batch_raw = torch.from_numpy(
            batch_raw_np
        ).to(
            device=device,
            dtype=torch.float32,
            non_blocking=True,
        )

        # -----------------------------------------------------
        # Raw -> SOREL signed-log model space
        # -----------------------------------------------------

        batch_scaled = scaler.transform(
            batch_raw
        )

        if not torch.isfinite(
            batch_scaled
        ).all():
            raise RuntimeError(
                "Signed-log transformed evaluation "
                "batch contains non-finite values."
            )

        # -----------------------------------------------------
        # PENetwork inference
        # -----------------------------------------------------

        model_outputs = model(
            batch_scaled
        )

        if not isinstance(
            model_outputs,
            dict,
        ):
            raise TypeError(
                "PENetwork is expected to return "
                "a dictionary of outputs."
            )

        if "malware" not in model_outputs:
            raise KeyError(
                "PENetwork output does not contain "
                "the 'malware' head."
            )

        malware_logits = (
            model_outputs[
                "malware"
            ]
            .reshape(-1)
        )

        # -----------------------------------------------------
        # Logit -> malware probability
        # -----------------------------------------------------

        probabilities = torch.sigmoid(
            malware_logits
        )

        if not torch.isfinite(
            probabilities
        ).all():
            raise RuntimeError(
                "Model produced non-finite "
                "malware probabilities."
            )

        outputs.append(
            probabilities
            .cpu()
            .numpy()
        )

    # =========================================================
    # Concatenate
    # =========================================================

    probabilities = np.concatenate(
        outputs,
        axis=0,
    ).astype(
        np.float32,
        copy=False,
    )

    if probabilities.shape != (
        num_samples,
    ):
        raise RuntimeError(
            "Prediction count mismatch: "
            f"expected {num_samples}, "
            f"received {probabilities.shape}."
        )

    return probabilities


# ---------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------

def binary_metrics_from_eval(
    benign_probs: np.ndarray,
    malware_probs: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:

    y_true = np.concatenate(
        [
            np.zeros(
                len(benign_probs),
                dtype=np.int64,
            ),

            np.ones(
                len(malware_probs),
                dtype=np.int64,
            ),
        ]
    )

    probabilities = np.concatenate(
        [
            benign_probs,
            malware_probs,
        ]
    ).astype(
        np.float32
    )

    predictions = (
        probabilities
        >= threshold
    ).astype(
        np.int64
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[
            0,
            1,
        ],
    ).ravel()

    return {
        "auc": float(
            roc_auc_score(
                y_true,
                probabilities,
            )
        ),

        "accuracy": float(
            accuracy_score(
                y_true,
                predictions,
            )
        ),

        "tpr_detection_rate": float(
            tp
            / max(
                tp + fn,
                1,
            )
        ),

        "fnr_evasion_rate": float(
            fn
            / max(
                tp + fn,
                1,
            )
        ),

        "fpr": float(
            fp
            / max(
                fp + tn,
                1,
            )
        ),

        "tnr": float(
            tn
            / max(
                fp + tn,
                1,
            )
        ),

        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def summarize(
    name: str,
    probs: np.ndarray,
    threshold: float,
    positive_label: bool,
    clean_probs: Optional[np.ndarray] = None,
) -> Dict[str, Any]:

    probs = np.asarray(
        probs,
        dtype=np.float32,
    )

    predicted_malware = (
        probs
        >= threshold
    )

    out: Dict[str, Any] = {
        "name": name,

        "num_samples": int(
            len(probs)
        ),

        "threshold": float(
            threshold
        ),

        "mean_malware_probability": float(
            np.mean(
                probs
            )
        ),

        "median_malware_probability": float(
            np.median(
                probs
            )
        ),

        "p10_malware_probability": float(
            np.percentile(
                probs,
                10,
            )
        ),

        "p25_malware_probability": float(
            np.percentile(
                probs,
                25,
            )
        ),

        "p75_malware_probability": float(
            np.percentile(
                probs,
                75,
            )
        ),

        "p90_malware_probability": float(
            np.percentile(
                probs,
                90,
            )
        ),

        "num_predicted_malware": int(
            np.sum(
                predicted_malware
            )
        ),

        "num_predicted_benign": int(
            np.sum(
                ~predicted_malware
            )
        ),
    }

    # =========================================================
    # Malware
    # =========================================================

    if positive_label:

        detection_rate = float(
            np.mean(
                predicted_malware
            )
        )

        out[
            "detection_rate"
        ] = detection_rate

        out[
            "evasion_rate"
        ] = float(
            1.0
            - detection_rate
        )

        out[
            "num_detected"
        ] = int(
            np.sum(
                predicted_malware
            )
        )

        out[
            "num_evasive"
        ] = int(
            np.sum(
                ~predicted_malware
            )
        )

        # -----------------------------------------------------
        # Matched problem-space attack analysis
        # -----------------------------------------------------

        if clean_probs is not None:

            clean_probs = np.asarray(
                clean_probs,
                dtype=np.float32,
            )

            if clean_probs.shape != probs.shape:
                raise ValueError(
                    f"{name}: clean probability shape "
                    f"{clean_probs.shape} does not match "
                    f"attack probability shape "
                    f"{probs.shape}."
                )

            initially_detected = (
                clean_probs
                >= threshold
            )

            successful_evasion = (
                initially_detected
                & (
                    probs
                    < threshold
                )
            )

            out[
                "additional_evasion_over_clean_points"
            ] = float(
                np.mean(
                    successful_evasion
                )
            )

            probability_drop = (
                clean_probs
                - probs
            )

            out[
                "mean_probability_drop_from_clean"
            ] = float(
                np.mean(
                    probability_drop
                )
            )

            out[
                "median_probability_drop_from_clean"
            ] = float(
                np.median(
                    probability_drop
                )
            )

            out[
                "initially_detected_count"
            ] = int(
                np.sum(
                    initially_detected
                )
            )

            out[
                "successful_evasion_count"
            ] = int(
                np.sum(
                    successful_evasion
                )
            )

            out[
                "attack_success_rate_on_detected"
            ] = float(
                np.sum(
                    successful_evasion
                )
                / max(
                    int(
                        np.sum(
                            initially_detected
                        )
                    ),
                    1,
                )
            )

    # =========================================================
    # Benign
    # =========================================================

    else:

        false_positive_rate = float(
            np.mean(
                predicted_malware
            )
        )

        out[
            "false_positive_rate"
        ] = false_positive_rate

        out[
            "true_negative_rate"
        ] = float(
            1.0
            - false_positive_rate
        )

    return out






def load_sorel_v2_detector(
    checkpoint_path,
    device,
) -> nn.Module:

    model = PENetwork(
        use_malware=USE_MALWARE,
        use_counts=USE_COUNTS,
        use_tags=USE_TAGS,
        n_tags=N_TAGS,
        feature_dimension=DIM_V2,
    ).to(
        device
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    # Support either a direct state_dict or a wrapped checkpoint.
    if isinstance(checkpoint, dict):

        if "model_state_dict" in checkpoint:
            state_dict = checkpoint[
                "model_state_dict"
            ]

        elif "state_dict" in checkpoint:
            state_dict = checkpoint[
                "state_dict"
            ]

        else:
            state_dict = checkpoint

    else:
        state_dict = checkpoint

    model.load_state_dict(
        state_dict
    )

    model.eval()

    return model




@torch.no_grad()
def calculate_sorel_success(
    model: nn.Module,
    clean_x: torch.Tensor,
    adversarial_x: torch.Tensor,
    threshold: float = THRESHOLD_V2,
):

    model.eval()

    clean_logits = model(
        clean_x
    )

    adversarial_logits = model(
        adversarial_x
    )

    clean_probs = torch.sigmoid(
        clean_logits[:, 1]
    )

    adversarial_probs = torch.sigmoid(
        adversarial_logits[:, 1]
    )

    clean_detected = (
        clean_probs >= threshold
    )

    adversarial_evasive = (
        adversarial_probs < threshold
    )

    success = (
        clean_detected
        & adversarial_evasive
    )

    return {
        "clean_probs": clean_probs,
        "adversarial_probs": adversarial_probs,
        "clean_detected": clean_detected,
        "adversarial_evasive": adversarial_evasive,
        "success": success,
    }
    
    
    
    
