
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Mapping 
from pathlib import Path
import joblib

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

import settings

from data.v3_shared_data import SharedData
from models.v3_mlp import EmberNNTorch


EVAL_BATCH_SIZE = settings.EVAL_BATCH_SIZE
CHECKPOINT_V3_PATH = settings.CHECKPOINT_V3_PATH
DETECTOR_V3_SCALER_PATH = settings.DETECTOR_V3_SCALER_PATH
DIM_V3 = settings.DIM_V3
THRESHOLD_V3 = settings.THRESHOLD_V3



# ---------------------------------------------------------------------
# Train/evaluate one variant
# ---------------------------------------------------------------------

def evaluate_model(
    model: nn.Module,
    shared: SharedData,
    include_attacks: bool, 
    threshold, 
) -> List[Dict[str, Any]]:
    probs_benign = predict_probs(
        model,
        shared.X_test_benign_scaled,
        shared.device,
        EVAL_BATCH_SIZE,
    )

    probs_clean = predict_probs(
        model,
        shared.X_test_malware_scaled,
        shared.device,
        EVAL_BATCH_SIZE,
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

    if include_attacks:
        for attack_name, pools in shared.attack_eval_pools.items():
            probs_attack_clean = predict_probs(
                model,
                pools["clean_scaled"],
                shared.device,
                EVAL_BATCH_SIZE,
            )

            probs_real_attack = predict_probs(
                model,
                pools["attack_scaled"],
                shared.device,
                EVAL_BATCH_SIZE,
            )

            summaries.extend(
                [
                    summarize(
                        name=f"{attack_name}-matched clean malware",
                        probs=probs_attack_clean,
                        threshold=threshold,
                        positive_label=True,
                    ),
                    summarize(
                        name=f"Real {attack_name} malware",
                        probs=probs_real_attack,
                        threshold=threshold,
                        positive_label=True,
                        clean_probs=probs_attack_clean,
                    ),
                ]
            )

    return summaries





# ---------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------

@torch.no_grad()
def predict_probs(
    model: nn.Module,
    X_scaled: np.ndarray,
    device: torch.device,
    batch_size: int = EVAL_BATCH_SIZE,
) -> np.ndarray:
    model.eval()
    outputs: List[np.ndarray] = []

    for start in range(
        0,
        len(X_scaled),
        batch_size,
    ):
        end = min(
            start + batch_size,
            len(X_scaled),
        )

        batch = torch.from_numpy(
            X_scaled[start:end].astype(
                np.float32,
                copy=False,
            )
        ).to(device)

        probabilities = torch.sigmoid(
            model(batch).view(-1)
        )

        outputs.append(
            probabilities.detach().cpu().numpy()
        )

    return np.concatenate(
        outputs,
        axis=0,
    ).astype(np.float32)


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
    ).astype(np.float32)

    predictions = (
        probabilities >= threshold
    ).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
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
            tp / max(tp + fn, 1)
        ),
        "fnr_evasion_rate": float(
            fn / max(tp + fn, 1)
        ),
        "fpr": float(
            fp / max(fp + tn, 1)
        ),
        "tnr": float(
            tn / max(fp + tn, 1)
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
    probs = np.asarray(probs, dtype=np.float32)
    predicted_malware = probs >= threshold

    out: Dict[str, Any] = {
        "name": name,
        "num_samples": int(len(probs)),
        "threshold": float(threshold),
        "mean_malware_probability": float(np.mean(probs)),
        "median_malware_probability": float(np.median(probs)),
        "p10_malware_probability": float(np.percentile(probs, 10)),
        "p25_malware_probability": float(np.percentile(probs, 25)),
        "p75_malware_probability": float(np.percentile(probs, 75)),
        "p90_malware_probability": float(np.percentile(probs, 90)),
        "num_predicted_malware": int(np.sum(predicted_malware)),
        "num_predicted_benign": int(np.sum(~predicted_malware)),
    }

    if positive_label:
        detection_rate = float(np.mean(predicted_malware))
        out["detection_rate"] = detection_rate
        out["evasion_rate"] = float(1.0 - detection_rate)
        out["num_detected"] = int(np.sum(predicted_malware))
        out["num_evasive"] = int(np.sum(~predicted_malware))

        if clean_probs is not None and clean_probs.shape == probs.shape:
            initially_detected = clean_probs >= threshold
            successful_evasion = initially_detected & (probs < threshold)

            out["additional_evasion_over_clean_points"] = float(np.mean(successful_evasion))
            out["mean_probability_drop_from_clean"] = float(np.mean(clean_probs - probs))
            out["median_probability_drop_from_clean"] = float(np.median(clean_probs - probs))
            out["initially_detected_count"] = int(np.sum(initially_detected))
            out["successful_evasion_count"] = int(np.sum(successful_evasion))
            out["attack_success_rate_on_detected"] = float(
                np.sum(successful_evasion) / max(int(np.sum(initially_detected)), 1)
            )
    else:
        false_positive_rate = float(np.mean(predicted_malware))
        out["false_positive_rate"] = false_positive_rate
        out["true_negative_rate"] = float(1.0 - false_positive_rate)

    return out





def load_mlp_v3_detector(
    checkpoint_path: Path = CHECKPOINT_V3_PATH,
    device: torch.device | str = "cpu",
) -> torch.nn.Module:
    """
    Load the EMBER-v3 neural detector for inference or attack generation.
    """
    checkpoint_path = Path(checkpoint_path)
    device = torch.device(device)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Detector checkpoint not found: {checkpoint_path}"
        )

    model = EmberNNTorch(
        n_features=DIM_V3,
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    state_dict = remove_module_prefix(
        extract_state_dict(checkpoint)
    )

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    return model





def load_sklearn_scaler(
    path: Path = DETECTOR_V3_SCALER_PATH,
):
    """
    Load and validate the StandardScaler used by the detector.
    """
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Detector scaler not found: {path}"
        )

    scaler = joblib.load(path)

    for attribute in ("mean_", "scale_"):
        if not hasattr(scaler, attribute):
            raise TypeError(
                f"Scaler does not provide required attribute "
                f"{attribute!r}."
            )

    if len(scaler.mean_) != DIM_V3:
        raise ValueError(
            f"Scaler mean has {len(scaler.mean_)} features; "
            f"expected {DIM_V3}."
        )

    if len(scaler.scale_) != DIM_V3:
        raise ValueError(
            f"Scaler scale has {len(scaler.scale_)} features; "
            f"expected {DIM_V3}."
        )

    return scaler

def calculate_mlp_success(
    model: torch.nn.Module,
    clean_x: torch.Tensor,
    adversarial_x: torch.Tensor,
    threshold: float = THRESHOLD_V3,
):
    if clean_x.shape[0] != adversarial_x.shape[0]:
        raise ValueError(
            "Clean and adversarial batches must contain the same "
            "number of samples."
        )

    with torch.no_grad():
        clean_output = model(clean_x)
        adversarial_output = model(adversarial_x)

        clean_probabilities = _extract_malware_probabilities(
            clean_output
        )

        adversarial_probabilities = (
            _extract_malware_probabilities(
                adversarial_output
            )
        )

    clean_detected = clean_probabilities >= threshold
    adversarial_evasive = adversarial_probabilities < threshold

    success = clean_detected & adversarial_evasive

    return {
        "clean_probabilities": clean_probabilities,
        "adversarial_probabilities": adversarial_probabilities,
        "clean_detected": clean_detected,
        "adversarial_evasive": adversarial_evasive,
        "success": success,
    }
    


def _extract_malware_probabilities(
    output: torch.Tensor,
) -> torch.Tensor:
    """
    Convert model output to one malware probability per sample.

    Supported shapes:
        (batch,)    -> one binary logit
        (batch, 1)  -> one binary logit
        (batch, 2)  -> [benign_logit, malware_logit]
    """
    if output.ndim == 1:
        return torch.sigmoid(output)

    if output.ndim == 2 and output.shape[1] == 1:
        return torch.sigmoid(output[:, 0])

    if output.ndim == 2 and output.shape[1] == 2:
        return torch.softmax(output, dim=1)[:, 1]

    raise ValueError(
        "Unsupported model output shape: "
        f"{tuple(output.shape)}"
    )
    




def remove_module_prefix(
    state_dict: Mapping[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """
    Remove the prefix added by DataParallel or DistributedDataParallel.
    """
    return {
        key.removeprefix("module."): value
        for key, value in state_dict.items()
    }





# =========================================================
# Model helpers
# =========================================================

def extract_state_dict(
    checkpoint: Any,
) -> Mapping[str, torch.Tensor]:
    """
    Extract a PyTorch state dictionary from common checkpoint formats.
    """
    if not isinstance(checkpoint, dict):
        raise TypeError(
            f"Checkpoint must be a dictionary, got {type(checkpoint)}."
        )

    for key in (
        "model_state_dict",
        "state_dict",
        "model",
        "network",
    ):
        value = checkpoint.get(key)

        if isinstance(value, dict):
            return value

    if checkpoint and all(
        isinstance(value, torch.Tensor)
        for value in checkpoint.values()
    ):
        return checkpoint

    raise ValueError(
        "Could not locate a model state dictionary in the checkpoint."
    )
