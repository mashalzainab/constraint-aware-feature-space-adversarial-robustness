from sklearn.metrics import roc_curve, roc_auc_score
import numpy as np
import torch 
import torch.nn as nn
from typing import Tuple 



def threshold_at_target_fpr_roc(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    target_fpr: float = 0.001,
) -> dict:
    """
    Select threshold from ROC curve at fixed FPR.

    Uses the largest threshold point with FPR <= target_fpr.
    This is conservative: actual validation FPR should not exceed target_fpr.
    """

    y_true = np.asarray(y_true).astype(int).reshape(-1)
    y_scores = np.asarray(y_scores, dtype=np.float64).reshape(-1)

    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    auc = roc_auc_score(y_true, y_scores)

    valid = np.where(fpr <= target_fpr)[0]

    if len(valid) == 0:
        idx = 0
    else:
        # Among ROC points satisfying FPR <= target_fpr,
        # choose the one with highest TPR.
        idx = valid[np.argmax(tpr[valid])]

    threshold = float(thresholds[idx])

    y_pred = y_scores >= threshold

    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    actual_fpr = fp / max(fp + tn, 1)
    actual_tpr = tp / max(tp + fn, 1)

    return {
        "target_fpr": float(target_fpr),
        "threshold": threshold,
        "roc_fpr": float(fpr[idx]),
        "roc_tpr": float(tpr[idx]),
        "actual_fpr": float(actual_fpr),
        "actual_tpr": float(actual_tpr),
        "auc": float(auc),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }
    
    
    
def calibrate_threshold(
    probs, 
    TARGET_FPR, 
) -> Tuple[float, float]:

    threshold = float(
        np.quantile(
            probs,
            1.0 - TARGET_FPR,
            method="higher",
        )
    )

    achieved_fpr = float(
        np.mean(
            probs >= threshold
        )
    )

    return threshold, achieved_fpr