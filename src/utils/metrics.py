"""Evaluation metrics and Student's t-distribution 95% confidence intervals."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score


# Exact two-tailed 95% Student's t critical values (alpha=0.05 -> t_{0.975, df})
_T_CRIT_95: Dict[int, float] = {
    1: 12.7062,
    2: 4.3027,
    3: 3.1824,
    4: 2.7764,
    5: 2.5706,
    6: 2.4469,
    7: 2.3646,
    8: 2.3060,
    9: 2.2622,
    10: 2.2281,
}


def compute_classification_and_inspection_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    glimpses: Sequence[int],
    defect_hits: Sequence[int],
    first_glimpse_hits: Optional[Sequence[int]] = None,
    total_patches: int = 32,
) -> Dict[str, float]:
    """Compute classification, cost, and inspection hit metrics over an evaluation split."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    gl = np.asarray(glimpses, dtype=np.float64)
    dh = np.asarray(defect_hits, dtype=np.float64)
    fg = (
        np.asarray(first_glimpse_hits, dtype=np.float64)
        if first_glimpse_hits is not None
        else np.zeros_like(dh)
    )

    tp = int(np.sum((yt == 1) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))

    macro_f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
    defect_recall = float(recall_score(yt, yp, pos_label=1, zero_division=0))
    precision = float(precision_score(yt, yp, pos_label=1, zero_division=0))
    balanced_acc = float(balanced_accuracy_score(yt, yp))
    accuracy = float(np.mean(yt == yp))

    fnr = float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    def_mask = yt == 1
    norm_mask = yt == 0

    defect_hit_rate = float(np.mean(dh[def_mask])) if np.any(def_mask) else 0.0
    first_glimpse_hit_rate = float(np.mean(fg[def_mask])) if np.any(def_mask) else 0.0

    avg_glimpses = float(np.mean(gl))
    avg_glimpses_good = float(np.mean(gl[norm_mask])) if np.any(norm_mask) else 0.0
    avg_glimpses_defect = float(np.mean(gl[def_mask])) if np.any(def_mask) else 0.0
    glimpse_ratio_pct = float((avg_glimpses / float(total_patches)) * 100.0)

    return {
        "macro_f1": macro_f1,
        "defect_recall": defect_recall,
        "fnr": fnr,
        "fpr": fpr,
        "precision": precision,
        "balanced_accuracy": balanced_acc,
        "accuracy": accuracy,
        "defect_hit_rate": defect_hit_rate,
        "first_glimpse_hit_rate": first_glimpse_hit_rate,
        "avg_glimpses": avg_glimpses,
        "avg_glimpses_good": avg_glimpses_good,
        "avg_glimpses_defect": avg_glimpses_defect,
        "glimpse_ratio_pct": glimpse_ratio_pct,
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }


def compute_student_t_ci(values: Sequence[float]) -> Dict[str, float]:
    """Compute mean, std, and Student's t 95% CI half-width across multiple seeds."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci95": 0.0, "n": 0.0}
    mean = float(np.mean(arr))
    if n == 1:
        return {"mean": mean, "std": 0.0, "ci95": 0.0, "n": 1.0}
    std = float(np.std(arr, ddof=1))
    df = n - 1
    if df in _T_CRIT_95:
        t_crit = _T_CRIT_95[df]
    else:
        try:
            from scipy import stats

            t_crit = float(stats.t.ppf(0.975, df=df))
        except ImportError:
            t_crit = 1.96
    ci95 = float(t_crit * std / np.sqrt(float(n)))
    return {"mean": mean, "std": std, "ci95": ci95, "n": float(n)}
