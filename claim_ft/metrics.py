from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from .io_utils import write_json


def compute_classification_metrics(y_true: List[str], y_pred: List[str], labels: List[str]) -> Dict[str, Any]:
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return {
        "n": len(y_true),
        "labels": labels,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "classification_report": report,
        "confusion_matrix": cm,
    }


def coverage_accuracy_curve(
    y_true: List[str],
    y_pred: List[str],
    confidences: List[float],
    thresholds: Iterable[float] = (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9),
) -> List[Dict[str, float]]:
    arr_t = np.asarray(y_true)
    arr_p = np.asarray(y_pred)
    arr_c = np.asarray(confidences, dtype=float)
    rows: List[Dict[str, float]] = []
    for th in thresholds:
        mask = arr_c >= th
        cov = float(mask.mean()) if len(mask) else 0.0
        acc = float((arr_t[mask] == arr_p[mask]).mean()) if mask.any() else float("nan")
        rows.append({"threshold": float(th), "coverage": cov, "accuracy_on_covered": acc})
    return rows


def save_metrics(metrics: Dict[str, Any], path: str | Path) -> None:
    write_json(metrics, path)
