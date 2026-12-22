"""Evaluation utilities: per-class precision/recall, confusion matrix, and modality comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix


@dataclass
class EvalReport:
    accuracy: float
    per_class: dict[str, dict[str, float]]
    confusion_matrix: list[list[int]]
    labels: list[str]
    mean_latency_ms: float


def compute_metrics(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
    latencies_ms: list[float] | None = None,
) -> EvalReport:
    """Compute per-class precision/recall/F1, confusion matrix, and mean latency."""
    report: dict[str, Any] = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    per_class = {
        lbl: {
            "precision": float(report[lbl]["precision"]),
            "recall": float(report[lbl]["recall"]),
            "f1": float(report[lbl]["f1-score"]),
            "support": int(report[lbl]["support"]),
        }
        for lbl in labels
        if lbl in report
    }
    acc = float(report.get("accuracy", 0.0))
    mean_lat = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    return EvalReport(
        accuracy=acc,
        per_class=per_class,
        confusion_matrix=cm,
        labels=labels,
        mean_latency_ms=mean_lat,
    )
