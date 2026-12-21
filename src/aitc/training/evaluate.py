"""Evaluation on the held-out test set, with a majority-class baseline."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion. Shows how shaky a score on few test rows is."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def evaluate(model: Pipeline, test: pd.DataFrame, target: str, y_train: pd.Series,
             thresholds: tuple[float, ...]) -> dict[str, Any]:
    """Metrics on the test set. `baseline_*` is what always guessing the biggest training class scores."""
    y_true = test[target].to_numpy()
    probs = model.predict_proba(test["text"])
    classes = list(model.classes_)
    pred = np.array(classes)[probs.argmax(axis=1)]
    conf = probs.max(axis=1)
    prec, rec, f1, support = precision_recall_fscore_support(
        y_true, pred, labels=classes, average=None, zero_division=0)
    majority = y_train.value_counts().idxmax()
    base_pred = np.full(len(y_true), majority)
    correct = int((pred == y_true).sum())
    low, high = wilson_interval(correct, len(y_true))
    return {
        "n_test": len(y_true),
        "accuracy": float(accuracy_score(y_true, pred)),
        "accuracy_ci95": [low, high],
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, pred, average="weighted", zero_division=0)),
        "baseline_majority_class": str(majority),
        "baseline_accuracy": float(accuracy_score(y_true, base_pred)),
        "baseline_macro_f1": float(f1_score(y_true, base_pred, average="macro", zero_division=0)),
        "per_class": [{"class": str(c), "precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
                      for c, p, r, f, s in zip(classes, prec, rec, f1, support)],
        "confusion_matrix": {"labels": [str(c) for c in classes],
                             "matrix": confusion_matrix(y_true, pred, labels=classes).tolist()},
        "mean_confidence": float(conf.mean()),
        "at_confidence": [{"threshold": t, "coverage": float((conf >= t).mean()),
                           "accuracy": float((pred[conf >= t] == y_true[conf >= t]).mean()) if (conf >= t).any() else None}
                          for t in thresholds],
    }
