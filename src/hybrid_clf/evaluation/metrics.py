"""Classification metrics. Abstentions (pred=None) count as errors, never dropped."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

NONE_LABEL = "<none>"


def compute_metrics(y_true: Sequence[str], y_pred: Sequence[str | None],
                    labels: Sequence[str]) -> dict:
    """Accuracy, per-class and macro/weighted P/R/F1, coverage, confusion matrix.

    Macro/weighted averages cover only labels present in `y_true` (a label with
    no test samples would otherwise force a spurious 0). The confusion matrix
    has rows = true labels, columns = labels + "<none>" (abstained)."""
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ValueError("y_true and y_pred must be non-empty and equal length")
    labels = list(labels)
    yp = [p if p is not None else NONE_LABEL for p in y_pred]
    present = [l for l in labels if l in set(y_true)]

    pc = precision_recall_fscore_support(y_true, yp, labels=labels, zero_division=0)
    per_class = {l: {"precision": float(pc[0][i]), "recall": float(pc[1][i]),
                     "f1": float(pc[2][i]), "support": int(pc[3][i])}
                 for i, l in enumerate(labels)}

    def avg(kind: str) -> dict:
        p, r, f, _ = precision_recall_fscore_support(
            y_true, yp, labels=present, average=kind, zero_division=0)
        return {"precision": float(p), "recall": float(r), "f1": float(f)}

    cols = labels + [NONE_LABEL]
    cm = confusion_matrix(y_true, yp, labels=cols)[: len(labels)]
    return {
        "n": len(y_true),
        "accuracy": float(accuracy_score(y_true, yp)),
        "coverage": float(np.mean([p is not None for p in y_pred])),
        "macro": avg("macro"),
        "weighted": avg("weighted"),
        "per_class": per_class,
        "confusion": {"rows_true": labels, "cols_pred": cols, "matrix": cm.tolist()},
    }
