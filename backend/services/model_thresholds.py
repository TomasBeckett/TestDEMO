from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.metrics import precision_recall_curve


def select_f1_threshold(y_true: Iterable[int], scores: Iterable[float]) -> float:
    """Choose the score threshold with the best F1 on a validation split."""
    labels = np.asarray(list(y_true), dtype=int)
    values = np.asarray(list(scores), dtype=float)
    if labels.size == 0 or labels.size != values.size:
        raise ValueError("Label dan skor validasi harus berukuran sama dan tidak kosong.")
    if np.unique(labels).size != 2:
        raise ValueError("Data validasi harus memiliki kelas NORMAL dan SUSPICIOUS.")
    if not np.isfinite(values).all():
        raise ValueError("Skor validasi harus berupa angka finite.")

    precision, recall, thresholds = precision_recall_curve(labels, values)
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1],
        precision[:-1] + recall[:-1],
        out=np.zeros_like(thresholds),
        where=(precision[:-1] + recall[:-1]) > 0,
    )
    best = np.flatnonzero(f1 == f1.max())[-1]
    return float(thresholds[best])
