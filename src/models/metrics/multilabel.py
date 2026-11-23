"""Multi-label classification metrics shared by the two probe entry points.

Kept in its own module (sklearn + numpy only, no torch/lightning/hydra) so both
``models/metrics/LP_SSL.py`` (the in-training probe) and ``LP_eval.py`` (the
standalone sweep) can import it without pulling either one into the other.
"""

from typing import Optional

import numpy as np
from sklearn.metrics import average_precision_score

__all__ = ["multilabel_average_precision"]


def multilabel_average_precision(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> Optional[float]:
    """Macro-averaged average precision (mAP) for multi-label targets.

    This is the standard headline metric for BigEarthNet: one average-precision
    value per class, averaged over classes.

    ``y_score`` must be **continuous scores** (sigmoid probabilities, decision
    values, neighbour vote fractions), NOT thresholded 0/1 predictions. AP is the
    area under the precision-recall curve, so it is computed by sweeping the
    threshold; feeding it hard predictions collapses that curve to a single
    operating point and silently reports a different, much lower quantity.

    Classes with no positive in ``y_true`` are skipped rather than counted as
    zero: average precision is undefined without a positive (sklearn returns NaN
    and warns), and with a capped eval subset some of BigEarthNet's 19 classes
    can legitimately be absent. Returns ``None`` if no class has a positive.

    Args:
        y_true: ``(N, K)`` multi-hot ground truth.
        y_score: ``(N, K)`` continuous scores.

    Returns:
        Macro mAP over the classes that have at least one positive, or ``None``.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true.ndim != 2 or y_score.shape != y_true.shape:
        raise ValueError(
            f"multilabel_average_precision expects matching (N, K) arrays; got "
            f"y_true={y_true.shape}, y_score={y_score.shape}."
        )

    valid = y_true.sum(axis=0) > 0
    if not valid.any():
        return None

    aps = [
        float(average_precision_score(y_true[:, k], y_score[:, k]))
        for k in np.flatnonzero(valid)
    ]
    aps = [a for a in aps if np.isfinite(a)]
    return float(np.mean(aps)) if aps else None
