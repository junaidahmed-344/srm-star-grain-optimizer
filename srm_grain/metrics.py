"""Thrust-profile neutrality metric."""
import numpy as np


def neutrality_sigma(Ab, op_fraction: float = 0.8) -> float:
    """Normalised standard deviation of the burning area.

    Only the first ``op_fraction`` of the burnback is used, so the sliver
    tail-off does not dominate the metric. ``sigma = std(Ab / mean(Ab))``;
    ``0`` is a perfectly neutral (constant-thrust) grain.
    """
    Ab = np.asarray(Ab, dtype=float)
    k = max(2, int(round(op_fraction * Ab.size)))
    a = Ab[:k]
    m = a.mean()
    if m <= 0:
        return float("inf")
    return float(np.std(a / m))
