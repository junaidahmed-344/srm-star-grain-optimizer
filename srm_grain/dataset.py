"""Random design sampling and labelling for the SVM screen."""
from __future__ import annotations

import numpy as np

from .geometry import burnback
from .metrics import neutrality_sigma

PARAM_NAMES = ["wf", "r1", "r2", "N", "eta_deg", "epsilon"]
BOUNDS = [
    (0.40, 0.60),   # wf
    (1.0, 2.0),     # r1 [mm]
    (1.0, 2.0),     # r2 [mm]
    (6, 12),        # N  (integer)
    (20.0, 60.0),   # eta [deg]
    (0.60, 0.95),   # epsilon
]
INT_GENES = {3}


def sample_designs(n: int, rng: np.random.Generator) -> np.ndarray:
    """Uniform random designs inside ``BOUNDS`` (N drawn as an integer)."""
    X = np.empty((n, len(BOUNDS)))
    for j, (lo, hi) in enumerate(BOUNDS):
        if j in INT_GENES:
            X[:, j] = rng.integers(int(lo), int(hi) + 1, size=n)
        else:
            X[:, j] = rng.uniform(lo, hi, size=n)
    return X


def generate_dataset(n: int = 1000, sigma_threshold: float = 0.08,
                     op_fraction: float = 0.8, seed: int = 0):
    """Sample designs, run the burnback and label them.

    Label 1 = "near-neutral" (sigma < threshold), 0 = otherwise.
    Returns ``X, y, sigma``.
    """
    rng = np.random.default_rng(seed)
    X = sample_designs(n, rng)
    sigma = np.empty(n)
    for i, x in enumerate(X):
        _, Ab, ok = burnback(x)
        sigma[i] = neutrality_sigma(Ab, op_fraction) if ok else np.inf
    y = (sigma < sigma_threshold).astype(int)
    return X, y, sigma
