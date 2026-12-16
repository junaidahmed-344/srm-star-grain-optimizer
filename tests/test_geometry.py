import numpy as np

from srm_grain.dataset import BOUNDS, sample_designs
from srm_grain.geometry import StarGrain, burnback
from srm_grain.metrics import neutrality_sigma


def test_reference_design_is_feasible_and_positive():
    w, Ab, ok = burnback([0.5, 1.5, 1.5, 8, 40, 0.8])
    assert ok
    assert np.all(np.diff(w) > 0)
    assert np.all(Ab[:-1] > 0)


def test_no_gaps_at_phase_boundaries():
    g = StarGrain.from_vector([0.5, 1.5, 1.5, 8, 40, 0.8])
    for wb in (g.r2, g.e_star, g.e1):
        assert g.perimeter(wb) > 0


def test_sampled_designs_respect_bounds():
    X = sample_designs(200, np.random.default_rng(1))
    for j, (lo, hi) in enumerate(BOUNDS):
        assert X[:, j].min() >= lo and X[:, j].max() <= hi
    assert np.allclose(X[:, 3], np.round(X[:, 3]))


def test_sigma_zero_for_constant_area():
    assert neutrality_sigma(np.full(100, 3.0)) == 0.0
