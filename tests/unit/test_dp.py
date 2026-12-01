"""Differential privacy engine: noise scale and budget accounting."""

import numpy as np
import pytest

from src.privacy.differential_privacy import DifferentialPrivacyEngine, PrivacyBudgetExceeded

N = 2000


def _noise_variance(epsilon, sensitivity=0.1):
    dp = DifferentialPrivacyEngine(initial_budget_epsilon=epsilon * N + 1)
    samples = [dp.apply_laplace_noise(0.0, sensitivity_delta=sensitivity, epsilon=epsilon)[0] for _ in range(N)]
    return float(np.var(samples))


def test_noise_scales_with_inverse_epsilon():
    np.random.seed(0)
    var_small_eps = _noise_variance(0.5)   # Laplace var = 2 * (0.1/0.5)^2 = 0.08
    var_large_eps = _noise_variance(2.0)   # Laplace var = 2 * (0.1/2.0)^2 = 0.005
    assert var_small_eps == pytest.approx(0.08, rel=0.25)
    assert var_large_eps == pytest.approx(0.005, rel=0.25)
    # Variance scales with 1/eps^2: 4x epsilon -> 16x less variance (loose tolerance).
    assert 10 < var_small_eps / var_large_eps < 25


def test_spending_beyond_budget_is_refused():
    dp = DifferentialPrivacyEngine(initial_budget_epsilon=1.0)
    dp.apply_laplace_noise(0.5, epsilon=0.6)
    with pytest.raises(PrivacyBudgetExceeded):
        dp.apply_laplace_noise(0.5, epsilon=0.6)
    assert dp.remaining_budget == pytest.approx(0.4)


def test_spending_exactly_the_budget_is_allowed():
    dp = DifferentialPrivacyEngine(initial_budget_epsilon=1.0)
    dp.apply_laplace_noise(0.5, epsilon=0.5)
    dp.apply_laplace_noise(0.5, epsilon=0.5)
    assert dp.remaining_budget == pytest.approx(0.0)


def test_reset_budget_restores_it():
    dp = DifferentialPrivacyEngine(initial_budget_epsilon=1.0)
    dp.apply_laplace_noise(0.5, epsilon=1.0)
    dp.reset_budget()
    assert dp.remaining_budget == 1.0
    assert dp.total_queries == 0
    dp.apply_laplace_noise(0.5, epsilon=0.5)  # does not raise


def test_non_positive_epsilon_rejected():
    with pytest.raises(ValueError):
        DifferentialPrivacyEngine().apply_laplace_noise(0.5, epsilon=0.0)
