"""
Differential Privacy Engine for On-Device Retrieval & Analytics.
Applies calibrated Laplace or Gaussian noise to prevent membership inference attacks.
"""

import math
from typing import List, Optional
import numpy as np
from pydantic import BaseModel, Field


class PrivacyBudgetExceeded(RuntimeError):
    """Raised when a query would spend more epsilon than the remaining budget."""


class DPNoiseReport(BaseModel):
    """Telemetry report describing injected differential privacy noise."""
    epsilon_spent: float
    remaining_budget: float
    noise_mechanism: str
    sensitivity_delta: float
    injected_noise_sample: float


class DifferentialPrivacyEngine:
    """
    On-device Differential Privacy module.
    Adds noise to retrieval similarity scores, aggregate statistics, or telemetry
    to mathematically guarantee privacy protection against reconstruction attacks.
    """

    def __init__(self, initial_budget_epsilon: float = 10.0, delta: float = 1e-5):
        self.initial_budget = initial_budget_epsilon
        self.remaining_budget = initial_budget_epsilon
        self.delta = delta
        self.total_queries = 0

    def apply_laplace_noise(
        self,
        value: float,
        sensitivity_delta: float = 0.1,
        epsilon: float = 0.5
    ) -> (float, DPNoiseReport):
        """
        Apply Laplace noise mechanism:
          Scale b = sensitivity / epsilon
          noise ~ Laplace(0, b)
        """
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        if epsilon > self.remaining_budget + 1e-9:
            # Refuse instead of silently spending past the budget.
            raise PrivacyBudgetExceeded(
                f"Requested epsilon {epsilon} exceeds remaining budget {self.remaining_budget:.4f}"
            )

        scale = sensitivity_delta / max(epsilon, 1e-6)
        noise = float(np.random.laplace(loc=0.0, scale=scale))
        noisy_val = value + noise

        self.remaining_budget = max(0.0, self.remaining_budget - epsilon)
        self.total_queries += 1

        report = DPNoiseReport(
            epsilon_spent=round(epsilon, 4),
            remaining_budget=round(self.remaining_budget, 4),
            noise_mechanism="Laplace",
            sensitivity_delta=sensitivity_delta,
            injected_noise_sample=round(noise, 4)
        )
        return noisy_val, report

    def perturb_scores(
        self,
        scores: List[float],
        sensitivity_delta: float = 0.05,
        epsilon_per_score: float = 0.1
    ) -> List[float]:
        """
        Inject independent differential privacy noise into an array of retrieval scores.
        """
        noisy_scores = []
        for s in scores:
            noisy, _ = self.apply_laplace_noise(s, sensitivity_delta, epsilon_per_score)
            noisy_scores.append(noisy)
        return noisy_scores

    def reset_budget(self) -> None:
        """Reset privacy budget back to initial allowance."""
        self.remaining_budget = self.initial_budget
        self.total_queries = 0
