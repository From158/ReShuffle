"""Privacy-budget allocation for the experiment simulators."""

from __future__ import annotations

from dataclasses import dataclass

from .noise import tmr1c_target_privacy_map


@dataclass(frozen=True, slots=True)
class PrivacyBudget:
    """Budget split used by the full and sampled feedback estimators.

    The default ``a=b=c=1/3``
    is a deterministic legal split; ``gamma_k`` and ``gamma_d`` are the
    source-level slack parameters of the imported bounded-sum primitive.
    """

    epsilon_total: float = 3.0
    delta_total: float = 1e-6
    a: float = 1.0 / 3.0
    b: float = 1.0 / 3.0
    c: float = 1.0 / 3.0
    gamma_k: float = 0.25
    gamma_d: float = 0.25

    def __post_init__(self) -> None:
        mapped = tmr1c_target_privacy_map(
            self.epsilon_total,
            self.delta_total,
            self.a,
            self.b,
            self.c,
        )
        if mapped["epsilon1"] > 1.0:
            raise ValueError("frozen small-privacy theorem requires epsilon1 <= 1")
        if mapped["eta_k"] > 1.0 or mapped["eta_d"] > 1.0:
            raise ValueError("frozen small-privacy theorem requires eta_k, eta_d <= 1")
        if not 0.0 < self.gamma_k < 0.5 or not 0.0 < self.gamma_d < 0.5:
            raise ValueError("gamma_k and gamma_d must lie in (0, 1/2)")

    @property
    def mapped(self) -> dict[str, float]:
        return tmr1c_target_privacy_map(
            self.epsilon_total,
            self.delta_total,
            self.a,
            self.b,
            self.c,
        )

    @property
    def epsilon1(self) -> float:
        return self.mapped["epsilon1"]

    @property
    def eta_k(self) -> float:
        return self.mapped["eta_k"]

    @property
    def eta_d(self) -> float:
        return self.mapped["eta_d"]
