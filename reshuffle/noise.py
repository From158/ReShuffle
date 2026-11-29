"""Randomized response and bounded-sum noise used by the simulators."""

from __future__ import annotations

import math

import numpy as np

def randomized_response_bit(
    value: int, epsilon: float, rng: np.random.Generator
) -> int:
    if value not in (0, 1):
        raise ValueError("randomized response accepts one bit")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")
    exp_epsilon = math.exp(epsilon)
    probability_one = exp_epsilon / (exp_epsilon + 1.0) if value else 1.0 / (
        exp_epsilon + 1.0
    )
    return int(rng.random() < probability_one)


def debiased_rr_bit(reported_bit: int, epsilon: float) -> float:
    if reported_bit not in (0, 1):
        raise ValueError("reported_bit must be binary")
    parameters = rr_feedback_parameters(epsilon)
    return (
        parameters["support_width"] * reported_bit
        + parameters["support_negative"]
    )


def sample_discrete_laplace_rate(rate: float, rng: np.random.Generator) -> int:
    """Sample the exact centered discrete-Laplace law proportional to exp(-rate|z|).

    The difference of two iid geometric-on-{0,1,...} variables has this law and
    variance ``2 exp(-rate)/(1-exp(-rate))^2``.
    """

    if rate <= 0.0:
        raise ValueError("rate must be positive")
    success_probability = -math.expm1(-rate)
    left = int(rng.geometric(success_probability)) - 1
    right = int(rng.geometric(success_probability)) - 1
    return left - right


def source_corrected_shuffle_sum(
    value_sum: int,
    integer_cap: int,
    eta: float,
    gamma: float,
    rng: np.random.Generator,
) -> tuple[int, int]:
    """Simulate the imported R_NB analyzer law, not its internal dummy messages."""

    if integer_cap < 0:
        raise ValueError("integer_cap must be nonnegative")
    if integer_cap == 0:
        return value_sum, 0
    if eta <= 0.0 or not 0.0 < gamma < 0.5:
        raise ValueError("invalid source-corrected shuffle-sum parameters")
    rate = (1.0 - gamma) * eta / integer_cap
    noise = sample_discrete_laplace_rate(rate, rng)
    return value_sum + noise, noise



def rr_feedback_parameters(epsilon: float) -> dict[str, float]:
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    exp_epsilon = math.exp(epsilon)
    denominator = exp_epsilon - 1.0
    return {
        "support_negative": -1.0 / denominator,
        "support_positive": exp_epsilon / denominator,
        "support_abs_bound": exp_epsilon / denominator,
        "support_width": (exp_epsilon + 1.0) / denominator,
        "variance": exp_epsilon / (denominator * denominator),
    }


def discrete_laplace_variance_rate(rate: float) -> float:
    """Exact variance for pmf proportional to exp(-rate * |k|)."""

    if rate <= 0:
        raise ValueError("rate must be positive")
    ratio = math.exp(-rate)
    return 2.0 * ratio / ((1.0 - ratio) ** 2)


def source_corrected_rnb_variance(
    integer_cap: int, eta: float, gamma: float
) -> float:
    """Ghazi Theorem-2 DLap variance with rate (1-gamma)*eta/cap."""

    if integer_cap < 1:
        raise ValueError("integer_cap must be positive")
    if eta <= 0:
        raise ValueError("eta must be positive")
    if not 0 < gamma < 0.5:
        raise ValueError("gamma must lie in (0, 1/2)")
    rate = (1.0 - gamma) * eta / integer_cap
    return discrete_laplace_variance_rate(rate)


def tmr1c_target_privacy_map(
    epsilon: float, delta: float, a: float, b: float, c: float
) -> dict[str, float]:
    """Fixed-fraction map whose conservative graph deltas sum to delta."""

    if epsilon <= 0 or not 0 < delta < 1:
        raise ValueError("epsilon must be positive and delta must lie in (0, 1)")
    if min(a, b, c) <= 0 or not math.isclose(a + b + c, 1.0):
        raise ValueError("a, b, c must be positive and sum to one")
    epsilon1 = a * epsilon
    eta_k = b * epsilon / 2.0
    eta_d = c * epsilon / 2.0
    delta_k = delta / (4.0 * math.exp(b * epsilon))
    delta_d = delta / (4.0 * math.exp(c * epsilon))
    return {
        "epsilon1": epsilon1,
        "eta_k": eta_k,
        "eta_d": eta_d,
        "delta_k": delta_k,
        "delta_d": delta_d,
        "epsilon_total": epsilon1 + 2.0 * eta_k + 2.0 * eta_d,
        "delta_total": 2.0 * math.exp(2.0 * eta_k) * delta_k
        + 2.0 * math.exp(2.0 * eta_d) * delta_d,
    }
