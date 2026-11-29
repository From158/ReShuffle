from __future__ import annotations

import math

import numpy as np
import pytest

from reshuffle.noise import (
    debiased_rr_bit,
    randomized_response_bit,
    sample_discrete_laplace_rate,
)
from reshuffle.noise import discrete_laplace_variance_rate, rr_feedback_parameters


@pytest.mark.parametrize("truth", [0, 1])
def test_t4_empirical_rr_debiased_mean_matches_truth(truth):
    epsilon = 1.0
    rng = np.random.default_rng(20260825 + truth)
    values = np.asarray(
        [
            debiased_rr_bit(randomized_response_bit(truth, epsilon, rng), epsilon)
            for _ in range(500)
        ]
    )
    standard_error = math.sqrt(rr_feedback_parameters(epsilon)["variance"] / 500)
    assert abs(float(values.mean()) - truth) <= 4.0 * standard_error + 0.02


def test_t5_empirical_rr_variance_matches_closed_form():
    epsilon = 1.0
    rng = np.random.default_rng(20260827)
    values = np.asarray(
        [
            debiased_rr_bit(randomized_response_bit(1, epsilon, rng), epsilon)
            for _ in range(500)
        ]
    )
    expected = math.exp(epsilon) / math.expm1(epsilon) ** 2
    assert float(values.var(ddof=1)) == pytest.approx(expected, rel=0.20)


def test_t6_round2_centered_noise_mean_is_approximately_zero():
    rate = 0.8
    rng = np.random.default_rng(20260828)
    values = np.asarray(
        [sample_discrete_laplace_rate(rate, rng) for _ in range(500)],
        dtype=float,
    )
    standard_error = math.sqrt(discrete_laplace_variance_rate(rate) / 500)
    assert abs(float(values.mean())) <= 4.0 * standard_error + 0.05


def test_t7_empirical_ht_mean_matches_analytical_expectation():
    epsilon = 1.0
    rho = 0.5
    rng = np.random.default_rng(20260829)
    values = []
    for _ in range(500):
        included = rng.random() < rho
        if included:
            report = randomized_response_bit(1, epsilon, rng)
            values.append(debiased_rr_bit(report, epsilon) / rho)
        else:
            values.append(0.0)
    sigma2 = rr_feedback_parameters(epsilon)["variance"]
    variance = sigma2 / rho + (1.0 - rho) / rho
    standard_error = math.sqrt(variance / 500)
    assert abs(float(np.mean(values)) - 1.0) <= 4.0 * standard_error + 0.02
