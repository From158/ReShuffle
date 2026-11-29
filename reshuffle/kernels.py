"""Aggregate-equivalent kernels for formal statistical experiments.

These kernels preserve the exact analyzer distribution while replacing dense
coordinate materialization with binomial/negative-binomial sufficient
statistics.  They measure the statistical simulator, not a network service.
"""

from __future__ import annotations

import math
import time
import tracemalloc
from dataclasses import dataclass
from math import comb

import numpy as np

from .noise import (
    rr_feedback_parameters,
    source_corrected_rnb_variance,
    source_corrected_shuffle_sum,
)

from .privacy import PrivacyBudget
from .profile import GraphProfile



@dataclass(frozen=True, slots=True)
class FormalKernelResult:
    method: str
    evidence_level: str
    estimate: float
    theorem_variance: float
    variance_components: dict[str, float]
    timings_seconds: dict[str, float]
    communication: dict[str, int | float | str | None]
    peak_memory_bytes: int
    kernel_mode: str


def ours_variance_components(
    profile: GraphProfile,
    budget: PrivacyBudget,
    public_degree: int,
    *,
    rho: float,
    tau: float,
) -> dict[str, float]:
    if public_degree < profile.max_degree:
        raise ValueError("public_degree must upper-bound the processed graph")
    if not 0.0 < rho <= 1.0 or not 0.0 < tau <= 1.0:
        raise ValueError("rho and tau must lie in (0, 1]")
    rr = rr_feedback_parameters(budget.epsilon1)
    sigma2 = rr["variance"]
    feedback = 0.0
    thinning = 0.0
    for item in profile.pair_classes:
        if item.common_neighbors == 0:
            continue
        c_e = item.common_neighbors
        feedback += item.count * c_e**2 * (
            sigma2 / rho + (1.0 - rho) * item.edge_bit / rho
        )
        thinning += item.count * c_e * (1.0 - tau) * (
            sigma2 + item.edge_bit
        ) / (rho * tau)

    cap = comb(public_degree, 2) if public_degree >= 2 else 0
    aggregate_k = 0.0
    aggregate_d = 0.0
    if cap:
        aggregate_k = (
            rr["support_width"] ** 2
            * source_corrected_rnb_variance(
                cap, budget.eta_k, budget.gamma_k
            )
            / (rho * rho * tau * tau)
        )
        aggregate_d = (
            (-rr["support_negative"]) ** 2
            * source_corrected_rnb_variance(
                cap, budget.eta_d, budget.gamma_d
            )
            / (rho * rho * tau * tau)
        )
    components = {
        "feedback_coordinate": feedback / 9.0,
        "user_thinning": thinning / 9.0,
        "aggregate_k": aggregate_k / 9.0,
        "aggregate_d": aggregate_d / 9.0,
    }
    components["total"] = sum(components.values())
    return components


def run_ours_aggregate(
    profile: GraphProfile,
    budget: PrivacyBudget,
    *,
    method: str,
    public_degree: int,
    rho: float,
    tau: float,
    seed: int,
) -> FormalKernelResult:
    if method not in {"T-MR1c", "T-MR2a", "T-MR2b"}:
        raise ValueError("unknown proposed-method label")
    if method == "T-MR1c" and (rho != 1.0 or tau != 1.0):
        raise ValueError("T-MR1c requires rho=tau=1")
    if method == "T-MR2a" and tau != 1.0:
        raise ValueError("T-MR2a requires tau=1")
    if not 0.0 < rho <= 1.0 or not 0.0 < tau <= 1.0:
        raise ValueError("rho and tau must lie in (0, 1]")
    if public_degree < profile.max_degree:
        raise ValueError("public_degree must upper-bound the graph")

    rng = np.random.default_rng(seed)
    tracemalloc.start()
    total_start = time.perf_counter()

    stage = time.perf_counter()
    selected_counts = [
        item.count if rho == 1.0 else int(rng.binomial(item.count, rho))
        for item in profile.pair_classes
    ]
    selected_total = sum(selected_counts)
    encoding_seconds = time.perf_counter() - stage

    stage = time.perf_counter()
    rr = rr_feedback_parameters(budget.epsilon1)
    probability_one = {
        0: 1.0 / (math.exp(budget.epsilon1) + 1.0),
        1: math.exp(budget.epsilon1) / (math.exp(budget.epsilon1) + 1.0),
    }
    reported_one_counts = [
        int(rng.binomial(selected, probability_one[item.edge_bit]))
        for item, selected in zip(profile.pair_classes, selected_counts)
    ]
    feedback_seconds = time.perf_counter() - stage

    stage = time.perf_counter()
    exact_k = 0
    exact_d = 0
    for item, selected, reported_ones in zip(
        profile.pair_classes, selected_counts, reported_one_counts
    ):
        trials_one = reported_ones * item.common_neighbors
        trials_zero = (selected - reported_ones) * item.common_neighbors
        if tau == 1.0:
            delivered_one = trials_one
            delivered_zero = trials_zero
        else:
            delivered_one = int(rng.binomial(trials_one, tau))
            delivered_zero = int(rng.binomial(trials_zero, tau))
        exact_k += delivered_one
        exact_d += delivered_one + delivered_zero
    local_wedge_seconds = time.perf_counter() - stage

    stage = time.perf_counter()
    cap = comb(public_degree, 2) if public_degree >= 2 else 0
    aggregate_k, _noise_k = source_corrected_shuffle_sum(
        exact_k, cap, budget.eta_k, budget.gamma_k, rng
    )
    aggregate_d, _noise_d = source_corrected_shuffle_sum(
        exact_d, cap, budget.eta_d, budget.gamma_d, rng
    )
    round2_seconds = time.perf_counter() - stage

    stage = time.perf_counter()
    estimate = (
        rr["support_width"] * aggregate_k
        + rr["support_negative"] * aggregate_d
    ) / (3.0 * rho * tau)
    variance_components = ours_variance_components(
        profile, budget, public_degree, rho=rho, tau=tau
    )
    communication = _ours_communication(
        profile, public_degree, selected_total, tau, rng
    )
    analysis_seconds = time.perf_counter() - stage
    total_seconds = time.perf_counter() - total_start
    _current, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return FormalKernelResult(
        method=method,
        evidence_level="OUR_RUN",
        estimate=estimate,
        theorem_variance=variance_components["total"],
        variance_components=variance_components,
        timings_seconds={
            "encoding": encoding_seconds,
            "feedback_construction": feedback_seconds,
            "local_wedge_processing": local_wedge_seconds,
            "round2_aggregation": round2_seconds,
            "analysis": analysis_seconds,
            "total": total_seconds,
        },
        communication=communication,
        peak_memory_bytes=int(peak_memory),
        kernel_mode="EXACT_ANALYZER_DISTRIBUTION_LAZY_COORDINATES",
    )


def _ours_communication(
    profile: GraphProfile,
    public_degree: int,
    selected_total: int,
    tau: float,
    rng: np.random.Generator,
) -> dict[str, int | float | str | None]:
    pair_bits = max(1, math.ceil(math.log2(max(1, profile.total_pairs))))
    coordinate_bits = pair_bits + 1
    round1_bits = selected_total * coordinate_bits
    bulletin_bytes = math.ceil(round1_bits / 8)
    if tau == 1.0:
        delivery_counts = np.full(profile.n, selected_total, dtype=np.int64)
    else:
        delivery_counts = rng.binomial(selected_total, tau, size=profile.n)
    delivery_bytes = (delivery_counts * coordinate_bits + 7) // 8
    cap = comb(public_degree, 2) if public_degree >= 2 else 0
    report_bits = max(1, math.ceil(math.log2(cap + 1)))
    round2_messages = 2 * profile.n
    round2_bits = round2_messages * report_bits
    total_upstream_bits = round1_bits + round2_bits
    return {
        "round1_upload_bytes": bulletin_bytes,
        "bulletin_bytes": bulletin_bytes,
        "mean_user_download_bytes": float(delivery_bytes.mean()) if profile.n else 0.0,
        "p95_user_download_bytes": float(
            np.percentile(delivery_bytes, 95, method="higher")
        ) if profile.n else 0.0,
        "total_downstream_bytes": int(delivery_bytes.sum()),
        "round2_upload_bytes": math.ceil(round2_bits / 8),
        "total_upstream_bytes": math.ceil(total_upstream_bits / 8),
        "round1_messages": selected_total,
        "round2_messages": round2_messages,
        "total_upstream_messages": selected_total + round2_messages,
        "communication_evidence": (
            "OUR_MEASURED_LOGICAL_PACKED_BITS; TMR2B_DELIVERY_METRICS_USE_EXACT_MARGINAL_SIMULATION"
            if tau < 1.0
            else "OUR_MEASURED_LOGICAL_PACKED_BITS"
        ),
    }
