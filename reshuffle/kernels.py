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
    discrete_laplace_variance_rate,
    rr_feedback_parameters,
    source_corrected_rnb_variance,
    source_corrected_shuffle_sum,
)

from .privacy import PrivacyBudget
from .profile import GraphProfile, GroupedGraphProfile, PairClass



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


def ccs25_variance_components(
    profile: GraphProfile,
    *,
    epsilon_total: float,
    delta_total: float,
    public_degree: int,
    q: float,
    groups_m: int | None = None,
    grouped_profile: GroupedGraphProfile | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    groups_m = profile.n if groups_m is None else groups_m
    if profile.n and not 1 <= groups_m <= profile.n:
        raise ValueError("groups_m must lie in [1, n]")
    if groups_m < profile.n and grouped_profile is None:
        raise ValueError("grouped_profile is required when groups_m < n")
    if grouped_profile is not None and grouped_profile.graph != profile:
        raise ValueError("grouped_profile does not wrap the supplied graph profile")
    epsilon_adj = epsilon_total / 2.0
    effective_degree = max(1, min(public_degree, max(1, groups_m)))
    epsilon_star = _solve_star_epsilon(
        epsilon_adj, effective_degree, delta_total
    )
    epsilon_star_presampled = math.log1p(math.expm1(epsilon_star) / q)
    rr = rr_feedback_parameters(epsilon_adj)
    sigma_adj2 = rr["variance"]
    noise_variance = discrete_laplace_variance_rate(epsilon_star_presampled)
    private_product = 0.0
    edge_rr = 0.0
    star = 0.0
    for item in profile.pair_classes:
        c_e = item.common_neighbors
        star_variance = (c_e * q * (1.0 - q) + noise_variance) / (q * q)
        private_product += item.count * sigma_adj2 * star_variance
        edge_rr += item.count * sigma_adj2 * c_e * c_e
        star += item.count * item.edge_bit * star_variance
    mechanism_scale = profile.n / groups_m if groups_m else 1.0
    group_sampling = 0.0
    if groups_m < profile.n and grouped_profile is not None and profile.n > 1:
        mean_signal = sum(grouped_profile.group_signals) / profile.n
        population_variance = sum(
            (signal - mean_signal) ** 2 for signal in grouped_profile.group_signals
        ) / (profile.n - 1)
        group_sampling = (
            profile.n**2
            * (1.0 - groups_m / profile.n)
            * population_variance
            / groups_m
            / 9.0
        )
    components = {
        "private_product": mechanism_scale * private_product / 9.0,
        "edge_rr": mechanism_scale * edge_rr / 9.0,
        "star": mechanism_scale * star / 9.0,
        "group_sampling": group_sampling,
    }
    components["total"] = sum(components.values())
    privacy = {
        "epsilon_adj": epsilon_adj,
        "epsilon_star": epsilon_star,
        "epsilon_star_presampled": epsilon_star_presampled,
        "effective_degree": float(effective_degree),
        "groups_m": float(groups_m),
    }
    return components, privacy


def run_ccs25_pf_aggregate(
    profile: GraphProfile,
    *,
    epsilon_total: float,
    delta_total: float,
    public_degree: int,
    q: float,
    seed: int,
    groups_m: int | None = None,
    grouped_profile: GroupedGraphProfile | None = None,
) -> FormalKernelResult:
    """Exact aggregate distribution for frozen CCS25-PF group settings."""

    if epsilon_total <= 0.0 or not 0.0 < delta_total < 1.0:
        raise ValueError("invalid privacy target")
    if not 0.0 < q <= 1.0:
        raise ValueError("q must lie in (0, 1]")
    if public_degree < profile.max_degree:
        raise ValueError("public_degree must upper-bound the graph")
    groups_m = profile.n if groups_m is None else groups_m
    if profile.n and not 1 <= groups_m <= profile.n:
        raise ValueError("groups_m must lie in [1, n]")
    if groups_m < profile.n and grouped_profile is None:
        raise ValueError("grouped_profile is required when groups_m < n")

    rng = np.random.default_rng(seed)
    tracemalloc.start()
    total_start = time.perf_counter()

    stage = time.perf_counter()
    components, privacy = ccs25_variance_components(
        profile,
        epsilon_total=epsilon_total,
        delta_total=delta_total,
        public_degree=public_degree,
        q=q,
        groups_m=groups_m,
        grouped_profile=grouped_profile,
    )
    epsilon_adj = privacy["epsilon_adj"]
    epsilon_star_presampled = privacy["epsilon_star_presampled"]
    rr = rr_feedback_parameters(epsilon_adj)
    encoding_seconds = time.perf_counter() - stage

    stage = time.perf_counter()
    if groups_m == profile.n:
        selected_classes = profile.pair_classes
    else:
        assert grouped_profile is not None
        selected_groups = rng.choice(profile.n, size=groups_m, replace=False)
        selected_counter: dict[tuple[int, int], int] = {}
        for group in selected_groups:
            for item in grouped_profile.group_pair_classes[int(group)]:
                key = (item.edge_bit, item.common_neighbors)
                selected_counter[key] = selected_counter.get(key, 0) + item.count
        selected_classes = tuple(
            PairClass(edge_bit, common_neighbors, count)
            for (edge_bit, common_neighbors), count in sorted(selected_counter.items())
        )
    exp_adj = math.exp(epsilon_adj)
    probability_one = {0: 1.0 / (exp_adj + 1.0), 1: exp_adj / (exp_adj + 1.0)}
    reported_one_counts = [
        int(rng.binomial(item.count, probability_one[item.edge_bit]))
        for item in selected_classes
    ]
    feedback_seconds = time.perf_counter() - stage

    stage = time.perf_counter()
    total = 0.0
    for item, reported_ones in zip(selected_classes, reported_one_counts):
        reported_zeros = item.count - reported_ones
        star_sum_ones = _sum_star_reports(
            reported_ones,
            item.common_neighbors,
            q,
            epsilon_star_presampled,
            rng,
        )
        star_sum_zeros = _sum_star_reports(
            reported_zeros,
            item.common_neighbors,
            q,
            epsilon_star_presampled,
            rng,
        )
        total += (
            rr["support_positive"] * star_sum_ones
            + rr["support_negative"] * star_sum_zeros
        )
    local_seconds = time.perf_counter() - stage

    stage = time.perf_counter()
    estimate = (profile.n / groups_m if groups_m else 1.0) * total / 3.0
    analysis_seconds = time.perf_counter() - stage
    total_seconds = time.perf_counter() - total_start
    _current, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    null_communication: dict[str, int | float | str | None] = {
        "round1_upload_bytes": None,
        "bulletin_bytes": None,
        "mean_user_download_bytes": None,
        "p95_user_download_bytes": None,
        "total_downstream_bytes": None,
        "round2_upload_bytes": None,
        "total_upstream_bytes": None,
        "round1_messages": None,
        "round2_messages": None,
        "total_upstream_messages": None,
        "communication_evidence": "REPORTED_REQUIRED_INTERNAL_TRANSCRIPT_NOT_REPRODUCED",
    }
    return FormalKernelResult(
        method="CCS25-PF",
        evidence_level="PAPER_FAITHFUL_REPRODUCTION",
        estimate=estimate,
        theorem_variance=components["total"],
        variance_components=components,
        timings_seconds={
            "encoding": encoding_seconds,
            "feedback_construction": feedback_seconds,
            "local_wedge_processing": local_seconds,
            "round2_aggregation": 0.0,
            "analysis": analysis_seconds,
            "total": total_seconds,
        },
        communication=null_communication,
        peak_memory_bytes=int(peak_memory),
        kernel_mode=(
            "PAPER_FAITHFUL_EXACT_AGGREGATE_DISTRIBUTION_M_EQUALS_N"
            if groups_m == profile.n
            else "PAPER_FAITHFUL_EXACT_AGGREGATE_DISTRIBUTION_GROUP_SAMPLED"
        ),
    )


def _sum_star_reports(
    pair_count: int,
    common_neighbors: int,
    q: float,
    noise_rate: float,
    rng: np.random.Generator,
) -> float:
    if pair_count == 0:
        return 0.0
    sampled_wedges = int(rng.binomial(pair_count * common_neighbors, q))
    success_probability = -math.expm1(-noise_rate)
    left = int(rng.negative_binomial(pair_count, success_probability))
    right = int(rng.negative_binomial(pair_count, success_probability))
    return (sampled_wedges + left - right) / q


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


def _solve_star_epsilon(epsilon_prime: float, degree: int, delta: float) -> float:
    if degree < 1:
        return epsilon_prime
    coefficient = math.sqrt(4.0 * degree * math.log(2.0 / delta))

    def left(value: float) -> float:
        return coefficient * value + 2.0 * degree * value * math.expm1(value)

    lower, upper = 0.0, epsilon_prime
    for _ in range(100):
        midpoint = (lower + upper) / 2.0
        if left(midpoint) <= epsilon_prime:
            lower = midpoint
        else:
            upper = midpoint
    return lower
