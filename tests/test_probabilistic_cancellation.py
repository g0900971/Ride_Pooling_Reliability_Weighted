"""Unit tests for src.evaluation.probabilistic_cancellation.

Covers the probabilistic cancellation laws and the OOS evaluator used by the
EJOR revision robustness check (experiments/probabilistic_cancellation_eval.py).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.config import SpeedConfig
from src.data_types import Assignment, EpochResult, Rider, ServiceType
from src.speed_distribution import SpeedDistribution
from src.evaluation.probabilistic_cancellation import (
    AssignmentArrays,
    CancellationLaw,
    _sigmoid,
    build_assignment_arrays,
    cancellation_probability,
    compute_insample_metrics,
    default_cancellation_laws,
    evaluate_all_laws,
    evaluate_law_on_arrays,
)


@pytest.fixture
def speed_dist() -> SpeedDistribution:
    cfg = SpeedConfig.default_10pt()
    return SpeedDistribution(cfg.speed_levels, cfg.cdf_values)


# --------------------------------------------------------------------------- #
# Cancellation law probabilities
# --------------------------------------------------------------------------- #

def test_hard_law_is_strict_threshold():
    t = np.array([1.0, 5.0, 9.0])
    tau = np.full(3, 5.0)
    p = cancellation_probability(t, tau, CancellationLaw("hard", "hard"))
    # t == tau is NOT a cancellation (strict >).
    assert np.allclose(p, [0.0, 0.0, 1.0])


@pytest.mark.parametrize("s", [0.5, 1.0, 2.0])
def test_logistic_is_half_at_threshold_and_monotone(s: float):
    t = np.array([1.0, 5.0, 9.0])
    tau = np.full(3, 5.0)
    p = cancellation_probability(t, tau, CancellationLaw("l", "logistic", s))
    assert p[1] == pytest.approx(0.5, abs=1e-12)  # 50% exactly at threshold
    assert p[0] < p[1] < p[2]                      # increasing in pickup time


def test_logistic_converges_to_hard_as_smoothing_vanishes():
    t = np.array([1.0, 5.0, 9.0])
    tau = np.full(3, 5.0)
    p = cancellation_probability(t, tau, CancellationLaw("t", "logistic", 1e-4))
    assert np.allclose(p, [0.0, 0.5, 1.0], atol=1e-6)


def test_sigmoid_is_stable_at_extremes():
    out = _sigmoid(np.array([-1000.0, 0.0, 1000.0]))
    assert np.allclose(out, [0.0, 0.5, 1.0])
    assert np.all(np.isfinite(out))


def test_invalid_law_raises():
    t = np.array([1.0])
    tau = np.array([1.0])
    with pytest.raises(ValueError):
        cancellation_probability(t, tau, CancellationLaw("x", "logistic", 0.0))
    with pytest.raises(ValueError):
        cancellation_probability(t, tau, CancellationLaw("x", "weibull", 1.0))


def test_default_laws_contains_hard_and_all_smoothings():
    laws = default_cancellation_laws((0.5, 1.0, 2.0))
    assert [l.name for l in laws] == ["hard", "logistic_s0.5", "logistic_s1", "logistic_s2"]
    assert laws[0].kind == "hard"


# --------------------------------------------------------------------------- #
# OOS evaluation on arrays
# --------------------------------------------------------------------------- #

def test_hard_law_matches_analytic_on_time_probability(speed_dist):
    """Under the hard law, MC fulfillment == empirical CDF on-time probability."""
    arrays = AssignmentArrays(
        pickup_distance=np.array([1.0]),
        remaining_patience=np.array([5.0]),
        reward=np.array([30.0]),
        is_pooling=np.array([False]),
        total_orders=1,
        total_order_revenue=30.0,
    )
    m = evaluate_law_on_arrays(
        arrays, speed_dist, CancellationLaw("hard", "hard"),
        num_scenarios=40_000, rng=np.random.default_rng(0),
    )
    analytic = speed_dist.phi(1.0, 5.0)
    assert m.fulfillment_rate == pytest.approx(analytic, abs=0.01)
    # Single order: revenue rate equals fulfillment rate.
    assert m.revenue_rate == pytest.approx(m.fulfillment_rate, abs=1e-9)


def test_smoothing_increases_cancellation_relative_to_hard(speed_dist):
    """For a threshold reachable with positive probability, smoothing adds risk."""
    arrays = AssignmentArrays(
        pickup_distance=np.array([1.0]),
        remaining_patience=np.array([5.0]),
        reward=np.array([30.0]),
        is_pooling=np.array([False]),
        total_orders=1,
        total_order_revenue=30.0,
    )
    laws = default_cancellation_laws((0.5, 1.0, 2.0))
    results = evaluate_all_laws(
        arrays, speed_dist, laws, num_scenarios=40_000,
        rng=np.random.default_rng(1),
    )
    cancels = [results[l.name].cancellation_rate for l in laws]
    # Monotone non-decreasing cancellation with larger smoothing.
    assert cancels[0] <= cancels[1] + 1e-3 <= cancels[2] + 1e-3 <= cancels[3] + 1e-3


def test_empty_assignments_yield_zero_metrics(speed_dist):
    arrays = AssignmentArrays(
        pickup_distance=np.array([]),
        remaining_patience=np.array([]),
        reward=np.array([]),
        is_pooling=np.array([], dtype=bool),
        total_orders=10,
        total_order_revenue=100.0,
    )
    m = evaluate_law_on_arrays(
        arrays, speed_dist, CancellationLaw("hard", "hard"),
        num_scenarios=100, rng=np.random.default_rng(2),
    )
    assert m.fulfillment_rate == 0.0
    assert m.cancellation_rate == 0.0
    assert m.total_matched == 0


# --------------------------------------------------------------------------- #
# Rolling-horizon array extraction
# --------------------------------------------------------------------------- #

def _rider(rid: int, arrival: float, patience: float, reward: float) -> Rider:
    return Rider(
        id=rid, arrival_time=arrival, patience=patience,
        origin=(0.0, 0.0), destination=(1.0, 1.0),
        trip_distance=1.0, reward=reward, reward_discounted=reward * 0.85,
    )


def test_build_arrays_uses_per_epoch_match_time():
    riders = {
        1: _rider(1, arrival=0.0, patience=10.0, reward=20.0),
        2: _rider(2, arrival=1.0, patience=8.0, reward=30.0),
        3: _rider(3, arrival=0.0, patience=5.0, reward=25.0),  # never matched
    }
    epochs = [
        EpochResult(
            epoch_index=0, match_time=2.0, solve_time=0.0,
            assignments=[Assignment(1, 100, ServiceType.HAILING, 1.0, 2.0, True)],
        ),
        EpochResult(
            epoch_index=1, match_time=3.0, solve_time=0.0,
            assignments=[Assignment(2, 101, ServiceType.POOLING, 1.5, 3.0, True)],
        ),
    ]
    arrays = build_assignment_arrays(epochs, riders)

    assert arrays.total_orders == 3  # all arrivals counted
    assert arrays.total_order_revenue == pytest.approx(75.0)
    # Remaining patience = patience - (match_time - arrival_time).
    # rider 1: 10 - (2 - 0) = 8 ; rider 2: 8 - (3 - 1) = 6
    assert np.allclose(arrays.remaining_patience, [8.0, 6.0])
    assert np.allclose(arrays.pickup_distance, [1.0, 1.5])
    assert np.allclose(arrays.reward, [20.0, 30.0])
    assert arrays.is_pooling.tolist() == [False, True]


def test_insample_metrics_from_on_time_flags():
    riders = {
        1: _rider(1, arrival=0.0, patience=10.0, reward=20.0),
        2: _rider(2, arrival=1.0, patience=8.0, reward=30.0),
        3: _rider(3, arrival=0.0, patience=5.0, reward=25.0),  # never matched
    }
    epochs = [
        EpochResult(
            epoch_index=0, match_time=2.0, solve_time=0.0,
            assignments=[
                Assignment(1, 100, ServiceType.HAILING, 1.0, 2.0, on_time=True),
                Assignment(2, 101, ServiceType.POOLING, 1.5, 3.0, on_time=False),
            ],
        ),
    ]
    m = compute_insample_metrics(epochs, riders)
    assert m.total_orders == 3
    assert m.total_matched == 2
    # 1 of 2 matched riders on time -> fulfillment 1/3, cancellation 1/2.
    assert m.fulfillment_rate == pytest.approx(1 / 3)
    assert m.cancellation_rate == pytest.approx(0.5)
