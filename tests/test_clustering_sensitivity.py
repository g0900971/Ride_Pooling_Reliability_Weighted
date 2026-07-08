"""Unit tests for the pure helpers in ``experiments.clustering_sensitivity``.

Only the stateless, solver-free functions are covered here -- the MIP-driven
sub-study runners are exercised end-to-end by the experiment itself.
"""

from __future__ import annotations

import numpy as np

from src.data_types import (
    Assignment,
    ClusterResult,
    Rider,
    ServiceType,
)
from experiments.clustering_sensitivity import (
    compute_realized_revenue,
    decompose_cross_cluster,
    equal_split_beta,
    mean_std,
    override_vehicles,
)


# ---------------------------------------------------------------------------
# equal_split_beta
# ---------------------------------------------------------------------------

def test_equal_split_even_division() -> None:
    """Drivers split evenly when divisible by the number of non-empty clusters."""
    beta = equal_split_beta([10, 10, 10, 10], 20)
    assert beta == [5, 5, 5, 5]
    assert sum(beta) == 20


def test_equal_split_remainder_to_earliest() -> None:
    """A remainder is handed to the earliest non-empty clusters, total preserved."""
    beta = equal_split_beta([3, 3, 3], 7)
    assert sum(beta) == 7
    assert beta == [3, 2, 2]


def test_equal_split_skips_empty_clusters() -> None:
    """Empty clusters receive zero drivers; the rest share the fleet."""
    beta = equal_split_beta([5, 0, 5], 8)
    assert beta[1] == 0
    assert sum(beta) == 8
    assert beta == [4, 0, 4]


def test_equal_split_zero_drivers() -> None:
    """No drivers yields an all-zero allocation."""
    assert equal_split_beta([4, 4], 0) == [0, 0]


# ---------------------------------------------------------------------------
# override_vehicles
# ---------------------------------------------------------------------------

def test_override_vehicles_preserves_partition() -> None:
    """Only the vehicle allocation changes; the partition is untouched."""
    cr = ClusterResult(
        num_clusters=2,
        cluster_labels=np.array([0, 1]),
        cluster_members=[[1], [2]],
        vehicles_per_cluster=[1, 1],
        indicator_matrix={(1, 0): 1, (2, 1): 1, (1, 1): 0, (2, 0): 0},
    )
    new_cr = override_vehicles(cr, [2, 0])
    assert new_cr.vehicles_per_cluster == [2, 0]
    assert new_cr.cluster_members == cr.cluster_members
    assert new_cr.indicator_matrix == cr.indicator_matrix
    # original is unchanged
    assert cr.vehicles_per_cluster == [1, 1]


# ---------------------------------------------------------------------------
# compute_realized_revenue
# ---------------------------------------------------------------------------

def _rider(rid: int, reward: float, discounted: float) -> Rider:
    return Rider(
        id=rid, arrival_time=0.0, patience=5.0, origin=(0.0, 0.0),
        destination=(1.0, 1.0), trip_distance=1.0, reward=reward,
        reward_discounted=discounted,
    )


def _assign(rid: int, service: ServiceType, on_time: bool) -> Assignment:
    return Assignment(
        rider_id=rid, driver_id=1, service_type=service, pickup_distance=0.1,
        pickup_time=0.1, on_time=on_time,
    )


def test_realized_revenue_discount_and_ontime() -> None:
    """Hailing pays full fare, pooling pays discount, late trips pay nothing."""
    riders = {
        1: _rider(1, 40.0, 34.0),
        2: _rider(2, 30.0, 25.5),
        3: _rider(3, 50.0, 42.5),
    }
    assignments = [
        _assign(1, ServiceType.HAILING, True),   # +40
        _assign(2, ServiceType.POOLING, True),    # +25.5
        _assign(3, ServiceType.HAILING, False),   # +0 (cancelled)
    ]
    assert compute_realized_revenue(assignments, riders) == 65.5


def test_realized_revenue_empty() -> None:
    """No assignments -> zero revenue."""
    assert compute_realized_revenue([], {}) == 0.0


# ---------------------------------------------------------------------------
# decompose_cross_cluster
# ---------------------------------------------------------------------------

def _cr4() -> ClusterResult:
    """Four riders in two clusters: {1,2} in cluster 0, {3,4} in cluster 1."""
    return ClusterResult(
        num_clusters=2,
        cluster_labels=np.array([0, 0, 1, 1]),
        cluster_members=[[1, 2], [3, 4]],
        vehicles_per_cluster=[1, 1],
        indicator_matrix={},
    )


def test_decompose_hailing_quota_excess() -> None:
    """Two hailing matches land in cluster 0 (beta=1) -> one excess."""
    cr = _cr4()
    k1 = [
        Assignment(1, 10, ServiceType.HAILING, 0.1, 0.1, True),
        Assignment(2, 11, ServiceType.HAILING, 0.1, 0.1, True),  # both cluster 0
        Assignment(3, 12, ServiceType.HAILING, 0.1, 0.1, True),  # cluster 1
    ]
    hail_share, pool_share, n_hail, n_pool = decompose_cross_cluster(k1, cr)
    # cluster0 has 2 matches vs beta=1 -> excess 1; cluster1 has 1 vs 1 -> 0.
    assert n_hail == 3 and n_pool == 0
    assert abs(hail_share - 1.0 / 3.0) < 1e-9
    assert pool_share == 0.0


def test_decompose_pooled_cross_cluster() -> None:
    """A pool coupling riders from different clusters is counted as cross-cluster."""
    cr = _cr4()
    k1 = [
        # secondary rider 2 (cluster 0) pooled with primary rider 3 (cluster 1)
        Assignment(2, 12, ServiceType.POOLING, 0.1, 0.1, True, pooling_partner_id=3),
        # secondary rider 1 (cluster 0) pooled with primary rider 2 (cluster 0)
        Assignment(1, 13, ServiceType.POOLING, 0.1, 0.1, True, pooling_partner_id=2),
    ]
    hail_share, pool_share, n_hail, n_pool = decompose_cross_cluster(k1, cr)
    assert n_hail == 0 and n_pool == 2
    assert pool_share == 0.5


# ---------------------------------------------------------------------------
# mean_std
# ---------------------------------------------------------------------------

def test_mean_std_basic() -> None:
    mean, std = mean_std([1.0, 2.0, 3.0])
    assert abs(mean - 2.0) < 1e-9
    assert abs(std - 1.0) < 1e-9  # sample std of {1,2,3}


def test_mean_std_single_element() -> None:
    """A single observation has zero (sample) std, not NaN."""
    mean, std = mean_std([5.0])
    assert mean == 5.0 and std == 0.0


def test_mean_std_empty() -> None:
    assert mean_std([]) == (0.0, 0.0)
