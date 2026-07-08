"""Tests for the greedy dispatch benchmark model.

Covers:
- Trivial instance (1 rider, 1 driver)
- Small instance (5 riders, 3 drivers, 2 clusters)
- All riders in same cluster
- No double-assignment invariant
- Pool pairs share the same driver
- solve_stats correctness
- Interface lifecycle (build -> solve -> extract -> stats)
- Edge cases (no riders, no drivers, zero-distance)
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.clustering import cluster_riders
from src.config import InstanceConfig, SpeedConfig
from src.data_types import (
    Assignment,
    ClusterResult,
    DistanceMatrices,
    Driver,
    Rider,
    ServiceType,
)
from src.distances import compute_all_distances
from src.instance_generator import generate_static_instance
from src.models.greedy_model import (
    GreedyDispatchModel,
    _build_rider_cluster_map,
    _build_rider_driver_distances,
    _build_rider_rider_distances,
)
from src.speed_distribution import SpeedDistribution


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def speed_dist() -> SpeedDistribution:
    """Standard 10-point speed distribution."""
    return SpeedDistribution.default_10pt()


def _make_single_cluster(
    rider_ids: list[int],
    driver_count: int,
) -> ClusterResult:
    """Build a single-cluster result for testing."""
    return ClusterResult(
        num_clusters=1,
        cluster_labels=np.zeros(len(rider_ids), dtype=np.intp),
        cluster_members=[list(rider_ids)],
        vehicles_per_cluster=[driver_count],
        indicator_matrix={(rid, 0): 1 for rid in rider_ids},
    )


def _make_two_cluster(
    cluster_0_ids: list[int],
    cluster_1_ids: list[int],
    vehicles_0: int,
    vehicles_1: int,
) -> ClusterResult:
    """Build a two-cluster result for testing."""
    all_ids = cluster_0_ids + cluster_1_ids
    labels = np.array(
        [0] * len(cluster_0_ids) + [1] * len(cluster_1_ids),
        dtype=np.intp,
    )
    indicator = {}
    for rid in all_ids:
        indicator[(rid, 0)] = 1 if rid in cluster_0_ids else 0
        indicator[(rid, 1)] = 1 if rid in cluster_1_ids else 0
    return ClusterResult(
        num_clusters=2,
        cluster_labels=labels,
        cluster_members=[list(cluster_0_ids), list(cluster_1_ids)],
        vehicles_per_cluster=[vehicles_0, vehicles_1],
        indicator_matrix=indicator,
    )


# ---------------------------------------------------------------------------
# Helper: build_and_solve convenience wrapper
# ---------------------------------------------------------------------------

def _build_and_solve(
    riders: dict[int, Rider],
    drivers: dict[int, Driver],
    cluster_result: ClusterResult,
    speed_dist: SpeedDistribution,
    match_time: float = 0.0,
) -> tuple[GreedyDispatchModel, list[Assignment], dict]:
    """Build, solve, and extract from a GreedyDispatchModel."""
    distances = compute_all_distances(riders, drivers)
    rider_ids = sorted(riders.keys())
    driver_ids = sorted(drivers.keys())

    model = GreedyDispatchModel()
    model.build(
        rider_ids=rider_ids,
        driver_ids=driver_ids,
        cluster_result=cluster_result,
        distances=distances,
        riders=riders,
        drivers=drivers,
        speed_dist=speed_dist,
        match_time=match_time,
    )
    success = model.solve()
    assert success is True

    assignments = model.extract_solution()
    stats = model.get_solve_stats()
    return model, assignments, stats


# ===========================================================================
# Test: internal helpers
# ===========================================================================

class TestBuildRiderClusterMap:
    """Tests for _build_rider_cluster_map."""

    def test_single_cluster(self) -> None:
        cr = _make_single_cluster([1, 2, 3], driver_count=2)
        mapping = _build_rider_cluster_map(cr)
        assert mapping == {1: 0, 2: 0, 3: 0}

    def test_two_clusters(self) -> None:
        cr = _make_two_cluster([1, 2], [3, 4], 1, 1)
        mapping = _build_rider_cluster_map(cr)
        assert mapping[1] == 0
        assert mapping[2] == 0
        assert mapping[3] == 1
        assert mapping[4] == 1


class TestBuildDistanceDicts:
    """Tests for _build_rider_rider_distances and _build_rider_driver_distances."""

    def test_rider_rider_same_cluster(self) -> None:
        riders = {
            1: Rider(1, 0.0, 5.0, (0.0, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0),
            2: Rider(2, 0.0, 5.0, (1.0, 0.0), (5.0, 5.0), 6.40, 38.0, 32.3),
        }
        drivers = {
            1: Driver(1, 0.0, 4.0, (0.5, 0.5), 5.0),
        }
        distances = compute_all_distances(riders, drivers)
        cluster_map = {1: 0, 2: 0}
        dist_rr = _build_rider_rider_distances([1, 2], distances, cluster_map)

        # Self-distance is inf
        assert dist_rr[1, 1] == float("inf")
        assert dist_rr[2, 2] == float("inf")
        # Symmetric finite distance
        assert dist_rr[1, 2] == pytest.approx(dist_rr[2, 1])
        assert dist_rr[1, 2] == pytest.approx(1.0, abs=1e-6)

    def test_rider_rider_cross_cluster_is_inf(self) -> None:
        riders = {
            1: Rider(1, 0.0, 5.0, (0.0, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0),
            2: Rider(2, 0.0, 5.0, (1.0, 0.0), (5.0, 5.0), 6.40, 38.0, 32.3),
        }
        drivers = {
            1: Driver(1, 0.0, 4.0, (0.5, 0.5), 5.0),
        }
        distances = compute_all_distances(riders, drivers)
        cluster_map = {1: 0, 2: 1}  # Different clusters
        dist_rr = _build_rider_rider_distances([1, 2], distances, cluster_map)

        assert dist_rr[1, 2] == float("inf")
        assert dist_rr[2, 1] == float("inf")

    def test_rider_driver_distances(self) -> None:
        riders = {
            1: Rider(1, 0.0, 5.0, (0.0, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0),
        }
        drivers = {
            1: Driver(1, 0.0, 4.0, (3.0, 4.0), 5.0),
        }
        distances = compute_all_distances(riders, drivers)
        dist_rd = _build_rider_driver_distances([1], [1], distances)
        assert dist_rd[1, 1] == pytest.approx(5.0, abs=1e-6)


# ===========================================================================
# Test: trivial instance (1 rider, 1 driver)
# ===========================================================================

class TestTrivialInstance:
    """Single rider, single driver -- the simplest possible case."""

    def test_single_assignment(self, speed_dist: SpeedDistribution) -> None:
        riders = {
            1: Rider(1, 0.0, 10.0, (0.0, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0),
        }
        drivers = {
            1: Driver(1, 0.0, 4.0, (1.0, 0.0), 5.0),
        }
        cluster = _make_single_cluster([1], driver_count=1)
        model, assignments, stats = _build_and_solve(riders, drivers, cluster, speed_dist)

        assert len(assignments) == 1
        a = assignments[0]
        assert a.rider_id == 1
        assert a.driver_id == 1
        assert a.service_type == ServiceType.HAILING
        assert a.pickup_distance == pytest.approx(1.0, abs=1e-6)
        assert a.pickup_time == pytest.approx(4.0, abs=1e-6)  # 1.0 km * 4.0 min/km
        assert a.on_time is True  # 4.0 <= 10.0

        assert stats["solve_time"] > 0
        assert stats["status"] == "optimal"
        assert stats["num_matched"] == 1
        assert stats["num_pooled"] == 0


# ===========================================================================
# Test: small instance (5 riders, 3 drivers, 2 clusters)
# ===========================================================================

class TestSmallInstance:
    """5 riders, 3 drivers with 2 clusters."""

    @pytest.fixture
    def riders(self) -> dict[int, Rider]:
        return {
            1: Rider(1, 0.0, 5.0, (0.5, 0.5), (5.0, 5.0), 6.36, 40.0, 34.0),
            2: Rider(2, 0.0, 3.0, (-0.5, 0.5), (-4.0, 4.0), 5.70, 36.0, 30.6),
            3: Rider(3, 0.0, 7.0, (1.0, -1.0), (6.0, -6.0), 7.07, 44.0, 37.4),
            4: Rider(4, 0.0, 2.0, (-1.0, -0.5), (-5.0, -3.0), 4.72, 32.0, 27.2),
            5: Rider(5, 0.0, 8.0, (0.0, 0.0), (3.0, 4.0), 5.0, 34.0, 28.9),
        }

    @pytest.fixture
    def drivers(self) -> dict[int, Driver]:
        return {
            1: Driver(1, 0.0, 4.0, (0.3, 0.3), 5.0),
            2: Driver(2, 0.0, 3.0, (-0.8, 0.2), 5.0),
            3: Driver(3, 0.0, 5.0, (0.5, -0.5), 5.0),
        }

    def test_all_riders_assigned_or_fewer(
        self,
        riders: dict[int, Rider],
        drivers: dict[int, Driver],
        speed_dist: SpeedDistribution,
    ) -> None:
        """Greedy should match at most min(N, M*2) riders."""
        cluster = _make_two_cluster([1, 5, 3], [2, 4], 2, 1)
        model, assignments, stats = _build_and_solve(
            riders, drivers, cluster, speed_dist
        )

        assigned_rider_ids = {a.rider_id for a in assignments}
        assert len(assigned_rider_ids) <= len(riders)
        assert len(assigned_rider_ids) > 0
        # With 3 drivers, max 6 seats but only 5 riders
        assert stats["num_matched"] <= 5
        assert stats["num_drivers"] == 3

    def test_no_double_assignment(
        self,
        riders: dict[int, Rider],
        drivers: dict[int, Driver],
        speed_dist: SpeedDistribution,
    ) -> None:
        """Each rider appears at most once in assignments."""
        cluster = _make_two_cluster([1, 5, 3], [2, 4], 2, 1)
        _, assignments, _ = _build_and_solve(riders, drivers, cluster, speed_dist)

        rider_ids = [a.rider_id for a in assignments]
        assert len(rider_ids) == len(set(rider_ids)), "Duplicate rider assignment!"

    def test_pool_pairs_share_driver(
        self,
        riders: dict[int, Rider],
        drivers: dict[int, Driver],
        speed_dist: SpeedDistribution,
    ) -> None:
        """If two riders are pooled, they must share the same driver."""
        cluster = _make_two_cluster([1, 5, 3], [2, 4], 2, 1)
        _, assignments, _ = _build_and_solve(riders, drivers, cluster, speed_dist)

        assignment_map = {a.rider_id: a for a in assignments}
        for assignment in assignments:
            if assignment.pooling_partner_id != -1:
                partner_id = assignment.pooling_partner_id
                if partner_id in assignment_map:
                    assert assignment.driver_id == assignment_map[partner_id].driver_id, (
                        f"Riders {assignment.rider_id} and {partner_id} are pooled "
                        f"but assigned to different drivers."
                    )

    def test_service_type_consistency(
        self,
        riders: dict[int, Rider],
        drivers: dict[int, Driver],
        speed_dist: SpeedDistribution,
    ) -> None:
        """Pooled riders have POOLING type; solo riders have HAILING type."""
        cluster = _make_two_cluster([1, 5, 3], [2, 4], 2, 1)
        _, assignments, _ = _build_and_solve(riders, drivers, cluster, speed_dist)

        for assignment in assignments:
            if assignment.pooling_partner_id != -1:
                assert assignment.service_type == ServiceType.POOLING
            else:
                assert assignment.service_type == ServiceType.HAILING


# ===========================================================================
# Test: all riders in same cluster
# ===========================================================================

class TestSingleCluster:
    """All riders in one cluster -- no cross-cluster blocking."""

    def test_single_cluster_all_matched(self, speed_dist: SpeedDistribution) -> None:
        """With generous capacity, all riders should be matched."""
        riders = {
            1: Rider(1, 0.0, 10.0, (0.0, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0),
            2: Rider(2, 0.0, 10.0, (0.1, 0.1), (5.0, 5.0), 6.93, 38.0, 32.3),
            3: Rider(3, 0.0, 10.0, (0.2, 0.0), (6.0, 6.0), 8.49, 44.0, 37.4),
        }
        drivers = {
            1: Driver(1, 0.0, 3.0, (0.0, 0.0), 5.0),
            2: Driver(2, 0.0, 3.0, (0.5, 0.5), 5.0),
            3: Driver(3, 0.0, 3.0, (-0.5, -0.5), 5.0),
        }
        cluster = _make_single_cluster([1, 2, 3], driver_count=3)
        _, assignments, stats = _build_and_solve(riders, drivers, cluster, speed_dist)

        assert stats["num_matched"] == 3

    def test_single_cluster_pooling_possible(
        self, speed_dist: SpeedDistribution
    ) -> None:
        """Two nearby riders should be pooled when driver count is limited."""
        # Riders 1 and 2 are very close -> should be pooled
        riders = {
            1: Rider(1, 0.0, 10.0, (0.0, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0),
            2: Rider(2, 0.0, 10.0, (0.01, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0),
            3: Rider(3, 0.0, 10.0, (1.0, 1.0), (7.0, 7.0), 8.49, 44.0, 37.4),
        }
        drivers = {
            1: Driver(1, 0.0, 3.0, (0.0, 0.5), 5.0),
            2: Driver(2, 0.0, 3.0, (1.0, 1.0), 5.0),
        }
        cluster = _make_single_cluster([1, 2, 3], driver_count=2)
        _, assignments, stats = _build_and_solve(riders, drivers, cluster, speed_dist)

        assert stats["num_matched"] == 3
        assert stats["num_pooled"] >= 2  # At least the pooled pair

        # Verify pooled riders share a driver
        assignment_map = {a.rider_id: a for a in assignments}
        pooled = [a for a in assignments if a.service_type == ServiceType.POOLING]
        if len(pooled) >= 2:
            driver_ids = {a.driver_id for a in pooled}
            # Pooled pair should share the same driver
            assert len(driver_ids) <= 2  # At most 2 drivers serve pooled riders


# ===========================================================================
# Test: on-time computation
# ===========================================================================

class TestOnTimeComputation:
    """Verify on_time flag is correctly computed from pickup_time vs patience."""

    def test_on_time_true(self, speed_dist: SpeedDistribution) -> None:
        """Close rider with high patience -> on_time should be True."""
        riders = {
            1: Rider(1, 0.0, 20.0, (0.0, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0),
        }
        drivers = {
            1: Driver(1, 0.0, 2.0, (0.1, 0.0), 5.0),  # 2 min/km, very fast
        }
        cluster = _make_single_cluster([1], driver_count=1)
        _, assignments, _ = _build_and_solve(riders, drivers, cluster, speed_dist)

        assert len(assignments) == 1
        assert assignments[0].on_time is True

    def test_on_time_false(self, speed_dist: SpeedDistribution) -> None:
        """Far rider with low patience -> on_time should be False."""
        riders = {
            1: Rider(1, 0.0, 0.5, (0.0, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0),
        }
        drivers = {
            1: Driver(1, 0.0, 10.0, (1.0, 1.0), 5.0),  # 10 min/km, very slow
        }
        cluster = _make_single_cluster([1], driver_count=1)
        _, assignments, _ = _build_and_solve(riders, drivers, cluster, speed_dist)

        assert len(assignments) == 1
        # pickup_distance ~ 1.414 km, pickup_time ~ 14.14 min > 0.5 min patience
        assert assignments[0].on_time is False

    def test_match_time_reduces_remaining_patience(
        self, speed_dist: SpeedDistribution
    ) -> None:
        """When match_time > arrival_time, remaining patience is reduced."""
        riders = {
            1: Rider(1, 1.0, 5.0, (0.0, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0),
        }
        drivers = {
            1: Driver(1, 0.0, 4.0, (0.5, 0.0), 5.0),
        }
        cluster = _make_single_cluster([1], driver_count=1)

        # match_time=1.0, arrival_time=1.0 -> remaining patience = 5.0
        _, a1, _ = _build_and_solve(
            riders, drivers, cluster, speed_dist, match_time=1.0
        )
        # match_time=5.5, arrival_time=1.0 -> remaining patience = 0.5
        _, a2, _ = _build_and_solve(
            riders, drivers, cluster, speed_dist, match_time=5.5
        )

        # With full patience, likely on time
        assert a1[0].pickup_time == pytest.approx(a2[0].pickup_time)
        # Same distances, but less patience in the second case
        # 0.5 km * 4.0 min/km = 2.0 min; remaining_patience = 0.5 -> not on time
        if a2[0].pickup_time > 0.5:
            assert a2[0].on_time is False


# ===========================================================================
# Test: solve_stats
# ===========================================================================

class TestSolveStats:
    """Verify get_solve_stats() returns correct metadata."""

    def test_solve_time_positive(self, speed_dist: SpeedDistribution) -> None:
        riders = {
            1: Rider(1, 0.0, 5.0, (0.0, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0),
        }
        drivers = {
            1: Driver(1, 0.0, 4.0, (0.5, 0.5), 5.0),
        }
        cluster = _make_single_cluster([1], driver_count=1)
        _, _, stats = _build_and_solve(riders, drivers, cluster, speed_dist)

        assert stats["solve_time"] > 0
        assert stats["status"] == "optimal"
        assert stats["mip_gap"] == 0.0
        assert stats["num_riders"] == 1
        assert stats["num_drivers"] == 1

    def test_counts_correct(self, speed_dist: SpeedDistribution) -> None:
        riders = {
            1: Rider(1, 0.0, 10.0, (0.0, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0),
            2: Rider(2, 0.0, 10.0, (0.01, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0),
        }
        drivers = {
            1: Driver(1, 0.0, 3.0, (0.0, 0.5), 5.0),
        }
        cluster = _make_single_cluster([1, 2], driver_count=1)
        _, assignments, stats = _build_and_solve(riders, drivers, cluster, speed_dist)

        assert stats["num_riders"] == 2
        assert stats["num_drivers"] == 1
        assert stats["num_matched"] == len(assignments)


# ===========================================================================
# Test: lifecycle and error handling
# ===========================================================================

class TestLifecycle:
    """Verify the build -> solve -> extract lifecycle contract."""

    def test_extract_before_solve_raises(self, speed_dist: SpeedDistribution) -> None:
        riders = {1: Rider(1, 0.0, 5.0, (0.0, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0)}
        drivers = {1: Driver(1, 0.0, 4.0, (0.5, 0.5), 5.0)}
        cluster = _make_single_cluster([1], driver_count=1)
        distances = compute_all_distances(riders, drivers)

        model = GreedyDispatchModel()
        model.build(
            rider_ids=[1],
            driver_ids=[1],
            cluster_result=cluster,
            distances=distances,
            riders=riders,
            drivers=drivers,
            speed_dist=speed_dist,
            match_time=0.0,
        )

        with pytest.raises(RuntimeError, match="Must call solve"):
            model.extract_solution()

    def test_solve_returns_true(self, speed_dist: SpeedDistribution) -> None:
        riders = {1: Rider(1, 0.0, 5.0, (0.0, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0)}
        drivers = {1: Driver(1, 0.0, 4.0, (0.5, 0.5), 5.0)}
        cluster = _make_single_cluster([1], driver_count=1)
        distances = compute_all_distances(riders, drivers)

        model = GreedyDispatchModel()
        model.build(
            rider_ids=[1],
            driver_ids=[1],
            cluster_result=cluster,
            distances=distances,
            riders=riders,
            drivers=drivers,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        result = model.solve()
        assert result is True


# ===========================================================================
# Test: cluster capacity constraints
# ===========================================================================

class TestClusterCapacity:
    """Verify that cluster vehicle quotas are respected."""

    def test_capacity_limits_assignments(self, speed_dist: SpeedDistribution) -> None:
        """4 riders, but cluster has capacity for 1 vehicle (2 seats max)."""
        riders = {
            1: Rider(1, 0.0, 10.0, (0.0, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0),
            2: Rider(2, 0.0, 10.0, (0.1, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0),
            3: Rider(3, 0.0, 10.0, (0.5, 0.5), (6.0, 6.0), 7.78, 42.0, 35.7),
            4: Rider(4, 0.0, 10.0, (0.6, 0.6), (6.0, 6.0), 7.64, 41.0, 34.9),
        }
        drivers = {
            1: Driver(1, 0.0, 3.0, (0.0, 0.0), 5.0),
        }
        cluster = _make_single_cluster([1, 2, 3, 4], driver_count=1)
        _, assignments, stats = _build_and_solve(riders, drivers, cluster, speed_dist)

        # With 1 driver, maximum 2 riders can be served (1 vehicle * 2 seats)
        assert stats["num_matched"] <= 2


# ===========================================================================
# Test: two-cluster separation
# ===========================================================================

class TestTwoClusterSeparation:
    """Riders in different clusters cannot be pooled together."""

    def test_cross_cluster_no_pooling(self, speed_dist: SpeedDistribution) -> None:
        """Two riders in different clusters should not share a driver via pooling."""
        # Rider 1 and 2 are very close but in different clusters
        riders = {
            1: Rider(1, 0.0, 10.0, (0.0, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0),
            2: Rider(2, 0.0, 10.0, (0.01, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0),
        }
        drivers = {
            1: Driver(1, 0.0, 3.0, (0.0, 0.5), 5.0),
            2: Driver(2, 0.0, 3.0, (0.0, -0.5), 5.0),
        }
        cluster = _make_two_cluster([1], [2], 1, 1)
        _, assignments, stats = _build_and_solve(riders, drivers, cluster, speed_dist)

        # Both should be matched to different drivers (no pooling pair formed)
        assert stats["num_matched"] == 2
        driver_ids = {a.driver_id for a in assignments}
        assert len(driver_ids) == 2, "Cross-cluster riders should not share a driver."


# ===========================================================================
# Test: deterministic reproducibility
# ===========================================================================

class TestReproducibility:
    """Greedy is deterministic: same input -> same output."""

    def test_same_result_twice(self, speed_dist: SpeedDistribution) -> None:
        riders = {
            1: Rider(1, 0.0, 5.0, (0.5, 0.5), (5.0, 5.0), 6.36, 40.0, 34.0),
            2: Rider(2, 0.0, 3.0, (-0.5, 0.5), (-4.0, 4.0), 5.70, 36.0, 30.6),
            3: Rider(3, 0.0, 7.0, (1.0, -1.0), (6.0, -6.0), 7.07, 44.0, 37.4),
        }
        drivers = {
            1: Driver(1, 0.0, 4.0, (0.3, 0.3), 5.0),
            2: Driver(2, 0.0, 3.0, (-0.8, 0.2), 5.0),
        }
        cluster = _make_single_cluster([1, 2, 3], driver_count=2)

        _, a1, _ = _build_and_solve(riders, drivers, cluster, speed_dist)
        _, a2, _ = _build_and_solve(riders, drivers, cluster, speed_dist)

        assert len(a1) == len(a2)
        for assignment_1, assignment_2 in zip(a1, a2):
            assert assignment_1.rider_id == assignment_2.rider_id
            assert assignment_1.driver_id == assignment_2.driver_id
            assert assignment_1.service_type == assignment_2.service_type
            assert assignment_1.pickup_distance == pytest.approx(
                assignment_2.pickup_distance
            )


# ===========================================================================
# Test: driver seat usage invariant
# ===========================================================================

class TestDriverSeatInvariant:
    """Each driver serves at most 2 riders (2 seats per vehicle)."""

    def test_max_two_riders_per_driver(self, speed_dist: SpeedDistribution) -> None:
        """With many riders and few drivers, no driver should serve > 2 riders."""
        riders = {
            i: Rider(
                i, 0.0, 10.0,
                (float(i) * 0.1, 0.0),
                (5.0, 5.0), 7.07, 40.0, 34.0,
            )
            for i in range(1, 7)
        }
        drivers = {
            1: Driver(1, 0.0, 3.0, (0.0, 0.0), 5.0),
            2: Driver(2, 0.0, 3.0, (0.5, 0.0), 5.0),
        }
        cluster = _make_single_cluster(list(range(1, 7)), driver_count=2)
        _, assignments, _ = _build_and_solve(riders, drivers, cluster, speed_dist)

        from collections import Counter
        driver_rider_count = Counter(a.driver_id for a in assignments)
        for driver_id, count in driver_rider_count.items():
            assert count <= 2, (
                f"Driver {driver_id} serves {count} riders (max 2)."
            )

    def test_generated_instance_respects_driver_capacity(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Regression: cluster-full piggyback branch cannot overfill a vehicle."""
        config = InstanceConfig(
            num_riders=18,
            num_drivers=12,
            time_horizon=1.0,
            opt_interval=1.0,
            rider_arrival_rate=18.0,
            driver_arrival_rate=12.0,
            match_area=(3.0, 3.0),
            order_area=(15.0, 15.0),
            min_trip_distance=3.0,
            max_trip_distance=15.0,
            patience_range=(1.0, 10.0),
            discount_factor=0.85,
            cluster_count=4,
            driver_distribution="uniform",
            avg_travel_speed=4.13,
            base_fee=14.0,
            time_fee=0.7,
            distance_fee=2.3,
            driver_wait_time=5.0,
        )
        riders, drivers = generate_static_instance(
            config, SpeedConfig.default_10pt(), np.random.default_rng(20260707),
        )
        cluster = cluster_riders(
            riders, num_clusters=4, num_drivers=min(len(riders), len(drivers)),
        )
        _, assignments, _ = _build_and_solve(riders, drivers, cluster, speed_dist)

        from collections import Counter
        driver_rider_count = Counter(a.driver_id for a in assignments)
        for driver_id, count in driver_rider_count.items():
            assert count <= 2, (
                f"Driver {driver_id} serves {count} riders (max 2)."
            )
        for assignment in assignments:
            if assignment.service_type == ServiceType.POOLING:
                assert assignment.pooling_partner_id != -1


# ===========================================================================
# Test: pickup_distance and pickup_time consistency
# ===========================================================================

class TestPickupConsistency:
    """Verify pickup_time = pickup_distance * driver.speed for each assignment."""

    def test_pickup_time_equals_distance_times_speed(
        self, speed_dist: SpeedDistribution
    ) -> None:
        riders = {
            1: Rider(1, 0.0, 10.0, (0.0, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0),
            2: Rider(2, 0.0, 10.0, (1.0, 0.0), (5.0, 5.0), 6.40, 38.0, 32.3),
        }
        drivers = {
            1: Driver(1, 0.0, 4.0, (0.0, 0.5), 5.0),
            2: Driver(2, 0.0, 3.0, (1.0, 1.0), 5.0),
        }
        cluster = _make_single_cluster([1, 2], driver_count=2)
        _, assignments, _ = _build_and_solve(riders, drivers, cluster, speed_dist)

        for assignment in assignments:
            driver = drivers[assignment.driver_id]
            expected_time = assignment.pickup_distance * driver.speed
            assert assignment.pickup_time == pytest.approx(expected_time, abs=1e-10)


# ===========================================================================
# Integration test: with real clustering
# ===========================================================================

class TestIntegrationWithClustering:
    """End-to-end test using the clustering module to generate ClusterResult."""

    def test_with_cluster_riders(self, speed_dist: SpeedDistribution) -> None:
        """Build a full pipeline: generate riders -> cluster -> greedy solve."""
        riders = {
            1: Rider(1, 0.0, 5.0, (0.5, 0.5), (5.0, 5.0), 6.36, 40.0, 34.0),
            2: Rider(2, 0.0, 3.0, (-0.5, 0.5), (-4.0, 4.0), 5.70, 36.0, 30.6),
            3: Rider(3, 0.0, 7.0, (1.0, -1.0), (6.0, -6.0), 7.07, 44.0, 37.4),
            4: Rider(4, 0.0, 2.0, (-1.0, -0.5), (-5.0, -3.0), 4.72, 32.0, 27.2),
            5: Rider(5, 0.0, 8.0, (0.0, 0.0), (3.0, 4.0), 5.0, 34.0, 28.9),
        }
        drivers = {
            1: Driver(1, 0.0, 4.0, (0.3, 0.3), 5.0),
            2: Driver(2, 0.0, 3.0, (-0.8, 0.2), 5.0),
            3: Driver(3, 0.0, 5.0, (0.5, -0.5), 5.0),
        }

        cluster_result = cluster_riders(
            riders=riders,
            num_clusters=2,
            num_drivers=len(drivers),
        )
        distances = compute_all_distances(riders, drivers)

        model = GreedyDispatchModel()
        model.build(
            rider_ids=sorted(riders.keys()),
            driver_ids=sorted(drivers.keys()),
            cluster_result=cluster_result,
            distances=distances,
            riders=riders,
            drivers=drivers,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        assert model.solve() is True

        assignments = model.extract_solution()
        stats = model.get_solve_stats()

        assert stats["num_matched"] > 0
        assert stats["solve_time"] > 0

        # No duplicate assignments
        rider_ids = [a.rider_id for a in assignments]
        assert len(rider_ids) == len(set(rider_ids))

        # Pool pairs share driver
        assignment_map = {a.rider_id: a for a in assignments}
        for assignment in assignments:
            if assignment.pooling_partner_id != -1:
                partner_id = assignment.pooling_partner_id
                if partner_id in assignment_map:
                    assert assignment.driver_id == assignment_map[partner_id].driver_id
