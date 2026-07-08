"""Tests for Model_Predecessor (Rong et al. 2024 + naive pooling add-on).

Covers:
- nominal_median_speed helper on the default distribution
- build_global_single_cluster structure
- Trivial instance (1 rider, 1 driver): valid one-to-one assignment
- Small instance validity invariants (no double assignment, <=2 riders/driver,
  pooled riders share their partner's driver, pooling served by a Step-A driver)
- Naive pooling add-on actually pools two nearby riders onto one driver
- Lifecycle contract (extract before solve raises)
- End-to-end dispatch through run_single_epoch with model_type="Predecessor"
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from src.data_types import Driver, Rider, ServiceType
from src.distances import compute_all_distances
from src.dispatch.single_epoch import run_single_epoch
from src.models.predecessor_model import (
    PredecessorDispatchModel,
    build_global_single_cluster,
    nominal_median_speed,
)
from src.speed_distribution import SpeedDistribution


@pytest.fixture
def speed_dist() -> SpeedDistribution:
    return SpeedDistribution.default_10pt()


def _build_and_solve(
    riders: dict[int, Rider],
    drivers: dict[int, Driver],
    speed_dist: SpeedDistribution,
    match_time: float = 0.0,
):
    distances = compute_all_distances(riders, drivers)
    model = PredecessorDispatchModel()
    model.build(
        rider_ids=sorted(riders.keys()),
        driver_ids=sorted(drivers.keys()),
        distances=distances,
        riders=riders,
        drivers=drivers,
        speed_dist=speed_dist,
        match_time=match_time,
    )
    assert model.solve() is True
    return model, model.extract_solution(), model.get_solve_stats()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class TestHelpers:
    def test_median_speed_default(self, speed_dist: SpeedDistribution) -> None:
        # For the paper's 10-point distribution the median is 4.0 min/km.
        assert nominal_median_speed(speed_dist) == pytest.approx(4.0)

    def test_single_cluster_structure(self) -> None:
        cr = build_global_single_cluster([3, 1, 2], num_drivers=5)
        assert cr.num_clusters == 1
        assert sorted(cr.cluster_members[0]) == [1, 2, 3]
        # Vehicle quota clamped to min(riders, drivers).
        assert cr.vehicles_per_cluster == [3]
        for rid in (1, 2, 3):
            assert cr.indicator_matrix[(rid, 0)] == 1


# ---------------------------------------------------------------------------
# Trivial instance
# ---------------------------------------------------------------------------

class TestTrivialInstance:
    def test_single_assignment(self, speed_dist: SpeedDistribution) -> None:
        riders = {1: Rider(1, 0.0, 10.0, (0.0, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0)}
        drivers = {1: Driver(1, 0.0, 4.0, (1.0, 0.0), 5.0)}
        _, assignments, stats = _build_and_solve(riders, drivers, speed_dist)

        assert len(assignments) == 1
        a = assignments[0]
        assert a.rider_id == 1
        assert a.driver_id == 1
        assert a.service_type == ServiceType.HAILING
        assert a.pickup_distance == pytest.approx(1.0, abs=1e-6)
        assert stats["num_primary"] == 1
        assert stats["num_pooled"] == 0
        assert stats["solve_time"] >= 0.0


# ---------------------------------------------------------------------------
# Validity invariants on a small instance
# ---------------------------------------------------------------------------

class TestSmallInstanceValidity:
    @pytest.fixture
    def riders(self) -> dict[int, Rider]:
        return {
            1: Rider(1, 0.0, 10.0, (0.0, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0),
            2: Rider(2, 0.0, 10.0, (0.05, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0),
            3: Rider(3, 0.0, 10.0, (1.0, 1.0), (6.0, 6.0), 7.07, 44.0, 37.4),
            4: Rider(4, 0.0, 10.0, (1.05, 1.0), (6.0, 6.0), 7.07, 44.0, 37.4),
            5: Rider(5, 0.0, 10.0, (-1.0, -1.0), (-5.0, -5.0), 7.07, 40.0, 34.0),
        }

    @pytest.fixture
    def drivers(self) -> dict[int, Driver]:
        return {
            1: Driver(1, 0.0, 3.0, (0.0, 0.1), 5.0),
            2: Driver(2, 0.0, 3.0, (1.0, 1.1), 5.0),
        }

    def test_no_double_assignment(self, riders, drivers, speed_dist) -> None:
        _, assignments, _ = _build_and_solve(riders, drivers, speed_dist)
        rider_ids = [a.rider_id for a in assignments]
        assert len(rider_ids) == len(set(rider_ids))

    def test_max_two_riders_per_driver(self, riders, drivers, speed_dist) -> None:
        _, assignments, _ = _build_and_solve(riders, drivers, speed_dist)
        counts = Counter(a.driver_id for a in assignments)
        for driver_id, count in counts.items():
            assert count <= 2, f"Driver {driver_id} serves {count} riders"

    def test_pooled_rider_shares_partner_driver(
        self, riders, drivers, speed_dist
    ) -> None:
        _, assignments, _ = _build_and_solve(riders, drivers, speed_dist)
        by_rider = {a.rider_id: a for a in assignments}
        for a in assignments:
            if a.service_type == ServiceType.POOLING:
                assert a.pooling_partner_id in by_rider
                assert by_rider[a.pooling_partner_id].driver_id == a.driver_id

    def test_pooling_driver_is_a_primary_driver(
        self, riders, drivers, speed_dist
    ) -> None:
        _, assignments, _ = _build_and_solve(riders, drivers, speed_dist)
        primary_drivers = {
            a.driver_id for a in assignments
            if a.service_type == ServiceType.HAILING
        }
        for a in assignments:
            if a.service_type == ServiceType.POOLING:
                assert a.driver_id in primary_drivers

    def test_pooling_actually_happens(self, riders, drivers, speed_dist) -> None:
        # 5 riders, 2 drivers -> Step A matches 2, the naive add-on should
        # pool the two nearby leftover riders onto the two vehicles.
        _, assignments, stats = _build_and_solve(riders, drivers, speed_dist)
        assert stats["num_primary"] == 2
        assert stats["num_pooled"] >= 1


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------

class TestLifecycle:
    def test_extract_before_solve_raises(self, speed_dist) -> None:
        riders = {1: Rider(1, 0.0, 5.0, (0.0, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0)}
        drivers = {1: Driver(1, 0.0, 4.0, (0.5, 0.5), 5.0)}
        distances = compute_all_distances(riders, drivers)
        model = PredecessorDispatchModel()
        model.build(
            rider_ids=[1], driver_ids=[1], distances=distances,
            riders=riders, drivers=drivers, speed_dist=speed_dist,
            match_time=0.0,
        )
        with pytest.raises(RuntimeError, match="Must call solve"):
            model.extract_solution()

    def test_build_rejects_empty(self, speed_dist) -> None:
        model = PredecessorDispatchModel()
        with pytest.raises(ValueError):
            model.build(
                rider_ids=[], driver_ids=[1],
                distances=compute_all_distances({}, {}),
                riders={}, drivers={}, speed_dist=speed_dist, match_time=0.0,
            )


# ---------------------------------------------------------------------------
# End-to-end through the dispatcher
# ---------------------------------------------------------------------------

class TestDispatcherIntegration:
    def test_run_single_epoch_predecessor(self, speed_dist) -> None:
        riders = {
            1: Rider(1, 0.0, 10.0, (0.0, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0),
            2: Rider(2, 0.0, 10.0, (0.05, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0),
            3: Rider(3, 0.0, 10.0, (1.0, 1.0), (6.0, 6.0), 7.07, 44.0, 37.4),
        }
        drivers = {
            1: Driver(1, 0.0, 3.0, (0.0, 0.1), 5.0),
            2: Driver(2, 0.0, 3.0, (1.0, 1.1), 5.0),
        }
        result = run_single_epoch(
            model_type="Predecessor",
            riders=riders,
            drivers=drivers,
            cluster_count=4,  # ignored by the predecessor (no batching)
            match_time=0.0,
            speed_dist=speed_dist,
            epoch_index=0,
        )
        rider_ids = [a.rider_id for a in result.assignments]
        assert len(rider_ids) == len(set(rider_ids))
        assert 0 < len(result.assignments) <= len(riders)
        assert result.solve_time >= 0.0
