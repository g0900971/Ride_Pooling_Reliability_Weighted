"""Tests for Model_PredecessorStrong (Rong et al. 2024 Step A + probability-
weighted pooling add-on WITHOUT reliability-spillover pricing).

Covers:
- Step A parity with the naive predecessor (identical primary assignment).
- Validity invariants (no double assignment, <=2 riders/driver, pooled riders
  share their partner's driver, pooling served by a Step-A driver).
- The strong Step-B rule: a secondary is pooled iff phi_ddagger > 0, and among
  admissible drivers the one maximising theta*r_i*phi_ddagger (== highest
  secondary on-time probability) is chosen -- with NO primary feasibility check.
- The distinctive contrast vs the naive add-on: the strong rule can pool a
  secondary that the median-speed naive rule rejects (phi_ddagger > 0 while the
  median-speed pick-up is late).
- End-to-end dispatch through run_single_epoch with model_type="PredecessorStrong".
"""

from __future__ import annotations

from collections import Counter

import pytest

from src.data_types import Driver, Rider, ServiceType
from src.distances import compute_all_distances
from src.dispatch.single_epoch import run_single_epoch
from src.models.predecessor_model import PredecessorDispatchModel
from src.models.predecessor_strong_model import PredecessorStrongDispatchModel
from src.speed_distribution import SpeedDistribution


@pytest.fixture
def speed_dist() -> SpeedDistribution:
    return SpeedDistribution.default_10pt()


def _build_and_solve(model, riders, drivers, speed_dist, match_time=0.0):
    distances = compute_all_distances(riders, drivers)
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
    return model.extract_solution(), model.get_solve_stats()


# ---------------------------------------------------------------------------
# Validity invariants on the same small instance used for the naive model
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

    def test_step_a_matches_naive_predecessor(self, riders, drivers, speed_dist):
        strong_asgn, strong_stats = _build_and_solve(
            PredecessorStrongDispatchModel(), riders, drivers, speed_dist
        )
        naive_asgn, naive_stats = _build_and_solve(
            PredecessorDispatchModel(), riders, drivers, speed_dist
        )
        strong_primaries = {
            (a.rider_id, a.driver_id) for a in strong_asgn
            if a.service_type == ServiceType.HAILING
        }
        naive_primaries = {
            (a.rider_id, a.driver_id) for a in naive_asgn
            if a.service_type == ServiceType.HAILING
        }
        assert strong_primaries == naive_primaries
        assert strong_stats["num_primary"] == naive_stats["num_primary"]

    def test_no_double_assignment(self, riders, drivers, speed_dist):
        asgn, _ = _build_and_solve(
            PredecessorStrongDispatchModel(), riders, drivers, speed_dist
        )
        rider_ids = [a.rider_id for a in asgn]
        assert len(rider_ids) == len(set(rider_ids))

    def test_max_two_riders_per_driver(self, riders, drivers, speed_dist):
        asgn, _ = _build_and_solve(
            PredecessorStrongDispatchModel(), riders, drivers, speed_dist
        )
        for driver_id, count in Counter(a.driver_id for a in asgn).items():
            assert count <= 2, f"Driver {driver_id} serves {count} riders"

    def test_pooled_rider_shares_partner_driver(self, riders, drivers, speed_dist):
        asgn, _ = _build_and_solve(
            PredecessorStrongDispatchModel(), riders, drivers, speed_dist
        )
        by_rider = {a.rider_id: a for a in asgn}
        for a in asgn:
            if a.service_type == ServiceType.POOLING:
                assert a.pooling_partner_id in by_rider
                assert by_rider[a.pooling_partner_id].driver_id == a.driver_id

    def test_pooling_driver_is_a_primary_driver(self, riders, drivers, speed_dist):
        asgn, _ = _build_and_solve(
            PredecessorStrongDispatchModel(), riders, drivers, speed_dist
        )
        primary_drivers = {
            a.driver_id for a in asgn if a.service_type == ServiceType.HAILING
        }
        for a in asgn:
            if a.service_type == ServiceType.POOLING:
                assert a.driver_id in primary_drivers

    def test_pooling_actually_happens(self, riders, drivers, speed_dist):
        asgn, stats = _build_and_solve(
            PredecessorStrongDispatchModel(), riders, drivers, speed_dist
        )
        assert stats["num_primary"] == 2
        assert stats["num_pooled"] >= 1


# ---------------------------------------------------------------------------
# The distinctive strong-vs-naive behaviour
# ---------------------------------------------------------------------------

class TestStrongVsNaive:
    def test_strong_pools_where_naive_rejects_on_median_speed(self, speed_dist):
        """A secondary whose primary-first pick-up is late at the MEDIAN speed
        (4.0 min/km) but has positive on-time probability under the empirical
        CDF is pooled by the strong rule and rejected by the naive rule.

        Driver at origin, primary co-located at the driver, secondary 1 km away
        along the detour leg, remaining patience 3 min.
            d_ddagger = 0 + 1 = 1 km
            median-speed pick-up = 1 * 4.0 = 4.0 min > 3.0  -> naive REJECTS
            phi_ddagger = F(3/1 = 3.0 min/km) = P(V <= 3) = 0.42 > 0 -> strong POOLS
        """
        riders = {
            1: Rider(1, 0.0, 10.0, (0.0, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0),
            2: Rider(2, 0.0, 3.0, (1.0, 0.0), (6.0, 5.0), 7.07, 40.0, 34.0),
        }
        drivers = {1: Driver(1, 0.0, 3.0, (0.0, 0.0), 5.0)}

        strong_asgn, _ = _build_and_solve(
            PredecessorStrongDispatchModel(), riders, drivers, speed_dist
        )
        naive_asgn, _ = _build_and_solve(
            PredecessorDispatchModel(), riders, drivers, speed_dist
        )

        strong_pooled = [a for a in strong_asgn if a.service_type == ServiceType.POOLING]
        naive_pooled = [a for a in naive_asgn if a.service_type == ServiceType.POOLING]

        assert len(strong_pooled) == 1
        assert strong_pooled[0].rider_id == 2
        assert strong_pooled[0].pooling_partner_id == 1
        assert strong_pooled[0].pickup_distance == pytest.approx(1.0, abs=1e-6)
        assert len(naive_pooled) == 0

    def test_strong_rejects_when_phi_is_zero(self, speed_dist):
        """When even the fastest speed cannot reach the secondary on time
        (phi_ddagger == 0), the strong rule pools nothing."""
        riders = {
            1: Rider(1, 0.0, 10.0, (0.0, 0.0), (5.0, 5.0), 7.07, 40.0, 34.0),
            # Secondary 10 km detour, patience 3 min: even V=1 gives 10 > 3.
            2: Rider(2, 0.0, 3.0, (10.0, 0.0), (15.0, 5.0), 7.07, 40.0, 34.0),
        }
        drivers = {1: Driver(1, 0.0, 3.0, (0.0, 0.0), 5.0)}
        strong_asgn, stats = _build_and_solve(
            PredecessorStrongDispatchModel(), riders, drivers, speed_dist
        )
        assert stats["num_primary"] == 1
        assert stats["num_pooled"] == 0
        assert all(a.service_type == ServiceType.HAILING for a in strong_asgn)


# ---------------------------------------------------------------------------
# End-to-end through the dispatcher
# ---------------------------------------------------------------------------

class TestDispatcherIntegration:
    def test_run_single_epoch_predecessor_strong(self, speed_dist):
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
            model_type="PredecessorStrong",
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
