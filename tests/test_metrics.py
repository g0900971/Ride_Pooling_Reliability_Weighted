"""Tests for performance metrics computation.

Covers:
    - compute_epoch_metrics with:
        - Empty assignments
        - All fulfilled
        - None fulfilled (all late)
        - Mixed (some on-time, some late)
        - Single assignment
        - Pooling assignments
        - No active riders (total_orders=0)
    - aggregate_simulation_metrics with:
        - Empty epoch list
        - Single epoch
        - Multi-epoch aggregation
        - Weighted average correctness
"""

from __future__ import annotations

import pytest

from src.data_types import Assignment, MetricsResult, Rider, ServiceType
from src.evaluation.metrics import (
    aggregate_simulation_metrics,
    compute_epoch_metrics,
)


# ---------------------------------------------------------------------------
# Test fixtures / helpers
# ---------------------------------------------------------------------------

def _make_rider(
    rider_id: int,
    reward: float = 40.0,
    trip_distance: float = 5.0,
) -> Rider:
    """Create a simple Rider for testing."""
    return Rider(
        id=rider_id,
        arrival_time=0.0,
        patience=10.0,
        origin=(0.0, 0.0),
        destination=(5.0, 0.0),
        trip_distance=trip_distance,
        reward=reward,
        reward_discounted=reward * 0.85,
    )


def _make_assignment(
    rider_id: int,
    driver_id: int,
    on_time: bool = True,
    pickup_distance: float = 1.0,
    pickup_time: float = 3.0,
    service_type: ServiceType = ServiceType.HAILING,
) -> Assignment:
    """Create a simple Assignment for testing."""
    return Assignment(
        rider_id=rider_id,
        driver_id=driver_id,
        service_type=service_type,
        pickup_distance=pickup_distance,
        pickup_time=pickup_time,
        on_time=on_time,
        cluster_id=0,
    )


# ===========================================================================
# compute_epoch_metrics tests
# ===========================================================================

class TestComputeEpochMetricsEmpty:
    """Tests with empty assignments or no active riders."""

    def test_no_active_riders(self) -> None:
        """No active riders -> all metrics zero."""
        result = compute_epoch_metrics(
            assignments=[],
            riders={},
            active_rider_ids=[],
        )

        assert result.total_orders == 0
        assert result.total_matched == 0
        assert result.total_fulfilled == 0
        assert result.total_cancelled == 0
        assert result.total_unmatched == 0
        assert result.fulfillment_rate == 0.0
        assert result.cancellation_rate == 0.0
        assert result.revenue_rate == 0.0

    def test_active_riders_but_no_assignments(self) -> None:
        """Active riders but no assignments -> all unmatched."""
        riders = {1: _make_rider(1), 2: _make_rider(2), 3: _make_rider(3)}
        active_rider_ids = [1, 2, 3]

        result = compute_epoch_metrics(
            assignments=[],
            riders=riders,
            active_rider_ids=active_rider_ids,
        )

        assert result.total_orders == 3
        assert result.total_matched == 0
        assert result.total_fulfilled == 0
        assert result.total_cancelled == 0
        assert result.total_unmatched == 3
        assert result.fulfillment_rate == 0.0
        assert result.cancellation_rate == 0.0
        assert result.revenue_rate == 0.0
        assert result.avg_pickup_distance == 0.0
        assert result.avg_pickup_time == 0.0
        assert result.avg_trip_distance == 0.0


class TestComputeEpochMetricsAllFulfilled:
    """Tests where all assignments are on-time."""

    def test_all_fulfilled_single(self) -> None:
        """Single assignment, on-time."""
        riders = {1: _make_rider(1, reward=50.0, trip_distance=6.0)}
        assignments = [_make_assignment(1, 101, on_time=True, pickup_distance=2.0, pickup_time=4.0)]

        result = compute_epoch_metrics(
            assignments=assignments,
            riders=riders,
            active_rider_ids=[1],
        )

        assert result.total_orders == 1
        assert result.total_matched == 1
        assert result.total_fulfilled == 1
        assert result.total_cancelled == 0
        assert result.total_unmatched == 0
        assert result.fulfillment_rate == pytest.approx(1.0)
        assert result.cancellation_rate == pytest.approx(0.0)
        assert result.revenue_rate == pytest.approx(1.0)
        assert result.avg_pickup_distance == pytest.approx(2.0)
        assert result.avg_pickup_time == pytest.approx(4.0)
        assert result.avg_trip_distance == pytest.approx(6.0)

    def test_all_fulfilled_multiple(self) -> None:
        """3 riders, 3 matched, all on-time."""
        riders = {
            1: _make_rider(1, reward=40.0, trip_distance=5.0),
            2: _make_rider(2, reward=50.0, trip_distance=7.0),
            3: _make_rider(3, reward=60.0, trip_distance=9.0),
        }
        assignments = [
            _make_assignment(1, 101, on_time=True, pickup_distance=1.0, pickup_time=2.0),
            _make_assignment(2, 102, on_time=True, pickup_distance=2.0, pickup_time=4.0),
            _make_assignment(3, 103, on_time=True, pickup_distance=3.0, pickup_time=6.0),
        ]

        result = compute_epoch_metrics(
            assignments=assignments,
            riders=riders,
            active_rider_ids=[1, 2, 3],
        )

        assert result.total_orders == 3
        assert result.total_matched == 3
        assert result.total_fulfilled == 3
        assert result.total_cancelled == 0
        assert result.total_unmatched == 0
        assert result.fulfillment_rate == pytest.approx(1.0)
        assert result.cancellation_rate == pytest.approx(0.0)
        assert result.revenue_rate == pytest.approx(1.0)
        assert result.avg_pickup_distance == pytest.approx(2.0)
        assert result.avg_pickup_time == pytest.approx(4.0)
        assert result.avg_trip_distance == pytest.approx(7.0)


class TestComputeEpochMetricsNoneFulfilled:
    """Tests where all assignments are late (not on-time)."""

    def test_all_late(self) -> None:
        """All matched riders are late -> total_cancelled = total_matched."""
        riders = {
            1: _make_rider(1, reward=40.0, trip_distance=5.0),
            2: _make_rider(2, reward=50.0, trip_distance=7.0),
        }
        assignments = [
            _make_assignment(1, 101, on_time=False, pickup_distance=3.0, pickup_time=8.0),
            _make_assignment(2, 102, on_time=False, pickup_distance=4.0, pickup_time=10.0),
        ]

        result = compute_epoch_metrics(
            assignments=assignments,
            riders=riders,
            active_rider_ids=[1, 2],
        )

        assert result.total_orders == 2
        assert result.total_matched == 2
        assert result.total_fulfilled == 0
        assert result.total_cancelled == 2
        assert result.total_unmatched == 0
        assert result.fulfillment_rate == pytest.approx(0.0)
        assert result.cancellation_rate == pytest.approx(1.0)
        assert result.revenue_rate == pytest.approx(0.0)
        # Averages are still computed over matched
        assert result.avg_pickup_distance == pytest.approx(3.5)
        assert result.avg_pickup_time == pytest.approx(9.0)


class TestComputeEpochMetricsMixed:
    """Tests with mixed on-time and late assignments."""

    def test_mixed_fulfillment(self) -> None:
        """5 active riders, 4 matched (2 on-time, 2 late), 1 unmatched."""
        riders = {
            1: _make_rider(1, reward=40.0, trip_distance=5.0),
            2: _make_rider(2, reward=50.0, trip_distance=7.0),
            3: _make_rider(3, reward=30.0, trip_distance=4.0),
            4: _make_rider(4, reward=60.0, trip_distance=8.0),
            5: _make_rider(5, reward=20.0, trip_distance=3.0),
        }
        assignments = [
            _make_assignment(1, 101, on_time=True, pickup_distance=1.0, pickup_time=2.0),
            _make_assignment(2, 102, on_time=True, pickup_distance=2.0, pickup_time=4.0),
            _make_assignment(3, 103, on_time=False, pickup_distance=5.0, pickup_time=12.0),
            _make_assignment(4, 104, on_time=False, pickup_distance=6.0, pickup_time=15.0),
        ]
        # Rider 5 is unmatched

        result = compute_epoch_metrics(
            assignments=assignments,
            riders=riders,
            active_rider_ids=[1, 2, 3, 4, 5],
        )

        assert result.total_orders == 5
        assert result.total_matched == 4
        assert result.total_fulfilled == 2
        assert result.total_cancelled == 2
        assert result.total_unmatched == 1

        # fulfillment_rate = 2/5 = 0.4
        assert result.fulfillment_rate == pytest.approx(0.4)
        # cancellation_rate = 2/4 = 0.5
        assert result.cancellation_rate == pytest.approx(0.5)
        # revenue_rate = (40+50) / (40+50+30+60+20) = 90/200 = 0.45
        assert result.revenue_rate == pytest.approx(0.45)

        # avg_pickup_distance = (1+2+5+6)/4 = 3.5
        assert result.avg_pickup_distance == pytest.approx(3.5)
        # avg_pickup_time = (2+4+12+15)/4 = 8.25
        assert result.avg_pickup_time == pytest.approx(8.25)
        # avg_trip_distance = (5+7+4+8)/4 = 6.0
        assert result.avg_trip_distance == pytest.approx(6.0)


class TestComputeEpochMetricsPooling:
    """Tests for pooling-related metrics."""

    def test_pooling_rate(self) -> None:
        """num_pooled_orders and pooling_rate should reflect POOLING assignments."""
        riders = {
            1: _make_rider(1, reward=40.0),
            2: _make_rider(2, reward=50.0),
            3: _make_rider(3, reward=60.0),
        }
        assignments = [
            _make_assignment(1, 101, on_time=True, service_type=ServiceType.HAILING),
            _make_assignment(2, 102, on_time=True, service_type=ServiceType.POOLING),
            _make_assignment(3, 103, on_time=True, service_type=ServiceType.POOLING),
        ]

        result = compute_epoch_metrics(
            assignments=assignments,
            riders=riders,
            active_rider_ids=[1, 2, 3],
        )

        assert result.num_pooled_orders == 2
        assert result.pooling_rate == pytest.approx(2.0 / 3.0)

    def test_no_pooling(self) -> None:
        """All hailing -> pooling_rate = 0."""
        riders = {1: _make_rider(1)}
        assignments = [
            _make_assignment(1, 101, on_time=True, service_type=ServiceType.HAILING),
        ]

        result = compute_epoch_metrics(
            assignments=assignments,
            riders=riders,
            active_rider_ids=[1],
        )

        assert result.num_pooled_orders == 0
        assert result.pooling_rate == pytest.approx(0.0)


class TestComputeEpochMetricsDetour:
    """Tests for detour placeholders."""

    def test_detour_defaults_to_zero(self) -> None:
        """avg_detour_distance and avg_detour_time should default to 0."""
        riders = {1: _make_rider(1)}
        assignments = [_make_assignment(1, 101, on_time=True)]

        result = compute_epoch_metrics(
            assignments=assignments,
            riders=riders,
            active_rider_ids=[1],
        )

        assert result.avg_detour_distance == 0.0
        assert result.avg_detour_time == 0.0


# ===========================================================================
# aggregate_simulation_metrics tests
# ===========================================================================

class TestAggregateEmpty:
    """Tests for empty input."""

    def test_empty_epoch_list(self) -> None:
        """Empty epoch list -> default MetricsResult."""
        result = aggregate_simulation_metrics([])

        assert result.total_orders == 0
        assert result.total_matched == 0
        assert result.total_fulfilled == 0
        assert result.fulfillment_rate == 0.0


class TestAggregateSingleEpoch:
    """Tests with a single epoch."""

    def test_single_epoch_passthrough(self) -> None:
        """Single epoch -> aggregate should match the epoch metrics."""
        epoch = MetricsResult(
            total_orders=10,
            total_matched=8,
            total_fulfilled=6,
            total_cancelled=2,
            total_unmatched=2,
            fulfillment_rate=0.6,
            cancellation_rate=0.25,
            revenue_rate=0.7,
            avg_pickup_distance=2.5,
            avg_pickup_time=5.0,
            avg_trip_distance=6.0,
            avg_detour_distance=0.5,
            avg_detour_time=1.0,
            total_solve_time=0.3,
            num_pooled_orders=3,
            pooling_rate=0.375,
        )

        result = aggregate_simulation_metrics([epoch])

        assert result.total_orders == 10
        assert result.total_matched == 8
        assert result.total_fulfilled == 6
        assert result.total_cancelled == 2
        assert result.total_unmatched == 2
        # Rates recomputed from totals
        assert result.fulfillment_rate == pytest.approx(0.6)
        assert result.cancellation_rate == pytest.approx(0.25)
        assert result.revenue_rate == pytest.approx(0.7)
        assert result.avg_pickup_distance == pytest.approx(2.5)
        assert result.avg_pickup_time == pytest.approx(5.0)
        assert result.avg_trip_distance == pytest.approx(6.0)
        assert result.avg_detour_distance == pytest.approx(0.5)
        assert result.avg_detour_time == pytest.approx(1.0)
        assert result.total_solve_time == pytest.approx(0.3)
        assert result.num_pooled_orders == 3
        assert result.pooling_rate == pytest.approx(0.375)


class TestAggregateMultiEpoch:
    """Tests with multiple epochs."""

    def test_counts_are_summed(self) -> None:
        """Counts (orders, matched, fulfilled, etc.) should be summed."""
        epoch1 = MetricsResult(
            total_orders=10,
            total_matched=8,
            total_fulfilled=6,
            total_cancelled=2,
            total_unmatched=2,
            fulfillment_rate=0.6,
            cancellation_rate=0.25,
            revenue_rate=0.7,
            avg_pickup_distance=2.0,
            avg_pickup_time=4.0,
            avg_trip_distance=5.0,
            total_solve_time=0.1,
            num_pooled_orders=2,
            pooling_rate=0.25,
        )
        epoch2 = MetricsResult(
            total_orders=5,
            total_matched=4,
            total_fulfilled=4,
            total_cancelled=0,
            total_unmatched=1,
            fulfillment_rate=0.8,
            cancellation_rate=0.0,
            revenue_rate=0.9,
            avg_pickup_distance=1.0,
            avg_pickup_time=2.0,
            avg_trip_distance=7.0,
            total_solve_time=0.2,
            num_pooled_orders=1,
            pooling_rate=0.25,
        )

        result = aggregate_simulation_metrics([epoch1, epoch2])

        assert result.total_orders == 15
        assert result.total_matched == 12
        assert result.total_fulfilled == 10
        assert result.total_cancelled == 2
        assert result.total_unmatched == 3
        assert result.num_pooled_orders == 3
        assert result.total_solve_time == pytest.approx(0.3)

    def test_rates_recomputed_from_totals(self) -> None:
        """Rates should be recomputed from summed counts, not averaged."""
        epoch1 = MetricsResult(
            total_orders=10,
            total_matched=8,
            total_fulfilled=6,
            total_cancelled=2,
            total_unmatched=2,
            fulfillment_rate=0.6,
            cancellation_rate=0.25,
            revenue_rate=0.7,
            avg_pickup_distance=2.0,
            avg_pickup_time=4.0,
            avg_trip_distance=5.0,
            num_pooled_orders=2,
            pooling_rate=0.25,
        )
        epoch2 = MetricsResult(
            total_orders=5,
            total_matched=4,
            total_fulfilled=4,
            total_cancelled=0,
            total_unmatched=1,
            fulfillment_rate=0.8,
            cancellation_rate=0.0,
            revenue_rate=0.9,
            avg_pickup_distance=1.0,
            avg_pickup_time=2.0,
            avg_trip_distance=7.0,
            num_pooled_orders=1,
            pooling_rate=0.25,
        )

        result = aggregate_simulation_metrics([epoch1, epoch2])

        # fulfillment_rate = 10/15
        assert result.fulfillment_rate == pytest.approx(10.0 / 15.0)
        # cancellation_rate = 2/12
        assert result.cancellation_rate == pytest.approx(2.0 / 12.0)
        # pooling_rate = 3/12
        assert result.pooling_rate == pytest.approx(3.0 / 12.0)

    def test_averages_are_weighted_by_matched(self) -> None:
        """Average metrics should be weighted by total_matched per epoch."""
        epoch1 = MetricsResult(
            total_orders=10,
            total_matched=8,
            total_fulfilled=6,
            total_cancelled=2,
            total_unmatched=2,
            fulfillment_rate=0.6,
            cancellation_rate=0.25,
            revenue_rate=0.7,
            avg_pickup_distance=2.0,
            avg_pickup_time=4.0,
            avg_trip_distance=5.0,
        )
        epoch2 = MetricsResult(
            total_orders=5,
            total_matched=4,
            total_fulfilled=4,
            total_cancelled=0,
            total_unmatched=1,
            fulfillment_rate=0.8,
            cancellation_rate=0.0,
            revenue_rate=0.9,
            avg_pickup_distance=1.0,
            avg_pickup_time=2.0,
            avg_trip_distance=7.0,
        )

        result = aggregate_simulation_metrics([epoch1, epoch2])

        # Weighted avg_pickup_distance = (2.0*8 + 1.0*4) / (8+4) = 20/12
        assert result.avg_pickup_distance == pytest.approx(20.0 / 12.0)
        # Weighted avg_pickup_time = (4.0*8 + 2.0*4) / 12 = 40/12
        assert result.avg_pickup_time == pytest.approx(40.0 / 12.0)
        # Weighted avg_trip_distance = (5.0*8 + 7.0*4) / 12 = 68/12
        assert result.avg_trip_distance == pytest.approx(68.0 / 12.0)

    def test_revenue_rate_order_weighted(self) -> None:
        """Revenue rate should be weighted by total_orders per epoch."""
        epoch1 = MetricsResult(
            total_orders=10,
            total_matched=8,
            total_fulfilled=6,
            total_cancelled=2,
            total_unmatched=2,
            fulfillment_rate=0.6,
            cancellation_rate=0.25,
            revenue_rate=0.5,
            avg_pickup_distance=2.0,
            avg_pickup_time=4.0,
            avg_trip_distance=5.0,
        )
        epoch2 = MetricsResult(
            total_orders=10,
            total_matched=10,
            total_fulfilled=10,
            total_cancelled=0,
            total_unmatched=0,
            fulfillment_rate=1.0,
            cancellation_rate=0.0,
            revenue_rate=1.0,
            avg_pickup_distance=1.0,
            avg_pickup_time=2.0,
            avg_trip_distance=7.0,
        )

        result = aggregate_simulation_metrics([epoch1, epoch2])

        # revenue_rate = (0.5*10 + 1.0*10) / 20 = 15/20 = 0.75
        assert result.revenue_rate == pytest.approx(0.75)

    def test_all_epochs_zero_matched(self) -> None:
        """If no epoch has matched orders, averages should be 0."""
        epoch1 = MetricsResult(
            total_orders=5,
            total_matched=0,
            total_fulfilled=0,
            total_cancelled=0,
            total_unmatched=5,
            fulfillment_rate=0.0,
            cancellation_rate=0.0,
            revenue_rate=0.0,
            avg_pickup_distance=0.0,
            avg_pickup_time=0.0,
            avg_trip_distance=0.0,
        )
        epoch2 = MetricsResult(
            total_orders=3,
            total_matched=0,
            total_fulfilled=0,
            total_cancelled=0,
            total_unmatched=3,
            fulfillment_rate=0.0,
            cancellation_rate=0.0,
            revenue_rate=0.0,
            avg_pickup_distance=0.0,
            avg_pickup_time=0.0,
            avg_trip_distance=0.0,
        )

        result = aggregate_simulation_metrics([epoch1, epoch2])

        assert result.total_orders == 8
        assert result.total_matched == 0
        assert result.avg_pickup_distance == 0.0
        assert result.avg_pickup_time == 0.0
        assert result.avg_trip_distance == 0.0
        assert result.cancellation_rate == 0.0
        assert result.pooling_rate == 0.0

    def test_three_epochs_varying_sizes(self) -> None:
        """Three epochs with different sizes to test weighting correctness."""
        epoch1 = MetricsResult(
            total_orders=2,
            total_matched=2,
            total_fulfilled=2,
            total_cancelled=0,
            total_unmatched=0,
            fulfillment_rate=1.0,
            cancellation_rate=0.0,
            revenue_rate=1.0,
            avg_pickup_distance=1.0,
            avg_pickup_time=2.0,
            avg_trip_distance=3.0,
            total_solve_time=0.01,
            num_pooled_orders=0,
            pooling_rate=0.0,
        )
        epoch2 = MetricsResult(
            total_orders=4,
            total_matched=3,
            total_fulfilled=1,
            total_cancelled=2,
            total_unmatched=1,
            fulfillment_rate=0.25,
            cancellation_rate=2.0/3.0,
            revenue_rate=0.3,
            avg_pickup_distance=3.0,
            avg_pickup_time=6.0,
            avg_trip_distance=9.0,
            total_solve_time=0.02,
            num_pooled_orders=1,
            pooling_rate=1.0/3.0,
        )
        epoch3 = MetricsResult(
            total_orders=4,
            total_matched=1,
            total_fulfilled=1,
            total_cancelled=0,
            total_unmatched=3,
            fulfillment_rate=0.25,
            cancellation_rate=0.0,
            revenue_rate=0.2,
            avg_pickup_distance=5.0,
            avg_pickup_time=10.0,
            avg_trip_distance=15.0,
            total_solve_time=0.03,
            num_pooled_orders=1,
            pooling_rate=1.0,
        )

        result = aggregate_simulation_metrics([epoch1, epoch2, epoch3])

        assert result.total_orders == 10
        assert result.total_matched == 6
        assert result.total_fulfilled == 4
        assert result.total_cancelled == 2
        assert result.total_unmatched == 4
        assert result.num_pooled_orders == 2
        assert result.total_solve_time == pytest.approx(0.06)

        # fulfillment_rate = 4/10
        assert result.fulfillment_rate == pytest.approx(0.4)
        # cancellation_rate = 2/6
        assert result.cancellation_rate == pytest.approx(1.0/3.0)
        # pooling_rate = 2/6
        assert result.pooling_rate == pytest.approx(1.0/3.0)

        # avg_pickup_distance = (1.0*2 + 3.0*3 + 5.0*1) / 6 = 16/6
        assert result.avg_pickup_distance == pytest.approx(16.0 / 6.0)


# ===========================================================================
# Integration: compute then aggregate
# ===========================================================================

class TestMetricsIntegration:
    """End-to-end: compute epoch metrics, then aggregate."""

    def test_compute_then_aggregate(self) -> None:
        """Two epochs: compute individually, then aggregate."""
        # Epoch 1: 3 riders, 2 matched (both on-time)
        riders_1 = {
            1: _make_rider(1, reward=40.0, trip_distance=5.0),
            2: _make_rider(2, reward=50.0, trip_distance=7.0),
            3: _make_rider(3, reward=60.0, trip_distance=9.0),
        }
        assignments_1 = [
            _make_assignment(1, 101, on_time=True, pickup_distance=1.0, pickup_time=2.0),
            _make_assignment(2, 102, on_time=True, pickup_distance=2.0, pickup_time=4.0),
        ]
        epoch1 = compute_epoch_metrics(assignments_1, riders_1, [1, 2, 3])

        # Epoch 2: 2 riders, 2 matched (1 on-time, 1 late)
        riders_2 = {
            4: _make_rider(4, reward=30.0, trip_distance=4.0),
            5: _make_rider(5, reward=70.0, trip_distance=10.0),
        }
        assignments_2 = [
            _make_assignment(4, 103, on_time=True, pickup_distance=1.5, pickup_time=3.0),
            _make_assignment(5, 104, on_time=False, pickup_distance=5.0, pickup_time=12.0),
        ]
        epoch2 = compute_epoch_metrics(assignments_2, riders_2, [4, 5])

        # Verify individual epochs
        assert epoch1.total_orders == 3
        assert epoch1.total_matched == 2
        assert epoch1.total_fulfilled == 2
        assert epoch1.total_unmatched == 1

        assert epoch2.total_orders == 2
        assert epoch2.total_matched == 2
        assert epoch2.total_fulfilled == 1
        assert epoch2.total_cancelled == 1

        # Aggregate
        result = aggregate_simulation_metrics([epoch1, epoch2])

        assert result.total_orders == 5
        assert result.total_matched == 4
        assert result.total_fulfilled == 3
        assert result.total_cancelled == 1
        assert result.total_unmatched == 1

        # fulfillment_rate = 3/5
        assert result.fulfillment_rate == pytest.approx(0.6)
        # cancellation_rate = 1/4
        assert result.cancellation_rate == pytest.approx(0.25)

        # Weighted avg_pickup_distance = (1.0+2.0 + 1.5+5.0) / 4 = 9.5/4
        # epoch1: avg=1.5, matched=2  -> sum=3.0
        # epoch2: avg=3.25, matched=2 -> sum=6.5
        # total / 4 = 9.5/4
        assert result.avg_pickup_distance == pytest.approx(9.5 / 4.0)
