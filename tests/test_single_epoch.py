"""Integration tests for the single-epoch dispatch pipeline.

Covers the full dispatch lifecycle for all model types:
    - Integrated (hailing + pooling two-stage)
    - OnlyHail (hailing-only)
    - Greedy (nearest-driver heuristic)
    - SAA (sample average approximation)
    - CC (chance-constrained)
    - Deterministic (two-stage with degenerate single-point speed)

Tests verify:
    - Return type (EpochResult)
    - Assignment validity (rider/driver IDs, service types, no double-assignment)
    - Edge cases (empty riders, empty drivers, unknown model type)
    - Determinism (same inputs -> same outputs)
    - Metrics pipeline integration (assignments -> MetricsResult)
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from src.data_types import (
    Assignment,
    EpochResult,
    MetricsResult,
    Rider,
    ServiceType,
)
from src.dispatch.single_epoch import run_single_epoch
from src.evaluation.metrics import compute_epoch_metrics
from src.speed_distribution import SpeedDistribution


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def speed_dist(speed_config_default) -> SpeedDistribution:
    """Build SpeedDistribution from the default 10-point SpeedConfig."""
    return SpeedDistribution(
        speed_levels=speed_config_default.speed_levels,
        cdf_values=speed_config_default.cdf_values,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _assert_valid_epoch_result(
    result: EpochResult,
    riders: dict[int, Rider],
    drivers: dict,
) -> None:
    """Shared assertions for a valid EpochResult."""
    assert isinstance(result, EpochResult)

    rider_id_set = set(riders.keys())
    driver_id_set = set(drivers.keys())

    for assignment in result.assignments:
        assert isinstance(assignment, Assignment)
        assert assignment.rider_id in rider_id_set, (
            f"rider_id {assignment.rider_id} not in riders"
        )
        assert assignment.driver_id in driver_id_set, (
            f"driver_id {assignment.driver_id} not in drivers"
        )
        assert assignment.service_type in (ServiceType.HAILING, ServiceType.POOLING)


def _assert_no_driver_double_assignment(assignments: list[Assignment]) -> None:
    """Assert that no driver is assigned to more than one rider (hailing).

    For pooling assignments, a driver may serve two riders (shared ride),
    but should appear at most twice total across hailing + pooling.
    Here we verify no driver appears more than twice.
    """
    driver_counts = Counter(a.driver_id for a in assignments)
    for driver_id, count in driver_counts.items():
        assert count <= 2, (
            f"Driver {driver_id} assigned {count} times (max 2 with pooling)"
        )


# ---------------------------------------------------------------------------
# Test 1: Integrated model
# ---------------------------------------------------------------------------

class TestSingleEpochIntegrated:
    """Integration test for model_type='Integrated' (hailing + pooling)."""

    def test_single_epoch_integrated(
        self, small_riders, small_drivers, speed_dist, rng, gurobi_env,
    ) -> None:
        result = run_single_epoch(
            model_type="Integrated",
            riders=small_riders,
            drivers=small_drivers,
            cluster_count=2,
            match_time=0.0,
            speed_dist=speed_dist,
            rng=rng,
        )

        assert isinstance(result, EpochResult)
        assert len(result.assignments) > 0, "Integrated should produce assignments"
        _assert_valid_epoch_result(result, small_riders, small_drivers)
        assert result.solve_time > 0.0
        _assert_no_driver_double_assignment(result.assignments)

        # Every assignment must be HAILING or POOLING
        for assignment in result.assignments:
            assert assignment.service_type in (
                ServiceType.HAILING,
                ServiceType.POOLING,
            )


# ---------------------------------------------------------------------------
# Test 2: OnlyHail model
# ---------------------------------------------------------------------------

class TestSingleEpochOnlyHail:
    """Integration test for model_type='OnlyHail'."""

    def test_single_epoch_only_hail(
        self, small_riders, small_drivers, speed_dist, rng, gurobi_env,
    ) -> None:
        result = run_single_epoch(
            model_type="OnlyHail",
            riders=small_riders,
            drivers=small_drivers,
            cluster_count=2,
            match_time=0.0,
            speed_dist=speed_dist,
            rng=rng,
        )

        assert isinstance(result, EpochResult)
        _assert_valid_epoch_result(result, small_riders, small_drivers)

        # OnlyHail should produce only HAILING assignments
        for assignment in result.assignments:
            assert assignment.service_type == ServiceType.HAILING, (
                f"OnlyHail produced {assignment.service_type}, expected HAILING"
            )

        # No driver double-assignment in hailing-only mode
        driver_ids = [a.driver_id for a in result.assignments]
        assert len(driver_ids) == len(set(driver_ids)), (
            "OnlyHail should not assign the same driver twice"
        )


# ---------------------------------------------------------------------------
# Test 3: Greedy model
# ---------------------------------------------------------------------------

class TestSingleEpochGreedy:
    """Integration test for model_type='Greedy'."""

    def test_single_epoch_greedy(
        self, small_riders, small_drivers, speed_dist, rng, gurobi_env,
    ) -> None:
        result = run_single_epoch(
            model_type="Greedy",
            riders=small_riders,
            drivers=small_drivers,
            cluster_count=2,
            match_time=0.0,
            speed_dist=speed_dist,
            rng=rng,
        )

        assert isinstance(result, EpochResult)
        _assert_valid_epoch_result(result, small_riders, small_drivers)

        # No driver double-assignment
        _assert_no_driver_double_assignment(result.assignments)


# ---------------------------------------------------------------------------
# Test 4: SAA model
# ---------------------------------------------------------------------------

class TestSingleEpochSAA:
    """Integration test for model_type='SAA'."""

    def test_single_epoch_saa(
        self, small_riders, small_drivers, speed_dist, rng, gurobi_env,
    ) -> None:
        result = run_single_epoch(
            model_type="SAA",
            riders=small_riders,
            drivers=small_drivers,
            cluster_count=2,
            match_time=0.0,
            speed_dist=speed_dist,
            rng=rng,
            saa_scenarios=10,
        )

        assert isinstance(result, EpochResult)
        _assert_valid_epoch_result(result, small_riders, small_drivers)
        _assert_no_driver_double_assignment(result.assignments)


# ---------------------------------------------------------------------------
# Test 5: Chance-Constrained model
# ---------------------------------------------------------------------------

class TestSingleEpochCC:
    """Integration test for model_type='CC'."""

    def test_single_epoch_cc(
        self, small_riders, small_drivers, speed_dist, rng, gurobi_env,
    ) -> None:
        result = run_single_epoch(
            model_type="CC",
            riders=small_riders,
            drivers=small_drivers,
            cluster_count=2,
            match_time=0.0,
            speed_dist=speed_dist,
            rng=rng,
            cc_alpha=0.80,
        )

        assert isinstance(result, EpochResult)
        _assert_valid_epoch_result(result, small_riders, small_drivers)

        # CC may produce fewer matches due to the reliability threshold,
        # but any match made must still be valid
        _assert_no_driver_double_assignment(result.assignments)


# ---------------------------------------------------------------------------
# Test 6: Empty riders
# ---------------------------------------------------------------------------

class TestSingleEpochEmptyRiders:
    """Edge case: no riders should produce zero assignments."""

    def test_single_epoch_empty_riders(
        self, small_drivers, speed_dist, rng,
    ) -> None:
        result = run_single_epoch(
            model_type="Integrated",
            riders={},
            drivers=small_drivers,
            cluster_count=2,
            match_time=0.0,
            speed_dist=speed_dist,
            rng=rng,
        )

        assert isinstance(result, EpochResult)
        assert result.assignments == []
        assert result.num_riders == 0
        assert result.num_drivers == len(small_drivers)


# ---------------------------------------------------------------------------
# Test 7: Empty drivers
# ---------------------------------------------------------------------------

class TestSingleEpochEmptyDrivers:
    """Edge case: no drivers should produce zero assignments."""

    def test_single_epoch_empty_drivers(
        self, small_riders, speed_dist, rng,
    ) -> None:
        result = run_single_epoch(
            model_type="Integrated",
            riders=small_riders,
            drivers={},
            cluster_count=2,
            match_time=0.0,
            speed_dist=speed_dist,
            rng=rng,
        )

        assert isinstance(result, EpochResult)
        assert result.assignments == []
        assert result.num_riders == len(small_riders)
        assert result.num_drivers == 0


# ---------------------------------------------------------------------------
# Test 8: Unknown model type
# ---------------------------------------------------------------------------

class TestSingleEpochUnknownModel:
    """Invalid model_type should raise ValueError."""

    def test_single_epoch_unknown_model(
        self, small_riders, small_drivers, speed_dist, rng,
    ) -> None:
        with pytest.raises(ValueError, match="Unknown model_type"):
            run_single_epoch(
                model_type="Unknown",
                riders=small_riders,
                drivers=small_drivers,
                cluster_count=2,
                match_time=0.0,
                speed_dist=speed_dist,
                rng=rng,
            )


# ---------------------------------------------------------------------------
# Test 9: Determinism
# ---------------------------------------------------------------------------

class TestSingleEpochDeterministic:
    """Same inputs with same RNG seed should produce identical results."""

    def test_single_epoch_deterministic(
        self, small_riders, small_drivers, speed_dist, gurobi_env,
    ) -> None:
        common_kwargs = dict(
            model_type="Integrated",
            riders=small_riders,
            drivers=small_drivers,
            cluster_count=2,
            match_time=0.0,
            speed_dist=speed_dist,
        )

        rng1 = np.random.default_rng(42)
        result1 = run_single_epoch(**common_kwargs, rng=rng1)

        rng2 = np.random.default_rng(42)
        result2 = run_single_epoch(**common_kwargs, rng=rng2)

        # Sort assignments by rider_id for stable comparison
        sorted1 = sorted(
            [(a.rider_id, a.driver_id) for a in result1.assignments]
        )
        sorted2 = sorted(
            [(a.rider_id, a.driver_id) for a in result2.assignments]
        )

        assert sorted1 == sorted2, (
            f"Determinism failed: run1={sorted1}, run2={sorted2}"
        )


# ---------------------------------------------------------------------------
# Test 10: Metrics pipeline integration
# ---------------------------------------------------------------------------

class TestSingleEpochMetricsPipeline:
    """Run dispatch then compute metrics to verify end-to-end pipeline."""

    def test_single_epoch_metrics_pipeline(
        self, small_riders, small_drivers, speed_dist, rng, gurobi_env,
    ) -> None:
        result = run_single_epoch(
            model_type="Integrated",
            riders=small_riders,
            drivers=small_drivers,
            cluster_count=2,
            match_time=0.0,
            speed_dist=speed_dist,
            rng=rng,
        )

        active_rider_ids = list(small_riders.keys())
        metrics = compute_epoch_metrics(
            assignments=result.assignments,
            riders=small_riders,
            active_rider_ids=active_rider_ids,
        )

        assert isinstance(metrics, MetricsResult)
        assert metrics.total_orders == 5, (
            f"Expected 5 total orders, got {metrics.total_orders}"
        )
        # With 3 drivers: hailing matches up to 3 riders, pooling can add
        # up to 2 more (one secondary rider per matched driver, limited by
        # unmatched riders).  Total matched <= 5.
        assert metrics.total_matched <= 5, (
            f"At most 5 riders can be matched (3 hailing + 2 pooling), "
            f"got {metrics.total_matched}"
        )
        assert metrics.total_matched >= 0
        assert metrics.total_unmatched == metrics.total_orders - metrics.total_matched
        assert 0.0 <= metrics.fulfillment_rate <= 1.0
        assert 0.0 <= metrics.cancellation_rate <= 1.0
        assert 0.0 <= metrics.pooling_rate <= 1.0


# ---------------------------------------------------------------------------
# Test 11: Deterministic model (two-stage with degenerate speed)
# ---------------------------------------------------------------------------

class TestSingleEpochDeterministicModel:
    """Integration test for model_type='Deterministic'.

    The Deterministic benchmark uses a degenerate speed distribution at E[V]
    and runs the full two-stage Integrated pipeline.
    """

    def test_single_epoch_deterministic_model(
        self, small_riders, small_drivers, speed_dist, rng, gurobi_env,
    ) -> None:
        result = run_single_epoch(
            model_type="Deterministic",
            riders=small_riders,
            drivers=small_drivers,
            cluster_count=2,
            match_time=0.0,
            speed_dist=speed_dist,
            rng=rng,
        )

        assert isinstance(result, EpochResult)
        _assert_valid_epoch_result(result, small_riders, small_drivers)
        assert result.solve_time > 0.0
        _assert_no_driver_double_assignment(result.assignments)

        # Assignments should be HAILING or POOLING (same as Integrated)
        for assignment in result.assignments:
            assert assignment.service_type in (
                ServiceType.HAILING,
                ServiceType.POOLING,
            )


# ---------------------------------------------------------------------------
# Test 12: _make_deterministic_speed_dist unit test
# ---------------------------------------------------------------------------

class TestMakeDeterministicSpeedDist:
    """Unit tests for the degenerate speed distribution constructor."""

    def test_expected_speed_preserved(self, speed_dist) -> None:
        """The deterministic distribution should have E[V] equal to the original."""
        from src.dispatch.single_epoch import _make_deterministic_speed_dist

        det = _make_deterministic_speed_dist(speed_dist)
        assert np.isclose(det.expected_speed, speed_dist.expected_speed, atol=1e-6)

    def test_all_mass_at_expected_speed(self, speed_dist) -> None:
        """PMF should place all mass at E[V] (second level)."""
        from src.dispatch.single_epoch import _make_deterministic_speed_dist

        det = _make_deterministic_speed_dist(speed_dist)
        pmf = det.pmf
        assert len(pmf) == 2
        assert np.isclose(pmf[0], 0.0, atol=1e-12), "Dummy level should have zero mass"
        assert np.isclose(pmf[1], 1.0, atol=1e-12), "E[V] level should have all mass"

    def test_phi_is_binary(self, speed_dist) -> None:
        """With a single-point distribution, phi should be 0 or 1."""
        from src.dispatch.single_epoch import _make_deterministic_speed_dist

        det = _make_deterministic_speed_dist(speed_dist)
        ev = speed_dist.expected_speed

        # Case: travel time < patience => phi = 1.0
        assert det.phi(1.0, ev + 1.0) == 1.0
        # Case: travel time > patience => phi = 0.0
        assert det.phi(1.0, ev - 1.0) == 0.0
        # Case: distance = 0 => phi = 1.0 always
        assert det.phi(0.0, 0.5) == 1.0

    def test_two_speed_levels(self, speed_dist) -> None:
        """Deterministic dist should have exactly 2 speed levels."""
        from src.dispatch.single_epoch import _make_deterministic_speed_dist

        det = _make_deterministic_speed_dist(speed_dist)
        assert det.num_levels == 2
