"""Integration tests for rolling-horizon dispatch and the experiment pipeline.

Covers:
    1. Rolling horizon with Integrated model (multi-epoch, valid assignments)
    2. Rolling horizon with Greedy model (no solver timeout)
    3. No double-assignment across epochs (driver per-epoch uniqueness)
    4. Expired riders are not reassigned in subsequent epochs
    5. Determinism (same seed -> same results)
    6. Experiment runner with static config (CSV output validation)
    7. Experiment runner with rolling config (CSV output validation)

Notes on instance sizing:
    The Integrated (hailing) model requires active_riders >= active_drivers
    within each epoch due to the cluster_quota constraint (Beta_k =
    num_drivers_in_cluster forces exactly that many matches).  When drivers
    outnumber riders in a rolling-horizon epoch the model becomes infeasible.
    To avoid this, Integrated tests use a 3:1 rider-to-driver arrival ratio
    with cluster_count=1 (no spatial partitioning).
"""

from __future__ import annotations

import csv
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.config import InstanceConfig, SpeedConfig
from src.data_types import (
    Assignment,
    EpochResult,
    SimulationResult,
)
from src.dispatch.rolling_horizon import run_rolling_horizon
from src.instance_generator import generate_rolling_instance
from src.speed_distribution import SpeedDistribution


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def rolling_instance_config() -> InstanceConfig:
    """Small rolling-horizon config: ~5 riders, ~3 drivers, 5 epochs.

    Used for Greedy tests where infeasibility is not a concern.
    """
    return InstanceConfig(
        num_riders=5,
        num_drivers=3,
        time_horizon=5.1,
        opt_interval=1.0,
        rider_arrival_rate=5.0,
        driver_arrival_rate=3.0,
        match_area=(3.0, 3.0),
        order_area=(15.0, 15.0),
        min_trip_distance=3.0,
        max_trip_distance=15.0,
        patience_range=(1.0, 10.0),
        discount_factor=0.85,
        cluster_count=2,
        driver_distribution="uniform",
        avg_travel_speed=4.13,
    )


@pytest.fixture
def integrated_rolling_config() -> InstanceConfig:
    """Rolling config safe for the Integrated model.

    High rider:driver ratio (3:1) and cluster_count=1 ensure that every
    epoch has at least as many active riders as drivers, preventing
    infeasibility in the cluster_quota constraint.
    """
    return InstanceConfig(
        num_riders=15,
        num_drivers=5,
        time_horizon=3.1,
        opt_interval=1.0,
        rider_arrival_rate=15.0,
        driver_arrival_rate=5.0,
        match_area=(3.0, 3.0),
        order_area=(15.0, 15.0),
        min_trip_distance=3.0,
        max_trip_distance=15.0,
        patience_range=(3.0, 10.0),
        discount_factor=0.85,
        cluster_count=1,
        driver_distribution="uniform",
        avg_travel_speed=4.13,
    )


@pytest.fixture
def short_patience_config() -> InstanceConfig:
    """Config with very short patience (1-2 min) to force rider expiry."""
    return InstanceConfig(
        num_riders=8,
        num_drivers=4,
        time_horizon=6.1,
        opt_interval=1.0,
        rider_arrival_rate=8.0,
        driver_arrival_rate=4.0,
        match_area=(3.0, 3.0),
        order_area=(15.0, 15.0),
        min_trip_distance=3.0,
        max_trip_distance=15.0,
        patience_range=(1.0, 2.0),
        discount_factor=0.85,
        cluster_count=1,
        driver_distribution="uniform",
        avg_travel_speed=4.13,
    )


@pytest.fixture
def speed_dist(speed_config_default) -> SpeedDistribution:
    """Build SpeedDistribution from the default 10-point SpeedConfig."""
    return SpeedDistribution(
        speed_levels=speed_config_default.speed_levels,
        cdf_values=speed_config_default.cdf_values,
    )


def _generate_and_run(
    config: InstanceConfig,
    speed_config: SpeedConfig,
    speed_dist: SpeedDistribution,
    model_type: str,
    seed: int = 42,
    mip_gap: float = 0.01,
    time_limit: float = 60.0,
    saa_scenarios: int = 5,
    cc_alpha: float = 0.80,
) -> tuple[
    SimulationResult,
    dict[int, object],
    dict[int, object],
    list[object],
]:
    """Generate a rolling instance and run rolling horizon dispatch.

    Returns the SimulationResult plus the generated riders, drivers, and events
    so tests can inspect them.
    """
    rng_instance = np.random.default_rng(seed)
    riders, drivers, events = generate_rolling_instance(
        config, speed_config, rng_instance,
    )

    rng_solver = np.random.default_rng(seed + 10000)
    result = run_rolling_horizon(
        model_type=model_type,
        riders=riders,
        drivers=drivers,
        arrival_events=events,
        speed_dist=speed_dist,
        config=config,
        mip_gap=mip_gap,
        time_limit=time_limit,
        rng=rng_solver,
        saa_scenarios=saa_scenarios,
        cc_alpha=cc_alpha,
    )
    return result, riders, drivers, events


# ---------------------------------------------------------------------------
# Test 1: Rolling horizon with Integrated model
# ---------------------------------------------------------------------------

class TestRollingHorizonIntegrated:
    """Integrated (hailing + pooling) model over a 3-epoch rolling horizon.

    Uses a high rider:driver ratio config with cluster_count=1 to prevent
    infeasibility when drivers outnumber riders in a given epoch.
    """

    def test_rolling_horizon_integrated(
        self,
        integrated_rolling_config,
        speed_config_default,
        speed_dist,
        gurobi_env,
    ) -> None:
        result, riders, drivers, events = _generate_and_run(
            config=integrated_rolling_config,
            speed_config=speed_config_default,
            speed_dist=speed_dist,
            model_type="Integrated",
        )

        # Returns a valid SimulationResult
        assert isinstance(result, SimulationResult)

        # Solve time is positive
        assert result.total_solve_time > 0.0

        # Exactly 3 epochs (time_horizon=3.1, opt_interval=1.0 -> int(3.1/1.0)=3)
        expected_epochs = int(integrated_rolling_config.time_horizon
                              / integrated_rolling_config.opt_interval)
        assert len(result.epoch_results) == expected_epochs, (
            f"Expected {expected_epochs} epochs, "
            f"got {len(result.epoch_results)}"
        )

        # Each epoch result is valid
        all_rider_ids = set(riders.keys())
        all_driver_ids = set(drivers.keys())
        for er in result.epoch_results:
            assert isinstance(er, EpochResult)
            assert er.solve_time >= 0.0
            for assignment in er.assignments:
                assert isinstance(assignment, Assignment)
                assert assignment.rider_id in all_rider_ids
                assert assignment.driver_id in all_driver_ids


# ---------------------------------------------------------------------------
# Test 2: Rolling horizon with Greedy model
# ---------------------------------------------------------------------------

class TestRollingHorizonGreedy:
    """Greedy benchmark over a rolling horizon -- should complete quickly."""

    def test_rolling_horizon_greedy(
        self,
        rolling_instance_config,
        speed_config_default,
        speed_dist,
        gurobi_env,
    ) -> None:
        result, riders, drivers, events = _generate_and_run(
            config=rolling_instance_config,
            speed_config=speed_config_default,
            speed_dist=speed_dist,
            model_type="Greedy",
        )

        assert isinstance(result, SimulationResult)
        expected_epochs = int(rolling_instance_config.time_horizon
                              / rolling_instance_config.opt_interval)
        assert len(result.epoch_results) == expected_epochs

        # Greedy should not time out on a small instance
        for er in result.epoch_results:
            assert er.solve_time < 30.0, (
                f"Epoch {er.epoch_index} took {er.solve_time:.2f}s, "
                "expected < 30s for greedy on a small instance"
            )


# ---------------------------------------------------------------------------
# Test 3: No double-assignment across epochs
# ---------------------------------------------------------------------------

class TestRollingHorizonNoDoubleAssignment:
    """Verify no driver is assigned more than once per epoch (hailing),
    and never reused across epochs."""

    def test_rolling_horizon_no_double_assignment(
        self,
        rolling_instance_config,
        speed_config_default,
        speed_dist,
        gurobi_env,
    ) -> None:
        # Use Greedy which handles arbitrary rider/driver counts gracefully
        result, riders, drivers, events = _generate_and_run(
            config=rolling_instance_config,
            speed_config=speed_config_default,
            speed_dist=speed_dist,
            model_type="Greedy",
        )

        for er in result.epoch_results:
            # Count assignments per driver in this epoch.
            # Greedy assigns at most 1 hailing + 1 pooling per driver => max 2.
            driver_counts: dict[int, int] = defaultdict(int)
            for assignment in er.assignments:
                driver_counts[assignment.driver_id] += 1

            for driver_id, count in driver_counts.items():
                assert count <= 2, (
                    f"Epoch {er.epoch_index}: driver {driver_id} assigned "
                    f"{count} times (max 2 with pooling)"
                )

        # Across all epochs: once a driver is assigned they should not
        # reappear in a later epoch.
        assigned_drivers: set[int] = set()
        for er in result.epoch_results:
            epoch_driver_ids = {a.driver_id for a in er.assignments}
            overlap = assigned_drivers & epoch_driver_ids
            assert len(overlap) == 0, (
                f"Epoch {er.epoch_index}: drivers {overlap} were already "
                f"assigned in a previous epoch"
            )
            assigned_drivers.update(epoch_driver_ids)


# ---------------------------------------------------------------------------
# Test 4: Expired riders not reassigned
# ---------------------------------------------------------------------------

class TestRollingHorizonExpiredRiders:
    """Riders who expire (patience runs out) must not be assigned later."""

    def test_rolling_horizon_expired_riders_not_reassigned(
        self,
        short_patience_config,
        speed_config_default,
        speed_dist,
        gurobi_env,
    ) -> None:
        result, riders, drivers, events = _generate_and_run(
            config=short_patience_config,
            speed_config=speed_config_default,
            speed_dist=speed_dist,
            model_type="Greedy",
            seed=123,
        )

        # Replay the rolling horizon logic to identify which riders should be
        # expired by each epoch.  Then verify none of them appear in
        # subsequent assignments.
        dt = short_patience_config.opt_interval
        all_assigned_rider_ids: set[int] = set()

        for er in result.epoch_results:
            epoch_time = (er.epoch_index + 1) * dt

            for assignment in er.assignments:
                rider = riders[assignment.rider_id]

                # This rider must not have expired before this epoch
                expired_time = rider.arrival_time + rider.patience
                assert epoch_time <= expired_time, (
                    f"Rider {assignment.rider_id} expired at "
                    f"t={expired_time:.1f} but was assigned at epoch "
                    f"time t={epoch_time:.1f}"
                )

                # This rider must not have been assigned in a previous epoch
                assert assignment.rider_id not in all_assigned_rider_ids, (
                    f"Rider {assignment.rider_id} was already assigned in a "
                    f"previous epoch but appeared again in epoch "
                    f"{er.epoch_index}"
                )

            # Track assigned riders
            for assignment in er.assignments:
                all_assigned_rider_ids.add(assignment.rider_id)


# ---------------------------------------------------------------------------
# Test 5: Determinism
# ---------------------------------------------------------------------------

class TestRollingHorizonDeterministic:
    """Same seed produces identical assignment counts."""

    def test_rolling_horizon_deterministic(
        self,
        rolling_instance_config,
        speed_config_default,
        speed_dist,
        gurobi_env,
    ) -> None:
        result1, _, _, _ = _generate_and_run(
            config=rolling_instance_config,
            speed_config=speed_config_default,
            speed_dist=speed_dist,
            model_type="Greedy",
            seed=99,
        )

        result2, _, _, _ = _generate_and_run(
            config=rolling_instance_config,
            speed_config=speed_config_default,
            speed_dist=speed_dist,
            model_type="Greedy",
            seed=99,
        )

        # Same number of epochs
        assert len(result1.epoch_results) == len(result2.epoch_results)

        # Same number of assignments per epoch
        for er1, er2 in zip(result1.epoch_results, result2.epoch_results):
            assert len(er1.assignments) == len(er2.assignments), (
                f"Epoch {er1.epoch_index}: "
                f"run1 has {len(er1.assignments)} assignments, "
                f"run2 has {len(er2.assignments)}"
            )

        # Same total assignments
        total1 = sum(len(er.assignments) for er in result1.epoch_results)
        total2 = sum(len(er.assignments) for er in result2.epoch_results)
        assert total1 == total2

        # Same (rider_id, driver_id) pairs per epoch
        for er1, er2 in zip(result1.epoch_results, result2.epoch_results):
            pairs1 = sorted(
                (a.rider_id, a.driver_id) for a in er1.assignments
            )
            pairs2 = sorted(
                (a.rider_id, a.driver_id) for a in er2.assignments
            )
            assert pairs1 == pairs2, (
                f"Epoch {er1.epoch_index}: assignments differ between runs"
            )


# ---------------------------------------------------------------------------
# Test 6: Experiment runner with static config
# ---------------------------------------------------------------------------

def _write_yaml(path: Path, data: dict) -> str:
    """Write a YAML config file and return its string path."""
    with open(path, "w", encoding="utf-8") as fh:
        yaml.dump(data, fh, default_flow_style=False)
    return str(path)


class TestExperimentRunnerStatic:
    """Run the experiment pipeline with a static (single-epoch) config."""

    def test_experiment_runner_static(
        self, tmp_path, gurobi_env,
    ) -> None:
        from experiments.run_experiment import run_experiment

        output_dir = str(tmp_path / "results_static")
        config_data = {
            "experiment_name": "test_static",
            "base_seed": 42,
            "num_replications": 2,
            "mip_gap": 0.01,
            "time_limit": 60,
            "output_dir": output_dir,
            "saa_scenarios": 5,
            "cc_alpha": 0.80,
            "instance": {
                "num_riders": 5,
                "num_drivers": 3,
                "time_horizon": 1.0,
                "opt_interval": 1.0,
                "rider_arrival_rate": 5,
                "driver_arrival_rate": 3,
                "match_area": [3.0, 3.0],
                "order_area": [15.0, 15.0],
                "min_trip_distance": 3.0,
                "max_trip_distance": 15.0,
                "patience_range": [1.0, 10.0],
                "discount_factor": 0.85,
                "cluster_count": 2,
                "driver_distribution": "uniform",
                "avg_travel_speed": 4.13,
            },
            "speed": "default",
            "model_types": ["Integrated"],
        }

        config_path = _write_yaml(tmp_path / "test_static.yaml", config_data)
        csv_path = run_experiment(config_path)

        # Returns a valid path
        assert csv_path is not None
        assert os.path.isfile(csv_path), f"CSV file not found: {csv_path}"

        # Read CSV and validate contents
        with open(csv_path, "r", newline="") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)

        # 2 replications * 1 model_type = 2 rows
        assert len(rows) == 2, f"Expected 2 rows, got {len(rows)}"

        # Check expected columns
        expected_columns = {
            "experiment", "replication", "seed", "model_type",
            "num_riders", "num_drivers", "cluster_count",
            "solve_time", "total_orders", "total_matched",
            "fulfillment_rate",
        }
        actual_columns = set(rows[0].keys())
        missing = expected_columns - actual_columns
        assert not missing, f"Missing columns: {missing}"

        # Validate content values
        for row in rows:
            assert row["experiment"] == "test_static"
            assert row["model_type"] == "Integrated"
            assert int(row["num_riders"]) == 5
            assert int(row["num_drivers"]) == 3


# ---------------------------------------------------------------------------
# Test 7: Experiment runner with rolling config
# ---------------------------------------------------------------------------

class TestExperimentRunnerRolling:
    """Run the experiment pipeline with a rolling-horizon config.

    Uses a high rider:driver ratio with cluster_count=1 and Greedy model
    to exercise the rolling experiment path without triggering infeasibility.
    """

    def test_experiment_runner_rolling(
        self, tmp_path, gurobi_env,
    ) -> None:
        from experiments.run_experiment import run_experiment

        output_dir = str(tmp_path / "results_rolling")
        config_data = {
            "experiment_name": "test_rolling",
            "base_seed": 42,
            "num_replications": 2,
            "mip_gap": 0.01,
            "time_limit": 60,
            "output_dir": output_dir,
            "saa_scenarios": 5,
            "cc_alpha": 0.80,
            "instance": {
                "num_riders": 15,
                "num_drivers": 5,
                "time_horizon": 3.1,
                "opt_interval": 1.0,
                "rider_arrival_rate": 15,
                "driver_arrival_rate": 5,
                "match_area": [3.0, 3.0],
                "order_area": [15.0, 15.0],
                "min_trip_distance": 3.0,
                "max_trip_distance": 15.0,
                "patience_range": [3.0, 10.0],
                "discount_factor": 0.85,
                "cluster_count": 1,
                "driver_distribution": "uniform",
                "avg_travel_speed": 4.13,
            },
            "speed": "default",
            "model_types": ["Greedy", "Integrated"],
        }

        config_path = _write_yaml(tmp_path / "test_rolling.yaml", config_data)
        csv_path = run_experiment(config_path)

        # Returns a valid path
        assert csv_path is not None
        assert os.path.isfile(csv_path), f"CSV file not found: {csv_path}"

        # Read CSV and validate contents
        with open(csv_path, "r", newline="") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)

        # 2 replications * 2 model_types = 4 rows
        assert len(rows) == 4, f"Expected 4 rows, got {len(rows)}"

        # Check expected columns for rolling experiments
        expected_columns = {
            "experiment", "replication", "seed", "model_type",
            "num_riders", "num_drivers", "total_solve_time",
            "num_epochs",
        }
        actual_columns = set(rows[0].keys())
        missing = expected_columns - actual_columns
        assert not missing, f"Missing columns: {missing}"

        # Both model types must be present
        model_types_seen = {row["model_type"] for row in rows}
        assert model_types_seen == {"Greedy", "Integrated"}, (
            f"Expected models {{'Greedy', 'Integrated'}}, "
            f"got {model_types_seen}"
        )

        # Each row should have valid values
        for row in rows:
            assert row["experiment"] == "test_rolling"
            # 3 epochs expected (time_horizon=3.1 / opt_interval=1.0)
            assert int(row["num_epochs"]) == 3, (
                f"Expected 3 epochs, got {row['num_epochs']}"
            )
