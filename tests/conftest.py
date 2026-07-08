"""Shared test fixtures for the ride-pooling dispatch system."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import InstanceConfig, SpeedConfig, ExperimentConfig
from src.data_types import Rider, Driver


# ---------------------------------------------------------------------------
# Speed distribution fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def speed_config_default() -> SpeedConfig:
    """The standard 10-point speed distribution from the paper."""
    return SpeedConfig.default_10pt()


# ---------------------------------------------------------------------------
# Instance config fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def small_instance_config() -> InstanceConfig:
    """Small instance for fast unit tests: 5 riders, 3 drivers."""
    return InstanceConfig(
        num_riders=5,
        num_drivers=3,
        time_horizon=10.0,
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
def medium_instance_config() -> InstanceConfig:
    """Medium instance matching the paper's N=30, M=20 setup."""
    return InstanceConfig(
        num_riders=30,
        num_drivers=20,
        time_horizon=30.1,
        opt_interval=1.0,
        rider_arrival_rate=30.0,
        driver_arrival_rate=20.0,
        match_area=(3.0, 3.0),
        order_area=(15.0, 15.0),
        min_trip_distance=3.0,
        max_trip_distance=15.0,
        patience_range=(1.0, 10.0),
        discount_factor=0.85,
        cluster_count=4,
        driver_distribution="uniform",
        avg_travel_speed=4.13,
    )


# ---------------------------------------------------------------------------
# Deterministic RNG fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def rng() -> np.random.Generator:
    """Deterministic random number generator with seed=42."""
    return np.random.default_rng(42)


# ---------------------------------------------------------------------------
# Pre-built small rider/driver sets
# ---------------------------------------------------------------------------

@pytest.fixture
def small_riders() -> dict[int, Rider]:
    """5 riders with known coordinates for deterministic testing."""
    return {
        1: Rider(id=1, arrival_time=0.0, patience=5.0,
                 origin=(0.5, 0.5), destination=(5.0, 5.0),
                 trip_distance=6.36, reward=40.0, reward_discounted=34.0),
        2: Rider(id=2, arrival_time=0.0, patience=3.0,
                 origin=(-0.5, 0.5), destination=(-4.0, 4.0),
                 trip_distance=5.70, reward=36.0, reward_discounted=30.6),
        3: Rider(id=3, arrival_time=0.0, patience=7.0,
                 origin=(1.0, -1.0), destination=(6.0, -6.0),
                 trip_distance=7.07, reward=44.0, reward_discounted=37.4),
        4: Rider(id=4, arrival_time=0.0, patience=2.0,
                 origin=(-1.0, -0.5), destination=(-5.0, -3.0),
                 trip_distance=4.72, reward=32.0, reward_discounted=27.2),
        5: Rider(id=5, arrival_time=0.0, patience=8.0,
                 origin=(0.0, 0.0), destination=(3.0, 4.0),
                 trip_distance=5.0, reward=34.0, reward_discounted=28.9),
    }


@pytest.fixture
def small_drivers() -> dict[int, Driver]:
    """3 drivers with known coordinates for deterministic testing."""
    return {
        1: Driver(id=1, arrival_time=0.0, speed=4.0, origin=(0.3, 0.3), wait_time=5.0),
        2: Driver(id=2, arrival_time=0.0, speed=3.0, origin=(-0.8, 0.2), wait_time=5.0),
        3: Driver(id=3, arrival_time=0.0, speed=5.0, origin=(0.5, -0.5), wait_time=5.0),
    }


# ---------------------------------------------------------------------------
# Gurobi environment fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def gurobi_env():
    """Check that Gurobi is available and properly licensed."""
    try:
        import gurobipy as gp
        env = gp.Env()
        return env
    except Exception:
        pytest.skip("Gurobi not available or not licensed")
