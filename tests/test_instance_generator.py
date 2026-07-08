"""Tests for the instance_generator module.

Covers:
- Static instance generation (correct sizes, spatial bounds, trip distances)
- Rolling instance generation (Poisson arrivals, event ordering)
- Reproducibility with fixed seeds
- Edge cases (single rider/driver, tight spatial constraints)
- Uneven driver distribution
- Reward calculation correctness
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.config import InstanceConfig, SpeedConfig, default_instance_config
from src.data_types import ArrivalEvent, Driver, Rider
from src.instance_generator import (
    _compute_reward,
    _generate_driver,
    _generate_rider,
    _is_inside_match_area,
    _sample_destination,
    _sample_driver_origin,
    _sample_driver_speed,
    _sample_patience,
    generate_rolling_instance,
    generate_static_instance,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def default_config() -> InstanceConfig:
    return default_instance_config()


@pytest.fixture
def speed_config() -> SpeedConfig:
    return SpeedConfig.default_10pt()


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


@pytest.fixture
def small_config() -> InstanceConfig:
    """Minimal config for fast tests."""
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
    )


# ---------------------------------------------------------------------------
# _is_inside_match_area
# ---------------------------------------------------------------------------

class TestIsInsideMatchArea:

    def test_origin_is_inside(self) -> None:
        assert _is_inside_match_area(0.0, 0.0, 1.5, 1.5) is True

    def test_corner_is_on_boundary(self) -> None:
        assert _is_inside_match_area(1.5, 1.5, 1.5, 1.5) is True

    def test_outside_x(self) -> None:
        assert _is_inside_match_area(2.0, 0.0, 1.5, 1.5) is False

    def test_outside_y(self) -> None:
        assert _is_inside_match_area(0.0, -2.0, 1.5, 1.5) is False

    def test_negative_boundary(self) -> None:
        assert _is_inside_match_area(-1.5, -1.5, 1.5, 1.5) is True

    def test_just_outside(self) -> None:
        assert _is_inside_match_area(1.5001, 0.0, 1.5, 1.5) is False


# ---------------------------------------------------------------------------
# _compute_reward
# ---------------------------------------------------------------------------

class TestComputeReward:

    def test_formula_matches_paper(self, default_config: InstanceConfig) -> None:
        """reward = 14 + 0.7 * d * 4.13 + 2.3 * d"""
        trip_dist = 5.0
        expected = 14.0 + 0.7 * 5.0 * 4.13 + 2.3 * 5.0
        result = _compute_reward(trip_dist, default_config)
        assert abs(result - expected) < 1e-10

    def test_zero_distance(self, default_config: InstanceConfig) -> None:
        result = _compute_reward(0.0, default_config)
        assert result == default_config.base_fee

    def test_reward_increases_with_distance(
        self, default_config: InstanceConfig,
    ) -> None:
        r1 = _compute_reward(3.0, default_config)
        r2 = _compute_reward(10.0, default_config)
        assert r2 > r1


# ---------------------------------------------------------------------------
# _sample_patience
# ---------------------------------------------------------------------------

class TestSamplePatience:

    def test_within_range(self, default_config: InstanceConfig) -> None:
        rng = np.random.default_rng(0)
        for _ in range(200):
            val = _sample_patience(default_config, rng)
            assert 1.0 <= val <= 10.0

    def test_integer_valued(self, default_config: InstanceConfig) -> None:
        rng = np.random.default_rng(0)
        for _ in range(200):
            val = _sample_patience(default_config, rng)
            assert val == int(val)

    def test_all_values_reachable(self, default_config: InstanceConfig) -> None:
        rng = np.random.default_rng(0)
        values = {_sample_patience(default_config, rng) for _ in range(1000)}
        expected = {float(v) for v in range(1, 11)}
        assert values == expected


# ---------------------------------------------------------------------------
# _sample_driver_speed
# ---------------------------------------------------------------------------

class TestSampleDriverSpeed:

    def test_speed_in_valid_levels(self, speed_config: SpeedConfig) -> None:
        rng = np.random.default_rng(0)
        valid = set(speed_config.speed_levels)
        for _ in range(200):
            speed = _sample_driver_speed(speed_config, rng)
            assert speed in valid

    def test_all_speeds_reachable(self, speed_config: SpeedConfig) -> None:
        rng = np.random.default_rng(0)
        speeds = {_sample_driver_speed(speed_config, rng) for _ in range(5000)}
        assert speeds == set(speed_config.speed_levels)


# ---------------------------------------------------------------------------
# _sample_destination
# ---------------------------------------------------------------------------

class TestSampleDestination:

    def test_outside_match_area(self, default_config: InstanceConfig) -> None:
        rng = np.random.default_rng(0)
        half_w = default_config.match_area[0] / 2.0
        half_h = default_config.match_area[1] / 2.0
        for _ in range(50):
            dx, dy, _ = _sample_destination(0.0, 0.0, default_config, rng)
            inside = (-half_w <= dx <= half_w and -half_h <= dy <= half_h)
            assert not inside

    def test_trip_distance_in_range(
        self, default_config: InstanceConfig,
    ) -> None:
        rng = np.random.default_rng(0)
        for _ in range(50):
            _, _, dist = _sample_destination(0.5, 0.5, default_config, rng)
            assert default_config.min_trip_distance <= dist <= default_config.max_trip_distance

    def test_infeasible_config_raises(self) -> None:
        """Trip distance range incompatible with spatial areas should raise."""
        bad_config = InstanceConfig(
            num_riders=1,
            num_drivers=1,
            time_horizon=10.0,
            opt_interval=1.0,
            rider_arrival_rate=1.0,
            driver_arrival_rate=1.0,
            match_area=(3.0, 3.0),
            order_area=(4.0, 4.0),  # tiny order area
            min_trip_distance=50.0,  # impossibly large min trip
            max_trip_distance=100.0,
            patience_range=(1.0, 5.0),
        )
        rng = np.random.default_rng(0)
        with pytest.raises(RuntimeError, match="Failed to sample a valid destination"):
            _sample_destination(0.0, 0.0, bad_config, rng)


# ---------------------------------------------------------------------------
# _sample_driver_origin
# ---------------------------------------------------------------------------

class TestSampleDriverOrigin:

    def test_uniform_within_match_area(
        self, default_config: InstanceConfig,
    ) -> None:
        rng = np.random.default_rng(0)
        half_w = default_config.match_area[0] / 2.0
        half_h = default_config.match_area[1] / 2.0
        for _ in range(100):
            x, y = _sample_driver_origin(default_config, rng)
            assert -half_w <= x <= half_w
            assert -half_h <= y <= half_h

    def test_uneven_in_correct_quadrants(self) -> None:
        config = InstanceConfig(
            num_riders=1,
            num_drivers=1,
            time_horizon=10.0,
            opt_interval=1.0,
            rider_arrival_rate=1.0,
            driver_arrival_rate=1.0,
            match_area=(4.0, 4.0),
            order_area=(15.0, 15.0),
            min_trip_distance=3.0,
            max_trip_distance=15.0,
            patience_range=(1.0, 5.0),
            driver_distribution="uneven",
        )
        rng = np.random.default_rng(0)
        lower_left = 0
        upper_right = 0
        for _ in range(1000):
            x, y = _sample_driver_origin(config, rng)
            if x <= 0 and y <= 0:
                lower_left += 1
            else:
                upper_right += 1
            # Must be in one of the two quadrants
            assert (x <= 0 and y <= 0) or (x >= 0 and y >= 0)

        # Roughly 50/50 split (allow some statistical variance)
        assert lower_left > 350, f"lower_left={lower_left}, expected ~500"
        assert upper_right > 350, f"upper_right={upper_right}, expected ~500"


# ---------------------------------------------------------------------------
# _generate_rider
# ---------------------------------------------------------------------------

class TestGenerateRider:

    def test_returns_rider_with_correct_id(
        self,
        default_config: InstanceConfig,
        speed_config: SpeedConfig,
        rng: np.random.Generator,
    ) -> None:
        rider = _generate_rider(42, 1.5, default_config, speed_config, rng)
        assert rider.id == 42
        assert rider.arrival_time == 1.5

    def test_origin_in_match_area(
        self,
        default_config: InstanceConfig,
        speed_config: SpeedConfig,
    ) -> None:
        half_w = default_config.match_area[0] / 2.0
        half_h = default_config.match_area[1] / 2.0
        rng = np.random.default_rng(0)
        for i in range(50):
            rider = _generate_rider(i, 0.0, default_config, speed_config, rng)
            assert -half_w <= rider.origin[0] <= half_w
            assert -half_h <= rider.origin[1] <= half_h

    def test_destination_outside_match_area(
        self,
        default_config: InstanceConfig,
        speed_config: SpeedConfig,
    ) -> None:
        half_w = default_config.match_area[0] / 2.0
        half_h = default_config.match_area[1] / 2.0
        rng = np.random.default_rng(0)
        for i in range(50):
            rider = _generate_rider(i, 0.0, default_config, speed_config, rng)
            dx, dy = rider.destination
            inside = (-half_w <= dx <= half_w and -half_h <= dy <= half_h)
            assert not inside

    def test_trip_distance_consistent(
        self,
        default_config: InstanceConfig,
        speed_config: SpeedConfig,
        rng: np.random.Generator,
    ) -> None:
        rider = _generate_rider(1, 0.0, default_config, speed_config, rng)
        dx = rider.destination[0] - rider.origin[0]
        dy = rider.destination[1] - rider.origin[1]
        computed = math.sqrt(dx * dx + dy * dy)
        assert abs(rider.trip_distance - computed) < 1e-10

    def test_reward_consistent(
        self,
        default_config: InstanceConfig,
        speed_config: SpeedConfig,
        rng: np.random.Generator,
    ) -> None:
        rider = _generate_rider(1, 0.0, default_config, speed_config, rng)
        expected_reward = _compute_reward(rider.trip_distance, default_config)
        assert abs(rider.reward - expected_reward) < 1e-10
        assert abs(
            rider.reward_discounted - default_config.discount_factor * expected_reward
        ) < 1e-10


# ---------------------------------------------------------------------------
# _generate_driver
# ---------------------------------------------------------------------------

class TestGenerateDriver:

    def test_returns_driver_with_correct_id(
        self,
        default_config: InstanceConfig,
        speed_config: SpeedConfig,
        rng: np.random.Generator,
    ) -> None:
        driver = _generate_driver(7, 3.14, default_config, speed_config, rng)
        assert driver.id == 7
        assert driver.arrival_time == 3.14

    def test_speed_in_valid_levels(
        self,
        default_config: InstanceConfig,
        speed_config: SpeedConfig,
    ) -> None:
        rng = np.random.default_rng(0)
        valid = set(speed_config.speed_levels)
        for i in range(50):
            driver = _generate_driver(i, 0.0, default_config, speed_config, rng)
            assert driver.speed in valid

    def test_wait_time_matches_config(
        self,
        default_config: InstanceConfig,
        speed_config: SpeedConfig,
        rng: np.random.Generator,
    ) -> None:
        driver = _generate_driver(1, 0.0, default_config, speed_config, rng)
        assert driver.wait_time == default_config.driver_wait_time


# ---------------------------------------------------------------------------
# generate_static_instance
# ---------------------------------------------------------------------------

class TestGenerateStaticInstance:

    def test_correct_size(
        self,
        default_config: InstanceConfig,
        speed_config: SpeedConfig,
        rng: np.random.Generator,
    ) -> None:
        riders, drivers = generate_static_instance(
            default_config, speed_config, rng,
        )
        assert len(riders) == default_config.num_riders
        assert len(drivers) == default_config.num_drivers

    def test_ids_are_one_indexed(
        self,
        small_config: InstanceConfig,
        speed_config: SpeedConfig,
        rng: np.random.Generator,
    ) -> None:
        riders, drivers = generate_static_instance(
            small_config, speed_config, rng,
        )
        assert set(riders.keys()) == set(range(1, small_config.num_riders + 1))
        assert set(drivers.keys()) == set(range(1, small_config.num_drivers + 1))

    def test_all_arrive_at_time_zero(
        self,
        default_config: InstanceConfig,
        speed_config: SpeedConfig,
        rng: np.random.Generator,
    ) -> None:
        riders, drivers = generate_static_instance(
            default_config, speed_config, rng,
        )
        for r in riders.values():
            assert r.arrival_time == 0.0
        for d in drivers.values():
            assert d.arrival_time == 0.0

    def test_reproducibility(
        self,
        default_config: InstanceConfig,
        speed_config: SpeedConfig,
    ) -> None:
        rng1 = np.random.default_rng(99)
        rng2 = np.random.default_rng(99)
        r1, d1 = generate_static_instance(default_config, speed_config, rng1)
        r2, d2 = generate_static_instance(default_config, speed_config, rng2)

        for rid in r1:
            assert r1[rid].origin == r2[rid].origin
            assert r1[rid].destination == r2[rid].destination
            assert r1[rid].patience == r2[rid].patience
            assert r1[rid].reward == r2[rid].reward
        for did in d1:
            assert d1[did].origin == d2[did].origin
            assert d1[did].speed == d2[did].speed

    def test_different_seeds_give_different_instances(
        self,
        default_config: InstanceConfig,
        speed_config: SpeedConfig,
    ) -> None:
        rng1 = np.random.default_rng(1)
        rng2 = np.random.default_rng(2)
        r1, _ = generate_static_instance(default_config, speed_config, rng1)
        r2, _ = generate_static_instance(default_config, speed_config, rng2)
        # Very unlikely to get same origin for rider 1 with different seeds
        assert r1[1].origin != r2[1].origin

    def test_all_trip_distances_in_range(
        self,
        default_config: InstanceConfig,
        speed_config: SpeedConfig,
        rng: np.random.Generator,
    ) -> None:
        riders, _ = generate_static_instance(
            default_config, speed_config, rng,
        )
        for rider in riders.values():
            assert default_config.min_trip_distance <= rider.trip_distance
            assert rider.trip_distance <= default_config.max_trip_distance

    def test_uneven_driver_distribution(
        self, speed_config: SpeedConfig,
    ) -> None:
        config = InstanceConfig(
            num_riders=10,
            num_drivers=100,
            time_horizon=10.0,
            opt_interval=1.0,
            rider_arrival_rate=10.0,
            driver_arrival_rate=100.0,
            match_area=(4.0, 4.0),
            order_area=(15.0, 15.0),
            min_trip_distance=3.0,
            max_trip_distance=15.0,
            patience_range=(1.0, 5.0),
            driver_distribution="uneven",
        )
        rng = np.random.default_rng(42)
        _, drivers = generate_static_instance(config, speed_config, rng)

        lower_left = sum(
            1 for d in drivers.values()
            if d.origin[0] <= 0 and d.origin[1] <= 0
        )
        upper_right = sum(
            1 for d in drivers.values()
            if d.origin[0] >= 0 and d.origin[1] >= 0
        )
        # All drivers must be in exactly one of the two quadrants
        assert lower_left + upper_right == len(drivers)
        # Roughly 50/50 (with 100 drivers, expect ~50 each, allow wide margin)
        assert lower_left > 30
        assert upper_right > 30


# ---------------------------------------------------------------------------
# generate_rolling_instance
# ---------------------------------------------------------------------------

class TestGenerateRollingInstance:

    def test_events_sorted_by_time(
        self,
        default_config: InstanceConfig,
        speed_config: SpeedConfig,
        rng: np.random.Generator,
    ) -> None:
        _, _, events = generate_rolling_instance(
            default_config, speed_config, rng,
        )
        for i in range(len(events) - 1):
            assert events[i].time <= events[i + 1].time

    def test_event_count_matches_entities(
        self,
        default_config: InstanceConfig,
        speed_config: SpeedConfig,
        rng: np.random.Generator,
    ) -> None:
        riders, drivers, events = generate_rolling_instance(
            default_config, speed_config, rng,
        )
        assert len(events) == len(riders) + len(drivers)

    def test_arrival_times_within_horizon(
        self,
        default_config: InstanceConfig,
        speed_config: SpeedConfig,
        rng: np.random.Generator,
    ) -> None:
        riders, drivers, _ = generate_rolling_instance(
            default_config, speed_config, rng,
        )
        for r in riders.values():
            assert 0.0 < r.arrival_time < default_config.time_horizon
        for d in drivers.values():
            assert 0.0 < d.arrival_time < default_config.time_horizon

    def test_events_reference_correct_entities(
        self,
        default_config: InstanceConfig,
        speed_config: SpeedConfig,
        rng: np.random.Generator,
    ) -> None:
        riders, drivers, events = generate_rolling_instance(
            default_config, speed_config, rng,
        )
        for event in events:
            if event.entity_type == "rider":
                assert event.entity_id in riders
                assert riders[event.entity_id].arrival_time == event.time
            else:
                assert event.entity_type == "driver"
                assert event.entity_id in drivers
                assert drivers[event.entity_id].arrival_time == event.time

    def test_reproducibility(
        self,
        default_config: InstanceConfig,
        speed_config: SpeedConfig,
    ) -> None:
        rng1 = np.random.default_rng(77)
        rng2 = np.random.default_rng(77)
        r1, d1, e1 = generate_rolling_instance(
            default_config, speed_config, rng1,
        )
        r2, d2, e2 = generate_rolling_instance(
            default_config, speed_config, rng2,
        )
        assert len(r1) == len(r2)
        assert len(d1) == len(d2)
        assert len(e1) == len(e2)
        for rid in r1:
            assert r1[rid].origin == r2[rid].origin
            assert r1[rid].arrival_time == r2[rid].arrival_time
        for did in d1:
            assert d1[did].speed == d2[did].speed
            assert d1[did].arrival_time == d2[did].arrival_time

    def test_rider_ids_are_contiguous_one_indexed(
        self,
        default_config: InstanceConfig,
        speed_config: SpeedConfig,
        rng: np.random.Generator,
    ) -> None:
        riders, _, _ = generate_rolling_instance(
            default_config, speed_config, rng,
        )
        if riders:
            assert set(riders.keys()) == set(range(1, len(riders) + 1))

    def test_driver_ids_are_contiguous_one_indexed(
        self,
        default_config: InstanceConfig,
        speed_config: SpeedConfig,
        rng: np.random.Generator,
    ) -> None:
        _, drivers, _ = generate_rolling_instance(
            default_config, speed_config, rng,
        )
        if drivers:
            assert set(drivers.keys()) == set(range(1, len(drivers) + 1))

    def test_expected_arrival_count_roughly_correct(
        self, speed_config: SpeedConfig,
    ) -> None:
        """Over many replications, average count should be close to rate."""
        config = InstanceConfig(
            num_riders=30,
            num_drivers=20,
            time_horizon=30.0,
            opt_interval=1.0,
            rider_arrival_rate=30.0,
            driver_arrival_rate=20.0,
            match_area=(3.0, 3.0),
            order_area=(15.0, 15.0),
            min_trip_distance=3.0,
            max_trip_distance=15.0,
            patience_range=(1.0, 10.0),
        )
        rider_counts = []
        driver_counts = []
        for seed in range(50):
            rng = np.random.default_rng(seed + 1000)
            riders, drivers, _ = generate_rolling_instance(
                config, speed_config, rng,
            )
            rider_counts.append(len(riders))
            driver_counts.append(len(drivers))

        avg_riders = np.mean(rider_counts)
        avg_drivers = np.mean(driver_counts)
        # Expected: ~30 riders, ~20 drivers; allow +-30% for 50 samples
        assert 20 < avg_riders < 40, f"avg_riders={avg_riders}"
        assert 13 < avg_drivers < 27, f"avg_drivers={avg_drivers}"


# ---------------------------------------------------------------------------
# Integration: static instance works with distance computation
# ---------------------------------------------------------------------------

class TestIntegrationWithDistances:

    def test_static_instance_with_compute_all_distances(
        self,
        default_config: InstanceConfig,
        speed_config: SpeedConfig,
        rng: np.random.Generator,
    ) -> None:
        from src.distances import compute_all_distances

        riders, drivers = generate_static_instance(
            default_config, speed_config, rng,
        )
        dist = compute_all_distances(riders, drivers)

        assert dist.rider_driver.shape == (
            default_config.num_riders,
            default_config.num_drivers,
        )
        assert dist.rider_rider_origin.shape == (
            default_config.num_riders,
            default_config.num_riders,
        )
        assert dist.trip_distances.shape == (default_config.num_riders,)

        # Trip distances from distance module should match rider.trip_distance
        sorted_rider_ids = sorted(riders.keys())
        for idx, rid in enumerate(sorted_rider_ids):
            assert abs(
                dist.trip_distances[idx] - riders[rid].trip_distance
            ) < 1e-10

    def test_rolling_instance_with_compute_all_distances(
        self,
        default_config: InstanceConfig,
        speed_config: SpeedConfig,
        rng: np.random.Generator,
    ) -> None:
        from src.distances import compute_all_distances

        riders, drivers, events = generate_rolling_instance(
            default_config, speed_config, rng,
        )
        dist = compute_all_distances(riders, drivers)

        num_riders = len(riders)
        num_drivers = len(drivers)
        assert dist.rider_driver.shape == (num_riders, num_drivers)
        assert dist.rider_rider_origin.shape == (num_riders, num_riders)
        assert len(events) == num_riders + num_drivers
