"""Reproducible instance generation for the ride-pooling dispatch system.

Replaces both variants of ``loadData.py`` from the old codebase with
deterministic, seed-controlled instance generation.  All randomness flows
through an explicit ``np.random.Generator`` -- no global state, no side
effects.

Two modes of generation:

* **Static** (``generate_static_instance``): Fixed-size instance with
  exactly ``config.num_riders`` riders and ``config.num_drivers`` drivers,
  all arriving at time 0.  Used for the clustering experiment (Table 3).

* **Rolling** (``generate_rolling_instance``): Dynamic instance with Poisson
  arrivals over ``[0, config.time_horizon]``.  Used for the rolling-horizon
  benchmark (Tables 4-5).

Example usage::

    import numpy as np
    from src.config import default_instance_config, SpeedConfig
    from src.instance_generator import generate_static_instance

    rng = np.random.default_rng(seed=42)
    cfg = default_instance_config()
    speed = SpeedConfig.default_10pt()
    riders, drivers = generate_static_instance(cfg, speed, rng)
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from src.config import InstanceConfig, SpeedConfig
from src.data_types import ArrivalEvent, Driver, Rider

# Maximum number of rejection-sampling attempts before raising an error.
_MAX_DESTINATION_ATTEMPTS: int = 1000


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _is_inside_match_area(
    x: float,
    y: float,
    half_width: float,
    half_height: float,
) -> bool:
    """Check whether point (x, y) lies inside the matching rectangle.

    The matching rectangle is centred at the origin with extent
    ``[-half_width, half_width] x [-half_height, half_height]``.

    Args:
        x: X-coordinate of the point.
        y: Y-coordinate of the point.
        half_width: Half of the matching area width (X_match / 2).
        half_height: Half of the matching area height (Y_match / 2).

    Returns:
        True if the point is strictly inside (or on the boundary of) the
        matching rectangle.
    """
    return -half_width <= x <= half_width and -half_height <= y <= half_height


def _compute_reward(
    trip_distance: float,
    config: InstanceConfig,
) -> float:
    """Compute the rider fare reward.

    ``reward = base_fee + time_fee * trip_distance * avg_travel_speed
               + distance_fee * trip_distance``

    Args:
        trip_distance: Euclidean origin-to-destination distance (km).
        config: Instance configuration with pricing parameters.

    Returns:
        The reward in currency units.
    """
    return (
        config.base_fee
        + config.time_fee * trip_distance * config.avg_travel_speed
        + config.distance_fee * trip_distance
    )


def _sample_destination(
    origin_x: float,
    origin_y: float,
    config: InstanceConfig,
    rng: np.random.Generator,
) -> tuple[float, float, float]:
    """Sample a valid rider destination via rejection sampling.

    A destination is valid if:
    1. It lies outside the matching rectangle.
    2. The Euclidean trip distance from origin is in
       ``[min_trip_distance, max_trip_distance]``.

    Args:
        origin_x: Rider origin X-coordinate.
        origin_y: Rider origin Y-coordinate.
        config: Instance configuration with spatial parameters.
        rng: NumPy random generator.

    Returns:
        A tuple ``(dest_x, dest_y, trip_distance)``.

    Raises:
        RuntimeError: If no valid destination is found within
            ``_MAX_DESTINATION_ATTEMPTS`` attempts.
    """
    half_match_w = config.match_area[0] / 2.0
    half_match_h = config.match_area[1] / 2.0
    order_half_w = config.order_area[0] / 2.0
    order_half_h = config.order_area[1] / 2.0

    for _ in range(_MAX_DESTINATION_ATTEMPTS):
        dest_x = float(rng.uniform(-order_half_w, order_half_w))
        dest_y = float(rng.uniform(-order_half_h, order_half_h))

        # Reject if inside matching area
        if _is_inside_match_area(dest_x, dest_y, half_match_w, half_match_h):
            continue

        # Check trip distance
        dx = dest_x - origin_x
        dy = dest_y - origin_y
        trip_dist = math.sqrt(dx * dx + dy * dy)

        if config.min_trip_distance <= trip_dist <= config.max_trip_distance:
            return dest_x, dest_y, trip_dist

    raise RuntimeError(
        f"Failed to sample a valid destination after "
        f"{_MAX_DESTINATION_ATTEMPTS} attempts. Check that the spatial "
        f"configuration allows feasible destinations "
        f"(match_area={config.match_area}, order_area={config.order_area}, "
        f"trip_distance=[{config.min_trip_distance}, {config.max_trip_distance}])."
    )


def _sample_patience(
    config: InstanceConfig,
    rng: np.random.Generator,
) -> float:
    """Sample a rider patience threshold from integer values in the range.

    Values are drawn uniformly from
    ``{patience_range[0], patience_range[0]+1, ..., patience_range[1]}``.

    Args:
        config: Instance configuration with patience_range.
        rng: NumPy random generator.

    Returns:
        A patience value in minutes (float, but integer-valued).
    """
    patience_values = np.arange(
        config.patience_range[0],
        config.patience_range[1] + 1,
        1.0,
    )
    return float(rng.choice(patience_values))


def _sample_driver_speed(
    speed_config: SpeedConfig,
    rng: np.random.Generator,
) -> float:
    """Sample a driver travel speed from the discrete PMF.

    Args:
        speed_config: Speed distribution configuration.
        rng: NumPy random generator.

    Returns:
        A speed value in min/km.
    """
    return float(
        rng.choice(speed_config.speed_levels, p=speed_config.speed_pmf)
    )


def _sample_driver_origin(
    config: InstanceConfig,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Sample a driver origin based on the configured distribution.

    Args:
        config: Instance configuration with match_area and
            driver_distribution.
        rng: NumPy random generator.

    Returns:
        A tuple ``(x, y)`` representing the driver origin.
    """
    half_w = config.match_area[0] / 2.0
    half_h = config.match_area[1] / 2.0

    if config.driver_distribution == "uniform":
        x = float(rng.uniform(-half_w, half_w))
        y = float(rng.uniform(-half_h, half_h))
        return x, y

    # "uneven": 50% lower-left quadrant, 50% upper-right quadrant
    if rng.random() < 0.5:
        # Lower-left: [-half_w, 0] x [-half_h, 0]
        x = float(rng.uniform(-half_w, 0.0))
        y = float(rng.uniform(-half_h, 0.0))
    else:
        # Upper-right: [0, half_w] x [0, half_h]
        x = float(rng.uniform(0.0, half_w))
        y = float(rng.uniform(0.0, half_h))
    return x, y


# ---------------------------------------------------------------------------
# Single-entity generators
# ---------------------------------------------------------------------------

def _generate_rider(
    rider_id: int,
    arrival_time: float,
    config: InstanceConfig,
    speed_config: SpeedConfig,
    rng: np.random.Generator,
) -> Rider:
    """Generate a single rider with random spatial and patience attributes.

    Args:
        rider_id: Unique rider identifier.
        arrival_time: Time the rider enters the system (minutes).
        config: Instance configuration.
        speed_config: Speed distribution (used for reward calculation via
            avg_travel_speed in config, not directly here).
        rng: NumPy random generator.

    Returns:
        A fully populated Rider dataclass instance.

    Raises:
        RuntimeError: If destination sampling fails after max attempts.
    """
    # Sample origin uniformly in matching area
    half_w = config.match_area[0] / 2.0
    half_h = config.match_area[1] / 2.0
    origin_x = float(rng.uniform(-half_w, half_w))
    origin_y = float(rng.uniform(-half_h, half_h))

    # Sample destination (rejection sampling)
    dest_x, dest_y, trip_distance = _sample_destination(
        origin_x, origin_y, config, rng,
    )

    # Sample patience
    patience = _sample_patience(config, rng)

    # Compute reward
    reward = _compute_reward(trip_distance, config)
    reward_discounted = config.discount_factor * reward

    return Rider(
        id=rider_id,
        arrival_time=arrival_time,
        patience=patience,
        origin=(origin_x, origin_y),
        destination=(dest_x, dest_y),
        trip_distance=trip_distance,
        reward=reward,
        reward_discounted=reward_discounted,
    )


def _generate_driver(
    driver_id: int,
    arrival_time: float,
    config: InstanceConfig,
    speed_config: SpeedConfig,
    rng: np.random.Generator,
) -> Driver:
    """Generate a single driver with random speed and location.

    Args:
        driver_id: Unique driver identifier.
        arrival_time: Time the driver enters the system (minutes).
        config: Instance configuration.
        speed_config: Speed distribution for sampling driver speed.
        rng: NumPy random generator.

    Returns:
        A fully populated Driver dataclass instance.
    """
    speed = _sample_driver_speed(speed_config, rng)
    origin = _sample_driver_origin(config, rng)

    return Driver(
        id=driver_id,
        arrival_time=arrival_time,
        speed=speed,
        origin=origin,
        wait_time=config.driver_wait_time,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_static_instance(
    config: InstanceConfig,
    speed_config: SpeedConfig,
    rng: np.random.Generator,
) -> tuple[dict[int, Rider], dict[int, Driver]]:
    """Generate a fixed-size instance for the clustering experiment.

    All riders and drivers arrive at time 0.0.  Rider IDs are
    ``1, 2, ..., num_riders`` and driver IDs are ``1, 2, ..., num_drivers``
    (1-indexed, matching the paper convention).

    Args:
        config: Instance configuration specifying num_riders, num_drivers,
            spatial areas, pricing, etc.
        speed_config: Discrete speed distribution for driver speed sampling.
        rng: NumPy random generator (controls all randomness).

    Returns:
        A tuple ``(riders, drivers)`` where:
        - ``riders`` is a dict mapping rider_id -> Rider
        - ``drivers`` is a dict mapping driver_id -> Driver
    """
    riders: dict[int, Rider] = {}
    for rider_id in range(1, config.num_riders + 1):
        riders[rider_id] = _generate_rider(
            rider_id=rider_id,
            arrival_time=0.0,
            config=config,
            speed_config=speed_config,
            rng=rng,
        )

    drivers: dict[int, Driver] = {}
    for driver_id in range(1, config.num_drivers + 1):
        drivers[driver_id] = _generate_driver(
            driver_id=driver_id,
            arrival_time=0.0,
            config=config,
            speed_config=speed_config,
            rng=rng,
        )

    return riders, drivers


def generate_rolling_instance(
    config: InstanceConfig,
    speed_config: SpeedConfig,
    rng: np.random.Generator,
) -> tuple[dict[int, Rider], dict[int, Driver], list[ArrivalEvent]]:
    """Generate a dynamic instance with Poisson arrivals.

    Riders and drivers arrive according to independent Poisson processes
    over the interval ``[0, config.time_horizon]``.  The inter-arrival time
    is ``Exponential(time_horizon / arrival_rate)``, which yields an expected
    ``arrival_rate`` arrivals in ``time_horizon`` minutes.

    IDs are 1-indexed and unique within each entity type (rider vs. driver).

    Args:
        config: Instance configuration specifying time_horizon,
            rider_arrival_rate, driver_arrival_rate, spatial areas, etc.
        speed_config: Discrete speed distribution for driver speed sampling.
        rng: NumPy random generator (controls all randomness).

    Returns:
        A tuple ``(riders, drivers, events)`` where:
        - ``riders`` is a dict mapping rider_id -> Rider
        - ``drivers`` is a dict mapping driver_id -> Driver
        - ``events`` is a list of ArrivalEvent sorted by time (ascending)
    """
    # Poisson arrival mean inter-arrival time
    rider_mean_interarrival = config.time_horizon / config.rider_arrival_rate
    driver_mean_interarrival = config.time_horizon / config.driver_arrival_rate

    # Generate rider arrivals
    riders: dict[int, Rider] = {}
    rider_id = 1
    current_time = float(rng.exponential(rider_mean_interarrival))
    while current_time < config.time_horizon:
        riders[rider_id] = _generate_rider(
            rider_id=rider_id,
            arrival_time=current_time,
            config=config,
            speed_config=speed_config,
            rng=rng,
        )
        current_time += float(rng.exponential(rider_mean_interarrival))
        rider_id += 1

    # Generate driver arrivals
    drivers: dict[int, Driver] = {}
    driver_id = 1
    current_time = float(rng.exponential(driver_mean_interarrival))
    while current_time < config.time_horizon:
        drivers[driver_id] = _generate_driver(
            driver_id=driver_id,
            arrival_time=current_time,
            config=config,
            speed_config=speed_config,
            rng=rng,
        )
        current_time += float(rng.exponential(driver_mean_interarrival))
        driver_id += 1

    # Build sorted arrival event list
    events: list[ArrivalEvent] = []
    for rid, rider in riders.items():
        events.append(ArrivalEvent(
            time=rider.arrival_time,
            entity_type="rider",
            entity_id=rid,
        ))
    for did, driver in drivers.items():
        events.append(ArrivalEvent(
            time=driver.arrival_time,
            entity_type="driver",
            entity_id=did,
        ))
    events.sort(key=lambda e: e.time)

    return riders, drivers, events
