"""Multi-epoch rolling-horizon dispatch controller.

This is the only module that manages mutable state — tracking which riders/drivers
are pending, assigned, or expired across dispatch epochs.
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Optional

import numpy as np

from src.data_types import (
    ArrivalEvent,
    Assignment,
    EpochResult,
    Rider,
    Driver,
    RiderStatus,
    DriverStatus,
    SimulationResult,
)
from src.distances import compute_all_distances
from src.speed_distribution import SpeedDistribution
from src.config import InstanceConfig
from src.dispatch.single_epoch import run_single_epoch


def _compute_driver_service_time(
    driver_assignments: list[Assignment],
    riders: dict[int, Rider],
    driver: Driver,
) -> float:
    """Compute total service time for a driver given their assignments.

    For each assigned rider, the completion time is pickup_time + trip_time.
    The driver is busy until the latest completion time among all assignments.

    Returns service duration in minutes from the dispatch time.
    """
    max_completion = 0.0
    for a in driver_assignments:
        rider = riders[a.rider_id]
        trip_time = rider.trip_distance * driver.speed
        completion = a.pickup_time + trip_time
        max_completion = max(max_completion, completion)
    return max_completion


def run_rolling_horizon(
    model_type: str,
    riders: dict[int, Rider],
    drivers: dict[int, Driver],
    arrival_events: list[ArrivalEvent],
    speed_dist: SpeedDistribution,
    config: InstanceConfig,
    mip_gap: float = 1e-4,
    time_limit: float = 300.0,
    rng: Optional[np.random.Generator] = None,
    saa_scenarios: int = 50,
    cc_alpha: float = 0.80,
    dro_epsilon: float = 0.10,
    driver_reentry: bool = False,
) -> SimulationResult:
    """Execute rolling-horizon dispatch over [0, T].

    Parameters
    ----------
    model_type : "Integrated", "OnlyHail", "Greedy", "SAA", or "CC"
    riders : dict of all riders (keyed by ID)
    drivers : dict of all drivers (keyed by ID)
    arrival_events : sorted list of ArrivalEvent
    speed_dist : speed distribution for phi computation
    config : instance configuration (for time_horizon, opt_interval, cluster_count)
    mip_gap : MIP optimality gap tolerance
    time_limit : solver time limit per epoch (seconds)
    rng : random generator (for SAA scenarios)
    saa_scenarios : number of SAA scenarios
    cc_alpha : chance-constraint reliability threshold
    driver_reentry : if True, drivers re-enter the system after completing
        their trip, with a new random position in the matching area and a
        freshly sampled speed.

    Returns
    -------
    SimulationResult with all epoch results.
    """
    t_start = time.perf_counter()

    # Local mutable copy of drivers (may add re-entered drivers)
    local_drivers: dict[int, Driver] = dict(drivers)

    # State tracking
    rider_status: dict[int, RiderStatus] = {}
    driver_status: dict[int, DriverStatus] = {}

    # Initialize all entities as not-yet-arrived
    for rid in riders:
        rider_status[rid] = RiderStatus.PENDING
    for did in local_drivers:
        driver_status[did] = DriverStatus.PENDING

    # Track which entities have actually arrived
    arrived_riders: set[int] = set()
    arrived_drivers: set[int] = set()

    # Driver re-entry queue: (available_time, driver_id)
    reentry_queue: list[tuple[float, int]] = []
    next_reentry_id = max(local_drivers.keys(), default=0) + 10000

    # Pre-index arrival events by time
    event_idx = 0
    num_events = len(arrival_events)

    # Compute number of epochs
    T = config.time_horizon
    dt = config.opt_interval
    num_epochs = int(T / dt)
    half_w = config.match_area[0] / 2.0
    half_h = config.match_area[1] / 2.0

    epoch_results: list[EpochResult] = []

    for epoch in range(num_epochs):
        epoch_time = (epoch + 1) * dt  # Match time at end of interval

        # Process arrivals up to this epoch's time
        while event_idx < num_events and arrival_events[event_idx].time <= epoch_time:
            ev = arrival_events[event_idx]
            if ev.entity_type == "rider":
                arrived_riders.add(ev.entity_id)
            elif ev.entity_type == "driver":
                arrived_drivers.add(ev.entity_id)
            event_idx += 1

        # Process driver re-entries
        if driver_reentry and rng is not None:
            remaining = []
            for avail_time, did in reentry_queue:
                if avail_time <= epoch_time:
                    # Driver re-enters at random position with new speed
                    new_origin = (
                        float(rng.uniform(-half_w, half_w)),
                        float(rng.uniform(-half_h, half_h)),
                    )
                    new_speed = speed_dist.sample_speed(rng)
                    new_driver = Driver(
                        id=next_reentry_id,
                        arrival_time=avail_time,
                        speed=new_speed,
                        origin=new_origin,
                        wait_time=config.driver_wait_time,
                    )
                    next_reentry_id += 1
                    local_drivers[new_driver.id] = new_driver
                    driver_status[new_driver.id] = DriverStatus.PENDING
                    arrived_drivers.add(new_driver.id)
                else:
                    remaining.append((avail_time, did))
            reentry_queue = remaining

        # Mark expired entities
        for rid in list(arrived_riders):
            if rider_status[rid] != RiderStatus.ASSIGNED:
                r = riders[rid]
                if epoch_time > r.arrival_time + r.patience:
                    rider_status[rid] = RiderStatus.EXPIRED
                    arrived_riders.discard(rid)

        for did in list(arrived_drivers):
            if driver_status[did] != DriverStatus.ASSIGNED:
                d = local_drivers[did]
                if epoch_time > d.arrival_time + d.wait_time:
                    driver_status[did] = DriverStatus.EXPIRED
                    arrived_drivers.discard(did)

        # Collect active (pending, arrived, not expired, not assigned) entities
        active_riders = {
            rid: riders[rid]
            for rid in arrived_riders
            if rider_status[rid] == RiderStatus.PENDING
        }
        active_drivers = {
            did: local_drivers[did]
            for did in arrived_drivers
            if driver_status[did] == DriverStatus.PENDING
        }

        # Skip epoch if no active entities
        if len(active_riders) == 0 or len(active_drivers) == 0:
            epoch_results.append(EpochResult(
                epoch_index=epoch,
                match_time=epoch_time,
                assignments=[],
                solve_time=0.0,
                num_riders=len(active_riders),
                num_drivers=len(active_drivers),
            ))
            continue

        # Run single-epoch dispatch
        epoch_result = run_single_epoch(
            model_type=model_type,
            riders=active_riders,
            drivers=active_drivers,
            cluster_count=config.cluster_count,
            match_time=epoch_time,
            speed_dist=speed_dist,
            epoch_index=epoch,
            mip_gap=mip_gap,
            time_limit=time_limit,
            rng=rng,
            saa_scenarios=saa_scenarios,
            cc_alpha=cc_alpha,
            dro_epsilon=dro_epsilon,
        )

        # Update statuses based on assignments
        for a in epoch_result.assignments:
            rider_status[a.rider_id] = RiderStatus.ASSIGNED
            arrived_riders.discard(a.rider_id)
            driver_status[a.driver_id] = DriverStatus.ASSIGNED
            arrived_drivers.discard(a.driver_id)

        # Schedule driver re-entries if enabled
        if driver_reentry:
            # Group assignments by driver
            by_driver: dict[int, list[Assignment]] = defaultdict(list)
            for a in epoch_result.assignments:
                by_driver[a.driver_id].append(a)
            for did, driver_assgns in by_driver.items():
                service_time = _compute_driver_service_time(
                    driver_assgns, riders, local_drivers[did],
                )
                available_time = epoch_time + service_time
                if available_time < T:
                    reentry_queue.append((available_time, did))

        epoch_results.append(epoch_result)

    t_total = time.perf_counter() - t_start

    return SimulationResult(
        config_id=f"{model_type}_N{config.num_riders}_M{config.num_drivers}",
        replication_id=0,
        seed=0,
        epoch_results=epoch_results,
        total_solve_time=t_total,
    )
