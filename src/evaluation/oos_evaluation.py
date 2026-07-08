"""Out-of-sample Monte Carlo evaluation of dispatch assignments.

Re-evaluates assignment on_time flags under stochastic speed realizations
drawn from the empirical CDF, rather than the deterministic E[V] used
during optimization.  This resolves the tautological zero cancellation
rate for Model_Deterministic (reviewer concern C3).

Usage::

    from src.evaluation.oos_evaluation import evaluate_assignments_oos

    result = evaluate_assignments_oos(
        assignments=epoch_result.assignments,
        riders=riders,
        active_rider_ids=list(riders.keys()),
        speed_dist=stochastic_speed_dist,
        match_time=0.0,
    )
    print(f"OOS cancellation: {result.oos_cancellation_rate:.2%}")
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.data_types import Assignment, Rider
from src.speed_distribution import SpeedDistribution


@dataclass
class OOSResult:
    """Result of out-of-sample evaluation for a set of assignments."""

    num_assignments: int
    num_total_orders: int
    # Out-of-sample metrics (averaged over MC scenarios)
    oos_fulfilled: float  # expected number of fulfilled orders
    oos_cancellation_rate: float  # (matched - oos_fulfilled) / matched
    oos_fulfillment_rate: float  # oos_fulfilled / total_orders
    # In-sample metrics (from original on_time flags)
    insample_fulfilled: int
    insample_cancellation_rate: float
    insample_fulfillment_rate: float
    # Per-assignment on-time rate across scenarios
    per_assignment_oos_rate: list[float] = field(default_factory=list)


def evaluate_assignments_oos(
    assignments: list[Assignment],
    riders: dict[int, Rider],
    active_rider_ids: list[int],
    speed_dist: SpeedDistribution,
    match_time: float = 0.0,
    num_scenarios: int = 1000,
    rng: np.random.Generator | None = None,
) -> OOSResult:
    """Re-evaluate assignments under Monte Carlo speed draws.

    For each assignment, draws ``num_scenarios`` speeds from ``speed_dist``,
    computes ``travel_time = pickup_distance * v_s`` for each scenario *s*,
    and checks ``travel_time <= remaining_patience``.

    Args:
        assignments: Assignments from any dispatch model.
        riders: All riders dict.
        active_rider_ids: Rider IDs that requested service this epoch.
        speed_dist: The **stochastic** speed distribution (not the
            deterministic degenerate one).
        match_time: Epoch dispatch time (for computing remaining patience).
        num_scenarios: Number of MC speed draws per assignment.
        rng: Random generator for reproducibility.

    Returns:
        OOSResult with both in-sample and OOS metrics.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    total_orders = len(active_rider_ids)
    num_asgn = len(assignments)

    if num_asgn == 0:
        insample_fulfilled = 0
        return OOSResult(
            num_assignments=0,
            num_total_orders=total_orders,
            oos_fulfilled=0.0,
            oos_cancellation_rate=0.0,
            oos_fulfillment_rate=0.0,
            insample_fulfilled=insample_fulfilled,
            insample_cancellation_rate=0.0,
            insample_fulfillment_rate=0.0,
        )

    # Build arrays: pickup_distance and remaining_patience per assignment
    distances = np.array(
        [a.pickup_distance for a in assignments], dtype=np.float64
    )
    patience = np.array(
        [
            riders[a.rider_id].patience
            - (match_time - riders[a.rider_id].arrival_time)
            for a in assignments
        ],
        dtype=np.float64,
    )

    # Draw speed scenarios: shape (num_scenarios, num_asgn)
    # Each assignment gets an independent speed draw per scenario
    speeds = speed_dist.sample_speeds(
        num_scenarios * num_asgn, rng
    ).reshape(num_scenarios, num_asgn)

    # travel_time[s, a] = distances[a] * speeds[s, a]
    travel_times = speeds * distances[np.newaxis, :]

    # on_time[s, a] = travel_time <= patience[a]
    on_time_matrix = travel_times <= patience[np.newaxis, :]

    # Per-assignment OOS on-time rate: fraction of scenarios where on-time
    per_asgn_rate = on_time_matrix.mean(axis=0)  # (num_asgn,)

    # Per-scenario fulfilled count (each rider appears at most once)
    oos_fulfilled_per_scenario = on_time_matrix.sum(axis=1)  # (num_scenarios,)
    oos_avg_fulfilled = float(oos_fulfilled_per_scenario.mean())

    total_matched = num_asgn
    oos_cancellation_rate = (
        (total_matched - oos_avg_fulfilled) / total_matched
        if total_matched > 0
        else 0.0
    )
    oos_fulfillment_rate = (
        oos_avg_fulfilled / total_orders if total_orders > 0 else 0.0
    )

    # In-sample metrics (from original on_time flags)
    insample_fulfilled = sum(1 for a in assignments if a.on_time)
    insample_cancellation_rate = (
        (total_matched - insample_fulfilled) / total_matched
        if total_matched > 0
        else 0.0
    )
    insample_fulfillment_rate = (
        insample_fulfilled / total_orders if total_orders > 0 else 0.0
    )

    return OOSResult(
        num_assignments=num_asgn,
        num_total_orders=total_orders,
        oos_fulfilled=oos_avg_fulfilled,
        oos_cancellation_rate=oos_cancellation_rate,
        oos_fulfillment_rate=oos_fulfillment_rate,
        insample_fulfilled=insample_fulfilled,
        insample_cancellation_rate=insample_cancellation_rate,
        insample_fulfillment_rate=insample_fulfillment_rate,
        per_assignment_oos_rate=per_asgn_rate.tolist(),
    )
