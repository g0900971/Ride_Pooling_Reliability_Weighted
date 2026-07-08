"""Stage 2 Ride-Pooling MIP model using Gurobi.

Takes the Stage 1 hailing solution and assigns UNMATCHED riders to
ALREADY-MATCHED drivers for ride pooling.  Each matched driver j has a
primary rider xi(j).  The model decides which unmatched riders to pair
with which drivers to maximise additional expected revenue.

The model is solved SEPARATELY per cluster for computational efficiency.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from math import sqrt
from typing import Optional

import numpy as np

from src.data_types import (
    Assignment,
    ClusterResult,
    DistanceMatrices,
    Driver,
    HailingInfo,
    Rider,
    ServiceType,
)
from src.models.base_model import BaseDispatchModel
from src.speed_distribution import SpeedDistribution

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data container for per-cluster pooling distances
# ---------------------------------------------------------------------------

@dataclass
class _PoolingPairInfo:
    """Precomputed distances for a candidate (unmatched_rider, driver) pair.

    Attributes:
        unmatched_rider_id: The secondary (unmatched) rider ID.
        driver_id: The matched driver ID.
        primary_rider_id: The primary (hailing-matched) rider xi(j).
        dist_primary: Pickup distance for the primary rider on the
            chosen route (feasibility first, then shorter total route).
        dist_secondary: Pickup distance for the secondary rider on the
            chosen route.
        feasible: Whether at least one route ordering is feasible at the
            best-case (fastest) speed.
    """

    unmatched_rider_id: int
    driver_id: int
    primary_rider_id: int
    dist_primary: float
    dist_secondary: float
    feasible: bool


# ---------------------------------------------------------------------------
# Pure functions for pooling distance computation and feasibility pruning
# ---------------------------------------------------------------------------

def compute_pooling_pair_distances(
    unmatched_rider: Rider,
    driver: Driver,
    primary_rider: Rider,
    rider_driver_dist: float,
    primary_driver_dist: float,
    inter_rider_dist: float,
) -> tuple[float, float, float, float]:
    """Compute pickup distances for both route orderings.

    Route A (primary first): driver -> primary -> secondary
        dist_primary_A  = d(driver, primary)
        dist_secondary_A = d(driver, primary) + d(primary, secondary)

    Route B (secondary first): driver -> secondary -> primary
        dist_secondary_B = d(driver, secondary)
        dist_primary_B   = d(driver, secondary) + d(secondary, primary)

    Args:
        unmatched_rider: The secondary rider candidate.
        driver: The matched driver.
        primary_rider: The primary rider xi(j).
        rider_driver_dist: d(secondary.origin, driver.origin).
        primary_driver_dist: d(primary.origin, driver.origin).
        inter_rider_dist: d(primary.origin, secondary.origin).

    Returns:
        (dist_primary_A, dist_secondary_A, dist_primary_B, dist_secondary_B)
    """
    # Route A: driver -> primary -> secondary
    dist_primary_a = primary_driver_dist
    dist_secondary_a = primary_driver_dist + inter_rider_dist

    # Route B: driver -> secondary -> primary
    dist_secondary_b = rider_driver_dist
    dist_primary_b = rider_driver_dist + inter_rider_dist

    return dist_primary_a, dist_secondary_a, dist_primary_b, dist_secondary_b


def check_route_feasibility(
    dist_primary: float,
    dist_secondary: float,
    patience_primary: float,
    patience_secondary: float,
    best_speed: float,
) -> bool:
    """Check whether a single route ordering is feasible at best-case speed.

    A route is feasible if BOTH riders can be picked up within their
    patience at the fastest possible speed.

    Args:
        dist_primary: Pickup distance for the primary rider.
        dist_secondary: Pickup distance for the secondary rider.
        patience_primary: Remaining patience of the primary rider (min).
        patience_secondary: Remaining patience of the secondary rider (min).
        best_speed: Fastest speed in min/km (smallest value = fastest).

    Returns:
        True if both riders can be served within patience.
    """
    return (
        dist_primary * best_speed <= patience_primary
        and dist_secondary * best_speed <= patience_secondary
    )


def select_route_and_distances(
    dist_primary_a: float,
    dist_secondary_a: float,
    dist_primary_b: float,
    dist_secondary_b: float,
    feasible_a: bool,
    feasible_b: bool,
) -> Optional[tuple[float, float]]:
    """Select the pick-up sequence by feasibility first, then by total distance.

    Both orderings produced by :func:`compute_pooling_pair_distances` are
    considered. Orderings that cannot meet BOTH riders' patience even at the
    fastest travel-time realization (``feasible_* is False``) are discarded.
    Among the surviving orderings, the one with the smaller *total* pick-up
    distance (the full route length, i.e. the cumulative second leg) is
    selected; ties are broken in favour of the primary-first ordering
    (Route A). This matches the manuscript: "sequences that cannot meet the
    riders' patience thresholds even at the fastest travel-time realization
    are pruned ... and the selected shared route determines the pick-up
    distances."

    Route A (primary first, driver -> primary -> secondary):
        dist_matched   = dist_primary_a
        dist_unmatched = dist_secondary_a
    Route B (secondary first, driver -> secondary -> primary):
        dist_matched   = dist_primary_b
        dist_unmatched = dist_secondary_b

    Args:
        dist_primary_a: Primary rider pick-up distance under Route A.
        dist_secondary_a: Secondary rider cumulative pick-up distance (Route A).
        dist_primary_b: Primary rider cumulative pick-up distance (Route B).
        dist_secondary_b: Secondary rider pick-up distance under Route B.
        feasible_a: Whether Route A meets both patiences at the fastest speed.
        feasible_b: Whether Route B meets both patiences at the fastest speed.

    Returns:
        ``(dist_matched, dist_unmatched)`` -- the pick-up distances for the
        primary (d-dagger) and secondary (d-double-dagger) riders under the
        selected ordering -- or ``None`` if neither ordering is feasible.
    """
    # Total route length = cumulative distance to complete BOTH pick-ups.
    total_a = dist_secondary_a  # driver -> primary -> secondary
    total_b = dist_primary_b    # driver -> secondary -> primary

    if feasible_a and feasible_b:
        # Both feasible: prefer the shorter total route; tie -> primary-first.
        if total_a <= total_b:
            return dist_primary_a, dist_secondary_a
        return dist_primary_b, dist_secondary_b
    if feasible_a:
        return dist_primary_a, dist_secondary_a
    if feasible_b:
        return dist_primary_b, dist_secondary_b
    return None


def prune_infeasible_pairs(
    unmatched_riders: list[int],
    matched_drivers: list[int],
    riders: dict[int, Rider],
    drivers: dict[int, Driver],
    driver_to_rider: dict[int, int],
    distances: DistanceMatrices,
    best_speed: float,
    match_time: float,
) -> tuple[list[tuple[int, int]], dict[tuple[int, int], float], dict[tuple[int, int], float]]:
    """Identify feasible (unmatched_rider, driver) pairs and compute distances.

    For each candidate pair, checks both route orderings at best speed.
    If neither ordering is feasible, the pair is pruned.

    Args:
        unmatched_riders: IDs of unmatched riders in this cluster.
        matched_drivers: IDs of matched drivers in this cluster.
        riders: All riders.
        drivers: All drivers.
        driver_to_rider: driver_id -> primary rider_id (xi function).
        distances: Precomputed distance matrices.
        best_speed: Fastest speed level in min/km.
        match_time: Current epoch time for computing remaining patience.

    Returns:
        A tuple of:
        - feasible_pairs: List of (unmatched_rider_id, driver_id) tuples.
        - dist_matched: Dict (unmatched_rider_id, driver_id) -> pickup dist
          for the primary rider under the selected route.
        - dist_unmatched: Dict (unmatched_rider_id, driver_id) -> pickup dist
          for the secondary rider under the selected route.
    """
    rider_idx = {rid: idx for idx, rid in enumerate(distances.rider_ids)}
    driver_idx = {did: idx for idx, did in enumerate(distances.driver_ids)}

    feasible_pairs: list[tuple[int, int]] = []
    dist_matched: dict[tuple[int, int], float] = {}
    dist_unmatched: dict[tuple[int, int], float] = {}

    for driver_id in matched_drivers:
        primary_id = driver_to_rider[driver_id]
        primary_rider = riders[primary_id]
        patience_primary = primary_rider.patience - (match_time - primary_rider.arrival_time)

        didx = driver_idx[driver_id]
        pidx = rider_idx[primary_id]

        for rider_id in unmatched_riders:
            sec_rider = riders[rider_id]
            patience_secondary = sec_rider.patience - (match_time - sec_rider.arrival_time)

            ridx = rider_idx[rider_id]

            primary_driver_d = float(distances.rider_driver[pidx, didx])
            rider_driver_d = float(distances.rider_driver[ridx, didx])
            inter_rider_d = float(distances.rider_rider_origin[pidx, ridx])

            # Check both route orderings for feasibility
            dp_a, ds_a, dp_b, ds_b = compute_pooling_pair_distances(
                sec_rider, drivers[driver_id], primary_rider,
                rider_driver_d, primary_driver_d, inter_rider_d,
            )
            feasible_a = check_route_feasibility(
                dp_a, ds_a, patience_primary, patience_secondary, best_speed,
            )
            feasible_b = check_route_feasibility(
                dp_b, ds_b, patience_primary, patience_secondary, best_speed,
            )

            selected = select_route_and_distances(
                dp_a, ds_a, dp_b, ds_b, feasible_a, feasible_b,
            )
            if selected is not None:
                dm, du = selected
                feasible_pairs.append((rider_id, driver_id))
                dist_matched[(rider_id, driver_id)] = dm
                dist_unmatched[(rider_id, driver_id)] = du

    return feasible_pairs, dist_matched, dist_unmatched


# ---------------------------------------------------------------------------
# Per-cluster Gurobi model builder
# ---------------------------------------------------------------------------

def build_cluster_model(
    cluster_idx: int,
    unmatched_riders: list[int],
    matched_drivers: list[int],
    riders: dict[int, Rider],
    driver_to_rider: dict[int, int],
    feasible_pairs: list[tuple[int, int]],
    dist_matched: dict[tuple[int, int], float],
    dist_unmatched: dict[tuple[int, int], float],
    speed_levels: list[float],
    cdf_values: list[float],
    r_bar: dict[int, float],
    match_time: float,
) -> "gp.Model | None":
    """Build the Gurobi MIP for a single cluster's pooling subproblem.

    Returns None if there are no feasible pairs (nothing to optimise).

    Args:
        cluster_idx: Cluster index (for naming).
        unmatched_riders: Unmatched rider IDs in this cluster.
        matched_drivers: Matched driver IDs in this cluster.
        riders: All riders dict.
        driver_to_rider: driver_id -> primary rider_id.
        feasible_pairs: List of (unmatched_rider_id, driver_id) tuples
            that survived pruning.
        dist_matched: Pickup distances for primary riders.
        dist_unmatched: Pickup distances for secondary riders.
        speed_levels: Descending speed levels in min/km.
        cdf_values: CDF values F(v_l) = P(V <= v_l).
        r_bar: Expected hailing revenue per matched rider.
        match_time: Current epoch time.

    Returns:
        A Gurobi Model ready to solve, or None if no feasible pairs exist.
    """
    import gurobipy as gp
    from gurobipy import GRB

    if not feasible_pairs:
        return None

    num_speed_levels = len(speed_levels)
    speed_range = range(num_speed_levels)
    v_bar = max(speed_levels)  # Big-M constant (slowest speed = largest value)

    # Build index sets
    pair_set = set(feasible_pairs)
    drivers_with_pairs = sorted(set(j for _, j in feasible_pairs))
    riders_with_pairs = sorted(set(i for i, _ in feasible_pairs))

    model = gp.Model(f"RidePooling_cluster_{cluster_idx}")
    model.Params.OutputFlag = 0

    # --- Decision Variables ---

    # y[i,j]: assign unmatched rider i to matched driver j
    y = {}
    for rider_id, driver_id in feasible_pairs:
        y[rider_id, driver_id] = model.addVar(
            vtype=GRB.BINARY,
            name=f"y_{rider_id}_{driver_id}",
        )

    # omega[j,l]: speed selection for primary-first route
    omega = {}
    for driver_id in drivers_with_pairs:
        for level in speed_range:
            omega[driver_id, level] = model.addVar(
                vtype=GRB.BINARY,
                name=f"omega_{driver_id}_{level}",
            )

    # lambda_[j,l]: speed selection for secondary-first route
    lambda_ = {}
    for driver_id in drivers_with_pairs:
        for level in speed_range:
            lambda_[driver_id, level] = model.addVar(
                vtype=GRB.BINARY,
                name=f"lambda_{driver_id}_{level}",
            )

    # s_omega[j], s_lambda[j]: selected speed variables
    s_omega = {}
    s_lambda = {}
    for driver_id in drivers_with_pairs:
        s_omega[driver_id] = model.addVar(
            lb=0.0, name=f"s_omega_{driver_id}",
        )
        s_lambda[driver_id] = model.addVar(
            lb=0.0, name=f"s_lambda_{driver_id}",
        )

    # u_omega[i,j], u_lambda[i,j]: linearization auxiliaries
    u_omega = {}
    u_lambda = {}
    for rider_id, driver_id in feasible_pairs:
        u_omega[rider_id, driver_id] = model.addVar(
            lb=0.0, name=f"u_omega_{rider_id}_{driver_id}",
        )
        u_lambda[rider_id, driver_id] = model.addVar(
            lb=0.0, name=f"u_lambda_{rider_id}_{driver_id}",
        )

    # delta_r[i,j]: additional revenue variable
    delta_r = {}
    for rider_id, driver_id in feasible_pairs:
        delta_r[rider_id, driver_id] = model.addVar(
            lb=-GRB.INFINITY, name=f"delta_r_{rider_id}_{driver_id}",
        )

    model.update()

    # --- Constraints ---

    # C1: Each matched driver can accept at most 1 pooled rider
    for driver_id in drivers_with_pairs:
        riders_for_driver = [
            rider_id for rider_id, did in feasible_pairs if did == driver_id
        ]
        model.addConstr(
            gp.quicksum(y[rid, driver_id] for rid in riders_for_driver) <= 1,
            name=f"driver_capacity_{driver_id}",
        )

    # C2: Each unmatched rider assigned to at most 1 driver
    for rider_id in riders_with_pairs:
        drivers_for_rider = [
            did for rid, did in feasible_pairs if rid == rider_id
        ]
        model.addConstr(
            gp.quicksum(y[rider_id, did] for did in drivers_for_rider) <= 1,
            name=f"rider_single_assign_{rider_id}",
        )

    # C3: s_omega[j] = sum_l omega[j,l] * speed_levels[l]
    for driver_id in drivers_with_pairs:
        model.addConstr(
            s_omega[driver_id] == gp.quicksum(
                omega[driver_id, level] * speed_levels[level]
                for level in speed_range
            ),
            name=f"s_omega_def_{driver_id}",
        )

    # C4: s_lambda[j] = sum_l lambda_[j,l] * speed_levels[l]
    for driver_id in drivers_with_pairs:
        model.addConstr(
            s_lambda[driver_id] == gp.quicksum(
                lambda_[driver_id, level] * speed_levels[level]
                for level in speed_range
            ),
            name=f"s_lambda_def_{driver_id}",
        )

    # C5: Exactly one speed level for omega per driver
    for driver_id in drivers_with_pairs:
        model.addConstr(
            gp.quicksum(omega[driver_id, level] for level in speed_range) == 1,
            name=f"omega_sos_{driver_id}",
        )

    # C6: Exactly one speed level for lambda per driver
    for driver_id in drivers_with_pairs:
        model.addConstr(
            gp.quicksum(lambda_[driver_id, level] for level in speed_range) == 1,
            name=f"lambda_sos_{driver_id}",
        )

    # C7: Primary pickup time feasibility
    # sum_i u_omega[i,j] * dist_matched[xi(j), i] <= patience(xi(j))
    for driver_id in drivers_with_pairs:
        primary_id = driver_to_rider[driver_id]
        primary_rider = riders[primary_id]
        patience_primary = primary_rider.patience - (match_time - primary_rider.arrival_time)

        riders_for_driver = [
            rider_id for rider_id, did in feasible_pairs if did == driver_id
        ]
        model.addConstr(
            gp.quicksum(
                u_omega[rid, driver_id] * dist_matched[(rid, driver_id)]
                for rid in riders_for_driver
            ) <= patience_primary,
            name=f"pickup_primary_{driver_id}",
        )

    # C8: Secondary pickup time feasibility
    # sum_j u_lambda[i,j] * dist_unmatched[xi(j), i] <= patience(i)
    for rider_id in riders_with_pairs:
        sec_rider = riders[rider_id]
        patience_secondary = sec_rider.patience - (match_time - sec_rider.arrival_time)

        drivers_for_rider = [
            did for rid, did in feasible_pairs if rid == rider_id
        ]
        model.addConstr(
            gp.quicksum(
                u_lambda[rider_id, did] * dist_unmatched[(rider_id, did)]
                for did in drivers_for_rider
            ) <= patience_secondary,
            name=f"pickup_secondary_{rider_id}",
        )

    # C9: Big-M linearization for u_omega
    # u_omega[i,j] >= s_omega[j] - (1 - y[i,j]) * v_bar
    for rider_id, driver_id in feasible_pairs:
        model.addConstr(
            u_omega[rider_id, driver_id]
            >= s_omega[driver_id] - (1 - y[rider_id, driver_id]) * v_bar,
            name=f"bigM_omega_{rider_id}_{driver_id}",
        )

    # C10: Big-M linearization for u_lambda
    # u_lambda[i,j] >= s_lambda[j] - (1 - y[i,j]) * v_bar
    for rider_id, driver_id in feasible_pairs:
        model.addConstr(
            u_lambda[rider_id, driver_id]
            >= s_lambda[driver_id] - (1 - y[rider_id, driver_id]) * v_bar,
            name=f"bigM_lambda_{rider_id}_{driver_id}",
        )

    # C11: Additional revenue definition
    # delta_r[i,j] = sum_l [ r_discounted(xi(j)) * omega[j,l] * F(v_l)
    #                       + r_discounted(i) * lambda_[j,l] * F(v_l) ]
    #                - r_bar(xi(j))
    for rider_id, driver_id in feasible_pairs:
        primary_id = driver_to_rider[driver_id]
        primary_reward_discounted = riders[primary_id].reward_discounted
        secondary_reward_discounted = riders[rider_id].reward_discounted
        r_bar_primary = r_bar.get(primary_id, 0.0)

        model.addConstr(
            delta_r[rider_id, driver_id] == gp.quicksum(
                primary_reward_discounted * omega[driver_id, level] * cdf_values[level]
                + secondary_reward_discounted * lambda_[driver_id, level] * cdf_values[level]
                for level in speed_range
            ) - r_bar_primary,
            name=f"delta_r_def_{rider_id}_{driver_id}",
        )

    # --- Objective ---
    # max sum_{(i,j)} y[i,j] * delta_r[i,j]
    # Since delta_r is a variable (not a constant), this is a quadratic objective.
    # We linearize by introducing z[i,j] = y[i,j] * delta_r[i,j] with McCormick.
    # However, following the old CPLEX code pattern, delta_r depends only on j
    # (through omega/lambda), not on i directly for the CDF part.
    # The objective is: max sum y[i,j] * delta_r[i,j]
    # Since delta_r[i,j] is defined by a constraint as a continuous variable,
    # y[i,j]*delta_r[i,j] is bilinear. The old code uses this directly.
    # Gurobi handles bilinear objectives for MIP.
    obj_expr = gp.QuadExpr()
    for rider_id, driver_id in feasible_pairs:
        obj_expr += y[rider_id, driver_id] * delta_r[rider_id, driver_id]

    model.setObjective(obj_expr, GRB.MAXIMIZE)
    model.update()

    return model


# ---------------------------------------------------------------------------
# Tight formulation: shared speed variable per driver
# ---------------------------------------------------------------------------

def build_cluster_model_tight(
    cluster_idx: int,
    unmatched_riders: list[int],
    matched_drivers: list[int],
    riders: dict[int, Rider],
    driver_to_rider: dict[int, int],
    feasible_pairs: list[tuple[int, int]],
    dist_matched: dict[tuple[int, int], float],
    dist_unmatched: dict[tuple[int, int], float],
    speed_levels: list[float],
    cdf_values: list[float],
    r_bar: dict[int, float],
    match_time: float,
) -> "gp.Model | None":
    """Build the *tight* Gurobi MIP for a single cluster's pooling subproblem.

    Unlike :func:`build_cluster_model`, which uses separate omega/lambda
    speed selection variables per driver (allowing the adversary to pick
    different worst-case speeds for primary-first vs. secondary-first
    routes), this formulation uses a **single** shared speed variable
    sigma[j,l] per driver.  This correctly models the fact that a driver
    has one realized speed.

    Pickup feasibility is enforced via Gurobi indicator constraints:
        y[i,j] = 1 => d_matched[i,j] * s_speed[j] <= patience_primary
        y[i,j] = 1 => d_unmatched[i,j] * s_speed[j] <= patience_secondary

    Returns None if there are no feasible pairs.
    """
    import gurobipy as gp
    from gurobipy import GRB

    if not feasible_pairs:
        return None

    num_speed_levels = len(speed_levels)
    speed_range = range(num_speed_levels)

    # Build index sets
    drivers_with_pairs = sorted(set(j for _, j in feasible_pairs))
    riders_with_pairs = sorted(set(i for i, _ in feasible_pairs))

    model = gp.Model(f"RidePoolingTight_cluster_{cluster_idx}")
    model.Params.OutputFlag = 0

    # --- Decision Variables ---

    # y[i,j]: assign unmatched rider i to matched driver j
    y = {}
    for rider_id, driver_id in feasible_pairs:
        y[rider_id, driver_id] = model.addVar(
            vtype=GRB.BINARY,
            name=f"y_{rider_id}_{driver_id}",
        )

    # sigma[j,l]: SHARED speed selection for driver j (replaces omega + lambda)
    sigma = {}
    for driver_id in drivers_with_pairs:
        for level in speed_range:
            sigma[driver_id, level] = model.addVar(
                vtype=GRB.BINARY,
                name=f"sigma_{driver_id}_{level}",
            )

    # s_speed[j]: selected speed for driver j (replaces s_omega + s_lambda)
    s_speed = {}
    for driver_id in drivers_with_pairs:
        s_speed[driver_id] = model.addVar(
            lb=0.0, name=f"s_speed_{driver_id}",
        )

    # delta_r[i,j]: additional revenue variable
    delta_r = {}
    for rider_id, driver_id in feasible_pairs:
        delta_r[rider_id, driver_id] = model.addVar(
            lb=-GRB.INFINITY, name=f"delta_r_{rider_id}_{driver_id}",
        )

    model.update()

    # --- Constraints ---

    # C1: Each matched driver can accept at most 1 pooled rider
    for driver_id in drivers_with_pairs:
        riders_for_driver = [
            rider_id for rider_id, did in feasible_pairs if did == driver_id
        ]
        model.addConstr(
            gp.quicksum(y[rid, driver_id] for rid in riders_for_driver) <= 1,
            name=f"driver_capacity_{driver_id}",
        )

    # C2: Each unmatched rider assigned to at most 1 driver
    for rider_id in riders_with_pairs:
        drivers_for_rider = [
            did for rid, did in feasible_pairs if rid == rider_id
        ]
        model.addConstr(
            gp.quicksum(y[rider_id, did] for did in drivers_for_rider) <= 1,
            name=f"rider_single_assign_{rider_id}",
        )

    # C3: s_speed[j] = sum_l sigma[j,l] * speed_levels[l]
    for driver_id in drivers_with_pairs:
        model.addConstr(
            s_speed[driver_id] == gp.quicksum(
                sigma[driver_id, level] * speed_levels[level]
                for level in speed_range
            ),
            name=f"s_speed_def_{driver_id}",
        )

    # C4: Exactly one speed level selected per driver
    for driver_id in drivers_with_pairs:
        model.addConstr(
            gp.quicksum(sigma[driver_id, level] for level in speed_range) == 1,
            name=f"sigma_sos_{driver_id}",
        )

    # C5-C6: Pickup feasibility via indicator constraints
    # When y[i,j]=1, BOTH riders (primary and secondary) must be picked up
    # on time at the adversary's chosen speed.
    for rider_id, driver_id in feasible_pairs:
        primary_id = driver_to_rider[driver_id]
        primary_rider = riders[primary_id]
        patience_primary = primary_rider.patience - (match_time - primary_rider.arrival_time)

        sec_rider = riders[rider_id]
        patience_secondary = sec_rider.patience - (match_time - sec_rider.arrival_time)

        dm = dist_matched[(rider_id, driver_id)]
        du = dist_unmatched[(rider_id, driver_id)]

        # y[i,j]=1 => dm * s_speed[j] <= patience_primary
        model.addGenConstrIndicator(
            y[rider_id, driver_id], True,
            dm * s_speed[driver_id], GRB.LESS_EQUAL, patience_primary,
            name=f"ind_primary_{rider_id}_{driver_id}",
        )

        # y[i,j]=1 => du * s_speed[j] <= patience_secondary
        model.addGenConstrIndicator(
            y[rider_id, driver_id], True,
            du * s_speed[driver_id], GRB.LESS_EQUAL, patience_secondary,
            name=f"ind_secondary_{rider_id}_{driver_id}",
        )

    # C7: Additional revenue definition (shared sigma)
    # delta_r[i,j] = sum_l [(r_primary_disc + r_secondary_disc) * sigma[j,l] * F(v_l)]
    #                - r_bar(primary)
    for rider_id, driver_id in feasible_pairs:
        primary_id = driver_to_rider[driver_id]
        primary_reward_discounted = riders[primary_id].reward_discounted
        secondary_reward_discounted = riders[rider_id].reward_discounted
        r_bar_primary = r_bar.get(primary_id, 0.0)

        model.addConstr(
            delta_r[rider_id, driver_id] == gp.quicksum(
                (primary_reward_discounted + secondary_reward_discounted)
                * sigma[driver_id, level] * cdf_values[level]
                for level in speed_range
            ) - r_bar_primary,
            name=f"delta_r_def_{rider_id}_{driver_id}",
        )

    # --- Objective ---
    # max sum_{(i,j)} y[i,j] * delta_r[i,j]  (bilinear)
    obj_expr = gp.QuadExpr()
    for rider_id, driver_id in feasible_pairs:
        obj_expr += y[rider_id, driver_id] * delta_r[rider_id, driver_id]

    model.setObjective(obj_expr, GRB.MAXIMIZE)
    model.update()

    return model


# ---------------------------------------------------------------------------
# RidePoolingModel class
# ---------------------------------------------------------------------------

class RidePoolingModel(BaseDispatchModel):
    """Stage 2 ride-pooling MIP solved per cluster.

    Lifecycle:
        1. build(...) -- compute distances, prune, build per-cluster models
        2. solve(...)  -- solve all per-cluster models
        3. extract_solution() -- gather all pooling assignments
        4. get_solve_stats()  -- aggregate solve statistics
    """

    def __init__(self, tight: bool = False) -> None:
        self._tight = tight
        self._cluster_models: list["gp.Model | None"] = []
        self._cluster_feasible_pairs: list[list[tuple[int, int]]] = []
        self._cluster_dist_matched: list[dict[tuple[int, int], float]] = []
        self._cluster_dist_unmatched: list[dict[tuple[int, int], float]] = []
        self._riders: dict[int, Rider] = {}
        self._drivers: dict[int, Driver] = {}
        self._hailing_info: Optional[HailingInfo] = None
        self._speed_dist: Optional[SpeedDistribution] = None
        self._match_time: float = 0.0
        self._solve_times: list[float] = []
        self._mip_gaps: list[float] = []
        self._solved: bool = False

    def build(
        self,
        hailing_info: HailingInfo,
        cluster_result: ClusterResult,
        distances: DistanceMatrices,
        riders: dict[int, Rider],
        drivers: dict[int, Driver],
        speed_dist: SpeedDistribution,
        match_time: float = 0.0,
    ) -> None:
        """Build per-cluster Gurobi models for the pooling stage.

        Args:
            hailing_info: Stage 1 solution output.
            cluster_result: Clustering result.
            distances: Precomputed distance matrices.
            riders: All riders (matched and unmatched).
            drivers: All drivers.
            speed_dist: Speed distribution for CDF computation.
            match_time: Current epoch time (for computing remaining patience).
        """
        self._riders = riders
        self._drivers = drivers
        self._hailing_info = hailing_info
        self._speed_dist = speed_dist
        self._match_time = match_time

        speed_levels = speed_dist.speed_levels.tolist()
        cdf_values = speed_dist.cdf_values.tolist()
        best_speed = min(speed_levels)  # min/km, fastest

        num_clusters = cluster_result.num_clusters

        self._cluster_models = []
        self._cluster_feasible_pairs = []
        self._cluster_dist_matched = []
        self._cluster_dist_unmatched = []

        for k in range(num_clusters):
            unmatched = hailing_info.unmatched_riders[k]
            matched_drv = hailing_info.cluster_drivers[k]

            if not unmatched or not matched_drv:
                self._cluster_models.append(None)
                self._cluster_feasible_pairs.append([])
                self._cluster_dist_matched.append({})
                self._cluster_dist_unmatched.append({})
                logger.debug(
                    "Cluster %d: no candidates (unmatched=%d, drivers=%d)",
                    k, len(unmatched), len(matched_drv),
                )
                continue

            # Prune infeasible pairs
            feasible_pairs, dist_matched, dist_unmatched = prune_infeasible_pairs(
                unmatched_riders=unmatched,
                matched_drivers=matched_drv,
                riders=riders,
                drivers=drivers,
                driver_to_rider=hailing_info.driver_to_rider,
                distances=distances,
                best_speed=best_speed,
                match_time=match_time,
            )

            logger.debug(
                "Cluster %d: %d unmatched riders, %d matched drivers, "
                "%d feasible pairs (of %d candidates)",
                k, len(unmatched), len(matched_drv),
                len(feasible_pairs), len(unmatched) * len(matched_drv),
            )

            # Build Gurobi model for this cluster
            builder_fn = build_cluster_model_tight if self._tight else build_cluster_model
            grb_model = builder_fn(
                cluster_idx=k,
                unmatched_riders=unmatched,
                matched_drivers=matched_drv,
                riders=riders,
                driver_to_rider=hailing_info.driver_to_rider,
                feasible_pairs=feasible_pairs,
                dist_matched=dist_matched,
                dist_unmatched=dist_unmatched,
                speed_levels=speed_levels,
                cdf_values=cdf_values,
                r_bar=hailing_info.r_bar,
                match_time=match_time,
            )

            self._cluster_models.append(grb_model)
            self._cluster_feasible_pairs.append(feasible_pairs)
            self._cluster_dist_matched.append(dist_matched)
            self._cluster_dist_unmatched.append(dist_unmatched)

    def solve(
        self,
        time_limit: float = 300.0,
        mip_gap: float = 1e-4,
    ) -> bool:
        """Solve each per-cluster model.

        Args:
            time_limit: Wall-clock time limit per cluster model (seconds).
            mip_gap: Relative MIP optimality gap tolerance.

        Returns:
            True if all non-None models solved successfully (optimal or
            feasible solution found).
        """
        import gurobipy as gp
        from gurobipy import GRB

        self._solve_times = []
        self._mip_gaps = []
        all_ok = True

        for k, grb_model in enumerate(self._cluster_models):
            if grb_model is None:
                self._solve_times.append(0.0)
                self._mip_gaps.append(0.0)
                continue

            grb_model.Params.TimeLimit = time_limit
            grb_model.Params.MIPGap = mip_gap

            start = time.time()
            grb_model.optimize()
            elapsed = time.time() - start

            self._solve_times.append(elapsed)

            status = grb_model.Status
            if status in (GRB.OPTIMAL, GRB.SUBOPTIMAL):
                gap = grb_model.MIPGap if grb_model.SolCount > 0 else 0.0
                self._mip_gaps.append(gap)
                logger.info(
                    "Cluster %d solved: status=%d, obj=%.4f, gap=%.6f, "
                    "time=%.3fs",
                    k, status, grb_model.ObjVal, gap, elapsed,
                )
            elif status == GRB.INFEASIBLE:
                self._mip_gaps.append(float("inf"))
                logger.warning("Cluster %d infeasible", k)
                all_ok = False
            elif status == GRB.TIME_LIMIT and grb_model.SolCount > 0:
                gap = grb_model.MIPGap
                self._mip_gaps.append(gap)
                logger.info(
                    "Cluster %d hit time limit with feasible solution: "
                    "gap=%.6f, time=%.3fs", k, gap, elapsed,
                )
            else:
                self._mip_gaps.append(float("inf"))
                logger.warning(
                    "Cluster %d: unexpected status %d", k, status,
                )
                all_ok = False

        self._solved = True
        return all_ok

    def extract_solution(self) -> list[Assignment]:
        """Extract pooling assignments from solved cluster models.

        Returns:
            List of Assignment dataclasses with service_type=POOLING.

        Raises:
            RuntimeError: If solve() has not been called.
        """
        if not self._solved:
            raise RuntimeError("Must call solve() before extract_solution().")

        assignments: list[Assignment] = []

        for k, grb_model in enumerate(self._cluster_models):
            if grb_model is None:
                continue
            if grb_model.SolCount == 0:
                continue

            expected_speed = self._speed_dist.expected_speed if self._speed_dist else 1.0

            for rider_id, driver_id in self._cluster_feasible_pairs[k]:
                var = grb_model.getVarByName(f"y_{rider_id}_{driver_id}")
                if var is not None and var.X > 0.5:
                    # Compute pickup distance and time for the assignment
                    dist_secondary = self._cluster_dist_unmatched[k].get(
                        (rider_id, driver_id), 0.0,
                    )
                    sec_rider = self._riders[rider_id]
                    remaining_patience = sec_rider.patience - (
                        self._match_time - sec_rider.arrival_time
                    )
                    pickup_time = dist_secondary * expected_speed
                    on_time = pickup_time <= remaining_patience

                    primary_id = self._hailing_info.driver_to_rider[driver_id]

                    assignments.append(Assignment(
                        rider_id=rider_id,
                        driver_id=driver_id,
                        service_type=ServiceType.POOLING,
                        pickup_distance=dist_secondary,
                        pickup_time=pickup_time,
                        on_time=on_time,
                        cluster_id=k,
                        pooling_partner_id=primary_id,
                    ))

        return assignments

    def get_solve_stats(self) -> dict:
        """Return aggregated solver statistics across all clusters.

        Returns:
            Dictionary with keys: solve_time, mip_gap, status, num_clusters,
            per_cluster_times, per_cluster_gaps.
        """
        total_time = sum(self._solve_times) if self._solve_times else 0.0
        worst_gap = max(self._mip_gaps) if self._mip_gaps else 0.0

        return {
            "solve_time": total_time,
            "mip_gap": worst_gap,
            "status": "solved" if self._solved else "not_solved",
            "num_clusters": len(self._cluster_models),
            "per_cluster_times": list(self._solve_times),
            "per_cluster_gaps": list(self._mip_gaps),
        }
