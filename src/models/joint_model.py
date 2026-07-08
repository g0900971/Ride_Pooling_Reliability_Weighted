"""Joint Stage 1+2 MIP model for simultaneous hailing and pooling optimization.

Combines the ride-hailing assignment (x variables) and ride-pooling matching
(y variables) into a single MIP, enabling the solver to trade off slightly
suboptimal hailing assignments for better pooling opportunities.

The sequential (Integrated) approach solves Stage 1 first, fixing x, then
solves Stage 2 given those fixed assignments.  This joint formulation removes
that information barrier: the solver sees the full picture and can make
globally optimal hailing+pooling decisions.

Formulation overview:

    max  sum_{i,j} r_i * phi_ij * x_ij                          [hailing revenue]
       + sum_{i,j} y_ij * delta_r_ij                             [pooling revenue]

    s.t. Hailing constraints (same as Stage 1):
         - Each rider served by at most 1 driver per cluster
         - Each driver serves at most 1 rider
         - Cluster vehicle quotas

         Pooling constraints (linking x and y):
         - y_ij <= 1 only if driver j has a hailing assignment (sum_i x_ij = 1)
         - Each driver pools with at most 1 additional rider
         - Each unmatched rider pooled with at most 1 driver
         - A rider matched in hailing cannot also be the secondary pooling rider
         - Pickup feasibility for both primary and secondary riders

The key linking constraint is: y_{i,j} can only be 1 if driver j is assigned
to some primary rider via x, AND rider i is NOT that primary rider, AND rider i
is not assigned as a primary rider to any other driver.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np
import gurobipy as gp
from gurobipy import GRB

from src.data_types import (
    Assignment,
    ClusterResult,
    DistanceMatrices,
    Driver,
    Rider,
    ServiceType,
)
from src.models.base_model import BaseDispatchModel
from src.models.hailing_model import compute_phi_dict
from src.models.pooling_model import (
    select_route_and_distances,
    check_route_feasibility,
    compute_pooling_pair_distances,
)
from src.speed_distribution import SpeedDistribution

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Precompute pooling distances for all potential (rider_i, driver_j) pairs
# ---------------------------------------------------------------------------

def precompute_pooling_data(
    rider_ids: list[int],
    driver_ids: list[int],
    riders: dict[int, Rider],
    distances: DistanceMatrices,
    best_speed: float,
    match_time: float,
) -> tuple[
    dict[tuple[int, int, int], tuple[float, float]],
    dict[tuple[int, int, int], bool],
]:
    """Precompute pooling route distances for all (secondary, driver, primary) triples.

    For the joint model, the primary rider for each driver is not known a priori
    (it depends on x).  We precompute route distances for ALL possible
    (secondary_rider, driver, primary_rider) triples where secondary != primary.

    Args:
        rider_ids: All rider IDs.
        driver_ids: All driver IDs.
        riders: Rider data.
        distances: Precomputed distance matrices.
        best_speed: Fastest speed level (min/km).
        match_time: Current epoch time.

    Returns:
        A tuple of:
        - route_distances: (secondary_id, driver_id, primary_id) ->
          (dist_primary, dist_secondary) under the selected route ordering.
        - feasibility: (secondary_id, driver_id, primary_id) -> bool
          whether the pair is feasible at best speed.
    """
    rider_idx = {rid: idx for idx, rid in enumerate(distances.rider_ids)}
    driver_idx = {did: idx for idx, did in enumerate(distances.driver_ids)}

    route_distances: dict[tuple[int, int, int], tuple[float, float]] = {}
    feasibility: dict[tuple[int, int, int], bool] = {}

    for driver_id in driver_ids:
        didx = driver_idx[driver_id]

        for primary_id in rider_ids:
            pidx = rider_idx[primary_id]
            primary_rider = riders[primary_id]
            patience_primary = primary_rider.patience - (match_time - primary_rider.arrival_time)
            primary_driver_d = float(distances.rider_driver[pidx, didx])

            for secondary_id in rider_ids:
                if secondary_id == primary_id:
                    continue

                sidx = rider_idx[secondary_id]
                sec_rider = riders[secondary_id]
                patience_secondary = sec_rider.patience - (match_time - sec_rider.arrival_time)

                rider_driver_d = float(distances.rider_driver[sidx, didx])
                inter_rider_d = float(distances.rider_rider_origin[pidx, sidx])

                # Check both route orderings
                dp_a, ds_a, dp_b, ds_b = compute_pooling_pair_distances(
                    sec_rider, None, primary_rider,  # driver not used in the function
                    rider_driver_d, primary_driver_d, inter_rider_d,
                )
                feasible_a = check_route_feasibility(
                    dp_a, ds_a, patience_primary, patience_secondary, best_speed,
                )
                feasible_b = check_route_feasibility(
                    dp_b, ds_b, patience_primary, patience_secondary, best_speed,
                )

                is_feasible = feasible_a or feasible_b
                feasibility[(secondary_id, driver_id, primary_id)] = is_feasible

                if is_feasible:
                    dm, du = select_route_and_distances(
                        primary_driver_d, rider_driver_d, inter_rider_d,
                    )
                    route_distances[(secondary_id, driver_id, primary_id)] = (dm, du)

    return route_distances, feasibility


# ---------------------------------------------------------------------------
# Joint Dispatch Model
# ---------------------------------------------------------------------------

class JointDispatchModel(BaseDispatchModel):
    """Joint Stage 1+2 MIP for simultaneous hailing and pooling.

    Lifecycle::

        model = JointDispatchModel()
        model.build(rider_ids=..., driver_ids=..., ...)
        if model.solve():
            assignments = model.extract_solution()
            stats = model.get_solve_stats()
    """

    def __init__(self) -> None:
        self._model: Optional[gp.Model] = None
        self._x: Optional[gp.tupledict] = None
        self._y: dict[tuple[int, int], gp.Var] = {}
        self._w: dict[tuple[int, int, int], gp.Var] = {}
        self._phi: dict[tuple[int, int], float] = {}
        self._route_distances: dict[tuple[int, int, int], tuple[float, float]] = {}

        # Build parameters stored for solution extraction
        self._rider_ids: list[int] = []
        self._driver_ids: list[int] = []
        self._riders: dict[int, Rider] = {}
        self._cluster_result: Optional[ClusterResult] = None
        self._distances_rd: dict[tuple[int, int], float] = {}
        self._distances: Optional[DistanceMatrices] = None
        self._speed_dist: Optional[SpeedDistribution] = None
        self._match_time: float = 0.0
        self._is_built: bool = False

    # ------------------------------------------------------------------ #
    #  Build
    # ------------------------------------------------------------------ #

    def build(  # type: ignore[override]
        self,
        rider_ids: list[int],
        driver_ids: list[int],
        cluster_result: ClusterResult,
        distances_rd: dict[tuple[int, int], float],
        distances: DistanceMatrices,
        riders: dict[int, Rider],
        drivers: dict[int, Driver],
        speed_dist: SpeedDistribution,
        match_time: float,
    ) -> None:
        """Construct the joint hailing+pooling Gurobi MIP.

        Args:
            rider_ids: Ordered list of rider IDs.
            driver_ids: Ordered list of driver IDs.
            cluster_result: Clustering output.
            distances_rd: Mapping (rider_id, driver_id) -> pickup distance.
            distances: Full distance matrices.
            riders: Mapping rider_id -> Rider.
            drivers: Mapping driver_id -> Driver.
            speed_dist: Discrete speed distribution.
            match_time: Current epoch dispatch time.

        Raises:
            ValueError: If rider_ids or driver_ids are empty.
        """
        if not rider_ids or not driver_ids:
            raise ValueError(
                "rider_ids and driver_ids must be non-empty. "
                f"Got {len(rider_ids)} riders, {len(driver_ids)} drivers."
            )

        # Store references
        self._rider_ids = list(rider_ids)
        self._driver_ids = list(driver_ids)
        self._riders = riders
        self._cluster_result = cluster_result
        self._distances_rd = distances_rd
        self._distances = distances
        self._speed_dist = speed_dist
        self._match_time = match_time

        # Precompute phi values (same as Stage 1)
        self._phi = compute_phi_dict(
            rider_ids, driver_ids, distances_rd, riders, speed_dist, match_time,
        )

        # Precompute pooling route data
        speed_levels = speed_dist.speed_levels.tolist()
        cdf_values = speed_dist.cdf_values.tolist()
        best_speed = min(speed_levels)

        self._route_distances, feasibility = precompute_pooling_data(
            rider_ids, driver_ids, riders, distances, best_speed, match_time,
        )

        # Shorthand
        h = cluster_result.indicator_matrix
        num_clusters = cluster_result.num_clusters
        cluster_range = range(num_clusters)
        beta = cluster_result.vehicles_per_cluster

        # ---- Create Gurobi model ----
        self._model = gp.Model("JointHailingPooling")
        self._model.Params.OutputFlag = 0
        model = self._model

        # ===============================================================
        # DECISION VARIABLES
        # ===============================================================

        # x[i, j] in {0,1}: rider i assigned to driver j (hailing)
        self._x = model.addVars(
            rider_ids, driver_ids, vtype=GRB.BINARY, name="x",
        )

        # Fix infeasible hailing pairs to 0
        for rider_id in rider_ids:
            for driver_id in driver_ids:
                if self._phi[(rider_id, driver_id)] <= 0.0:
                    self._x[rider_id, driver_id].UB = 0.0

        # Identify feasible pooling triples (secondary, driver, primary)
        # w[s, j, p] in {0,1}: secondary rider s pooled with driver j
        # whose primary rider is p.  This linearizes the product y[s,j]*x[p,j].
        feasible_triples: list[tuple[int, int, int]] = []
        for (sec_id, drv_id, pri_id), is_feas in feasibility.items():
            if is_feas:
                feasible_triples.append((sec_id, drv_id, pri_id))

        self._w = {}
        for sec_id, drv_id, pri_id in feasible_triples:
            self._w[sec_id, drv_id, pri_id] = model.addVar(
                vtype=GRB.BINARY,
                name=f"w_{sec_id}_{drv_id}_{pri_id}",
            )

        # ===============================================================
        # CONSTRAINTS
        # ===============================================================

        # ---- Hailing Constraints (same as Stage 1) ----

        # C1: Each driver assigned to at most 1 rider
        model.addConstrs(
            (
                gp.quicksum(
                    self._x[i, j] * h[(i, k)]
                    for i in rider_ids
                    for k in cluster_range
                )
                <= 1
                for j in driver_ids
            ),
            name="driver_capacity",
        )

        # C2: Each rider served by at most 1 driver per cluster
        model.addConstrs(
            (
                gp.quicksum(
                    self._x[i, j] * h[(i, k)]
                    for j in driver_ids
                )
                <= 1
                for i in rider_ids
                for k in cluster_range
            ),
            name="rider_capacity",
        )

        # C3: Cluster vehicle quota
        model.addConstrs(
            (
                gp.quicksum(
                    self._x[i, j] * h[(i, k)]
                    for i in rider_ids
                    for j in driver_ids
                )
                <= beta[k]
                for k in cluster_range
            ),
            name="cluster_quota",
        )

        # ---- Linking Constraints: w[s,j,p] <= x[p,j] ----
        # w[s,j,p] can only be 1 if primary rider p IS assigned to driver j
        for sec_id, drv_id, pri_id in feasible_triples:
            model.addConstr(
                self._w[sec_id, drv_id, pri_id] <= self._x[pri_id, drv_id],
                name=f"link_w_x_{sec_id}_{drv_id}_{pri_id}",
            )

        # ---- Pooling Constraints ----

        # C4: Each driver pools with at most 1 secondary rider
        # sum_{s,p} w[s,j,p] <= 1 for each driver j
        drivers_in_triples = sorted(set(drv_id for _, drv_id, _ in feasible_triples))
        for drv_id in drivers_in_triples:
            relevant_w = [
                self._w[s, d, p]
                for (s, d, p) in feasible_triples
                if d == drv_id
            ]
            if relevant_w:
                model.addConstr(
                    gp.quicksum(relevant_w) <= 1,
                    name=f"pool_driver_cap_{drv_id}",
                )

        # C5: Each rider can be a secondary pooling rider for at most 1 driver
        # sum_{j,p} w[s,j,p] <= 1 for each secondary s
        secondaries_in_triples = sorted(set(sec_id for sec_id, _, _ in feasible_triples))
        for sec_id in secondaries_in_triples:
            relevant_w = [
                self._w[s, d, p]
                for (s, d, p) in feasible_triples
                if s == sec_id
            ]
            if relevant_w:
                model.addConstr(
                    gp.quicksum(relevant_w) <= 1,
                    name=f"pool_rider_cap_{sec_id}",
                )

        # C6: A rider matched in hailing cannot also be the secondary pooling rider
        # sum_{j} x[i,j] + sum_{j,p} w[i,j,p] <= 1 for each rider i
        for rider_id in rider_ids:
            hailing_sum = gp.quicksum(
                self._x[rider_id, j] for j in driver_ids
            )
            pooling_sum = gp.quicksum(
                self._w[s, d, p]
                for (s, d, p) in feasible_triples
                if s == rider_id
            )
            model.addConstr(
                hailing_sum + pooling_sum <= 1,
                name=f"exclusive_{rider_id}",
            )

        # C7: For each triple (s,j,p), w[s,j,p] = 1 implies the primary rider
        #     p must be the ONLY one assigned to driver j via x.
        #     This is already enforced by C1 (driver capacity) + the linking
        #     constraint w[s,j,p] <= x[p,j].
        #     We also need: the sum over all primaries for this (s,j) pair
        #     is at most 1 (there can be only one primary per pooling).
        for sec_id in secondaries_in_triples:
            for drv_id in drivers_in_triples:
                relevant_w = [
                    self._w[s, d, p]
                    for (s, d, p) in feasible_triples
                    if s == sec_id and d == drv_id
                ]
                if len(relevant_w) > 1:
                    model.addConstr(
                        gp.quicksum(relevant_w) <= 1,
                        name=f"pool_one_primary_{sec_id}_{drv_id}",
                    )

        # ---- Pickup Feasibility for Pooling (CDF-based) ----
        # For each feasible triple (s, j, p), compute the pooling revenue
        # coefficient and embed feasibility into the objective coefficient.
        #
        # The pooling revenue for w[s,j,p] = 1 is:
        #   delta_r = theta*r_p * phi_pooling(p) + theta*r_s * phi_pooling(s) - r_p * phi_hailing(p)
        #
        # where phi_pooling uses the pooling pickup distances (with detour)
        # and phi_hailing uses the direct hailing pickup distance.
        #
        # Since all phi values can be precomputed, the objective is LINEAR.

        pooling_revenue: dict[tuple[int, int, int], float] = {}

        for sec_id, drv_id, pri_id in feasible_triples:
            dm, du = self._route_distances[(sec_id, drv_id, pri_id)]

            pri_rider = riders[pri_id]
            sec_rider = riders[sec_id]
            patience_pri = pri_rider.patience - (match_time - pri_rider.arrival_time)
            patience_sec = sec_rider.patience - (match_time - sec_rider.arrival_time)

            # On-time probability for primary rider under pooling route
            phi_pri_pooling = speed_dist.phi(dm, patience_pri)
            # On-time probability for secondary rider under pooling route
            phi_sec_pooling = speed_dist.phi(du, patience_sec)
            # Original hailing phi for primary rider (direct pickup)
            phi_pri_hailing = self._phi[(pri_id, drv_id)]

            # Pooling revenue increment
            # = discounted_primary_revenue + discounted_secondary_revenue - original_hailing_revenue
            delta = (
                pri_rider.reward_discounted * phi_pri_pooling
                + sec_rider.reward_discounted * phi_sec_pooling
                - pri_rider.reward * phi_pri_hailing
            )

            pooling_revenue[(sec_id, drv_id, pri_id)] = delta

        # ===============================================================
        # OBJECTIVE
        # ===============================================================
        # max  sum_{i,j} r_i * phi_ij * x_ij  +  sum_{s,j,p} delta_r_{s,j,p} * w_{s,j,p}
        obj = gp.LinExpr()

        # Hailing revenue
        for i in rider_ids:
            for j in driver_ids:
                coeff = riders[i].reward * self._phi[(i, j)]
                if coeff > 0:
                    obj += coeff * self._x[i, j]

        # Pooling revenue
        for (sec_id, drv_id, pri_id), delta in pooling_revenue.items():
            obj += delta * self._w[sec_id, drv_id, pri_id]

        model.setObjective(obj, GRB.MAXIMIZE)
        model.update()

        self._is_built = True

        num_w = len(self._w)
        logger.debug(
            "JointDispatchModel built: %d riders, %d drivers, %d clusters, "
            "%d x-vars, %d w-vars, %d constraints",
            len(rider_ids), len(driver_ids), num_clusters,
            len(rider_ids) * len(driver_ids), num_w,
            model.NumConstrs,
        )

    # ------------------------------------------------------------------ #
    #  Solve
    # ------------------------------------------------------------------ #

    def solve(self, time_limit: float = 300.0, mip_gap: float = 1e-4) -> bool:
        """Solve the joint MIP.

        Args:
            time_limit: Solver wall-clock time limit in seconds.
            mip_gap: Relative MIP optimality gap tolerance.

        Returns:
            True if an optimal or feasible solution was found.

        Raises:
            RuntimeError: If build() has not been called.
        """
        if not self._is_built or self._model is None:
            raise RuntimeError("Must call build() before solve().")

        self._model.Params.TimeLimit = time_limit
        self._model.Params.MIPGap = mip_gap
        self._model.optimize()

        status = self._model.Status
        is_feasible = status in (GRB.OPTIMAL, GRB.SUBOPTIMAL, GRB.TIME_LIMIT)

        if status == GRB.TIME_LIMIT and self._model.SolCount == 0:
            is_feasible = False

        logger.info(
            "JointDispatchModel solved: status=%d, obj=%.4f, gap=%.6f, "
            "time=%.3fs",
            status,
            self._model.ObjVal if is_feasible else float("nan"),
            self._model.MIPGap if is_feasible else float("nan"),
            self._model.Runtime,
        )

        return is_feasible

    # ------------------------------------------------------------------ #
    #  Solution extraction
    # ------------------------------------------------------------------ #

    def extract_solution(self) -> list[Assignment]:
        """Extract hailing and pooling assignments from the solved model.

        Returns:
            List of Assignment dataclasses for all matched pairs.

        Raises:
            RuntimeError: If the model has not been solved.
        """
        self._check_solution_available()
        assert self._model is not None
        assert self._x is not None
        assert self._speed_dist is not None

        assignments: list[Assignment] = []
        expected_speed = self._speed_dist.expected_speed

        # Extract hailing assignments (x[i,j] > 0.5)
        hailing_map: dict[int, int] = {}  # rider_id -> driver_id
        for rider_id in self._rider_ids:
            for driver_id in self._driver_ids:
                if self._x[rider_id, driver_id].X > 0.5:
                    hailing_map[rider_id] = driver_id
                    distance = self._distances_rd[(rider_id, driver_id)]
                    pickup_time = distance * expected_speed
                    rider = self._riders[rider_id]
                    remaining_patience = rider.patience - (
                        self._match_time - rider.arrival_time
                    )
                    on_time = pickup_time <= remaining_patience
                    cluster_id = self._get_rider_cluster(rider_id)

                    assignments.append(
                        Assignment(
                            rider_id=rider_id,
                            driver_id=driver_id,
                            service_type=ServiceType.HAILING,
                            pickup_distance=distance,
                            pickup_time=pickup_time,
                            on_time=on_time,
                            cluster_id=cluster_id,
                        )
                    )
                    break

        # Extract pooling assignments (w[s,j,p] > 0.5)
        for (sec_id, drv_id, pri_id), var in self._w.items():
            if var.X > 0.5:
                dm, du = self._route_distances[(sec_id, drv_id, pri_id)]
                sec_rider = self._riders[sec_id]
                remaining_patience = sec_rider.patience - (
                    self._match_time - sec_rider.arrival_time
                )
                pickup_time = du * expected_speed
                on_time = pickup_time <= remaining_patience
                cluster_id = self._get_rider_cluster(sec_id)

                assignments.append(
                    Assignment(
                        rider_id=sec_id,
                        driver_id=drv_id,
                        service_type=ServiceType.POOLING,
                        pickup_distance=du,
                        pickup_time=pickup_time,
                        on_time=on_time,
                        cluster_id=cluster_id,
                        pooling_partner_id=pri_id,
                    )
                )

        return assignments

    # ------------------------------------------------------------------ #
    #  Solver statistics
    # ------------------------------------------------------------------ #

    def get_solve_stats(self) -> dict:
        """Return solver statistics.

        Returns:
            Dictionary with keys: solve_time, mip_gap, status, obj_val,
            num_vars, num_constrs, sol_count.

        Raises:
            RuntimeError: If the model has not been solved.
        """
        if self._model is None:
            raise RuntimeError("No model to report stats for.")

        status = self._model.Status
        has_solution = self._model.SolCount > 0

        return {
            "solve_time": self._model.Runtime,
            "mip_gap": self._model.MIPGap if has_solution else float("inf"),
            "status": status,
            "obj_val": self._model.ObjVal if has_solution else float("nan"),
            "num_vars": self._model.NumVars,
            "num_constrs": self._model.NumConstrs,
            "sol_count": self._model.SolCount,
        }

    # ------------------------------------------------------------------ #
    #  Properties
    # ------------------------------------------------------------------ #

    @property
    def objective_value(self) -> float:
        """Optimal objective value."""
        if self._model is None or self._model.SolCount == 0:
            return float("nan")
        return self._model.ObjVal

    # ------------------------------------------------------------------ #
    #  Private helpers
    # ------------------------------------------------------------------ #

    def _check_solution_available(self) -> None:
        """Raise RuntimeError if no solution is available."""
        if self._model is None:
            raise RuntimeError("Model has not been built.")
        if self._model.SolCount == 0:
            raise RuntimeError(
                f"No solution available. Model status: {self._model.Status}"
            )

    def _get_rider_cluster(self, rider_id: int) -> int:
        """Return the cluster index for a given rider."""
        if self._cluster_result is None:
            return -1
        h = self._cluster_result.indicator_matrix
        for k in range(self._cluster_result.num_clusters):
            if h.get((rider_id, k), 0) == 1:
                return k
        return -1
