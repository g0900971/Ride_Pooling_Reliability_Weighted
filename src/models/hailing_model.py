"""Stage 1 Ride-Hailing MIP model using Gurobi.

Solves a binary assignment problem within each cluster to maximise expected
on-time revenue.  The formulation follows Proposition 1 in the paper:

    max  sum_{i in I, j in J}  r_i * phi_ij * x_ij

    s.t. sum_{i in I}  x_ij * h_ik  <= 1    for all j in J, k in K
         sum_{j in J}  x_ij * h_ik  <= 1    for all i in I, k in K
         sum_{i,j}     x_ij * h_ik  == Beta_k   for all k in K
         x_ij = 0                             if phi_ij == 0
         x_ij in {0, 1}

where phi_ij = on-time probability computed via SpeedDistribution.phi().

This module replaces the old CPLEX-based ``riderHailingMatches.py``.
"""

from __future__ import annotations

import logging
from typing import Optional

import gurobipy as gp
from gurobipy import GRB

from src.data_types import (
    Assignment,
    ClusterResult,
    HailingInfo,
    Rider,
    ServiceType,
)
from src.models.base_model import BaseDispatchModel
from src.speed_distribution import SpeedDistribution

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper: precompute phi matrix
# ---------------------------------------------------------------------------

def compute_phi_dict(
    rider_ids: list[int],
    driver_ids: list[int],
    distances_rd: dict[tuple[int, int], float],
    riders: dict[int, Rider],
    speed_dist: SpeedDistribution,
    match_time: float,
) -> dict[tuple[int, int], float]:
    """Compute on-time probabilities for all (rider, driver) pairs.

    For each pair (i, j), computes the on-time pickup probability
    phi_ij = P(pickup_time <= remaining_patience_i) using the discrete
    speed distribution CDF.

    Args:
        rider_ids: List of rider IDs in the current epoch.
        driver_ids: List of driver IDs in the current epoch.
        distances_rd: Mapping (rider_id, driver_id) -> pickup distance (km).
        riders: Mapping rider_id -> Rider dataclass.
        speed_dist: Discrete speed distribution with phi() method.
        match_time: Current dispatch epoch time.

    Returns:
        Dictionary mapping (rider_id, driver_id) -> phi value in [0, 1].
    """
    phi: dict[tuple[int, int], float] = {}
    for rider_id in rider_ids:
        rider = riders[rider_id]
        remaining_patience = rider.patience - (match_time - rider.arrival_time)
        for driver_id in driver_ids:
            distance = distances_rd[(rider_id, driver_id)]
            phi[(rider_id, driver_id)] = speed_dist.phi(distance, remaining_patience)
    return phi


# ---------------------------------------------------------------------------
# Main model class
# ---------------------------------------------------------------------------

class RideHailingModel(BaseDispatchModel):
    """Stage 1 ride-hailing binary assignment MIP.

    Lifecycle::

        model = RideHailingModel()
        model.build(rider_ids=..., driver_ids=..., ...)
        if model.solve():
            assignments = model.extract_solution()
            hailing_info = model.extract_hailing_info()
            stats = model.get_solve_stats()
    """

    def __init__(self) -> None:
        self._model: Optional[gp.Model] = None
        self._x: Optional[gp.tupledict] = None
        self._phi: dict[tuple[int, int], float] = {}

        # Stored build parameters (needed for solution extraction)
        self._rider_ids: list[int] = []
        self._driver_ids: list[int] = []
        self._riders: dict[int, Rider] = {}
        self._cluster_result: Optional[ClusterResult] = None
        self._distances_rd: dict[tuple[int, int], float] = {}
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
        riders: dict[int, Rider],
        speed_dist: SpeedDistribution,
        match_time: float,
    ) -> None:
        """Construct the Gurobi MIP model.

        Args:
            rider_ids: Ordered list of rider IDs in this epoch.
            driver_ids: Ordered list of driver IDs in this epoch.
            cluster_result: Clustering output with indicator_matrix and
                vehicles_per_cluster.
            distances_rd: Mapping (rider_id, driver_id) -> pickup distance.
            riders: Mapping rider_id -> Rider dataclass.
            speed_dist: Discrete speed distribution for phi computation.
            match_time: Current epoch dispatch time (minutes).

        Raises:
            ValueError: If rider_ids or driver_ids are empty.
        """
        if not rider_ids or not driver_ids:
            raise ValueError(
                "rider_ids and driver_ids must be non-empty. "
                f"Got {len(rider_ids)} riders, {len(driver_ids)} drivers."
            )

        # Store references for solution extraction
        self._rider_ids = list(rider_ids)
        self._driver_ids = list(driver_ids)
        self._riders = riders
        self._cluster_result = cluster_result
        self._distances_rd = distances_rd
        self._speed_dist = speed_dist
        self._match_time = match_time

        # Precompute phi values
        self._phi = compute_phi_dict(
            rider_ids, driver_ids, distances_rd, riders, speed_dist, match_time,
        )

        # Shorthand
        h = cluster_result.indicator_matrix
        num_clusters = cluster_result.num_clusters
        cluster_range = range(num_clusters)
        beta = cluster_result.vehicles_per_cluster

        # Create Gurobi model
        self._model = gp.Model("RideHailing")
        self._model.Params.OutputFlag = 0
        model = self._model

        # Decision variables: x[i, j] in {0, 1}
        self._x = model.addVars(
            rider_ids, driver_ids, vtype=GRB.BINARY, name="x",
        )

        # Fix infeasible pairs to 0
        for rider_id in rider_ids:
            for driver_id in driver_ids:
                if self._phi[(rider_id, driver_id)] <= 0.0:
                    self._x[rider_id, driver_id].UB = 0.0

        # Constraint 1: Each driver assigned to at most 1 rider globally
        #   sum_{i in I, k in K} x_ij * h_ik <= 1   for all j in J
        #   Since each rider i belongs to exactly one cluster k (h_ik=1),
        #   this simplifies to sum_i x_ij <= 1 for each driver j.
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

        # Constraint 2: Each rider served by at most 1 driver per cluster
        #   sum_{j in J} x_ij * h_ik <= 1   for all i in I, k in K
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

        # Constraint 3: At most Beta_k vehicles dispatched per cluster
        #   sum_{i,j} x_ij * h_ik <= Beta_k   for all k in K
        #   Using <= instead of == for robustness in rolling-horizon epochs
        #   where a cluster may have fewer riders than allocated vehicles.
        #   The maximisation objective ensures the solver fills quotas when possible.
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

        # Objective: maximise expected on-time revenue
        model.setObjective(
            gp.quicksum(
                riders[i].reward * self._phi[(i, j)] * self._x[i, j]
                for i in rider_ids
                for j in driver_ids
            ),
            GRB.MAXIMIZE,
        )

        self._is_built = True
        logger.debug(
            "RideHailingModel built: %d riders, %d drivers, %d clusters, "
            "%d variables, %d constraints",
            len(rider_ids),
            len(driver_ids),
            num_clusters,
            model.NumVars,
            model.NumConstrs,
        )

    # ------------------------------------------------------------------ #
    #  Solve
    # ------------------------------------------------------------------ #

    def solve(self, time_limit: float = 300.0, mip_gap: float = 1e-4) -> bool:
        """Solve the ride-hailing MIP.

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
            "RideHailingModel solved: status=%d, obj=%.4f, gap=%.6f, "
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
        """Extract assignments from the solved model.

        Returns a list of Assignment dataclasses for all matched rider-driver
        pairs (x_ij > 0.5).  Each assignment includes the realized pickup
        time computed from the rider's Rider object and the matched driver's
        realized speed (from the Rider dataclass -- note: we use the speed
        distribution expected speed for pickup_time since the actual driver
        speed is only realized post-dispatch).

        Returns:
            List of Assignment objects for matched pairs.

        Raises:
            RuntimeError: If the model has not been solved or no solution exists.
        """
        self._check_solution_available()
        assert self._model is not None
        assert self._x is not None
        assert self._speed_dist is not None

        assignments: list[Assignment] = []
        expected_speed = self._speed_dist.expected_speed

        for rider_id in self._rider_ids:
            for driver_id in self._driver_ids:
                if self._x[rider_id, driver_id].X > 0.5:
                    distance = self._distances_rd[(rider_id, driver_id)]
                    # Pickup time using expected speed (min/km)
                    pickup_time = distance * expected_speed
                    rider = self._riders[rider_id]
                    remaining_patience = rider.patience - (
                        self._match_time - rider.arrival_time
                    )
                    on_time = pickup_time <= remaining_patience

                    # Determine cluster membership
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
                    break  # Each rider matched to at most one driver

        return assignments

    def extract_hailing_info(self) -> HailingInfo:
        """Build structured output for Stage 2 pooling model.

        Returns:
            HailingInfo with:
            - sol_hailing: {rider_id: driver_id} for matched pairs
            - r_bar: {rider_id: r_i * phi_ij} for matched riders
            - cluster_drivers: cluster_k -> [driver_ids]
            - matched_riders: cluster_k -> [matched rider_ids]
            - unmatched_riders: cluster_k -> [unmatched rider_ids]
            - driver_to_rider: {driver_id: rider_id}

        Raises:
            RuntimeError: If the model has not been solved or no solution exists.
        """
        self._check_solution_available()
        assert self._model is not None
        assert self._x is not None
        assert self._cluster_result is not None

        h = self._cluster_result.indicator_matrix
        num_clusters = self._cluster_result.num_clusters

        # Extract matched pairs
        sol_hailing: dict[int, int] = {}
        for rider_id in self._rider_ids:
            for driver_id in self._driver_ids:
                if self._x[rider_id, driver_id].X > 0.5:
                    sol_hailing[rider_id] = driver_id
                    break

        # Compute r_bar: expected revenue for each matched pair
        r_bar: dict[int, float] = {}
        for rider_id, driver_id in sol_hailing.items():
            r_bar[rider_id] = (
                self._riders[rider_id].reward
                * self._phi[(rider_id, driver_id)]
            )

        # Driver-to-rider mapping (inverse of sol_hailing)
        driver_to_rider: dict[int, int] = {
            driver_id: rider_id
            for rider_id, driver_id in sol_hailing.items()
        }

        # Build per-cluster structures
        matched_set = set(sol_hailing.keys())
        cluster_drivers: list[list[int]] = [[] for _ in range(num_clusters)]
        matched_riders: list[list[int]] = [[] for _ in range(num_clusters)]
        unmatched_riders: list[list[int]] = [[] for _ in range(num_clusters)]

        for k in range(num_clusters):
            for rider_id in self._rider_ids:
                if h.get((rider_id, k), 0) == 1:
                    if rider_id in matched_set:
                        matched_riders[k].append(rider_id)
                    else:
                        unmatched_riders[k].append(rider_id)

            # Drivers assigned to cluster k: those serving a rider in cluster k
            for rider_id in matched_riders[k]:
                cluster_drivers[k].append(sol_hailing[rider_id])

        return HailingInfo(
            sol_hailing=sol_hailing,
            r_bar=r_bar,
            cluster_drivers=cluster_drivers,
            matched_riders=matched_riders,
            unmatched_riders=unmatched_riders,
            driver_to_rider=driver_to_rider,
        )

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
    def phi_values(self) -> dict[tuple[int, int], float]:
        """Access the precomputed phi matrix (read-only copy).

        Returns:
            Dictionary mapping (rider_id, driver_id) -> phi value.
        """
        return dict(self._phi)

    @property
    def objective_value(self) -> float:
        """Optimal objective value.

        Returns:
            The objective value if a solution exists, NaN otherwise.
        """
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
                "No solution available. Model status: "
                f"{self._model.Status}"
            )

    def _get_rider_cluster(self, rider_id: int) -> int:
        """Return the cluster index for a given rider.

        Args:
            rider_id: The rider's ID.

        Returns:
            Cluster index (0-based), or -1 if not found.
        """
        if self._cluster_result is None:
            return -1
        h = self._cluster_result.indicator_matrix
        for k in range(self._cluster_result.num_clusters):
            if h.get((rider_id, k), 0) == 1:
                return k
        return -1
