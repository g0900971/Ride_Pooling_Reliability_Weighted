"""SAA (Sample Average Approximation) benchmark dispatch model.

Approximates expected on-time revenue by averaging over S sampled speed
scenarios.  For each scenario s and driver j, a speed v_j^s is drawn from the
discrete speed distribution PMF.  The on-time indicator w_ijs is a binary
*parameter* (not a variable): w_ijs = 1 iff d_ij * v_j^s <= tau_i.

Using the simplified (computationally preferred) formulation, the empirical
on-time rate for pair (i, j) is:

    phi_ij_saa = (1/S) * sum_{s=1..S} 1[d_ij * v_j^s <= tau_i]

The assignment MIP is then identical to the hailing model but with phi_ij_saa
coefficients instead of the CDF-based phi_ij:

    max  sum_{i,j}  r_i * phi_ij_saa * x_ij

    s.t. same assignment constraints as the hailing model
         x_ij in {0, 1}
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import gurobipy as gp
from gurobipy import GRB

from src.data_types import (
    Assignment,
    ClusterResult,
    Rider,
    ServiceType,
)
from src.models.base_model import BaseDispatchModel
from src.speed_distribution import SpeedDistribution

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper: compute SAA phi values from sampled speed scenarios
# ---------------------------------------------------------------------------

def compute_phi_saa(
    rider_ids: list[int],
    driver_ids: list[int],
    distances_rd: dict[tuple[int, int], float],
    riders: dict[int, Rider],
    speed_dist: SpeedDistribution,
    match_time: float,
    num_scenarios: int,
    rng: np.random.Generator,
) -> dict[tuple[int, int], float]:
    """Compute empirical on-time rates from sampled speed scenarios.

    For each scenario s in {1, ..., S}, we sample one speed v_j^s per driver j
    from the speed distribution PMF.  The on-time indicator for pair (i, j) in
    scenario s is:

        w_ijs = 1   if d_ij * v_j^s <= remaining_patience_i
              = 0   otherwise

    The SAA phi is the empirical average: phi_ij_saa = (1/S) * sum_s w_ijs.

    Args:
        rider_ids: List of rider IDs in the current epoch.
        driver_ids: List of driver IDs in the current epoch.
        distances_rd: Mapping (rider_id, driver_id) -> pickup distance (km).
        riders: Mapping rider_id -> Rider dataclass.
        speed_dist: Discrete speed distribution with sample_speeds() method.
        match_time: Current dispatch epoch time (minutes).
        num_scenarios: Number of speed scenarios S to sample.
        rng: NumPy random generator for reproducibility.

    Returns:
        Dictionary mapping (rider_id, driver_id) -> empirical on-time rate
        in [0, 1].
    """
    num_drivers = len(driver_ids)

    # Sample speed matrix: shape (S, M), each entry is a speed in min/km
    # speed_scenarios[s, j_idx] = v_j^s
    speed_scenarios = np.empty((num_scenarios, num_drivers), dtype=np.float64)
    for scenario_idx in range(num_scenarios):
        speed_scenarios[scenario_idx, :] = speed_dist.sample_speeds(
            num_drivers, rng,
        )

    # Precompute remaining patience for each rider
    remaining_patience: dict[int, float] = {}
    for rider_id in rider_ids:
        rider = riders[rider_id]
        remaining_patience[rider_id] = rider.patience - (
            match_time - rider.arrival_time
        )

    # Compute empirical on-time rates
    phi_saa: dict[tuple[int, int], float] = {}
    for rider_id in rider_ids:
        tau_i = remaining_patience[rider_id]
        for driver_idx, driver_id in enumerate(driver_ids):
            distance = distances_rd[(rider_id, driver_id)]

            if distance <= 0.0:
                # Co-located: always on time
                phi_saa[(rider_id, driver_id)] = 1.0
                continue

            if tau_i <= 0.0:
                # No patience left: never on time for positive distance
                phi_saa[(rider_id, driver_id)] = 0.0
                continue

            # Count on-time scenarios: d_ij * v_j^s <= tau_i
            # speed_scenarios[:, driver_idx] gives all S sampled speeds for
            # driver j. Travel time = distance * speed (since speed is min/km).
            travel_times = distance * speed_scenarios[:, driver_idx]
            on_time_count = np.sum(travel_times <= tau_i)
            phi_saa[(rider_id, driver_id)] = float(on_time_count) / num_scenarios

    return phi_saa


# ---------------------------------------------------------------------------
# Main model class
# ---------------------------------------------------------------------------

class SAADispatchModel(BaseDispatchModel):
    """SAA benchmark dispatch model using sampled speed scenarios.

    Instead of computing phi from the exact CDF, this model samples S speed
    scenarios and uses empirical on-time rates.  As S -> infinity, phi_saa
    converges to the CDF-based phi.

    Lifecycle::

        model = SAADispatchModel(num_scenarios=50)
        model.build(rider_ids=..., driver_ids=..., ..., rng=rng)
        if model.solve():
            assignments = model.extract_solution()
            stats = model.get_solve_stats()

    Args:
        num_scenarios: Number of speed scenarios to sample. Higher values
            give better approximation but slower phi computation.
    """

    def __init__(self, num_scenarios: int = 50) -> None:
        if num_scenarios < 1:
            raise ValueError(
                f"num_scenarios must be >= 1, got {num_scenarios}."
            )
        self.num_scenarios = num_scenarios

        self._model: Optional[gp.Model] = None
        self._x: Optional[gp.tupledict] = None
        self._phi_saa: dict[tuple[int, int], float] = {}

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
        rng: np.random.Generator,
    ) -> None:
        """Construct the SAA dispatch MIP model.

        Samples S speed scenarios, computes empirical on-time rates phi_saa,
        and builds the same assignment MIP structure as the hailing model but
        with phi_saa coefficients.

        Args:
            rider_ids: Ordered list of rider IDs in this epoch.
            driver_ids: Ordered list of driver IDs in this epoch.
            cluster_result: Clustering output with indicator_matrix and
                vehicles_per_cluster.
            distances_rd: Mapping (rider_id, driver_id) -> pickup distance.
            riders: Mapping rider_id -> Rider dataclass.
            speed_dist: Discrete speed distribution for sampling.
            match_time: Current epoch dispatch time (minutes).
            rng: NumPy random generator for reproducible sampling.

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

        # Compute SAA phi values via sampling
        self._phi_saa = compute_phi_saa(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            distances_rd=distances_rd,
            riders=riders,
            speed_dist=speed_dist,
            match_time=match_time,
            num_scenarios=self.num_scenarios,
            rng=rng,
        )

        # Shorthand
        h = cluster_result.indicator_matrix
        num_clusters = cluster_result.num_clusters
        cluster_range = range(num_clusters)
        beta = cluster_result.vehicles_per_cluster

        # Create Gurobi model
        self._model = gp.Model("SAA_Dispatch")
        self._model.Params.OutputFlag = 0
        model = self._model

        # Decision variables: x[i, j] in {0, 1}
        self._x = model.addVars(
            rider_ids, driver_ids, vtype=GRB.BINARY, name="x",
        )

        # Fix infeasible pairs to 0 (phi_saa == 0)
        for rider_id in rider_ids:
            for driver_id in driver_ids:
                if self._phi_saa[(rider_id, driver_id)] <= 0.0:
                    self._x[rider_id, driver_id].UB = 0.0

        # Constraint 1: Each driver assigned to at most 1 rider globally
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

        # Objective: maximise expected on-time revenue (SAA approximation)
        model.setObjective(
            gp.quicksum(
                riders[i].reward * self._phi_saa[(i, j)] * self._x[i, j]
                for i in rider_ids
                for j in driver_ids
            ),
            GRB.MAXIMIZE,
        )

        self._is_built = True
        logger.debug(
            "SAADispatchModel built: %d riders, %d drivers, %d clusters, "
            "%d scenarios, %d variables, %d constraints",
            len(rider_ids),
            len(driver_ids),
            num_clusters,
            self.num_scenarios,
            model.NumVars,
            model.NumConstrs,
        )

    # ------------------------------------------------------------------ #
    #  Solve
    # ------------------------------------------------------------------ #

    def solve(self, time_limit: float = 300.0, mip_gap: float = 1e-4) -> bool:
        """Solve the SAA dispatch MIP.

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
            "SAADispatchModel solved: status=%d, obj=%.4f, gap=%.6f, "
            "time=%.3fs, scenarios=%d",
            status,
            self._model.ObjVal if is_feasible else float("nan"),
            self._model.MIPGap if is_feasible else float("nan"),
            self._model.Runtime,
            self.num_scenarios,
        )

        return is_feasible

    # ------------------------------------------------------------------ #
    #  Solution extraction
    # ------------------------------------------------------------------ #

    def extract_solution(self) -> list[Assignment]:
        """Extract assignments from the solved model.

        Returns a list of Assignment dataclasses for all matched rider-driver
        pairs (x_ij > 0.5).  Pickup time is computed using the expected speed
        from the distribution.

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
                    break  # Each rider matched to at most one driver

        return assignments

    # ------------------------------------------------------------------ #
    #  Solver statistics
    # ------------------------------------------------------------------ #

    def get_solve_stats(self) -> dict:
        """Return solver statistics.

        Returns:
            Dictionary with keys: solve_time, mip_gap, status, obj_val,
            num_vars, num_constrs, sol_count, num_scenarios.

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
            "num_scenarios": self.num_scenarios,
        }

    # ------------------------------------------------------------------ #
    #  Properties
    # ------------------------------------------------------------------ #

    @property
    def phi_saa_values(self) -> dict[tuple[int, int], float]:
        """Access the precomputed SAA phi matrix (read-only copy).

        Returns:
            Dictionary mapping (rider_id, driver_id) -> phi_saa value.
        """
        return dict(self._phi_saa)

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
