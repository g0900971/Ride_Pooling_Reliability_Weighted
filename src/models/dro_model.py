"""Wasserstein DRO (Distributionally Robust Optimization) benchmark dispatch model.

Implements a conservative variant of the ride-hailing assignment using a
pessimistic adjustment to the on-time probability phi_ij.  The Wasserstein DRO
formulation protects against distributional ambiguity by penalising phi values
by the Wasserstein ball radius epsilon:

    phi_ij^DRO = max(0, phi_ij - epsilon)

This yields a tractable approximation of the exact Wasserstein DRO problem
(Esfahani & Kuhn, 2018):

    max_{x in X}  min_{P in B_eps(P_hat)}  E_P[ sum_i r_i * 1(t_i <= tau_i) ]

The assignment MIP becomes:

    max  sum_{i in I, j in J}  r_i * phi_ij^DRO * x_ij

    s.t. same assignment constraints as the hailing model
         x_ij = 0  if phi_ij^DRO == 0
         x_ij in {0, 1}

When epsilon=0, this reduces to the standard RideHailingModel.  As epsilon
increases, the model becomes more conservative.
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
from src.models.hailing_model import compute_phi_dict
from src.speed_distribution import SpeedDistribution

logger = logging.getLogger(__name__)


def compute_phi_dro(
    phi_nominal: dict[tuple[int, int], float],
    epsilon: float,
) -> dict[tuple[int, int], float]:
    """Apply Wasserstein DRO pessimistic adjustment to nominal phi values.

    phi_ij^DRO = max(0, phi_ij - epsilon)

    Args:
        phi_nominal: Mapping (rider_id, driver_id) -> nominal phi in [0, 1].
        epsilon: Wasserstein ball radius (non-negative).

    Returns:
        Dictionary mapping (rider_id, driver_id) -> DRO-adjusted phi in [0, 1].
    """
    return {
        key: max(0.0, phi_val - epsilon)
        for key, phi_val in phi_nominal.items()
    }


class DRODispatchModel(BaseDispatchModel):
    """Wasserstein DRO benchmark binary assignment MIP.

    Assigns riders to drivers to maximise worst-case expected on-time revenue
    over distributions in a Wasserstein ball of radius epsilon.

    Lifecycle::

        model = DRODispatchModel(epsilon=0.10)
        model.build(rider_ids=..., driver_ids=..., ...)
        if model.solve():
            assignments = model.extract_solution()
            stats = model.get_solve_stats()

    Args:
        epsilon: Wasserstein ball radius in [0, 1].  Default 0.10.
    """

    def __init__(self, epsilon: float = 0.10) -> None:
        if not (0.0 <= epsilon <= 1.0):
            raise ValueError(f"epsilon must be in [0, 1], got {epsilon}.")
        self.epsilon = epsilon

        self._model: Optional[gp.Model] = None
        self._x: Optional[gp.tupledict] = None
        self._phi_nominal: dict[tuple[int, int], float] = {}
        self._phi_dro: dict[tuple[int, int], float] = {}

        self._rider_ids: list[int] = []
        self._driver_ids: list[int] = []
        self._riders: dict[int, Rider] = {}
        self._cluster_result: Optional[ClusterResult] = None
        self._distances_rd: dict[tuple[int, int], float] = {}
        self._speed_dist: Optional[SpeedDistribution] = None
        self._match_time: float = 0.0
        self._is_built: bool = False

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
        """Construct the DRO dispatch MIP.

        Computes nominal phi values, applies DRO penalty, and builds the
        assignment MIP with DRO-adjusted coefficients.
        """
        if not rider_ids or not driver_ids:
            raise ValueError(
                "rider_ids and driver_ids must be non-empty. "
                f"Got {len(rider_ids)} riders, {len(driver_ids)} drivers."
            )

        self._rider_ids = list(rider_ids)
        self._driver_ids = list(driver_ids)
        self._riders = riders
        self._cluster_result = cluster_result
        self._distances_rd = distances_rd
        self._speed_dist = speed_dist
        self._match_time = match_time

        # Compute nominal phi values (reuse hailing model helper)
        self._phi_nominal = compute_phi_dict(
            rider_ids, driver_ids, distances_rd, riders, speed_dist, match_time,
        )

        # Apply DRO penalty
        self._phi_dro = compute_phi_dro(self._phi_nominal, self.epsilon)

        h = cluster_result.indicator_matrix
        num_clusters = cluster_result.num_clusters
        cluster_range = range(num_clusters)
        beta = cluster_result.vehicles_per_cluster

        self._model = gp.Model("DRO_Dispatch")
        self._model.Params.OutputFlag = 0
        model = self._model

        self._x = model.addVars(
            rider_ids, driver_ids, vtype=GRB.BINARY, name="x",
        )

        # Fix infeasible pairs
        for rider_id in rider_ids:
            for driver_id in driver_ids:
                if self._phi_dro[(rider_id, driver_id)] <= 0.0:
                    self._x[rider_id, driver_id].UB = 0.0

        # Constraint 1: Each driver assigned to at most 1 rider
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

        # Constraint 3: Cluster vehicle quota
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

        # Objective: maximise DRO-adjusted expected on-time revenue
        model.setObjective(
            gp.quicksum(
                riders[i].reward * self._phi_dro[(i, j)] * self._x[i, j]
                for i in rider_ids
                for j in driver_ids
            ),
            GRB.MAXIMIZE,
        )

        self._is_built = True
        logger.debug(
            "DRODispatchModel built: %d riders, %d drivers, %d clusters, "
            "epsilon=%.3f",
            len(rider_ids), len(driver_ids), num_clusters, self.epsilon,
        )

    def solve(self, time_limit: float = 300.0, mip_gap: float = 1e-4) -> bool:
        """Solve the DRO dispatch MIP."""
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
            "DRODispatchModel solved: status=%d, obj=%.4f, gap=%.6f, "
            "time=%.3fs, epsilon=%.3f",
            status,
            self._model.ObjVal if is_feasible else float("nan"),
            self._model.MIPGap if is_feasible else float("nan"),
            self._model.Runtime,
            self.epsilon,
        )
        return is_feasible

    def extract_solution(self) -> list[Assignment]:
        """Extract assignments from the solved model."""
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
                    break

        return assignments

    def get_solve_stats(self) -> dict:
        """Return solver statistics."""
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
            "epsilon": self.epsilon,
        }

    @property
    def phi_dro_values(self) -> dict[tuple[int, int], float]:
        """Access the DRO-adjusted phi matrix (read-only copy)."""
        return dict(self._phi_dro)

    @property
    def objective_value(self) -> float:
        if self._model is None or self._model.SolCount == 0:
            return float("nan")
        return self._model.ObjVal

    def _check_solution_available(self) -> None:
        if self._model is None:
            raise RuntimeError("Model has not been built.")
        if self._model.SolCount == 0:
            raise RuntimeError(
                f"No solution available. Model status: {self._model.Status}"
            )

    def _get_rider_cluster(self, rider_id: int) -> int:
        if self._cluster_result is None:
            return -1
        h = self._cluster_result.indicator_matrix
        for k in range(self._cluster_result.num_clusters):
            if h.get((rider_id, k), 0) == 1:
                return k
        return -1
