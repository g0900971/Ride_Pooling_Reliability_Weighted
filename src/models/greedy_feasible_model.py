"""Feasibility-aware greedy dispatch model.

Extends the distance-based greedy by pruning rider-driver pairs
where the expected pickup time exceeds the rider's remaining patience.
This reduces cancellation rates compared to the pure-distance greedy.

Algorithm
---------
Inherits the two-phase greedy (rider-rider pairing + rider-driver
assignment) from GreedyDispatchModel.  Three changes relative to the
base class:

1.  **build()**: After the parent populates ``_dist_rd``, sets
    ``dist_rd[i, j] = inf`` whenever ``d_ij * E[V] > tau_i`` (initial
    pruning of direct rider-driver pairs).

2.  **_process_rider_driver_pair()**: When a solo rider is assigned and
    the greedy updates ``_dist_rd[other, driver]`` to the rider-rider
    distance for potential pooling, re-applies the feasibility check on
    the new distance value.

3.  **_process_rider_rider_pair()**: When an unmatched rider joins an
    already-assigned rider's driver (pooling), checks that the computed
    pickup distance is feasible before committing the assignment.

Together, these three hooks ensure that no rider is ever assigned a
pickup that exceeds patience at expected speed --- whether through
direct hailing, rider-driver pool entry, or rider-rider pool entry.
"""

from __future__ import annotations

import logging

from src.data_types import (
    ClusterResult,
    DistanceMatrices,
    Driver,
    Rider,
)
from src.models.greedy_model import GreedyDispatchModel
from src.speed_distribution import SpeedDistribution

logger = logging.getLogger(__name__)


class GreedyFeasibleModel(GreedyDispatchModel):
    """Greedy dispatch with feasibility-aware pruning.

    Before and during matching, prunes rider-driver pairs where
    ``d_ij * E[V] > remaining_patience_i``.  This prevents assigning
    riders to drivers who cannot reach them on time at expected speed.

    All other behaviour (solve, extract_solution, get_solve_stats)
    is inherited unchanged from GreedyDispatchModel.
    """

    def __init__(self) -> None:
        super().__init__()
        # Set during build(), used by feasibility checks in solve loop
        self._expected_speed: float = 0.0
        self._remaining_patience: dict[int, float] = {}

    # ------------------------------------------------------------------ #
    #  Feasibility helper
    # ------------------------------------------------------------------ #

    def _is_feasible_pickup(self, rider_id: int, pickup_distance: float) -> bool:
        """Check whether a pickup is feasible at expected speed.

        Args:
            rider_id: The rider being picked up.
            pickup_distance: Distance the driver must travel to reach the rider (km).

        Returns:
            True if expected pickup time is within remaining patience.
        """
        remaining = self._remaining_patience.get(rider_id, 0.0)
        if remaining <= 0.0:
            return False
        return pickup_distance * self._expected_speed <= remaining

    # ------------------------------------------------------------------ #
    #  build() override
    # ------------------------------------------------------------------ #

    def build(
        self,
        rider_ids: list[int],
        driver_ids: list[int],
        cluster_result: ClusterResult,
        distances: DistanceMatrices,
        riders: dict[int, Rider],
        drivers: dict[int, Driver],
        speed_dist: SpeedDistribution,
        match_time: float,
        **kwargs,
    ) -> None:
        """Build with feasibility-aware distance pre-filtering.

        After the parent class populates all data structures, this method
        walks through every (rider, driver) pair and sets the distance to
        infinity whenever the expected pickup time exceeds the rider's
        remaining patience.

        Args:
            rider_ids: IDs of riders eligible for dispatch in this epoch.
            driver_ids: IDs of available drivers in this epoch.
            cluster_result: Clustering output (cluster_members, vehicles_per_cluster).
            distances: Precomputed distance matrices.
            riders: Full rider dict (id -> Rider).
            drivers: Full driver dict (id -> Driver).
            speed_dist: Discrete speed distribution.
            match_time: Epoch timestamp (used to compute remaining patience).
        """
        # Delegate to parent -- sets up _dist_rd, _dist_rr, status trackers, etc.
        super().build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster_result,
            distances=distances,
            riders=riders,
            drivers=drivers,
            speed_dist=speed_dist,
            match_time=match_time,
            **kwargs,
        )

        # Cache expected speed and per-rider remaining patience for solve-time checks
        self._expected_speed = speed_dist.expected_speed
        self._remaining_patience = {
            rid: riders[rid].patience - (match_time - riders[rid].arrival_time)
            for rid in rider_ids
        }

        # Pre-filter rider-driver distances by feasibility at expected speed
        pruned_count = 0
        for rider_id in rider_ids:
            for driver_id in driver_ids:
                dist = self._dist_rd.get((rider_id, driver_id), float("inf"))
                if dist < float("inf") and not self._is_feasible_pickup(rider_id, dist):
                    self._dist_rd[rider_id, driver_id] = float("inf")
                    pruned_count += 1

        logger.debug(
            "GreedyFeasibleModel.build: pruned %d infeasible rd pairs "
            "(expected_speed=%.2f min/km)",
            pruned_count,
            self._expected_speed,
        )

    # ------------------------------------------------------------------ #
    #  _process_rider_rider_pair() override
    # ------------------------------------------------------------------ #

    def _process_rider_rider_pair(self) -> None:
        """Process the closest rider-rider pair with feasibility checks.

        Extends the parent logic by checking feasibility before allowing
        an unmatched rider to join an already-assigned rider's driver.

        In the base class, when ``status_i == 0, status_j == 1`` (or
        vice versa), the unmatched rider is immediately assigned to the
        matched rider's driver with a computed pickup distance.  Here we
        first verify that the pickup distance is feasible at expected
        speed; if not, the pair is skipped (distance set to inf).
        """
        index = min(self._dist_rr, key=self._dist_rr.get)
        rider_i = index[0]
        rider_j = index[1]
        cluster_key = self._cluster_key(rider_i)

        # -- Cluster capacity check (same as parent) --
        if self._cluster_seat_num[cluster_key] >= self._cluster_capacity[cluster_key] * 2:
            for other_id in self._rider_ids:
                self._dist_rr[rider_i, other_id] = float("inf")
                self._dist_rr[other_id, rider_i] = float("inf")
            return

        # -- Pool membership check (same as parent) --
        if rider_i in self._rider_pools or rider_j in self._rider_pools:
            self._dist_rr[rider_i, rider_j] = float("inf")
            self._dist_rr[rider_j, rider_i] = float("inf")
            return

        status_i = self._rider_status[rider_i]
        status_j = self._rider_status[rider_j]

        if status_i == 0 and status_j == 0:
            # Both unmatched: form a pool pair (no driver yet) -- same as parent
            self._rider_pools[rider_i] = (rider_i, rider_j)
            self._rider_pools[rider_j] = (rider_j, rider_i)
            self._dist_rr[rider_i, rider_j] = float("inf")
            self._dist_rr[rider_j, rider_i] = float("inf")

        elif status_i == 0 and status_j == 1:
            # rider_i unmatched, rider_j already assigned to a driver
            dispatched_driver = self._matched_orders[rider_j][0]
            if self._driver_use_status[dispatched_driver] < 2:
                # Compute pickup distance for rider_i
                ridx_i = self._rider_idx_map[rider_i]
                ridx_j = self._rider_idx_map[rider_j]
                didx = self._driver_idx_map[dispatched_driver]
                pickup_distance = float(
                    self._distances.rider_rider_origin[ridx_i, ridx_j]
                    + self._distances.rider_driver[ridx_j, didx]
                )

                # FEASIBILITY CHECK: is rider_i's pickup feasible?
                if not self._is_feasible_pickup(rider_i, pickup_distance):
                    self._dist_rr[rider_i, rider_j] = float("inf")
                    self._dist_rr[rider_j, rider_i] = float("inf")
                    return

                # Proceed with assignment (same as parent)
                self._rider_pools[rider_i] = (rider_i, rider_j)
                self._rider_pools[rider_j] = (rider_j, rider_i)
                self._rider_status[rider_i] = 1

                self._matched_orders[rider_i] = (dispatched_driver, pickup_distance, True)

                old_info = self._matched_orders[rider_j]
                self._matched_orders[rider_j] = old_info + (True,)

                for did in self._driver_ids:
                    self._dist_rd[rider_i, did] = float("inf")
                for other_id in self._rider_ids:
                    self._dist_rr[rider_i, other_id] = float("inf")
                    self._dist_rr[rider_j, other_id] = float("inf")
                    self._dist_rr[other_id, rider_i] = float("inf")
                    self._dist_rr[other_id, rider_j] = float("inf")
                for other_id in self._rider_ids:
                    self._dist_rd[other_id, dispatched_driver] = float("inf")

                self._cluster_seat_num[cluster_key] += 1
                self._driver_use_status[dispatched_driver] += 1
            else:
                self._dist_rr[rider_i, rider_j] = float("inf")
                self._dist_rr[rider_j, rider_i] = float("inf")

        elif status_i == 1 and status_j == 0:
            # rider_i already assigned, rider_j unmatched
            dispatched_driver = self._matched_orders[rider_i][0]
            if self._driver_use_status[dispatched_driver] < 2:
                # Compute pickup distance for rider_j
                ridx_i = self._rider_idx_map[rider_i]
                ridx_j = self._rider_idx_map[rider_j]
                didx = self._driver_idx_map[dispatched_driver]
                pickup_distance_partner = float(
                    self._distances.rider_rider_origin[ridx_i, ridx_j]
                    + self._distances.rider_driver[ridx_i, didx]
                )

                # FEASIBILITY CHECK: is rider_j's pickup feasible?
                if not self._is_feasible_pickup(rider_j, pickup_distance_partner):
                    self._dist_rr[rider_i, rider_j] = float("inf")
                    self._dist_rr[rider_j, rider_i] = float("inf")
                    return

                # Proceed with assignment (same as parent)
                self._rider_pools[rider_i] = (rider_i, rider_j)
                self._rider_pools[rider_j] = (rider_j, rider_i)
                self._rider_status[rider_j] = 1

                self._matched_orders[rider_j] = (dispatched_driver, pickup_distance_partner, True)

                old_info = self._matched_orders[rider_i]
                self._matched_orders[rider_i] = old_info + (True,)

                for did in self._driver_ids:
                    self._dist_rd[rider_j, did] = float("inf")
                for other_id in self._rider_ids:
                    self._dist_rr[rider_i, other_id] = float("inf")
                    self._dist_rr[rider_j, other_id] = float("inf")
                    self._dist_rr[other_id, rider_i] = float("inf")
                    self._dist_rr[other_id, rider_j] = float("inf")
                for other_id in self._rider_ids:
                    self._dist_rd[other_id, dispatched_driver] = float("inf")

                self._cluster_seat_num[cluster_key] += 1
                self._driver_use_status[dispatched_driver] += 1
            else:
                self._dist_rr[rider_i, rider_j] = float("inf")
                self._dist_rr[rider_j, rider_i] = float("inf")

        elif status_i == 1 and status_j == 1:
            # Both already matched -- nothing to do
            self._dist_rr[rider_i, rider_j] = float("inf")
            self._dist_rr[rider_j, rider_i] = float("inf")

    # ------------------------------------------------------------------ #
    #  _process_rider_driver_pair() override
    # ------------------------------------------------------------------ #

    def _process_rider_driver_pair(self) -> None:
        """Process the closest rider-driver pair with feasibility checks.

        Extends the parent logic in two ways:

        1.  When a solo rider is assigned and ``_dist_rd`` is updated for
            remaining unmatched riders (potential pooling), re-applies
            the feasibility filter so infeasible pool entries are not
            created.

        2.  When a pool pair is being assigned to a driver, checks that
            the partner's pickup is feasible.

        3.  When a rider piggybacks onto an already-assigned driver in a
            full cluster, checks feasibility of the computed pickup.
        """
        index = min(self._dist_rd, key=self._dist_rd.get)
        rider_i = index[0]
        driver_j = index[1]
        cluster_key = self._cluster_key(rider_i)

        if self._cluster_quota[cluster_key] < self._cluster_capacity[cluster_key]:
            # Cluster has vehicle quota remaining
            if self._driver_status[driver_j] == 0:
                # Driver is free
                if rider_i not in self._rider_pools:
                    # Solo assignment (same as parent)
                    ridx = self._rider_idx_map[rider_i]
                    didx = self._driver_idx_map[driver_j]
                    pickup_distance = float(
                        self._distances.rider_driver[ridx, didx]
                    )
                    self._matched_orders[rider_i] = (driver_j, pickup_distance)
                    self._matched_drivers[driver_j] = rider_i

                    # Block rider_i from all other drivers
                    for did in self._driver_ids:
                        self._dist_rd[rider_i, did] = float("inf")

                    # Update other riders' distance to this driver
                    # (potential pooling through rider_i)
                    for other_id in self._rider_ids:
                        if self._rider_status[other_id] == 0:
                            candidate_dist = self._dist_rr[other_id, rider_i]
                            # FEASIBILITY CHECK on the new pooling distance
                            if candidate_dist < float("inf"):
                                # Actual pickup for other_id through rider_i:
                                # driver -> rider_i -> other_id
                                # pickup_dist = d(driver, rider_i) + d(rider_i, other_id)
                                ridx_other = self._rider_idx_map[other_id]
                                pool_pickup = float(
                                    self._distances.rider_driver[ridx, didx]
                                    + self._distances.rider_rider_origin[ridx, ridx_other]
                                )
                                if self._is_feasible_pickup(other_id, pool_pickup):
                                    self._dist_rd[other_id, driver_j] = candidate_dist
                                else:
                                    self._dist_rd[other_id, driver_j] = float("inf")
                            else:
                                self._dist_rd[other_id, driver_j] = float("inf")
                        else:
                            self._dist_rd[other_id, driver_j] = float("inf")

                    self._driver_use_status[driver_j] += 1
                    self._rider_status[rider_i] = 1
                    self._driver_status[driver_j] = 1
                    self._cluster_quota[cluster_key] += 1
                    self._cluster_seat_num[cluster_key] += 1

                else:
                    # Rider is in a pool pair
                    partner_id = self._rider_pools[rider_i][1]
                    ridx_i = self._rider_idx_map[rider_i]
                    didx = self._driver_idx_map[driver_j]
                    pickup_distance = float(
                        self._distances.rider_driver[ridx_i, didx]
                    )

                    if self._rider_status[partner_id] == 0:
                        # Partner is unmatched -> assign both together
                        ridx_p = self._rider_idx_map[partner_id]
                        pickup_distance_partner = float(
                            self._distances.rider_driver[ridx_i, didx]
                            + self._distances.rider_rider_origin[ridx_i, ridx_p]
                        )

                        # FEASIBILITY CHECK: partner's pickup
                        if not self._is_feasible_pickup(partner_id, pickup_distance_partner):
                            # Cannot assign partner; treat as if partner already matched
                            # and assign rider_i solo instead
                            self._matched_orders[rider_i] = (driver_j, pickup_distance)
                            self._matched_drivers[driver_j] = rider_i

                            for did in self._driver_ids:
                                self._dist_rd[rider_i, did] = float("inf")
                            for other_id in self._rider_ids:
                                if self._rider_status[other_id] == 0:
                                    candidate_dist = self._dist_rr[other_id, rider_i]
                                    if candidate_dist < float("inf"):
                                        ridx_other = self._rider_idx_map[other_id]
                                        pool_pickup = float(
                                            self._distances.rider_driver[ridx_i, didx]
                                            + self._distances.rider_rider_origin[ridx_i, ridx_other]
                                        )
                                        if self._is_feasible_pickup(other_id, pool_pickup):
                                            self._dist_rd[other_id, driver_j] = candidate_dist
                                        else:
                                            self._dist_rd[other_id, driver_j] = float("inf")
                                    else:
                                        self._dist_rd[other_id, driver_j] = float("inf")
                                else:
                                    self._dist_rd[other_id, driver_j] = float("inf")

                            self._rider_status[rider_i] = 1
                            self._driver_status[driver_j] = 1
                            self._cluster_quota[cluster_key] += 1
                            self._cluster_seat_num[cluster_key] += 1
                            self._driver_use_status[driver_j] += 1
                            return

                        # Both feasible -- proceed (same as parent)
                        self._matched_orders[rider_i] = (driver_j, pickup_distance, True)
                        self._matched_orders[partner_id] = (driver_j, pickup_distance_partner, True)
                        self._matched_drivers[driver_j] = rider_i

                        for other_id in self._rider_ids:
                            self._dist_rd[other_id, driver_j] = float("inf")
                            self._dist_rr[other_id, rider_i] = float("inf")
                            self._dist_rr[rider_i, other_id] = float("inf")
                            self._dist_rr[partner_id, other_id] = float("inf")
                            self._dist_rr[other_id, partner_id] = float("inf")
                        for did in self._driver_ids:
                            self._dist_rd[rider_i, did] = float("inf")
                            self._dist_rd[partner_id, did] = float("inf")

                        self._rider_status[rider_i] = 1
                        self._rider_status[partner_id] = 1
                        self._driver_status[driver_j] = 1
                        self._cluster_quota[cluster_key] += 1
                        self._cluster_seat_num[cluster_key] += 2
                        self._driver_use_status[driver_j] += 2

                    else:
                        # Partner already matched -> assign rider_i solo to this driver
                        self._matched_orders[rider_i] = (driver_j, pickup_distance)
                        self._matched_drivers[driver_j] = rider_i

                        for did in self._driver_ids:
                            self._dist_rd[rider_i, did] = float("inf")
                        for other_id in self._rider_ids:
                            if self._rider_status[other_id] == 0:
                                candidate_dist = self._dist_rr[other_id, rider_i]
                                if candidate_dist < float("inf"):
                                    ridx_other = self._rider_idx_map[other_id]
                                    pool_pickup = float(
                                        self._distances.rider_driver[ridx_i, didx]
                                        + self._distances.rider_rider_origin[ridx_i, ridx_other]
                                    )
                                    if self._is_feasible_pickup(other_id, pool_pickup):
                                        self._dist_rd[other_id, driver_j] = candidate_dist
                                    else:
                                        self._dist_rd[other_id, driver_j] = float("inf")
                                else:
                                    self._dist_rd[other_id, driver_j] = float("inf")
                            else:
                                self._dist_rd[other_id, driver_j] = float("inf")

                        self._rider_status[rider_i] = 1
                        self._driver_status[driver_j] = 1
                        self._cluster_quota[cluster_key] += 1
                        self._cluster_seat_num[cluster_key] += 1
                        self._driver_use_status[driver_j] += 1

            elif self._driver_status[driver_j] == 1:
                # Driver already fully assigned -> block
                self._dist_rd[rider_i, driver_j] = float("inf")

        else:
            # Cluster quota is full
            if self._driver_status[driver_j] == 0:
                # Driver free but cluster full -> cannot assign new vehicle
                self._dist_rd[rider_i, driver_j] = float("inf")
            else:
                # Driver already assigned; rider can piggyback as a pooling partner
                first_rider = self._matched_drivers[driver_j]
                ridx_first = self._rider_idx_map[first_rider]
                didx = self._driver_idx_map[driver_j]
                ridx_i = self._rider_idx_map[rider_i]

                pickup_distance = float(
                    self._distances.rider_driver[ridx_first, didx]
                    + self._distances.rider_rider_origin[ridx_first, ridx_i]
                )

                # FEASIBILITY CHECK: piggyback pickup
                if not self._is_feasible_pickup(rider_i, pickup_distance):
                    self._dist_rd[rider_i, driver_j] = float("inf")
                    return

                self._matched_orders[rider_i] = (driver_j, pickup_distance, True)

                for did in self._driver_ids:
                    self._dist_rd[rider_i, did] = float("inf")
                for other_id in self._rider_ids:
                    self._dist_rd[other_id, driver_j] = float("inf")

                self._rider_status[rider_i] = 1
                self._cluster_seat_num[cluster_key] += 1
                self._driver_use_status[driver_j] += 1
