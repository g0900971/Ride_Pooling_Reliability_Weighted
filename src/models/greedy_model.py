"""Greedy distance-based dispatch benchmark for the ride-pooling system.

Implements the two-phase greedy heuristic from the old codebase
(GreedyMatches.py) as a clean, testable class conforming to the
BaseDispatchModel interface.

Algorithm
---------
Phase 1 -- Rider-Rider Pairing (within clusters):
    Compare the minimum rider-rider distance with the minimum rider-driver
    distance.  When a rider-rider pair is closer, attempt to form a pool pair.
    Both riders must be in the same cluster.  The pairing respects cluster
    capacity limits (each cluster k has 2 * Beta[k] seats).

Phase 2 -- Rider(s)-Driver Assignment:
    When a rider-driver pair is closer, assign the rider (and its pooling
    partner if one exists and is unassigned) to that driver, subject to
    cluster vehicle quotas and driver availability.

The algorithm interleaves these two phases in a single loop, always
processing whichever global minimum (rider-rider or rider-driver) is
smallest, mirroring the original GreedyMatches.py logic exactly.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np

from src.data_types import (
    Assignment,
    ClusterResult,
    DistanceMatrices,
    Driver,
    Rider,
    ServiceType,
)
from src.models.base_model import BaseDispatchModel
from src.speed_distribution import SpeedDistribution

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_rider_cluster_map(
    cluster_result: ClusterResult,
) -> dict[int, int]:
    """Map each rider ID to its 0-indexed cluster label.

    Args:
        cluster_result: Clustering output with cluster_members.

    Returns:
        Dict mapping rider_id -> cluster_index (0-based).
    """
    rider_to_cluster: dict[int, int] = {}
    for cluster_idx, members in enumerate(cluster_result.cluster_members):
        for rider_id in members:
            rider_to_cluster[rider_id] = cluster_idx
    return rider_to_cluster


def _build_rider_rider_distances(
    rider_ids: list[int],
    distances: DistanceMatrices,
    rider_to_cluster: dict[int, int],
) -> dict[tuple[int, int], float]:
    """Build the rider-rider distance dictionary with cluster restrictions.

    Same-rider pairs and cross-cluster pairs are set to infinity.

    Args:
        rider_ids: Ordered list of rider IDs (matching distances matrix rows).
        distances: Precomputed distance matrices.
        rider_to_cluster: Mapping rider_id -> cluster_index.

    Returns:
        Dict mapping (rider_i, rider_j) -> distance (or inf).
    """
    rider_idx_map = {rid: idx for idx, rid in enumerate(rider_ids)}
    dist_rr: dict[tuple[int, int], float] = {}

    for rider_i in rider_ids:
        idx_i = rider_idx_map[rider_i]
        cluster_i = rider_to_cluster[rider_i]
        for rider_j in rider_ids:
            if rider_i == rider_j:
                dist_rr[rider_i, rider_j] = float("inf")
            elif cluster_i == rider_to_cluster[rider_j]:
                idx_j = rider_idx_map[rider_j]
                dist_rr[rider_i, rider_j] = float(
                    distances.rider_rider_origin[idx_i, idx_j]
                )
            else:
                dist_rr[rider_i, rider_j] = float("inf")

    return dist_rr


def _build_rider_driver_distances(
    rider_ids: list[int],
    driver_ids: list[int],
    distances: DistanceMatrices,
) -> dict[tuple[int, int], float]:
    """Build the rider-driver distance dictionary.

    Args:
        rider_ids: Ordered rider IDs (matching distances matrix rows).
        driver_ids: Ordered driver IDs (matching distances matrix columns).
        distances: Precomputed distance matrices.

    Returns:
        Dict mapping (rider_id, driver_id) -> pickup distance.
    """
    rider_idx_map = {rid: idx for idx, rid in enumerate(rider_ids)}
    driver_idx_map = {did: idx for idx, did in enumerate(driver_ids)}
    dist_rd: dict[tuple[int, int], float] = {}

    for rider_id in rider_ids:
        ridx = rider_idx_map[rider_id]
        for driver_id in driver_ids:
            didx = driver_idx_map[driver_id]
            dist_rd[rider_id, driver_id] = float(
                distances.rider_driver[ridx, didx]
            )

    return dist_rd


# ---------------------------------------------------------------------------
# Main model class
# ---------------------------------------------------------------------------

class GreedyDispatchModel(BaseDispatchModel):
    """Distance-based greedy dispatch benchmark.

    Faithfully reimplements the two-phase greedy matching algorithm from
    the old GreedyMatches.py, adapted to the new data-type infrastructure.

    Lifecycle::

        model = GreedyDispatchModel()
        model.build(rider_ids=..., driver_ids=..., ...)
        model.solve()
        assignments = model.extract_solution()
        stats = model.get_solve_stats()
    """

    def __init__(self) -> None:
        # State populated by build()
        self._rider_ids: list[int] = []
        self._driver_ids: list[int] = []
        self._riders: dict[int, Rider] = {}
        self._drivers: dict[int, Driver] = {}
        self._distances: Optional[DistanceMatrices] = None
        self._cluster_result: Optional[ClusterResult] = None
        self._speed_dist: Optional[SpeedDistribution] = None
        self._match_time: float = 0.0

        # Mutable algorithm state populated by build(), mutated by solve()
        self._dist_rr: dict[tuple[int, int], float] = {}
        self._dist_rd: dict[tuple[int, int], float] = {}
        self._rider_to_cluster: dict[int, int] = {}
        self._rider_idx_map: dict[int, int] = {}
        self._driver_idx_map: dict[int, int] = {}

        # Tracking structures populated by solve()
        self._rider_status: dict[int, int] = {}      # 0=unmatched, 1=matched
        self._driver_status: dict[int, int] = {}      # 0=free, 1=assigned
        self._driver_use_status: dict[int, int] = {}  # seat usage count (0/1/2)
        self._cluster_quota: dict[int, int] = {}      # vehicles used per cluster
        self._cluster_seat_num: dict[int, int] = {}   # seats used per cluster
        self._cluster_capacity: dict[int, int] = {}   # Beta[k] per cluster

        self._rider_pools: dict[int, tuple[int, int]] = {}  # pool pair tracking
        self._matched_orders: dict[int, tuple] = {}   # rider -> (driver, dist, [shared])
        self._matched_drivers: dict[int, int] = {}    # driver -> first matched rider

        # Solve statistics
        self._solve_time: float = 0.0
        self._solved: bool = False

    # ------------------------------------------------------------------ #
    #  BaseDispatchModel interface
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
        """Prepare all data structures for the greedy algorithm.

        Args:
            rider_ids: IDs of riders eligible for dispatch in this epoch.
            driver_ids: IDs of available drivers in this epoch.
            cluster_result: Clustering output (cluster_members, vehicles_per_cluster).
            distances: Precomputed distance matrices (rider-rider, rider-driver, etc.).
            riders: Full rider dict (id -> Rider).
            drivers: Full driver dict (id -> Driver).
            speed_dist: Discrete speed distribution (used only in extract_solution
                for on-time probability, not by the greedy algorithm itself).
            match_time: Epoch timestamp (used to compute remaining patience).
        """
        self._rider_ids = list(rider_ids)
        self._driver_ids = list(driver_ids)
        self._riders = riders
        self._drivers = drivers
        self._distances = distances
        self._cluster_result = cluster_result
        self._speed_dist = speed_dist
        self._match_time = match_time

        # Build index maps for matrix lookup
        self._rider_idx_map = {
            rid: idx for idx, rid in enumerate(distances.rider_ids)
        }
        self._driver_idx_map = {
            did: idx for idx, did in enumerate(distances.driver_ids)
        }

        # Build cluster map
        self._rider_to_cluster = _build_rider_cluster_map(cluster_result)

        # Build working distance dictionaries (will be mutated during solve)
        self._dist_rr = _build_rider_rider_distances(
            rider_ids, distances, self._rider_to_cluster,
        )
        self._dist_rd = _build_rider_driver_distances(
            rider_ids, driver_ids, distances,
        )

        # Initialize status trackers
        self._rider_status = {rid: 0 for rid in rider_ids}
        self._driver_status = {did: 0 for did in driver_ids}
        self._driver_use_status = {did: 0 for did in driver_ids}

        num_clusters = cluster_result.num_clusters
        # 1-indexed cluster keys to match old code
        self._cluster_capacity = {
            k + 1: cluster_result.vehicles_per_cluster[k]
            for k in range(num_clusters)
        }
        self._cluster_quota = {k + 1: 0 for k in range(num_clusters)}
        self._cluster_seat_num = {k + 1: 0 for k in range(num_clusters)}

        self._rider_pools = {}
        self._matched_orders = {}
        self._matched_drivers = {}

        self._solved = False
        self._solve_time = 0.0

        logger.debug(
            "GreedyDispatchModel.build: %d riders, %d drivers, %d clusters",
            len(rider_ids),
            len(driver_ids),
            num_clusters,
        )

    def solve(self, time_limit: float = 300.0, mip_gap: float = 0.0) -> bool:
        """Run the greedy matching algorithm.

        The algorithm interleaves rider-rider pairing and rider-driver
        assignment, always processing whichever global minimum distance
        is smallest.  This faithfully mirrors the old GreedyMatches.py.

        Args:
            time_limit: Wall-clock time limit in seconds (respected via
                periodic checks).
            mip_gap: Ignored (present for interface compatibility).

        Returns:
            True (greedy always produces a solution).
        """
        start = time.perf_counter()
        num_drivers = len(self._driver_ids)
        num_clusters = len(self._cluster_capacity)

        while (
            0 in self._rider_status.values()
            and sum(
                self._cluster_seat_num[k + 1] for k in range(num_clusters)
            )
            < num_drivers * 2
        ):
            # Check time limit
            if time.perf_counter() - start > time_limit:
                logger.warning("Greedy solve: time limit reached.")
                break

            min_rr = min(self._dist_rr.values()) if self._dist_rr else float("inf")
            min_rd = min(self._dist_rd.values()) if self._dist_rd else float("inf")

            if min_rr <= min_rd < float("inf"):
                self._process_rider_rider_pair()
            elif min_rd < min_rr and min_rr <= float("inf"):
                self._process_rider_driver_pair()
            else:
                # Both are inf -- no more feasible matches
                break

        self._solve_time = time.perf_counter() - start
        self._solved = True

        logger.debug(
            "GreedyDispatchModel.solve: %.4f s, %d matched of %d riders",
            self._solve_time,
            sum(1 for v in self._rider_status.values() if v == 1),
            len(self._rider_ids),
        )
        return True

    def extract_solution(self) -> list[Assignment]:
        """Convert internal matching state to a list of Assignment objects.

        For each matched rider:
        - pickup_distance = stored in matched_orders
        - pickup_time = pickup_distance * driver.speed
        - on_time = pickup_time <= remaining_patience
        - service_type = POOLING if the matched_orders tuple has 3 elements
          (shared flag), HAILING otherwise

        Returns:
            List of Assignment dataclasses, one per matched rider.

        Raises:
            RuntimeError: If called before solve().
        """
        if not self._solved:
            raise RuntimeError("Must call solve() before extract_solution().")

        assignments: list[Assignment] = []

        for rider_id in self._rider_ids:
            if rider_id not in self._matched_orders:
                continue

            order_info = self._matched_orders[rider_id]
            driver_id = order_info[0]
            pickup_distance = order_info[1]
            is_pooling = len(order_info) >= 3

            driver = self._drivers[driver_id]
            rider = self._riders[rider_id]

            pickup_time = pickup_distance * driver.speed
            remaining_patience = rider.patience - (self._match_time - rider.arrival_time)
            on_time = pickup_time <= remaining_patience

            service_type = ServiceType.POOLING if is_pooling else ServiceType.HAILING

            # Determine cluster_id
            cluster_id = self._rider_to_cluster.get(rider_id, -1)

            # Determine pooling partner
            pooling_partner_id = -1
            if rider_id in self._rider_pools:
                pooling_partner_id = self._rider_pools[rider_id][1]

            assignments.append(
                Assignment(
                    rider_id=rider_id,
                    driver_id=driver_id,
                    service_type=service_type,
                    pickup_distance=pickup_distance,
                    pickup_time=pickup_time,
                    on_time=on_time,
                    cluster_id=cluster_id,
                    pooling_partner_id=pooling_partner_id,
                )
            )

        return assignments

    def get_solve_stats(self) -> dict:
        """Return solver statistics.

        Returns:
            Dict with keys: solve_time, status, mip_gap, num_matched,
            num_riders, num_drivers, num_pooled.
        """
        num_matched = sum(1 for v in self._rider_status.values() if v == 1)
        num_pooled = sum(
            1
            for rid, info in self._matched_orders.items()
            if len(info) >= 3
        )
        return {
            "solve_time": self._solve_time,
            "status": "optimal",
            "mip_gap": 0.0,
            "num_matched": num_matched,
            "num_riders": len(self._rider_ids),
            "num_drivers": len(self._driver_ids),
            "num_pooled": num_pooled,
        }

    # ------------------------------------------------------------------ #
    #  Private greedy algorithm steps
    # ------------------------------------------------------------------ #

    def _cluster_key(self, rider_id: int) -> int:
        """Get the 1-indexed cluster key for a rider (matches old code convention)."""
        return self._rider_to_cluster[rider_id] + 1

    def _process_rider_rider_pair(self) -> None:
        """Process the closest rider-rider pair (Phase 1 logic).

        Mirrors the ``min(dist_r_r) <= min(dist_r_d)`` branch of the old
        GreedyMatches.py, handling all sub-cases:
        - Both unmatched, both unmatched -> form pool pair
        - One unmatched, one already assigned to a driver -> join that driver
        - Either already in a pool -> skip
        - Both already matched -> skip
        - Cluster capacity full -> skip and block rider
        """
        index = min(self._dist_rr, key=self._dist_rr.get)
        rider_i = index[0]
        rider_j = index[1]
        cluster_key = self._cluster_key(rider_i)

        # Check if cluster has reached seat capacity
        if self._cluster_seat_num[cluster_key] >= self._cluster_capacity[cluster_key] * 2:
            # Block this rider from further rider-rider pairing
            for other_id in self._rider_ids:
                self._dist_rr[rider_i, other_id] = float("inf")
                self._dist_rr[other_id, rider_i] = float("inf")
            return

        # If either is already in a pool, block this pair
        if rider_i in self._rider_pools or rider_j in self._rider_pools:
            self._dist_rr[rider_i, rider_j] = float("inf")
            self._dist_rr[rider_j, rider_i] = float("inf")
            return

        status_i = self._rider_status[rider_i]
        status_j = self._rider_status[rider_j]

        if status_i == 0 and status_j == 0:
            # Both unmatched: form a pool pair (no driver yet)
            self._rider_pools[rider_i] = (rider_i, rider_j)
            self._rider_pools[rider_j] = (rider_j, rider_i)
            self._dist_rr[rider_i, rider_j] = float("inf")
            self._dist_rr[rider_j, rider_i] = float("inf")

        elif status_i == 0 and status_j == 1:
            # rider_i unmatched, rider_j already assigned to a driver
            dispatched_driver = self._matched_orders[rider_j][0]
            if self._driver_use_status[dispatched_driver] < 2:
                self._rider_pools[rider_i] = (rider_i, rider_j)
                self._rider_pools[rider_j] = (rider_j, rider_i)
                self._rider_status[rider_i] = 1

                # Pickup: rider_j origin -> rider_i origin + driver -> rider_j origin
                ridx_i = self._rider_idx_map[rider_i]
                ridx_j = self._rider_idx_map[rider_j]
                didx = self._driver_idx_map[dispatched_driver]
                pickup_distance = float(
                    self._distances.rider_rider_origin[ridx_i, ridx_j]
                    + self._distances.rider_driver[ridx_j, didx]
                )
                self._matched_orders[rider_i] = (dispatched_driver, pickup_distance, True)

                # Update rider_j's record to add shared flag
                old_info = self._matched_orders[rider_j]
                self._matched_orders[rider_j] = old_info + (True,)

                # Block rider_i from further rider-driver matching
                for did in self._driver_ids:
                    self._dist_rd[rider_i, did] = float("inf")
                # Block both from further rider-rider matching
                for other_id in self._rider_ids:
                    self._dist_rr[rider_i, other_id] = float("inf")
                    self._dist_rr[rider_j, other_id] = float("inf")
                    self._dist_rr[other_id, rider_i] = float("inf")
                    self._dist_rr[other_id, rider_j] = float("inf")
                # Block the dispatched driver from further rider-driver matching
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
                self._rider_pools[rider_i] = (rider_i, rider_j)
                self._rider_pools[rider_j] = (rider_j, rider_i)
                self._rider_status[rider_j] = 1

                ridx_i = self._rider_idx_map[rider_i]
                ridx_j = self._rider_idx_map[rider_j]
                didx = self._driver_idx_map[dispatched_driver]
                pickup_distance_partner = float(
                    self._distances.rider_rider_origin[ridx_i, ridx_j]
                    + self._distances.rider_driver[ridx_i, didx]
                )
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

    def _process_rider_driver_pair(self) -> None:
        """Process the closest rider-driver pair (Phase 2 logic).

        Mirrors the ``min(dist_r_d) < min(dist_r_r)`` branch of the old
        GreedyMatches.py, handling all sub-cases:
        - Rider not in a pool, driver free, cluster has quota -> assign solo
        - Rider in a pool, partner unmatched, driver free -> assign both
        - Rider in a pool, partner already matched -> assign solo
        - Driver already assigned (status=1) -> skip this (rider, driver) pair
        - Cluster quota full, driver free -> skip
        - Cluster quota full, driver assigned -> add rider as pooling partner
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
                    # Solo assignment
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
                    # Update other riders' distance to this driver:
                    # now must go through rider_i (potential pooling)
                    for other_id in self._rider_ids:
                        if self._rider_status[other_id] == 0:
                            self._dist_rd[other_id, driver_j] = self._dist_rr[other_id, rider_i]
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
                        self._matched_orders[rider_i] = (driver_j, pickup_distance, True)
                        self._matched_orders[partner_id] = (driver_j, pickup_distance_partner, True)
                        self._matched_drivers[driver_j] = rider_i

                        # Block both riders and this driver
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
                                self._dist_rd[other_id, driver_j] = self._dist_rr[other_id, rider_i]
                            else:
                                self._dist_rd[other_id, driver_j] = float("inf")

                        self._rider_status[rider_i] = 1
                        self._driver_status[driver_j] = 1
                        self._cluster_quota[cluster_key] += 1
                        self._cluster_seat_num[cluster_key] += 1
                        self._driver_use_status[driver_j] += 1

            elif self._driver_status[driver_j] == 1:
                # Driver already fully assigned as a vehicle -> block
                self._dist_rd[rider_i, driver_j] = float("inf")

        else:
            # Cluster quota is full
            if self._driver_status[driver_j] == 0:
                # Driver free but cluster full -> cannot assign new vehicle
                self._dist_rd[rider_i, driver_j] = float("inf")
            else:
                # Driver already assigned; rider can piggyback as a pooling partner
                if self._driver_use_status[driver_j] >= 2:
                    self._dist_rd[rider_i, driver_j] = float("inf")
                    return

                first_rider = self._matched_drivers[driver_j]
                ridx_first = self._rider_idx_map[first_rider]
                didx = self._driver_idx_map[driver_j]
                ridx_i = self._rider_idx_map[rider_i]

                pickup_distance = float(
                    self._distances.rider_driver[ridx_first, didx]
                    + self._distances.rider_rider_origin[ridx_first, ridx_i]
                )
                self._matched_orders[rider_i] = (driver_j, pickup_distance, True)
                self._rider_pools[rider_i] = (rider_i, first_rider)

                # Block rider_i from all drivers
                for did in self._driver_ids:
                    self._dist_rd[rider_i, did] = float("inf")
                # Block this driver from all riders
                for other_id in self._rider_ids:
                    self._dist_rd[other_id, driver_j] = float("inf")

                self._rider_status[rider_i] = 1
                self._cluster_seat_num[cluster_key] += 1
                self._driver_use_status[driver_j] += 1
