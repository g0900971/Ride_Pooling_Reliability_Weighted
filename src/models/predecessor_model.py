"""Model_Predecessor: Rong et al. (2024) satisficing one-to-one matching
plus a naive pooling add-on.

This benchmark answers Reviewer 3's "direct predecessor" request: it applies
the satisficing on-demand ride-matching method of

    Rong, Sun, Zhang & He (2024), "Satisficing approach to on-demand ride
    matching", INFORMS Journal on Computing 37(2):413-427

as directly as possible to our integrated ride-hailing / ride-pooling setting,
followed by the simplest natural pooling extension.  It tests whether our
two-stage robust-stochastic formulation contributes anything beyond a natural
extension of the published predecessor.

The model has two sequential steps.

Step A -- Rong-style one-to-one matching (primary requests)
----------------------------------------------------------
A single global bipartite rider-driver assignment maximising expected revenue
weighted by the on-time pickup probability::

    max  sum_{i, j}  r_i * phi_ij * x_ij
    s.t. sum_i x_ij <= 1   for every driver j    (at most one rider per driver)
         sum_j x_ij <= 1   for every rider  i    (at most one driver per rider)
         x_ij in {0, 1}

with ``phi_ij = P(d_ij * v_tilde_j <= tau_i)`` precomputed from the driver's
empirical speed CDF (identical coefficient to our Stage-1 model).  Crucially,
unlike our proposed framework this step has:

  * NO spatial clustering / order batching (a single global matching),
  * NO pooling awareness (one rider per driver), and
  * NO Stage-2 robust design.

Because this is exactly a probability-weighted bipartite assignment, it is
solved by reusing :class:`~src.models.hailing_model.RideHailingModel` with a
single all-encompassing cluster.

Step B -- Naive pooling add-on (secondary requests)
---------------------------------------------------
After Step A commits the primary assignments, each still-unmatched rider is
attached as a *secondary* passenger by the following natural, deterministic,
distance-greedy rule (documented here so the benchmark is fully reproducible):

  1. Candidate drivers are exactly those that received a primary rider in
     Step A and are not yet carrying a secondary (each vehicle seats two).
  2. The vehicle serves its committed **primary rider first**, then detours to
     the secondary.  This protects the already-committed primary: its pickup
     distance is unchanged by the add-on.  Concretely, for a driver ``j`` with
     primary ``p`` and candidate secondary ``s``::

         primary_pickup_dist   = d(j.origin, p.origin)                # unchanged
         secondary_pickup_dist = d(j.origin, p.origin) + d(p.origin, s.origin)
         added_pickup_dist     = d(p.origin, s.origin)                # the detour leg

  3. A (driver, secondary) match is *feasible* iff BOTH riders arrive on time
     under the driver's **median (nominal) speed** ``v_med`` (the median of the
     empirical speed distribution) -- a single point estimate, not a
     probability::

         primary_pickup_dist   * v_med <= remaining_patience(p)
         secondary_pickup_dist * v_med <= remaining_patience(s)

  4. Among all feasible candidate drivers, the secondary is assigned to the one
     with the SMALLEST ``added_pickup_dist`` (ties broken by driver id).  A
     driver can accept at most one secondary.

Secondary riders are processed in ascending rider-id order for determinism.
There is deliberately NO probability-weighted optimisation, NO risk /
spillover control, and NO joint re-optimisation -- this is the "simple pooling
add-on" a practitioner would bolt onto the Rong et al. matcher.

Reporting convention
--------------------
For strict comparability with Model_Integrated / Model_Hailing (whose stored
``pickup_time`` / ``on_time`` use the distribution's expected speed E[V]), the
extracted :class:`~src.data_types.Assignment` objects also record
``pickup_time = pickup_distance * E[V]`` and the corresponding ``on_time``
flag.  The median speed ``v_med`` governs only the Step-B *acceptance decision*
(the predecessor's internal point-estimate logic); it does not change the way
downstream metrics or out-of-sample Monte-Carlo evaluation re-assess on-time
performance under the true stochastic speeds.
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
from src.models.hailing_model import RideHailingModel
from src.speed_distribution import SpeedDistribution

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def nominal_median_speed(speed_dist: SpeedDistribution) -> float:
    """Return the median of the discrete empirical speed distribution.

    The median is ``inf{ v : P(V <= v) >= 0.5 }``.  Speeds are stored in
    descending order with ``cdf_values[l] = P(V <= speed_levels[l])``, so the
    median is the *smallest* speed level whose CDF still reaches 0.5, i.e. the
    largest index ``l`` with ``cdf_values[l] >= 0.5``.

    Args:
        speed_dist: Discrete driver-speed distribution (min/km).

    Returns:
        The median speed in min/km.  Falls back to the slowest level if no
        level reaches CDF 0.5 (degenerate distribution).
    """
    speed_levels = speed_dist.speed_levels
    cdf_values = speed_dist.cdf_values
    median = float(speed_levels[0])
    for idx in range(len(speed_levels)):
        if cdf_values[idx] >= 0.5:
            median = float(speed_levels[idx])
    return median


def build_global_single_cluster(
    rider_ids: list[int],
    num_drivers: int,
) -> ClusterResult:
    """Build a single all-encompassing cluster (i.e. no clustering).

    Placing every rider in one cluster and reusing the Stage-1 hailing MIP
    yields a plain global bipartite assignment -- exactly the Rong-style
    matching with no order batching.

    Args:
        rider_ids: Ordered rider IDs in the epoch.
        num_drivers: Number of available drivers (used as the cluster's
            vehicle quota upper bound; the per-driver and per-rider capacity
            constraints already enforce one-to-one matching).

    Returns:
        A :class:`ClusterResult` with a single cluster containing all riders.
    """
    return ClusterResult(
        num_clusters=1,
        cluster_labels=np.zeros(len(rider_ids), dtype=np.intp),
        cluster_members=[list(rider_ids)],
        vehicles_per_cluster=[max(1, min(len(rider_ids), num_drivers))],
        indicator_matrix={(rid, 0): 1 for rid in rider_ids},
    )


# ---------------------------------------------------------------------------
# Main model class
# ---------------------------------------------------------------------------

class PredecessorDispatchModel(BaseDispatchModel):
    """Rong et al. (2024) one-to-one satisficing matcher + naive pooling.

    Lifecycle::

        model = PredecessorDispatchModel()
        model.build(rider_ids=..., driver_ids=..., distances=..., riders=...,
                    drivers=..., speed_dist=..., match_time=...)
        model.solve(time_limit=..., mip_gap=...)
        assignments = model.extract_solution()
        stats = model.get_solve_stats()
    """

    def __init__(self) -> None:
        # Build inputs (populated by build()).
        self._rider_ids: list[int] = []
        self._driver_ids: list[int] = []
        self._distances: Optional[DistanceMatrices] = None
        self._riders: dict[int, Rider] = {}
        self._drivers: dict[int, Driver] = {}
        self._speed_dist: Optional[SpeedDistribution] = None
        self._match_time: float = 0.0

        # Index maps into the distance matrices.
        self._rider_idx: dict[int, int] = {}
        self._driver_idx: dict[int, int] = {}

        # Step-A model (reused hailing MIP).
        self._step_a_model: Optional[RideHailingModel] = None

        # Results (populated by solve()).
        self._primary_assignments: list[Assignment] = []
        self._secondary_assignments: list[Assignment] = []
        self._step_a_gap: float = 0.0
        self._step_a_time: float = 0.0
        self._step_b_time: float = 0.0
        self._median_speed: float = 0.0
        self._is_built: bool = False
        self._solved: bool = False

    # ------------------------------------------------------------------ #
    #  Build
    # ------------------------------------------------------------------ #

    def build(  # type: ignore[override]
        self,
        rider_ids: list[int],
        driver_ids: list[int],
        distances: DistanceMatrices,
        riders: dict[int, Rider],
        drivers: dict[int, Driver],
        speed_dist: SpeedDistribution,
        match_time: float,
        cluster_result: Optional[ClusterResult] = None,
        **kwargs,
    ) -> None:
        """Construct Step A (the bipartite hailing MIP).

        Step B is a pure-Python post-processing step and is executed inside
        :meth:`solve`, so nothing is built for it here.

        Args:
            rider_ids: Ordered rider IDs in this epoch.
            driver_ids: Ordered driver IDs in this epoch.
            distances: Precomputed distance matrices (need ``rider_driver`` and
                ``rider_rider_origin``, with ``rider_ids`` / ``driver_ids``
                giving the matrix ordering).
            riders: Mapping rider_id -> Rider.
            drivers: Mapping driver_id -> Driver.
            speed_dist: Discrete driver-speed distribution.
            match_time: Current epoch dispatch time (minutes).
            cluster_result: Optional clustering for Step A.  When ``None``
                (the default and the faithful Rong et al. behaviour) a single
                all-encompassing cluster is used, i.e. a plain *global*
                bipartite matching with NO order batching.  Passing a real
                multi-cluster result is used ONLY for the reviewer's reverse
                isolation experiment (predecessor Step A with the paper's K=4
                batching) to quantify the clustering confound; Step B pooling
                remains global regardless.

        Raises:
            ValueError: If rider_ids or driver_ids are empty.
        """
        if not rider_ids or not driver_ids:
            raise ValueError(
                "rider_ids and driver_ids must be non-empty. "
                f"Got {len(rider_ids)} riders, {len(driver_ids)} drivers."
            )

        self._rider_ids = list(rider_ids)
        self._driver_ids = list(driver_ids)
        self._distances = distances
        self._riders = riders
        self._drivers = drivers
        self._speed_dist = speed_dist
        self._match_time = match_time

        self._rider_idx = {rid: i for i, rid in enumerate(distances.rider_ids)}
        self._driver_idx = {did: j for j, did in enumerate(distances.driver_ids)}
        self._median_speed = nominal_median_speed(speed_dist)

        # --- Step A: global one-to-one probability-weighted matching -------
        dist_rd: dict[tuple[int, int], float] = {}
        for rid in rider_ids:
            ridx = self._rider_idx[rid]
            for did in driver_ids:
                didx = self._driver_idx[did]
                dist_rd[(rid, did)] = float(distances.rider_driver[ridx, didx])

        if cluster_result is None:
            cluster_result = build_global_single_cluster(rider_ids, len(driver_ids))

        self._step_a_model = RideHailingModel()
        self._step_a_model.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster_result,
            distances_rd=dist_rd,
            riders=riders,
            speed_dist=speed_dist,
            match_time=match_time,
        )

        self._primary_assignments = []
        self._secondary_assignments = []
        self._solved = False
        self._is_built = True

        logger.debug(
            "PredecessorDispatchModel built: %d riders, %d drivers, "
            "median_speed=%.3f min/km",
            len(rider_ids), len(driver_ids), self._median_speed,
        )

    # ------------------------------------------------------------------ #
    #  Solve
    # ------------------------------------------------------------------ #

    def solve(self, time_limit: float = 300.0, mip_gap: float = 1e-4) -> bool:
        """Solve Step A (MIP) then run the Step-B naive pooling add-on.

        Args:
            time_limit: Solver wall-clock time limit for Step A (seconds).
            mip_gap: Relative MIP optimality gap tolerance for Step A.

        Returns:
            True if Step A produced a feasible solution; False otherwise.

        Raises:
            RuntimeError: If :meth:`build` has not been called.
        """
        if not self._is_built or self._step_a_model is None:
            raise RuntimeError("Must call build() before solve().")

        # --- Step A ---------------------------------------------------------
        t_a = time.perf_counter()
        feasible = self._step_a_model.solve(time_limit=time_limit, mip_gap=mip_gap)
        self._step_a_time = time.perf_counter() - t_a

        if not feasible:
            self._primary_assignments = []
            self._secondary_assignments = []
            self._step_a_gap = float("inf")
            self._solved = True
            return False

        self._primary_assignments = self._step_a_model.extract_solution()
        self._step_a_gap = self._step_a_model.get_solve_stats().get("mip_gap", 0.0)

        # --- Step B ---------------------------------------------------------
        t_b = time.perf_counter()
        self._secondary_assignments = self._pool_unmatched()
        self._step_b_time = time.perf_counter() - t_b

        self._solved = True
        logger.debug(
            "PredecessorDispatchModel solved: %d primaries, %d pooled "
            "(Step A %.3fs, Step B %.4fs)",
            len(self._primary_assignments), len(self._secondary_assignments),
            self._step_a_time, self._step_b_time,
        )
        return True

    # ------------------------------------------------------------------ #
    #  Step B: naive pooling add-on
    # ------------------------------------------------------------------ #

    def _remaining_patience(self, rider_id: int) -> float:
        """Remaining patience for a rider at the current match time (minutes)."""
        rider = self._riders[rider_id]
        return rider.patience - (self._match_time - rider.arrival_time)

    def _pool_unmatched(self) -> list[Assignment]:
        """Step-B pooling hook (overridable).

        The base :class:`PredecessorDispatchModel` implements the *naive*
        distance-greedy, median-speed feasibility rule.  Subclasses (e.g.
        :class:`~src.models.predecessor_strong_model.PredecessorStrongDispatchModel`)
        override this hook to substitute a different Step-B pooling rule while
        reusing the identical Step-A infrastructure.  This method exists solely
        so the strong-predecessor benchmark can be defined by a single focused
        override; the base behaviour is byte-for-byte unchanged.

        Returns:
            List of POOLING Assignment objects for the successfully pooled
            secondary riders.
        """
        return self._run_naive_pooling()

    def _run_naive_pooling(self) -> list[Assignment]:
        """Attach unmatched riders as secondary passengers (see module docstring).

        Returns:
            List of POOLING Assignment objects, one per successfully pooled
            secondary rider.
        """
        assert self._distances is not None
        assert self._speed_dist is not None

        expected_speed = self._speed_dist.expected_speed
        v_med = self._median_speed
        rr_origin = self._distances.rider_rider_origin
        rd = self._distances.rider_driver

        # driver_id -> primary_rider_id for every Step-A vehicle.
        driver_to_primary: dict[int, int] = {
            a.driver_id: a.rider_id for a in self._primary_assignments
        }
        matched_rider_ids = {a.rider_id for a in self._primary_assignments}
        # Track drivers that already received a secondary (two seats max).
        driver_has_secondary: set[int] = set()

        unmatched = sorted(
            rid for rid in self._rider_ids if rid not in matched_rider_ids
        )

        secondary_assignments: list[Assignment] = []

        for sec_id in unmatched:
            sec_idx = self._rider_idx[sec_id]
            rem_sec = self._remaining_patience(sec_id)

            best_driver: Optional[int] = None
            best_added_dist = float("inf")
            best_secondary_dist = 0.0

            # Deterministic candidate order (by driver id).
            for driver_id in sorted(driver_to_primary.keys()):
                if driver_id in driver_has_secondary:
                    continue

                primary_id = driver_to_primary[driver_id]
                primary_idx = self._rider_idx[primary_id]
                didx = self._driver_idx[driver_id]

                # Serve the committed primary first, then detour to secondary.
                primary_pickup_dist = float(rd[primary_idx, didx])
                added_dist = float(rr_origin[primary_idx, sec_idx])
                secondary_pickup_dist = primary_pickup_dist + added_dist

                # Feasibility: BOTH riders on time under the nominal median speed.
                rem_primary = self._remaining_patience(primary_id)
                primary_ok = primary_pickup_dist * v_med <= rem_primary
                secondary_ok = secondary_pickup_dist * v_med <= rem_sec
                if not (primary_ok and secondary_ok):
                    continue

                if added_dist < best_added_dist:
                    best_added_dist = added_dist
                    best_driver = driver_id
                    best_secondary_dist = secondary_pickup_dist

            if best_driver is None:
                continue

            driver_has_secondary.add(best_driver)
            primary_id = driver_to_primary[best_driver]
            pickup_time = best_secondary_dist * expected_speed
            on_time = pickup_time <= rem_sec

            secondary_assignments.append(
                Assignment(
                    rider_id=sec_id,
                    driver_id=best_driver,
                    service_type=ServiceType.POOLING,
                    pickup_distance=best_secondary_dist,
                    pickup_time=pickup_time,
                    on_time=on_time,
                    cluster_id=-1,
                    pooling_partner_id=primary_id,
                )
            )

        return secondary_assignments

    # ------------------------------------------------------------------ #
    #  Solution extraction
    # ------------------------------------------------------------------ #

    def extract_solution(self) -> list[Assignment]:
        """Return the combined primary + secondary assignments.

        Returns:
            List of Assignment objects: HAILING primaries from Step A followed
            by POOLING secondaries from Step B.

        Raises:
            RuntimeError: If :meth:`solve` has not been called.
        """
        if not self._solved:
            raise RuntimeError("Must call solve() before extract_solution().")
        return list(self._primary_assignments) + list(self._secondary_assignments)

    # ------------------------------------------------------------------ #
    #  Solver statistics
    # ------------------------------------------------------------------ #

    def get_solve_stats(self) -> dict:
        """Return solver statistics.

        Returns:
            Dictionary with keys: solve_time, mip_gap, status, num_matched,
            num_primary, num_pooled, step_a_time, step_b_time, median_speed.
        """
        num_primary = len(self._primary_assignments)
        num_pooled = len(self._secondary_assignments)
        return {
            "solve_time": self._step_a_time + self._step_b_time,
            "mip_gap": self._step_a_gap,
            "status": "solved" if self._solved else "not_solved",
            "num_matched": num_primary + num_pooled,
            "num_primary": num_primary,
            "num_pooled": num_pooled,
            "step_a_time": self._step_a_time,
            "step_b_time": self._step_b_time,
            "median_speed": self._median_speed,
        }
