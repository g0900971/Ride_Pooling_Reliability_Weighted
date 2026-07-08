"""Model_RTV: an Alonso-Mora et al. (2017) style trip-vehicle benchmark,
adapted to our capacity-2 ride-pooling setting.

Reference
---------
Alonso-Mora, Samaranayake, Wallar, Frazzoli & Rus (2017),
"On-demand high-capacity ride-sharing via dynamic trip-vehicle assignment",
PNAS 114(3):462-467.

The original RTV pipeline has three parts:

1. **RV graph** -- feasible rider-vehicle and rider-rider pairs under
   deterministic travel times.
2. **RTV graph** -- enumerate the set of feasible *trips* (groups of riders)
   that each vehicle can serve, checking pickup/drop-off time windows.
3. **Assignment ILP** -- a set-packing problem selecting one trip per vehicle
   and covering each rider at most once, maximising a served-benefit objective.

Adaptations to our setting (documented for the paper / response letter)
----------------------------------------------------------------------
* **Capacity 2, not 4+.**  Each vehicle serves at most two riders, so the RTV
  graph only contains trips of size 1 (solo) and size 2 (one pair).  The
  exponential trip-enumeration of the original method collapses to enumerating
  reachable rider *pairs* per vehicle.
* **Pick-up-time patience only.**  Our model constrains only the *pick-up*
  time against each rider's patience threshold ``tau_i`` (there is no
  in-vehicle detour / maximum-delay constraint in the paper).  A size-2 trip
  is feasible for a vehicle iff there exists a pick-up ordering in which BOTH
  riders are reached within their remaining patience.  Both orderings are
  checked; the RTV graph naturally admits either.
* **Deterministic feasibility at the expected speed E[V].**  As in the
  original RTV method, trip feasibility and the objective are evaluated with a
  *single deterministic* travel-time estimate -- here the driver's expected
  inverse speed ``E[V]`` (min/km) -- NOT the probability-weighted on-time
  coefficients used by our proposed Model_Integrated.  This is precisely the
  distinction the benchmark is meant to expose: RTV plans as if travel times
  were their expected values.
* **Revenue objective consistent with our paper.**  ``benefit`` of a solo trip
  is the full fare ``r_i``; ``benefit`` of a pooled (size-2) trip is the
  discounted total ``theta * (r_a + r_b)`` with ``theta = 0.85``.  Because only
  *feasible* trips are enumerated, the deterministic on-time probability of
  every enumerated trip is 1, so no probability weighting enters the objective.
* **No rebalancing, single static epoch.**  The original method includes an
  idle-vehicle rebalancing LP and runs in a rolling loop; we compare a single
  static dispatch snapshot, so rebalancing is omitted.

Reporting convention
--------------------
For a selected pooled trip the *first-picked-up* rider is emitted as a
``HAILING`` primary (its pick-up distance is the direct driver->rider leg, i.e.
it is protected from the detour, matching Model_Integrated's convention) and
the *second-picked-up* rider as a ``POOLING`` secondary (its pick-up distance
is the cumulative route distance to its origin).  Both riders of a pooled trip
carry a ``pooling_partner_id`` so that downstream revenue accounting applies
the ``theta`` discount to both.  ``pickup_time`` / ``on_time`` are stored at
``E[V]`` for structural comparability; out-of-sample Monte-Carlo evaluation
re-assesses on-time performance under the true stochastic speeds.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from src.data_types import (
    Assignment,
    DistanceMatrices,
    Driver,
    Rider,
    ServiceType,
)
from src.models.base_model import BaseDispatchModel
from src.speed_distribution import SpeedDistribution

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RTVTrip:
    """A feasible (trip, vehicle) candidate in the RTV graph.

    Attributes:
        driver_id: The vehicle serving this trip.
        rider_ids: Tuple of 1 or 2 rider IDs in the trip.
        benefit: Deterministic served benefit (revenue) of the trip:
            ``r_i`` for solo, ``theta * (r_a + r_b)`` for pooled.
        pickup_order: Tuple of ``(rider_id, cumulative_pickup_distance)`` pairs
            in the order the riders are picked up.  For a pooled trip the first
            element is the primary (direct leg), the second is the secondary
            (cumulative leg).
        is_pooled: True for size-2 trips.
    """

    driver_id: int
    rider_ids: tuple[int, ...]
    benefit: float
    pickup_order: tuple[tuple[int, float], ...]
    is_pooled: bool


@dataclass
class RVGraph:
    """The rider-vehicle graph (feasible pairs under deterministic speed).

    Attributes:
        rider_vehicle: ``(rider_id, driver_id) -> direct pick-up distance`` for
            every feasible rider-vehicle pair.
        rider_rider: Set of unordered ``frozenset({rider_a, rider_b})`` pairs
            that are pairwise shareable (a necessary pruning condition for a
            size-2 trip).
        reachable_riders: ``driver_id -> list[rider_id]`` of riders each vehicle
            can reach solo (derived from ``rider_vehicle``).
    """

    rider_vehicle: dict[tuple[int, int], float] = field(default_factory=dict)
    rider_rider: set[frozenset] = field(default_factory=set)
    reachable_riders: dict[int, list[int]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def remaining_patience(rider: Rider, match_time: float) -> float:
    """Remaining patience of a rider at the current dispatch time (minutes)."""
    return rider.patience - (match_time - rider.arrival_time)


def is_reachable(pickup_distance: float, patience_rem: float, expected_speed: float) -> bool:
    """Deterministic feasibility of a single pick-up leg at the expected speed.

    A leg is feasible iff ``pickup_distance * E[V] <= remaining_patience``.

    Args:
        pickup_distance: Distance (km) of the pick-up leg.
        patience_rem: Remaining rider patience (minutes).
        expected_speed: Expected inverse speed E[V] (min/km).

    Returns:
        True iff the rider can be reached on time under the deterministic
        expected speed.
    """
    return pickup_distance * expected_speed <= patience_rem + 1e-9


def solo_benefit(reward: float) -> float:
    """Benefit of serving a rider solo: the full fare."""
    return reward


def pooled_benefit(reward_a: float, reward_b: float, discount: float) -> float:
    """Benefit of a pooled trip: the discounted sum of both fares."""
    return discount * (reward_a + reward_b)


def evaluate_pair_ordering(
    driver_to_a: float,
    driver_to_b: float,
    inter_ab: float,
    patience_a: float,
    patience_b: float,
    expected_speed: float,
) -> Optional[tuple[tuple[int, float], tuple[int, float]]]:
    """Return the best feasible pick-up ordering for a rider pair, or ``None``.

    Two orderings are checked deterministically at ``expected_speed``:

    * **A-first**: pick a (leg ``driver_to_a``) then b (leg
      ``driver_to_a + inter_ab``).
    * **B-first**: pick b (leg ``driver_to_b``) then a (leg
      ``driver_to_b + inter_ab``).

    Among feasible orderings the one with the smaller *total* pick-up distance
    is returned (ties -> A-first) to mirror the delay-minimising spirit of the
    original RTV trip generator.

    Args:
        driver_to_a: d(driver.origin, a.origin) (km).
        driver_to_b: d(driver.origin, b.origin) (km).
        inter_ab: d(a.origin, b.origin) (km).
        patience_a: Remaining patience of rider a (minutes).
        patience_b: Remaining patience of rider b (minutes).
        expected_speed: Expected inverse speed E[V] (min/km).

    Returns:
        ``((first_id_placeholder, first_dist), (second_id_placeholder,
        second_dist))`` encoded as index 0 = "a", 1 = "b" placeholders for the
        first-picked and second-picked rider, together with their cumulative
        pick-up distances; or ``None`` if no ordering is feasible.  The caller
        substitutes real rider IDs for the placeholders 0/1.
    """
    a_first_ok = (
        is_reachable(driver_to_a, patience_a, expected_speed)
        and is_reachable(driver_to_a + inter_ab, patience_b, expected_speed)
    )
    b_first_ok = (
        is_reachable(driver_to_b, patience_b, expected_speed)
        and is_reachable(driver_to_b + inter_ab, patience_a, expected_speed)
    )

    a_first_total = driver_to_a + (driver_to_a + inter_ab)
    b_first_total = driver_to_b + (driver_to_b + inter_ab)

    candidates: list[tuple[float, tuple[tuple[int, float], tuple[int, float]]]] = []
    if a_first_ok:
        # placeholder 0 = a picked first, placeholder 1 = b picked second
        candidates.append(
            (a_first_total, ((0, driver_to_a), (1, driver_to_a + inter_ab)))
        )
    if b_first_ok:
        # placeholder 1 = b picked first, placeholder 0 = a picked second
        candidates.append(
            (b_first_total, ((1, driver_to_b), (0, driver_to_b + inter_ab)))
        )

    if not candidates:
        return None
    # Smaller total pick-up distance wins; A-first (index 0) already precedes
    # B-first in insertion order so ties resolve to A-first via stable min.
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def is_pairwise_shareable(
    inter_ab: float,
    patience_a: float,
    patience_b: float,
    expected_speed: float,
) -> bool:
    """Necessary pruning condition for a rider-rider RV edge.

    Following Alonso-Mora et al., a pair is pairwise shareable if a virtual
    vehicle located at one rider's origin could still reach the other rider on
    time.  Since the second-picked rider bears at least the inter-rider leg,
    the pair can only ever share if ``inter_ab * E[V]`` fits within at least one
    of the two remaining patiences.

    Args:
        inter_ab: d(a.origin, b.origin) (km).
        patience_a: Remaining patience of rider a (minutes).
        patience_b: Remaining patience of rider b (minutes).
        expected_speed: Expected inverse speed E[V] (min/km).

    Returns:
        True iff the pair passes the shareability pruning test.
    """
    return (
        is_reachable(inter_ab, patience_b, expected_speed)
        or is_reachable(inter_ab, patience_a, expected_speed)
    )


# ---------------------------------------------------------------------------
# Graph construction (pure w.r.t. inputs, timed by the caller)
# ---------------------------------------------------------------------------

def build_rv_graph(
    rider_ids: list[int],
    driver_ids: list[int],
    distances: DistanceMatrices,
    riders: dict[int, Rider],
    match_time: float,
    expected_speed: float,
) -> RVGraph:
    """Construct the rider-vehicle and rider-rider RV graph.

    Args:
        rider_ids: Rider IDs active this epoch.
        driver_ids: Driver IDs active this epoch.
        distances: Precomputed distance matrices (uses ``rider_driver`` and
            ``rider_rider_origin``).
        riders: Mapping rider_id -> Rider.
        match_time: Current dispatch time (minutes).
        expected_speed: Expected inverse speed E[V] (min/km).

    Returns:
        A populated :class:`RVGraph`.
    """
    rider_idx = {rid: i for i, rid in enumerate(distances.rider_ids)}
    driver_idx = {did: j for j, did in enumerate(distances.driver_ids)}
    rd = distances.rider_driver
    rr = distances.rider_rider_origin

    patience_rem = {rid: remaining_patience(riders[rid], match_time) for rid in rider_ids}

    graph = RVGraph()
    for did in driver_ids:
        didx = driver_idx[did]
        reachable: list[int] = []
        for rid in rider_ids:
            dist = float(rd[rider_idx[rid], didx])
            if is_reachable(dist, patience_rem[rid], expected_speed):
                graph.rider_vehicle[(rid, did)] = dist
                reachable.append(rid)
        graph.reachable_riders[did] = reachable

    # Rider-rider shareability edges (pruning).  Only pairs that co-occur in at
    # least one vehicle's reachable set can ever form a size-2 trip, so restrict
    # the O(N^2) scan to those.
    candidate_pairs: set[frozenset] = set()
    for reachable in graph.reachable_riders.values():
        m = len(reachable)
        for a in range(m):
            for b in range(a + 1, m):
                candidate_pairs.add(frozenset((reachable[a], reachable[b])))

    for pair in candidate_pairs:
        ra, rb = tuple(pair)
        inter = float(rr[rider_idx[ra], rider_idx[rb]])
        if is_pairwise_shareable(inter, patience_rem[ra], patience_rem[rb], expected_speed):
            graph.rider_rider.add(pair)

    return graph


def build_rtv_trips(
    driver_ids: list[int],
    graph: RVGraph,
    distances: DistanceMatrices,
    riders: dict[int, Rider],
    match_time: float,
    expected_speed: float,
    discount: float,
    graph_time_limit: float = float("inf"),
    max_trips: int = 10_000_000,
    _t_start: Optional[float] = None,
) -> tuple[list[RTVTrip], bool, int]:
    """Enumerate feasible size-1 and size-2 trips per vehicle (the RTV graph).

    Args:
        driver_ids: Driver IDs active this epoch.
        graph: The RV graph from :func:`build_rv_graph`.
        distances: Precomputed distance matrices.
        riders: Mapping rider_id -> Rider.
        match_time: Current dispatch time (minutes).
        expected_speed: Expected inverse speed E[V] (min/km).
        discount: Pooled-fare discount theta.
        graph_time_limit: Wall-clock budget (seconds) for trip enumeration.
            If exceeded, enumeration aborts and the partial result is returned
            with the timeout flag set -- this records the scalability failure
            point precisely.
        max_trips: Hard cap on the number of enumerated trips.  Enumeration
            aborts (with the timeout flag set) once this many trips have been
            produced -- a memory-safety guard so an intractably large RTV graph
            is *recorded* as a failure point rather than exhausting RAM.
        _t_start: Optional externally supplied start time (perf_counter) so the
            budget spans RV + RTV construction.  Defaults to now.

    Returns:
        ``(trips, timed_out, vehicles_processed)`` where ``trips`` is the list
        of feasible :class:`RTVTrip`, ``timed_out`` indicates the budget (time
        or trip-count) was exceeded, and ``vehicles_processed`` is how many
        vehicles were fully enumerated before returning.
    """
    if _t_start is None:
        _t_start = time.perf_counter()

    rider_idx = {rid: i for i, rid in enumerate(distances.rider_ids)}
    driver_idx = {did: j for j, did in enumerate(distances.driver_ids)}
    rd = distances.rider_driver
    rr = distances.rider_rider_origin
    patience_rem = {
        rid: remaining_patience(riders[rid], match_time)
        for rid in {r for pair in graph.rider_vehicle for r in (pair[0],)}
    }

    trips: list[RTVTrip] = []
    timed_out = False
    vehicles_processed = 0

    for did in driver_ids:
        if time.perf_counter() - _t_start > graph_time_limit:
            timed_out = True
            break
        if len(trips) > max_trips:
            timed_out = True
            break

        didx = driver_idx[did]
        reachable = graph.reachable_riders.get(did, [])

        # Size-1 trips (solo).
        for rid in reachable:
            dist = graph.rider_vehicle[(rid, did)]
            trips.append(
                RTVTrip(
                    driver_id=did,
                    rider_ids=(rid,),
                    benefit=solo_benefit(riders[rid].reward),
                    pickup_order=((rid, dist),),
                    is_pooled=False,
                )
            )

        # Size-2 trips (pooled): reachable pairs that are pairwise shareable.
        m = len(reachable)
        for ia in range(m):
            ra = reachable[ia]
            for ib in range(ia + 1, m):
                rb = reachable[ib]
                if frozenset((ra, rb)) not in graph.rider_rider:
                    continue

                driver_to_a = float(rd[rider_idx[ra], didx])
                driver_to_b = float(rd[rider_idx[rb], didx])
                inter_ab = float(rr[rider_idx[ra], rider_idx[rb]])

                ordering = evaluate_pair_ordering(
                    driver_to_a, driver_to_b, inter_ab,
                    patience_rem[ra], patience_rem[rb], expected_speed,
                )
                if ordering is None:
                    continue

                # Substitute real IDs for the 0/1 placeholders.
                id_map = {0: ra, 1: rb}
                first = (id_map[ordering[0][0]], ordering[0][1])
                second = (id_map[ordering[1][0]], ordering[1][1])
                trips.append(
                    RTVTrip(
                        driver_id=did,
                        rider_ids=(first[0], second[0]),
                        benefit=pooled_benefit(
                            riders[ra].reward, riders[rb].reward, discount
                        ),
                        pickup_order=(first, second),
                        is_pooled=True,
                    )
                )
        vehicles_processed += 1

    return trips, timed_out, vehicles_processed


# ---------------------------------------------------------------------------
# Assignment ILP (set packing)
# ---------------------------------------------------------------------------

def solve_assignment_ilp(
    trips: list[RTVTrip],
    driver_ids: list[int],
    rider_ids: list[int],
    time_limit: float = 300.0,
    mip_gap: float = 1e-4,
    max_trip_vars: int = 3_000_000,
) -> tuple[list[RTVTrip], dict]:
    """Solve the RTV set-packing assignment ILP.

    ::

        max   sum_{t}  benefit(t) * z_t
        s.t.  sum_{t : driver(t)=v}  z_t <= 1     for every vehicle v
              sum_{t : i in t}       z_t <= 1     for every rider  i
              z_t in {0, 1}

    Riders may be left unassigned (packing inequality), consistent with a
    revenue-maximising objective.

    Args:
        trips: Feasible (trip, vehicle) candidates.
        driver_ids: All driver IDs (for the per-vehicle constraints).
        rider_ids: All rider IDs (for the per-rider constraints).
        time_limit: Solver wall-clock limit (seconds).
        mip_gap: Relative MIP optimality gap tolerance.
        max_trip_vars: Memory-safety cap on the number of trip variables.  If
            the trip set is larger the ILP is *not* built and a
            ``trip_limit_exceeded`` status is returned -- recording the
            scalability failure without risking an out-of-memory crash.

    Returns:
        ``(selected_trips, stats)`` where ``stats`` carries solver diagnostics
        (objective, gap, status, runtime, node count).

    Raises:
        RuntimeError: If gurobipy is unavailable.
    """
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("gurobipy is required for the RTV assignment ILP.") from exc

    stats: dict = {
        "objective": 0.0,
        "mip_gap": 0.0,
        "status": "empty",
        "ilp_runtime": 0.0,
        "node_count": 0.0,
        "num_trip_vars": len(trips),
    }

    if not trips:
        return [], stats

    if len(trips) > max_trip_vars:
        stats["status"] = "trip_limit_exceeded"
        return [], stats

    model = gp.Model("rtv_assignment")
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = time_limit
    model.Params.MIPGap = mip_gap

    z = [
        model.addVar(vtype=GRB.BINARY, name=f"z_{k}", obj=trip.benefit)
        for k, trip in enumerate(trips)
    ]
    model.ModelSense = GRB.MAXIMIZE

    # One trip per vehicle.
    trips_by_driver: dict[int, list[int]] = {did: [] for did in driver_ids}
    for k, trip in enumerate(trips):
        trips_by_driver[trip.driver_id].append(k)
    for did, ks in trips_by_driver.items():
        if ks:
            model.addConstr(
                gp.quicksum(z[k] for k in ks) <= 1, name=f"veh_{did}"
            )

    # Each rider covered at most once.
    trips_by_rider: dict[int, list[int]] = {rid: [] for rid in rider_ids}
    for k, trip in enumerate(trips):
        for rid in trip.rider_ids:
            trips_by_rider[rid].append(k)
    for rid, ks in trips_by_rider.items():
        if ks:
            model.addConstr(
                gp.quicksum(z[k] for k in ks) <= 1, name=f"rider_{rid}"
            )

    t0 = time.perf_counter()
    model.optimize()
    stats["ilp_runtime"] = time.perf_counter() - t0
    stats["node_count"] = float(model.NodeCount)

    status = model.Status
    if model.SolCount == 0:
        stats["status"] = "infeasible" if status == GRB.INFEASIBLE else "no_solution"
        return [], stats

    stats["objective"] = float(model.ObjVal)
    stats["mip_gap"] = float(model.MIPGap)
    stats["status"] = "optimal" if status == GRB.OPTIMAL else "time_limit"

    selected = [trips[k] for k in range(len(trips)) if z[k].X > 0.5]
    return selected, stats


# ---------------------------------------------------------------------------
# Assignment extraction
# ---------------------------------------------------------------------------

def trips_to_assignments(
    selected_trips: list[RTVTrip],
    riders: dict[int, Rider],
    match_time: float,
    expected_speed: float,
) -> list[Assignment]:
    """Convert selected RTV trips into :class:`Assignment` objects.

    Solo trips yield one ``HAILING`` assignment.  Pooled trips yield a
    ``HAILING`` primary (first-picked, direct leg) plus a ``POOLING`` secondary
    (second-picked, cumulative leg); both carry the partner ID.

    Args:
        selected_trips: Trips chosen by the assignment ILP.
        riders: Mapping rider_id -> Rider.
        match_time: Current dispatch time (minutes).
        expected_speed: Expected inverse speed E[V] (min/km).

    Returns:
        Flat list of Assignment objects.
    """
    assignments: list[Assignment] = []
    for trip in selected_trips:
        if not trip.is_pooled:
            rid, dist = trip.pickup_order[0]
            rem = remaining_patience(riders[rid], match_time)
            pickup_time = dist * expected_speed
            assignments.append(
                Assignment(
                    rider_id=rid,
                    driver_id=trip.driver_id,
                    service_type=ServiceType.HAILING,
                    pickup_distance=dist,
                    pickup_time=pickup_time,
                    on_time=pickup_time <= rem + 1e-9,
                    cluster_id=-1,
                    pooling_partner_id=-1,
                )
            )
            continue

        (first_id, first_dist), (second_id, second_dist) = trip.pickup_order
        rem_first = remaining_patience(riders[first_id], match_time)
        rem_second = remaining_patience(riders[second_id], match_time)
        t_first = first_dist * expected_speed
        t_second = second_dist * expected_speed
        assignments.append(
            Assignment(
                rider_id=first_id,
                driver_id=trip.driver_id,
                service_type=ServiceType.HAILING,
                pickup_distance=first_dist,
                pickup_time=t_first,
                on_time=t_first <= rem_first + 1e-9,
                cluster_id=-1,
                pooling_partner_id=second_id,
            )
        )
        assignments.append(
            Assignment(
                rider_id=second_id,
                driver_id=trip.driver_id,
                service_type=ServiceType.POOLING,
                pickup_distance=second_dist,
                pickup_time=t_second,
                on_time=t_second <= rem_second + 1e-9,
                cluster_id=-1,
                pooling_partner_id=first_id,
            )
        )
    return assignments


# ---------------------------------------------------------------------------
# Model class
# ---------------------------------------------------------------------------

class RTVDispatchModel(BaseDispatchModel):
    """Alonso-Mora et al. (2017) RTV benchmark for the capacity-2 setting.

    Lifecycle::

        model = RTVDispatchModel(discount=0.85)
        model.build(rider_ids=..., driver_ids=..., distances=..., riders=...,
                    drivers=..., speed_dist=..., match_time=...)
        model.solve(time_limit=300.0, mip_gap=1e-4)
        assignments = model.extract_solution()
        stats = model.get_solve_stats()
    """

    def __init__(
        self,
        discount: float = 0.85,
        graph_time_limit: float = 300.0,
        max_trips: int = 3_000_000,
        max_trip_vars: int = 3_000_000,
    ) -> None:
        self._discount = discount
        self._graph_time_limit = graph_time_limit
        self._max_trips = max_trips
        self._max_trip_vars = max_trip_vars

        self._rider_ids: list[int] = []
        self._driver_ids: list[int] = []
        self._distances: Optional[DistanceMatrices] = None
        self._riders: dict[int, Rider] = {}
        self._drivers: dict[int, Driver] = {}
        self._speed_dist: Optional[SpeedDistribution] = None
        self._match_time: float = 0.0
        self._expected_speed: float = 0.0

        self._graph: Optional[RVGraph] = None
        self._trips: list[RTVTrip] = []
        self._selected_trips: list[RTVTrip] = []
        self._assignments: list[Assignment] = []

        self._rv_time: float = 0.0
        self._rtv_time: float = 0.0
        self._ilp_stats: dict = {}
        self._graph_timed_out: bool = False
        self._vehicles_processed: int = 0
        self._is_built: bool = False
        self._solved: bool = False

    # ------------------------------------------------------------------ #
    #  Build (RV + RTV graph construction, timed)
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
        **kwargs,
    ) -> None:
        """Construct the RV graph and enumerate the RTV trip set.

        Args:
            rider_ids: Rider IDs active this epoch.
            driver_ids: Driver IDs active this epoch.
            distances: Precomputed distance matrices.
            riders: Mapping rider_id -> Rider.
            drivers: Mapping driver_id -> Driver.
            speed_dist: Discrete driver-speed distribution (E[V] is used).
            match_time: Current dispatch time (minutes).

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
        self._expected_speed = speed_dist.expected_speed

        t_rv = time.perf_counter()
        self._graph = build_rv_graph(
            rider_ids, driver_ids, distances, riders, match_time, self._expected_speed,
        )
        self._rv_time = time.perf_counter() - t_rv

        t_rtv = time.perf_counter()
        self._trips, self._graph_timed_out, self._vehicles_processed = build_rtv_trips(
            driver_ids, self._graph, distances, riders, match_time,
            self._expected_speed, self._discount,
            graph_time_limit=self._graph_time_limit,
            max_trips=self._max_trips,
            _t_start=t_rtv,
        )
        self._rtv_time = time.perf_counter() - t_rtv

        self._is_built = True
        self._solved = False
        logger.debug(
            "RTV built: %d riders, %d drivers, %d RV edges, %d rr edges, "
            "%d trips (rv %.3fs, rtv %.3fs, timed_out=%s)",
            len(rider_ids), len(driver_ids), len(self._graph.rider_vehicle),
            len(self._graph.rider_rider), len(self._trips),
            self._rv_time, self._rtv_time, self._graph_timed_out,
        )

    # ------------------------------------------------------------------ #
    #  Solve (assignment ILP)
    # ------------------------------------------------------------------ #

    def solve(self, time_limit: float = 300.0, mip_gap: float = 1e-4) -> bool:
        """Solve the assignment ILP over the enumerated trips.

        Args:
            time_limit: Solver wall-clock limit (seconds).
            mip_gap: Relative MIP optimality gap tolerance.

        Returns:
            True if a feasible assignment was found (the empty assignment when
            no trips exist still counts as feasible, returning False only when
            the ILP reports no solution over a non-empty trip set).

        Raises:
            RuntimeError: If build() has not been called.
        """
        if not self._is_built:
            raise RuntimeError("Must call build() before solve().")

        self._selected_trips, self._ilp_stats = solve_assignment_ilp(
            self._trips, self._driver_ids, self._rider_ids,
            time_limit=time_limit, mip_gap=mip_gap,
            max_trip_vars=self._max_trip_vars,
        )
        self._assignments = trips_to_assignments(
            self._selected_trips, self._riders, self._match_time, self._expected_speed,
        )
        self._solved = True
        return self._ilp_stats.get("status") not in {"infeasible", "no_solution"}

    # ------------------------------------------------------------------ #
    #  Extraction & stats
    # ------------------------------------------------------------------ #

    def extract_solution(self) -> list[Assignment]:
        """Return the assignments selected by the RTV pipeline.

        Raises:
            RuntimeError: If solve() has not been called.
        """
        if not self._solved:
            raise RuntimeError("Must call solve() before extract_solution().")
        return list(self._assignments)

    def get_solve_stats(self) -> dict:
        """Return solver + graph statistics for scalability reporting.

        Returns:
            Dictionary with graph timings/sizes and ILP diagnostics.
        """
        assert self._graph is not None or not self._is_built
        num_rv = len(self._graph.rider_vehicle) if self._graph else 0
        num_rr = len(self._graph.rider_rider) if self._graph else 0
        num_trips = len(self._trips)
        num_trips_size2 = sum(1 for t in self._trips if t.is_pooled)
        num_trips_size1 = num_trips - num_trips_size2
        num_pooled = sum(1 for a in self._assignments if a.service_type == ServiceType.POOLING)

        return {
            "solve_time": self._rv_time + self._rtv_time + self._ilp_stats.get("ilp_runtime", 0.0),
            "graph_time": self._rv_time + self._rtv_time,
            "rv_time": self._rv_time,
            "rtv_time": self._rtv_time,
            "ilp_runtime": self._ilp_stats.get("ilp_runtime", 0.0),
            "mip_gap": self._ilp_stats.get("mip_gap", 0.0),
            "status": self._ilp_stats.get("status", "not_solved"),
            "node_count": self._ilp_stats.get("node_count", 0.0),
            "objective": self._ilp_stats.get("objective", 0.0),
            "num_rv_rider_vehicle": num_rv,
            "num_rv_rider_rider": num_rr,
            "num_trips": num_trips,
            "num_trips_size1": num_trips_size1,
            "num_trips_size2": num_trips_size2,
            "num_matched": len({a.rider_id for a in self._assignments}),
            "num_pooled": num_pooled,
            "graph_timed_out": self._graph_timed_out,
            "vehicles_processed": self._vehicles_processed,
            "num_vehicles": len(self._driver_ids),
            "expected_speed": self._expected_speed,
        }


# ---------------------------------------------------------------------------
# Convenience end-to-end runner
# ---------------------------------------------------------------------------

def run_rtv_dispatch(
    riders: dict[int, Rider],
    drivers: dict[int, Driver],
    distances: DistanceMatrices,
    speed_dist: SpeedDistribution,
    match_time: float = 0.0,
    discount: float = 0.85,
    time_limit: float = 300.0,
    graph_time_limit: float = 300.0,
    mip_gap: float = 1e-4,
    max_trips: int = 3_000_000,
    max_trip_vars: int = 3_000_000,
) -> tuple[list[Assignment], dict]:
    """Run the full RTV pipeline and return ``(assignments, stats)``.

    Args:
        riders: Mapping rider_id -> Rider.
        drivers: Mapping driver_id -> Driver.
        distances: Precomputed distance matrices.
        speed_dist: Discrete driver-speed distribution.
        match_time: Current dispatch time (minutes).
        discount: Pooled-fare discount theta.
        time_limit: ILP solver time limit (seconds).
        graph_time_limit: Trip-enumeration wall-clock budget (seconds).
        mip_gap: Relative MIP optimality gap tolerance.
        max_trips: Memory-safety cap on enumerated trips (see
            :func:`build_rtv_trips`).
        max_trip_vars: Memory-safety cap on ILP trip variables (see
            :func:`solve_assignment_ilp`).

    Returns:
        ``(assignments, stats)`` -- the flat assignment list and the merged
        graph/ILP statistics dictionary.
    """
    model = RTVDispatchModel(
        discount=discount, graph_time_limit=graph_time_limit,
        max_trips=max_trips, max_trip_vars=max_trip_vars,
    )
    model.build(
        rider_ids=distances.rider_ids,
        driver_ids=distances.driver_ids,
        distances=distances,
        riders=riders,
        drivers=drivers,
        speed_dist=speed_dist,
        match_time=match_time,
    )
    model.solve(time_limit=time_limit, mip_gap=mip_gap)
    return model.extract_solution(), model.get_solve_stats()
