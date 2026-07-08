"""Single-epoch dispatch controller.

Orchestrates the full dispatch pipeline for one batch of pending riders/drivers:
cluster -> Stage 1 (hailing) -> Stage 2 (pooling) or greedy.
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np

from src.data_types import (
    Assignment,
    ClusterResult,
    DistanceMatrices,
    EpochResult,
    Rider,
    Driver,
    ServiceType,
)
from src.speed_distribution import SpeedDistribution
from src.clustering import cluster_riders
from src.distances import compute_all_distances, compute_spatial_dissimilarity
from src.dispatch.collate_hailing import collate_hailing_info


def _array_to_distance_dict(
    matrix: np.ndarray,
    row_ids: list[int],
    col_ids: list[int],
) -> dict[tuple[int, int], float]:
    """Convert a (N, M) numpy distance array into a {(row_id, col_id): float} dict.

    The hailing, SAA, and CC models expect distances_rd as a dict keyed by
    (rider_id, driver_id), while compute_all_distances returns numpy arrays
    indexed by positional order.  This helper bridges the two interfaces.

    Args:
        matrix: Shape (N, M) distance array.
        row_ids: Ordered IDs corresponding to matrix rows.
        col_ids: Ordered IDs corresponding to matrix columns.

    Returns:
        Dictionary mapping (row_id, col_id) -> float distance.
    """
    result: dict[tuple[int, int], float] = {}
    for i, rid in enumerate(row_ids):
        for j, cid in enumerate(col_ids):
            result[(rid, cid)] = float(matrix[i, j])
    return result


def run_single_epoch(
    model_type: str,
    riders: dict[int, Rider],
    drivers: dict[int, Driver],
    cluster_count: int,
    match_time: float,
    speed_dist: SpeedDistribution,
    epoch_index: int = 0,
    mip_gap: float = 1e-4,
    time_limit: float = 300.0,
    rng: Optional[np.random.Generator] = None,
    saa_scenarios: int = 50,
    cc_alpha: float = 0.80,
    distances: Optional[DistanceMatrices] = None,
    dro_epsilon: float = 0.10,
) -> EpochResult:
    """Execute one epoch of dispatch.

    Parameters
    ----------
    model_type : one of "Integrated", "OnlyHail", "Greedy", "GreedyFeasible",
        "SAA", "CC", "DRO", "Deterministic", "Predecessor"
    riders : active riders in this epoch
    drivers : active drivers in this epoch
    cluster_count : number of clusters (1 = no clustering)
    match_time : current epoch time
    speed_dist : speed distribution
    epoch_index : index of this epoch in the rolling horizon
    mip_gap : MIP optimality gap tolerance
    time_limit : solver time limit (seconds)
    rng : random generator (needed for SAA)
    saa_scenarios : number of SAA scenarios
    cc_alpha : chance-constraint reliability threshold
    distances : precomputed distances (if None, computed internally)

    Returns
    -------
    EpochResult with assignments and solve statistics.
    """
    t_start = time.perf_counter()

    n_riders = len(riders)
    n_drivers = len(drivers)

    # Handle empty inputs
    if n_riders == 0 or n_drivers == 0:
        return EpochResult(
            epoch_index=epoch_index,
            match_time=match_time,
            assignments=[],
            solve_time=0.0,
            mip_gap=0.0,
            num_riders=n_riders,
            num_drivers=n_drivers,
        )

    # Step 1: Compute distances if not provided
    if distances is None:
        distances = compute_all_distances(riders, drivers)

    rider_ids = distances.rider_ids
    driver_ids = distances.driver_ids

    # Step 2: Cluster riders
    # Clamp vehicle allocation to min(riders, drivers) to prevent infeasibility
    # when there are more drivers than riders in a rolling-horizon epoch.
    effective_drivers = min(n_riders, n_drivers)
    dissim = compute_spatial_dissimilarity(riders)
    cr = cluster_riders(riders, cluster_count, effective_drivers, dissim)

    # Step 3: Dispatch based on model type
    all_assignments: list[Assignment] = []
    total_gap = 0.0

    if model_type == "Greedy":
        all_assignments, total_gap = _run_greedy(
            rider_ids, driver_ids, cr, distances, riders, drivers,
            speed_dist, match_time,
        )

    elif model_type == "GreedyFeasible":
        all_assignments, total_gap = _run_greedy_feasible(
            rider_ids, driver_ids, cr, distances, riders, drivers,
            speed_dist, match_time,
        )

    elif model_type == "OnlyHail":
        all_assignments, total_gap = _run_hailing_only(
            rider_ids, driver_ids, cr, distances, riders,
            speed_dist, match_time, time_limit, mip_gap,
        )

    elif model_type == "Integrated":
        all_assignments, total_gap = _run_integrated(
            rider_ids, driver_ids, cr, distances, riders, drivers,
            speed_dist, match_time, time_limit, mip_gap,
        )

    elif model_type == "SAA":
        all_assignments, total_gap = _run_saa(
            rider_ids, driver_ids, cr, distances, riders, drivers,
            speed_dist, match_time, time_limit, mip_gap,
            rng, saa_scenarios,
        )

    elif model_type == "CC":
        all_assignments, total_gap = _run_chance_constrained(
            rider_ids, driver_ids, cr, distances, riders,
            speed_dist, match_time, time_limit, mip_gap, cc_alpha,
        )

    elif model_type == "DRO":
        all_assignments, total_gap = _run_dro(
            rider_ids, driver_ids, cr, distances, riders,
            speed_dist, match_time, time_limit, mip_gap, dro_epsilon,
        )

    elif model_type == "Deterministic":
        all_assignments, total_gap = _run_deterministic(
            rider_ids, driver_ids, cr, distances, riders, drivers,
            speed_dist, match_time, time_limit, mip_gap,
        )

    elif model_type == "IntegratedTight":
        all_assignments, total_gap = _run_integrated_tight(
            rider_ids, driver_ids, cr, distances, riders, drivers,
            speed_dist, match_time, time_limit, mip_gap,
        )

    elif model_type == "Joint":
        all_assignments, total_gap = _run_joint(
            rider_ids, driver_ids, cr, distances, riders, drivers,
            speed_dist, match_time, time_limit, mip_gap,
        )

    elif model_type == "Predecessor":
        all_assignments, total_gap = _run_predecessor(
            rider_ids, driver_ids, distances, riders, drivers,
            speed_dist, match_time, time_limit, mip_gap,
        )

    elif model_type == "PredecessorStrong":
        all_assignments, total_gap = _run_predecessor_strong(
            rider_ids, driver_ids, distances, riders, drivers,
            speed_dist, match_time, time_limit, mip_gap,
        )

    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    t_end = time.perf_counter()

    return EpochResult(
        epoch_index=epoch_index,
        match_time=match_time,
        assignments=all_assignments,
        solve_time=t_end - t_start,
        mip_gap=total_gap,
        num_riders=n_riders,
        num_drivers=n_drivers,
    )


def _run_hailing_only(
    rider_ids, driver_ids, cr, distances, riders,
    speed_dist, match_time, time_limit, mip_gap,
) -> tuple[list[Assignment], float]:
    """Run Stage 1 only (hailing, no pooling)."""
    from src.models.hailing_model import RideHailingModel

    dist_dict = _array_to_distance_dict(
        distances.rider_driver, rider_ids, driver_ids,
    )
    model = RideHailingModel()
    model.build(
        rider_ids=rider_ids,
        driver_ids=driver_ids,
        cluster_result=cr,
        distances_rd=dist_dict,
        riders=riders,
        speed_dist=speed_dist,
        match_time=match_time,
    )
    feasible = model.solve(time_limit=time_limit, mip_gap=mip_gap)
    if not feasible:
        return [], 0.0
    assignments = model.extract_solution()
    stats = model.get_solve_stats()
    return assignments, stats.get("mip_gap", 0.0)


def _run_integrated(
    rider_ids, driver_ids, cr, distances, riders, drivers,
    speed_dist, match_time, time_limit, mip_gap,
) -> tuple[list[Assignment], float]:
    """Run Stage 1 (hailing) + Stage 2 (pooling)."""
    from src.models.hailing_model import RideHailingModel
    from src.models.pooling_model import RidePoolingModel

    # Stage 1: Hailing
    dist_dict = _array_to_distance_dict(
        distances.rider_driver, rider_ids, driver_ids,
    )
    hailing_model = RideHailingModel()
    hailing_model.build(
        rider_ids=rider_ids,
        driver_ids=driver_ids,
        cluster_result=cr,
        distances_rd=dist_dict,
        riders=riders,
        speed_dist=speed_dist,
        match_time=match_time,
    )
    feasible = hailing_model.solve(time_limit=time_limit, mip_gap=mip_gap)
    if not feasible:
        return [], 0.0
    hailing_assignments = hailing_model.extract_solution()
    hailing_stats = hailing_model.get_solve_stats()

    # Collate hailing info for Stage 2
    hailing_info = collate_hailing_info(
        hailing_assignments=hailing_assignments,
        riders=riders,
        drivers=drivers,
        cluster_result=cr,
        distances_rd=distances.rider_driver,
        rider_ids=rider_ids,
        driver_ids=driver_ids,
        speed_dist=speed_dist,
        match_time=match_time,
    )

    # Stage 2: Pooling
    pooling_model = RidePoolingModel()
    pooling_model.build(
        hailing_info=hailing_info,
        cluster_result=cr,
        distances=distances,
        riders=riders,
        drivers=drivers,
        speed_dist=speed_dist,
        match_time=match_time,
    )
    pooling_model.solve(time_limit=time_limit, mip_gap=mip_gap)
    pooling_assignments = pooling_model.extract_solution()
    pooling_stats = pooling_model.get_solve_stats()

    # Combine assignments
    all_assignments = hailing_assignments + pooling_assignments
    worst_gap = max(
        hailing_stats.get("mip_gap", 0.0),
        pooling_stats.get("mip_gap", 0.0),
    )
    return all_assignments, worst_gap


def _run_greedy(
    rider_ids, driver_ids, cr, distances, riders, drivers,
    speed_dist, match_time,
) -> tuple[list[Assignment], float]:
    """Run greedy benchmark."""
    from src.models.greedy_model import GreedyDispatchModel

    model = GreedyDispatchModel()
    model.build(
        rider_ids=rider_ids,
        driver_ids=driver_ids,
        cluster_result=cr,
        distances=distances,
        riders=riders,
        drivers=drivers,
        speed_dist=speed_dist,
        match_time=match_time,
    )
    model.solve()
    assignments = model.extract_solution()
    return assignments, 0.0


def _run_greedy_feasible(
    rider_ids, driver_ids, cr, distances, riders, drivers,
    speed_dist, match_time,
) -> tuple[list[Assignment], float]:
    """Run feasibility-aware greedy benchmark.

    Identical to _run_greedy but uses GreedyFeasibleModel, which prunes
    rider-driver pairs where expected pickup time exceeds patience before
    running the greedy matching loop.
    """
    from src.models.greedy_feasible_model import GreedyFeasibleModel

    model = GreedyFeasibleModel()
    model.build(
        rider_ids=rider_ids,
        driver_ids=driver_ids,
        cluster_result=cr,
        distances=distances,
        riders=riders,
        drivers=drivers,
        speed_dist=speed_dist,
        match_time=match_time,
    )
    model.solve()
    assignments = model.extract_solution()
    return assignments, 0.0


def _run_saa(
    rider_ids, driver_ids, cr, distances, riders, drivers,
    speed_dist, match_time, time_limit, mip_gap,
    rng, saa_scenarios,
) -> tuple[list[Assignment], float]:
    """Run two-stage SAA benchmark (hailing + pooling).

    Stage 1 uses sampled speed scenarios for on-time probability estimation.
    Stage 2 uses the exact CDF-based pooling model (same as Integrated).
    """
    from src.models.saa_model import SAADispatchModel
    from src.models.pooling_model import RidePoolingModel

    # Stage 1: SAA hailing
    dist_dict = _array_to_distance_dict(
        distances.rider_driver, rider_ids, driver_ids,
    )
    saa_model = SAADispatchModel(num_scenarios=saa_scenarios)
    saa_model.build(
        rider_ids=rider_ids,
        driver_ids=driver_ids,
        cluster_result=cr,
        distances_rd=dist_dict,
        riders=riders,
        speed_dist=speed_dist,
        match_time=match_time,
        rng=rng,
    )
    feasible = saa_model.solve(time_limit=time_limit, mip_gap=mip_gap)
    if not feasible:
        return [], 0.0
    hailing_assignments = saa_model.extract_solution()
    saa_stats = saa_model.get_solve_stats()

    # Collate hailing info for Stage 2
    hailing_info = collate_hailing_info(
        hailing_assignments=hailing_assignments,
        riders=riders,
        drivers=drivers,
        cluster_result=cr,
        distances_rd=distances.rider_driver,
        rider_ids=rider_ids,
        driver_ids=driver_ids,
        speed_dist=speed_dist,
        match_time=match_time,
    )

    # Stage 2: Pooling (same as Integrated)
    pooling_model = RidePoolingModel()
    pooling_model.build(
        hailing_info=hailing_info,
        cluster_result=cr,
        distances=distances,
        riders=riders,
        drivers=drivers,
        speed_dist=speed_dist,
        match_time=match_time,
    )
    pooling_model.solve(time_limit=time_limit, mip_gap=mip_gap)
    pooling_assignments = pooling_model.extract_solution()
    pooling_stats = pooling_model.get_solve_stats()

    # Combine assignments
    all_assignments = hailing_assignments + pooling_assignments
    worst_gap = max(
        saa_stats.get("mip_gap", 0.0),
        pooling_stats.get("mip_gap", 0.0),
    )
    return all_assignments, worst_gap


def _run_chance_constrained(
    rider_ids, driver_ids, cr, distances, riders,
    speed_dist, match_time, time_limit, mip_gap, cc_alpha,
) -> tuple[list[Assignment], float]:
    """Run chance-constrained benchmark."""
    from src.models.chance_constrained import ChanceConstrainedModel

    dist_dict = _array_to_distance_dict(
        distances.rider_driver, rider_ids, driver_ids,
    )
    model = ChanceConstrainedModel(alpha=cc_alpha)
    model.build(
        rider_ids=rider_ids,
        driver_ids=driver_ids,
        cluster_result=cr,
        distances_rd=dist_dict,
        riders=riders,
        speed_dist=speed_dist,
        match_time=match_time,
    )
    feasible = model.solve(time_limit=time_limit, mip_gap=mip_gap)
    if not feasible:
        return [], 0.0
    assignments = model.extract_solution()
    stats = model.get_solve_stats()
    return assignments, stats.get("mip_gap", 0.0)


def _run_dro(
    rider_ids, driver_ids, cr, distances, riders,
    speed_dist, match_time, time_limit, mip_gap, dro_epsilon,
) -> tuple[list[Assignment], float]:
    """Run Wasserstein DRO benchmark."""
    from src.models.dro_model import DRODispatchModel

    dist_dict = _array_to_distance_dict(
        distances.rider_driver, rider_ids, driver_ids,
    )
    model = DRODispatchModel(epsilon=dro_epsilon)
    model.build(
        rider_ids=rider_ids,
        driver_ids=driver_ids,
        cluster_result=cr,
        distances_rd=dist_dict,
        riders=riders,
        speed_dist=speed_dist,
        match_time=match_time,
    )
    feasible = model.solve(time_limit=time_limit, mip_gap=mip_gap)
    if not feasible:
        return [], 0.0
    assignments = model.extract_solution()
    stats = model.get_solve_stats()
    return assignments, stats.get("mip_gap", 0.0)


def _make_deterministic_speed_dist(speed_dist: SpeedDistribution) -> SpeedDistribution:
    """Create a degenerate speed distribution with all mass at E[V].

    Constructs a two-point distribution where all probability mass is
    concentrated at the expected speed.  The extra point (E[V] + epsilon)
    carries zero mass and exists only to satisfy the strictly-descending
    speed-level requirement of SpeedDistribution.

    Parameters
    ----------
    speed_dist : SpeedDistribution
        The original (stochastic) speed distribution.

    Returns
    -------
    SpeedDistribution
        A degenerate distribution where V = E[V] with probability 1.
    """
    ev = speed_dist.expected_speed
    epsilon = 0.001
    return SpeedDistribution(
        speed_levels=[ev + epsilon, ev],
        cdf_values=[1.0, 1.0],
    )


def _run_deterministic(
    rider_ids: list[int],
    driver_ids: list[int],
    cr: ClusterResult,
    distances: DistanceMatrices,
    riders: dict[int, Rider],
    drivers: dict[int, Driver],
    speed_dist: SpeedDistribution,
    match_time: float,
    time_limit: float,
    mip_gap: float,
) -> tuple[list[Assignment], float]:
    """Run deterministic two-stage benchmark (no speed uncertainty).

    Replaces the original multi-point speed distribution with a degenerate
    single-point distribution at E[V], then runs the full two-stage
    Integrated pipeline (Stage 1 hailing + Stage 2 pooling).  This
    eliminates all uncertainty and serves as a baseline to quantify the
    value of explicitly modeling speed uncertainty.

    Parameters
    ----------
    rider_ids : list[int]
        Ordered rider IDs matching distance matrix rows.
    driver_ids : list[int]
        Ordered driver IDs matching distance matrix columns.
    cr : ClusterResult
        Clustering result from Stage 0.
    distances : DistanceMatrices
        Pre-computed distance matrices.
    riders : dict[int, Rider]
        Active riders keyed by ID.
    drivers : dict[int, Driver]
        Active drivers keyed by ID.
    speed_dist : SpeedDistribution
        Original stochastic speed distribution (used to compute E[V]).
    match_time : float
        Current epoch time.
    time_limit : float
        Solver time limit in seconds.
    mip_gap : float
        MIP optimality gap tolerance.

    Returns
    -------
    tuple[list[Assignment], float]
        (assignments, worst MIP gap across both stages).
    """
    det_speed = _make_deterministic_speed_dist(speed_dist)

    return _run_integrated(
        rider_ids, driver_ids, cr, distances, riders, drivers,
        det_speed, match_time, time_limit, mip_gap,
    )


def _run_integrated_tight(
    rider_ids: list[int],
    driver_ids: list[int],
    cr: ClusterResult,
    distances: DistanceMatrices,
    riders: dict[int, Rider],
    drivers: dict[int, Driver],
    speed_dist: SpeedDistribution,
    match_time: float,
    time_limit: float,
    mip_gap: float,
) -> tuple[list[Assignment], float]:
    """Run Stage 1 (hailing) + Stage 2 (tight pooling with shared speed).

    Identical to _run_integrated except the pooling model uses the tight
    formulation with a single shared sigma[j,l] speed variable per driver
    and Gurobi indicator constraints for pickup feasibility.
    """
    from src.models.hailing_model import RideHailingModel
    from src.models.pooling_model import RidePoolingModel

    # Stage 1: Hailing (identical to Integrated)
    dist_dict = _array_to_distance_dict(
        distances.rider_driver, rider_ids, driver_ids,
    )
    hailing_model = RideHailingModel()
    hailing_model.build(
        rider_ids=rider_ids,
        driver_ids=driver_ids,
        cluster_result=cr,
        distances_rd=dist_dict,
        riders=riders,
        speed_dist=speed_dist,
        match_time=match_time,
    )
    feasible = hailing_model.solve(time_limit=time_limit, mip_gap=mip_gap)
    if not feasible:
        return [], 0.0
    hailing_assignments = hailing_model.extract_solution()
    hailing_stats = hailing_model.get_solve_stats()

    # Collate hailing info for Stage 2
    hailing_info = collate_hailing_info(
        hailing_assignments=hailing_assignments,
        riders=riders,
        drivers=drivers,
        cluster_result=cr,
        distances_rd=distances.rider_driver,
        rider_ids=rider_ids,
        driver_ids=driver_ids,
        speed_dist=speed_dist,
        match_time=match_time,
    )

    # Stage 2: Tight pooling (shared speed variable)
    pooling_model = RidePoolingModel(tight=True)
    pooling_model.build(
        hailing_info=hailing_info,
        cluster_result=cr,
        distances=distances,
        riders=riders,
        drivers=drivers,
        speed_dist=speed_dist,
        match_time=match_time,
    )
    pooling_model.solve(time_limit=time_limit, mip_gap=mip_gap)
    pooling_assignments = pooling_model.extract_solution()
    pooling_stats = pooling_model.get_solve_stats()

    all_assignments = hailing_assignments + pooling_assignments
    worst_gap = max(
        hailing_stats.get("mip_gap", 0.0),
        pooling_stats.get("mip_gap", 0.0),
    )
    return all_assignments, worst_gap


def _run_predecessor(
    rider_ids: list[int],
    driver_ids: list[int],
    distances: DistanceMatrices,
    riders: dict[int, Rider],
    drivers: dict[int, Driver],
    speed_dist: SpeedDistribution,
    match_time: float,
    time_limit: float,
    mip_gap: float,
) -> tuple[list[Assignment], float]:
    """Run the Rong et al. (2024) predecessor benchmark + naive pooling.

    Step A is a global (un-clustered) probability-weighted one-to-one
    rider-driver matching; Step B attaches unmatched riders as secondary
    passengers by a distance-greedy nominal-speed feasibility rule.  See
    :mod:`src.models.predecessor_model` for the precise definition.

    Note: the passed clustering result ``cr`` is intentionally ignored -- the
    predecessor performs NO order batching by construction.
    """
    from src.models.predecessor_model import PredecessorDispatchModel

    model = PredecessorDispatchModel()
    model.build(
        rider_ids=rider_ids,
        driver_ids=driver_ids,
        distances=distances,
        riders=riders,
        drivers=drivers,
        speed_dist=speed_dist,
        match_time=match_time,
    )
    feasible = model.solve(time_limit=time_limit, mip_gap=mip_gap)
    if not feasible:
        return [], 0.0
    assignments = model.extract_solution()
    stats = model.get_solve_stats()
    return assignments, stats.get("mip_gap", 0.0)


def _run_predecessor_strong(
    rider_ids: list[int],
    driver_ids: list[int],
    distances: DistanceMatrices,
    riders: dict[int, Rider],
    drivers: dict[int, Driver],
    speed_dist: SpeedDistribution,
    match_time: float,
    time_limit: float,
    mip_gap: float,
) -> tuple[list[Assignment], float]:
    """Run the STRONG predecessor benchmark (probability-weighted pooling, no
    spillover netting).

    Step A is identical to :func:`_run_predecessor` (global probability-weighted
    one-to-one matching); Step B applies the same Stage-2 phi machinery to the
    secondary leg but deliberately omits the primary reliability-spillover
    pricing.  See :mod:`src.models.predecessor_strong_model` for the precise
    definition and the experimental rationale.

    Note: the clustering result is intentionally ignored -- like the naive
    predecessor, this benchmark performs NO order batching by construction.
    """
    from src.models.predecessor_strong_model import PredecessorStrongDispatchModel

    model = PredecessorStrongDispatchModel()
    model.build(
        rider_ids=rider_ids,
        driver_ids=driver_ids,
        distances=distances,
        riders=riders,
        drivers=drivers,
        speed_dist=speed_dist,
        match_time=match_time,
    )
    feasible = model.solve(time_limit=time_limit, mip_gap=mip_gap)
    if not feasible:
        return [], 0.0
    assignments = model.extract_solution()
    stats = model.get_solve_stats()
    return assignments, stats.get("mip_gap", 0.0)


def _run_joint(
    rider_ids: list[int],
    driver_ids: list[int],
    cr: ClusterResult,
    distances: DistanceMatrices,
    riders: dict[int, Rider],
    drivers: dict[int, Driver],
    speed_dist: SpeedDistribution,
    match_time: float,
    time_limit: float,
    mip_gap: float,
) -> tuple[list[Assignment], float]:
    """Run the joint Stage 1+2 formulation (simultaneous hailing + pooling).

    Unlike the sequential Integrated approach, the joint model optimizes
    hailing and pooling decisions simultaneously in a single MIP, removing
    the myopic information barrier between stages.

    Parameters
    ----------
    rider_ids : list[int]
        Ordered rider IDs matching distance matrix rows.
    driver_ids : list[int]
        Ordered driver IDs matching distance matrix columns.
    cr : ClusterResult
        Clustering result from Stage 0.
    distances : DistanceMatrices
        Pre-computed distance matrices.
    riders : dict[int, Rider]
        Active riders keyed by ID.
    drivers : dict[int, Driver]
        Active drivers keyed by ID.
    speed_dist : SpeedDistribution
        Speed distribution for CDF computation.
    match_time : float
        Current epoch time.
    time_limit : float
        Solver time limit in seconds.
    mip_gap : float
        MIP optimality gap tolerance.

    Returns
    -------
    tuple[list[Assignment], float]
        (assignments, MIP gap).
    """
    from src.models.joint_model import JointDispatchModel

    dist_dict = _array_to_distance_dict(
        distances.rider_driver, rider_ids, driver_ids,
    )
    model = JointDispatchModel()
    model.build(
        rider_ids=rider_ids,
        driver_ids=driver_ids,
        cluster_result=cr,
        distances_rd=dist_dict,
        distances=distances,
        riders=riders,
        drivers=drivers,
        speed_dist=speed_dist,
        match_time=match_time,
    )
    feasible = model.solve(time_limit=time_limit, mip_gap=mip_gap)
    if not feasible:
        return [], 0.0
    assignments = model.extract_solution()
    stats = model.get_solve_stats()
    return assignments, stats.get("mip_gap", 0.0)
