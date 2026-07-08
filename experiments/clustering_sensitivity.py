"""Clustering-based decomposition sensitivity study (EJOR major revision, R2).

Addresses Reviewer 2's demand that the clustering heuristic be analysed
systematically rather than treated only as a tractability device.  Three
self-contained sub-studies, all in the static single-epoch setting:

  Study 1  Cut-height / K sensitivity.
           Sweep K over {1,2,3,4,5,6,8,10} at (N=50, M=35) and (N=100, M=70).
           Report fulfillment, cancellation, revenue, detour, pooling rate and
           solve time, plus the mapping between dendrogram cut height and the
           resulting cluster count.  Used to locate the knee and to test the
           paper's "K approx 4 per 50 orders" guidance.

  Study 2  Driver-allocation-rule justification (K=4).
           Compare, on identical instances, three rules for beta_k:
             (a) proportional  -- the paper's round-adjusted share rule;
             (b) equal split   -- beta_k = |J|/K;
             (c) optimized     -- best allocation found by best-improvement
                                  local search over single-driver transfers,
                                  maximising realised platform revenue.
           Quantifies the fulfillment/revenue gap of (a) vs (c).

  Study 3  Cross-cluster loss quantification (K=4 vs K=1).
           On identical instances, compare K=4 against the un-clustered global
           benchmark K=1, and decompose the loss: in the K=1 optimal solution,
           what fraction of hailing matches exceed the per-cluster quota and
           what fraction of pooled pairs would be cross-cluster under the K=4
           partition.  Separates the assignment loss of forbidding cross-cluster
           matches from any solver/time effects.

All randomness flows through an explicit seed.  Raw per-seed CSVs, aggregated
mean/std CSVs, a machine-readable JSON summary, an environment log and
publication-quality PDF figures are written under
``results/revision2/clustering/``.

Usage::

    cd /mnt/c/Users/21410/workspace/paper9_Ride_Pooling
    python -m experiments.clustering_sensitivity --study all
    python -m experiments.clustering_sensitivity --study 1 --scale     # N=100 too
    python -m experiments.clustering_sensitivity --study 2 --seeds 30
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import InstanceConfig, SpeedConfig
from src.data_types import (
    Assignment,
    ClusterResult,
    DistanceMatrices,
    Driver,
    Rider,
    ServiceType,
)
from src.instance_generator import generate_static_instance
from src.speed_distribution import SpeedDistribution
from src.clustering import cluster_riders
from src.distances import compute_all_distances, compute_spatial_dissimilarity
from src.dispatch.collate_hailing import collate_hailing_info
from src.evaluation.metrics import compute_epoch_metrics

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_SEED: int = 42
MIP_GAP: float = 1e-4

# Instance geometry / pricing -- paper defaults (Section 4).
MATCH_AREA: tuple[float, float] = (3.0, 3.0)
ORDER_AREA: tuple[float, float] = (15.0, 15.0)
MIN_TRIP: float = 3.0
MAX_TRIP: float = 15.0
PATIENCE_RANGE: tuple[float, float] = (1.0, 10.0)
DISCOUNT_FACTOR: float = 0.85

K_GRID: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 8, 10)
DEFAULT_K: int = 4

# (N, M, num_seeds, per-stage solver time limit seconds)
SCALE_BASE: tuple[int, int, int, float] = (50, 35, 30, 60.0)
SCALE_LARGE: tuple[int, int, int, float] = (100, 70, 15, 30.0)

OUTPUT_DIR: str = str(PROJECT_ROOT / "results" / "revision2" / "clustering")
FIG_DIR: str = str(PROJECT_ROOT / "results" / "revision2" / "clustering" / "figs")


# ---------------------------------------------------------------------------
# Instance configuration
# ---------------------------------------------------------------------------

def make_config(num_riders: int, num_drivers: int) -> InstanceConfig:
    """Build an :class:`InstanceConfig` for a static single-epoch instance.

    Args:
        num_riders: Number of riders |I|.
        num_drivers: Number of drivers |J|.

    Returns:
        An :class:`InstanceConfig` using the paper's spatial / pricing defaults.
    """
    return InstanceConfig(
        num_riders=num_riders,
        num_drivers=num_drivers,
        time_horizon=1.0,
        opt_interval=1.0,
        rider_arrival_rate=float(num_riders),
        driver_arrival_rate=float(num_drivers),
        match_area=MATCH_AREA,
        order_area=ORDER_AREA,
        min_trip_distance=MIN_TRIP,
        max_trip_distance=MAX_TRIP,
        patience_range=PATIENCE_RANGE,
        discount_factor=DISCOUNT_FACTOR,
        cluster_count=DEFAULT_K,
        driver_distribution="uniform",
        avg_travel_speed=4.13,
        base_fee=14.0,
        time_fee=0.7,
        distance_fee=2.3,
        driver_wait_time=5.0,
    )


# ---------------------------------------------------------------------------
# Cluster-result helpers
# ---------------------------------------------------------------------------

def override_vehicles(cr: ClusterResult, new_beta: list[int]) -> ClusterResult:
    """Return a copy of *cr* with a different per-cluster vehicle allocation.

    The partition (labels / members / indicator) is preserved; only
    ``vehicles_per_cluster`` is replaced.  Used to test alternative
    driver-allocation rules on an identical clustering.

    Args:
        cr: Original clustering result.
        new_beta: Replacement vehicle counts, one per cluster.

    Returns:
        A new :class:`ClusterResult`.
    """
    return ClusterResult(
        num_clusters=cr.num_clusters,
        cluster_labels=cr.cluster_labels,
        cluster_members=cr.cluster_members,
        vehicles_per_cluster=list(new_beta),
        indicator_matrix=cr.indicator_matrix,
    )


def equal_split_beta(cluster_sizes: list[int], num_drivers: int) -> list[int]:
    """Allocate drivers as evenly as possible across clusters, ignoring size.

    Empty clusters receive no drivers.  The remainder after even division is
    handed to the earliest non-empty clusters.  The total equals
    ``min(num_drivers, ...)`` -- exactly ``num_drivers`` when at least one
    cluster is non-empty.

    Args:
        cluster_sizes: Rider count per cluster.
        num_drivers: Total drivers to allocate.

    Returns:
        Vehicle counts per cluster summing to *num_drivers*.
    """
    num_clusters = len(cluster_sizes)
    non_empty = [k for k in range(num_clusters) if cluster_sizes[k] > 0]
    beta = [0] * num_clusters
    if not non_empty or num_drivers == 0:
        return beta
    base = num_drivers // len(non_empty)
    remainder = num_drivers - base * len(non_empty)
    for k in non_empty:
        beta[k] = base
    for k in non_empty[:remainder]:
        beta[k] += 1
    return beta


# ---------------------------------------------------------------------------
# Integrated dispatch on a supplied ClusterResult
# ---------------------------------------------------------------------------

@dataclass
class DispatchOutcome:
    """All quantities extracted from one integrated dispatch run."""
    assignments: list[Assignment]
    mip_gap: float
    solve_time: float
    fulfillment_rate: float
    cancellation_rate: float
    revenue_rate: float
    realized_revenue: float
    detour_distance: float
    pooling_rate: float
    num_matched: int
    num_fulfilled: int
    num_pooled: int
    num_orders: int


def _array_to_dist_dict(
    matrix: np.ndarray, row_ids: list[int], col_ids: list[int],
) -> dict[tuple[int, int], float]:
    """Convert an (N, M) distance array into a {(row_id, col_id): float} dict."""
    return {
        (rid, cid): float(matrix[i, j])
        for i, rid in enumerate(row_ids)
        for j, cid in enumerate(col_ids)
    }


def compute_realized_revenue(
    assignments: list[Assignment], riders: dict[int, Rider],
) -> float:
    """Realised platform revenue: fulfilled hailing at full fare, pooled at discount.

    Only on-time (fulfilled) assignments generate revenue.  Pooled riders pay
    the discounted fare ``reward_discounted``; hailing riders pay ``reward``.

    Args:
        assignments: All assignments from the dispatch.
        riders: rider_id -> Rider.

    Returns:
        Total realised revenue.
    """
    total = 0.0
    for a in assignments:
        if not a.on_time:
            continue
        rider = riders[a.rider_id]
        if a.service_type == ServiceType.POOLING:
            total += rider.reward_discounted
        else:
            total += rider.reward
    return total


def run_integrated_on_cluster(
    cr: ClusterResult,
    riders: dict[int, Rider],
    drivers: dict[int, Driver],
    distances: DistanceMatrices,
    speed_dist: SpeedDistribution,
    time_limit: float,
    mip_gap: float = MIP_GAP,
    match_time: float = 0.0,
) -> DispatchOutcome:
    """Run the two-stage Integrated pipeline for a *given* clustering result.

    Mirrors :func:`src.dispatch.single_epoch._run_integrated` but accepts a
    pre-built :class:`ClusterResult`, enabling alternative driver allocations
    to be evaluated on an identical partition.  Solve time is the wall-clock
    sum of both MIP stages.

    Args:
        cr: Clustering result (partition + vehicle allocation).
        riders: rider_id -> Rider.
        drivers: driver_id -> Driver.
        distances: Pre-computed distance matrices.
        speed_dist: Speed distribution for CDF computation.
        time_limit: Per-stage solver time limit (seconds).
        mip_gap: Relative MIP gap tolerance.
        match_time: Epoch time (0 for the static setting).

    Returns:
        A :class:`DispatchOutcome` with assignments and metrics.
    """
    from src.models.hailing_model import RideHailingModel
    from src.models.pooling_model import RidePoolingModel

    rider_ids = distances.rider_ids
    driver_ids = distances.driver_ids
    dist_dict = _array_to_dist_dict(distances.rider_driver, rider_ids, driver_ids)

    t0 = time.perf_counter()

    # Stage 1: hailing
    hailing = RideHailingModel()
    hailing.build(
        rider_ids=rider_ids, driver_ids=driver_ids, cluster_result=cr,
        distances_rd=dist_dict, riders=riders, speed_dist=speed_dist,
        match_time=match_time,
    )
    if not hailing.solve(time_limit=time_limit, mip_gap=mip_gap):
        return _empty_outcome(len(rider_ids))
    hail_assignments = hailing.extract_solution()
    hail_gap = hailing.get_solve_stats().get("mip_gap", 0.0)

    hailing_info = collate_hailing_info(
        hailing_assignments=hail_assignments, riders=riders, drivers=drivers,
        cluster_result=cr, distances_rd=distances.rider_driver,
        rider_ids=rider_ids, driver_ids=driver_ids, speed_dist=speed_dist,
        match_time=match_time,
    )

    # Stage 2: pooling
    pooling = RidePoolingModel()
    pooling.build(
        hailing_info=hailing_info, cluster_result=cr, distances=distances,
        riders=riders, drivers=drivers, speed_dist=speed_dist,
        match_time=match_time,
    )
    pooling.solve(time_limit=time_limit, mip_gap=mip_gap)
    pool_assignments = pooling.extract_solution()
    pool_gap = pooling.get_solve_stats().get("mip_gap", 0.0)

    solve_time = time.perf_counter() - t0

    assignments = hail_assignments + pool_assignments
    metrics = compute_epoch_metrics(assignments, riders, list(riders.keys()))
    realized_rev = compute_realized_revenue(assignments, riders)

    return DispatchOutcome(
        assignments=assignments,
        mip_gap=max(hail_gap, pool_gap),
        solve_time=solve_time,
        fulfillment_rate=metrics.fulfillment_rate,
        cancellation_rate=metrics.cancellation_rate,
        revenue_rate=metrics.revenue_rate,
        realized_revenue=realized_rev,
        detour_distance=metrics.avg_detour_distance,
        pooling_rate=metrics.pooling_rate,
        num_matched=metrics.total_matched,
        num_fulfilled=metrics.total_fulfilled,
        num_pooled=metrics.num_pooled_orders,
        num_orders=metrics.total_orders,
    )


def _empty_outcome(num_orders: int) -> DispatchOutcome:
    """Return a zeroed :class:`DispatchOutcome` for an infeasible Stage 1."""
    return DispatchOutcome(
        assignments=[], mip_gap=0.0, solve_time=0.0, fulfillment_rate=0.0,
        cancellation_rate=0.0, revenue_rate=0.0, realized_revenue=0.0,
        detour_distance=0.0, pooling_rate=0.0, num_matched=0, num_fulfilled=0,
        num_pooled=0, num_orders=num_orders,
    )


def build_instance(
    config: InstanceConfig, speed_config: SpeedConfig, seed: int,
) -> tuple[dict[int, Rider], dict[int, Driver], DistanceMatrices]:
    """Generate a seeded static instance and its distance matrices."""
    rng = np.random.default_rng(seed)
    riders, drivers = generate_static_instance(config, speed_config, rng)
    distances = compute_all_distances(riders, drivers)
    return riders, drivers, distances


def make_cluster_result(
    riders: dict[int, Rider], num_clusters: int, num_drivers: int,
) -> ClusterResult:
    """Cluster riders with the paper's proportional allocation (Stage 0).

    Uses ``effective_drivers = min(|I|, |J|)`` for allocation, matching
    :func:`src.dispatch.single_epoch.run_single_epoch`.
    """
    effective_drivers = min(len(riders), num_drivers)
    dissim = compute_spatial_dissimilarity(riders)
    return cluster_riders(riders, num_clusters, effective_drivers, dissim)


# ---------------------------------------------------------------------------
# Aggregation utility
# ---------------------------------------------------------------------------

def mean_std(values: list[float]) -> tuple[float, float]:
    """Return (mean, sample-std) of *values*; std is 0 for a single element."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return mean, std


# ===========================================================================
# STUDY 1 -- cut-height / K sensitivity
# ===========================================================================

def cut_height_to_k(
    riders: dict[int, Rider], heights: list[float],
) -> dict[float, int]:
    """Map dendrogram cut heights to resulting cluster counts for one instance.

    Builds the same complete-linkage dendrogram on the normalised spatial
    dissimilarity used by the dispatcher, then cuts it at each height.

    Args:
        riders: rider_id -> Rider.
        heights: Cut heights on the normalised [0, 1] dissimilarity scale.

    Returns:
        Mapping height -> number of clusters.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    dissim = compute_spatial_dissimilarity(riders)
    condensed = squareform(dissim, checks=False)
    linkage_matrix = linkage(condensed, method="complete")
    result: dict[float, int] = {}
    for height in heights:
        labels = fcluster(linkage_matrix, t=height, criterion="distance")
        result[height] = int(labels.max())
    return result


@dataclass
class Study1Record:
    """One (K, seed) result for the K-sensitivity sweep."""
    scale: str
    num_riders: int
    num_drivers: int
    num_clusters: int
    actual_clusters: int
    seed: int
    fulfillment_rate: float
    cancellation_rate: float
    revenue_rate: float
    realized_revenue: float
    detour_distance: float
    pooling_rate: float
    solve_time: float
    num_matched: int
    num_pooled: int
    mip_gap: float


def run_study1_scale(
    num_riders: int,
    num_drivers: int,
    num_seeds: int,
    time_limit: float,
    scale_label: str,
    speed_config: SpeedConfig,
    speed_dist: SpeedDistribution,
    k_grid: tuple[int, ...] = K_GRID,
) -> tuple[list[Study1Record], dict[float, list[int]]]:
    """Run the K sweep for one problem scale.

    Args:
        num_riders: |I|.
        num_drivers: |J|.
        num_seeds: Number of replications.
        time_limit: Per-stage solver time limit.
        scale_label: Human-readable scale identifier.
        speed_config: Instance speed configuration.
        speed_dist: Dispatch speed distribution.
        k_grid: Cluster counts to sweep.

    Returns:
        (per-seed records, cut-height -> [K per seed] mapping).
    """
    config = make_config(num_riders, num_drivers)
    records: list[Study1Record] = []
    cut_heights = [round(0.05 * i, 2) for i in range(1, 20)]  # 0.05 .. 0.95
    cut_map: dict[float, list[int]] = {h: [] for h in cut_heights}

    for rep in range(num_seeds):
        seed = BASE_SEED + rep
        riders, drivers, distances = build_instance(config, speed_config, seed)

        for height, k in cut_height_to_k(riders, cut_heights).items():
            cut_map[height].append(k)

        for k in k_grid:
            cr = make_cluster_result(riders, k, num_drivers)
            outcome = run_integrated_on_cluster(
                cr, riders, drivers, distances, speed_dist, time_limit,
            )
            records.append(Study1Record(
                scale=scale_label, num_riders=num_riders,
                num_drivers=num_drivers, num_clusters=k,
                actual_clusters=cr.num_clusters, seed=seed,
                fulfillment_rate=outcome.fulfillment_rate,
                cancellation_rate=outcome.cancellation_rate,
                revenue_rate=outcome.revenue_rate,
                realized_revenue=outcome.realized_revenue,
                detour_distance=outcome.detour_distance,
                pooling_rate=outcome.pooling_rate,
                solve_time=outcome.solve_time,
                num_matched=outcome.num_matched,
                num_pooled=outcome.num_pooled,
                mip_gap=outcome.mip_gap,
            ))
            logger.info(
                "[S1 %s] seed=%d K=%d p=%.3f c=%.3f rev=%.0f detour=%.3f "
                "q=%.3f t=%.2fs",
                scale_label, seed, k, outcome.fulfillment_rate,
                outcome.cancellation_rate, outcome.realized_revenue,
                outcome.detour_distance, outcome.pooling_rate,
                outcome.solve_time,
            )
    return records, cut_map


# ===========================================================================
# STUDY 2 -- driver-allocation-rule justification
# ===========================================================================

@dataclass
class Study2Record:
    """One (rule, seed) result for the allocation-rule comparison at K=4."""
    seed: int
    rule: str
    beta: str
    fulfillment_rate: float
    cancellation_rate: float
    revenue_rate: float
    realized_revenue: float
    pooling_rate: float
    solve_time: float
    num_evaluations: int


def optimize_allocation(
    cr: ClusterResult,
    riders: dict[int, Rider],
    drivers: dict[int, Driver],
    distances: DistanceMatrices,
    speed_dist: SpeedDistribution,
    time_limit: float,
    start_beta: list[int],
    max_rounds: int = 3,
) -> tuple[list[int], DispatchOutcome, int]:
    """Best-improvement local search over single-driver transfers.

    Starting from *start_beta*, repeatedly evaluates every ``a -> b`` transfer
    of a single driver between clusters and applies the transfer with the
    largest realised-revenue gain, until no transfer improves or *max_rounds*
    is reached.  The partition is fixed throughout.

    Args:
        cr: Base clustering result (defines the partition).
        riders: rider_id -> Rider.
        drivers: driver_id -> Driver.
        distances: Distance matrices.
        speed_dist: Speed distribution.
        time_limit: Per-stage solver time limit.
        start_beta: Initial allocation (must sum to the fleet size).
        max_rounds: Maximum improvement rounds.

    Returns:
        (best beta, best outcome, number of MIP evaluations performed).
    """
    num_clusters = cr.num_clusters
    best_beta = list(start_beta)
    best_outcome = run_integrated_on_cluster(
        override_vehicles(cr, best_beta), riders, drivers, distances,
        speed_dist, time_limit,
    )
    evaluations = 1

    for _ in range(max_rounds):
        best_gain = 0.0
        best_candidate: Optional[list[int]] = None
        best_candidate_outcome: Optional[DispatchOutcome] = None
        for a in range(num_clusters):
            if best_beta[a] <= 0:
                continue
            for b in range(num_clusters):
                if a == b:
                    continue
                candidate = list(best_beta)
                candidate[a] -= 1
                candidate[b] += 1
                outcome = run_integrated_on_cluster(
                    override_vehicles(cr, candidate), riders, drivers,
                    distances, speed_dist, time_limit,
                )
                evaluations += 1
                gain = outcome.realized_revenue - best_outcome.realized_revenue
                if gain > best_gain + 1e-6:
                    best_gain = gain
                    best_candidate = candidate
                    best_candidate_outcome = outcome
        if best_candidate is None:
            break
        best_beta = best_candidate
        best_outcome = best_candidate_outcome  # type: ignore[assignment]

    return best_beta, best_outcome, evaluations


def run_study2(
    num_riders: int,
    num_drivers: int,
    num_seeds: int,
    time_limit: float,
    speed_config: SpeedConfig,
    speed_dist: SpeedDistribution,
) -> list[Study2Record]:
    """Compare proportional, equal-split and optimized allocation at K=4."""
    config = make_config(num_riders, num_drivers)
    records: list[Study2Record] = []

    for rep in range(num_seeds):
        seed = BASE_SEED + rep
        riders, drivers, distances = build_instance(config, speed_config, seed)
        cr = make_cluster_result(riders, DEFAULT_K, num_drivers)
        sizes = [len(m) for m in cr.cluster_members]
        fleet = sum(cr.vehicles_per_cluster)

        # (a) proportional -- the paper's rule
        prop_beta = list(cr.vehicles_per_cluster)
        prop = run_integrated_on_cluster(
            cr, riders, drivers, distances, speed_dist, time_limit,
        )
        records.append(_study2_record(seed, "proportional", prop_beta, prop, 1))

        # (b) equal split
        eq_beta = equal_split_beta(sizes, fleet)
        eq = run_integrated_on_cluster(
            override_vehicles(cr, eq_beta), riders, drivers, distances,
            speed_dist, time_limit,
        )
        records.append(_study2_record(seed, "equal", eq_beta, eq, 1))

        # (c) optimized -- local search from the proportional allocation
        opt_beta, opt, evals = optimize_allocation(
            cr, riders, drivers, distances, speed_dist, time_limit, prop_beta,
        )
        records.append(_study2_record(seed, "optimized", opt_beta, opt, evals))

        logger.info(
            "[S2] seed=%d prop(p=%.3f rev=%.0f) equal(p=%.3f rev=%.0f) "
            "opt(p=%.3f rev=%.0f, evals=%d)",
            seed, prop.fulfillment_rate, prop.realized_revenue,
            eq.fulfillment_rate, eq.realized_revenue,
            opt.fulfillment_rate, opt.realized_revenue, evals,
        )
    return records


def _study2_record(
    seed: int, rule: str, beta: list[int], outcome: DispatchOutcome,
    evaluations: int,
) -> Study2Record:
    """Assemble a :class:`Study2Record` from an outcome."""
    return Study2Record(
        seed=seed, rule=rule, beta="-".join(str(b) for b in beta),
        fulfillment_rate=outcome.fulfillment_rate,
        cancellation_rate=outcome.cancellation_rate,
        revenue_rate=outcome.revenue_rate,
        realized_revenue=outcome.realized_revenue,
        pooling_rate=outcome.pooling_rate,
        solve_time=outcome.solve_time, num_evaluations=evaluations,
    )


# ===========================================================================
# STUDY 3 -- cross-cluster loss quantification
# ===========================================================================

@dataclass
class Study3Record:
    """One seed's K=1 vs K=4 comparison and cross-cluster decomposition."""
    seed: int
    # K=1 (global) optimum
    k1_fulfillment: float
    k1_cancellation: float
    k1_revenue_rate: float
    k1_realized_revenue: float
    k1_pooling_rate: float
    k1_solve_time: float
    k1_num_matched: int
    k1_num_pooled: int
    # K=4 (clustered)
    k4_fulfillment: float
    k4_cancellation: float
    k4_revenue_rate: float
    k4_realized_revenue: float
    k4_pooling_rate: float
    k4_solve_time: float
    # losses (K4 relative to K1)
    fulfillment_loss_pp: float
    revenue_loss_pct: float
    solve_time_ratio: float
    # cross-cluster decomposition of the K=1 optimum under the K=4 partition
    hailing_quota_excess_share: float
    pooled_cross_cluster_share: float
    num_hailing_k1: int
    num_pooled_k1: int


def decompose_cross_cluster(
    k1_assignments: list[Assignment],
    k4_cr: ClusterResult,
) -> tuple[float, float, int, int]:
    """Quantify how much of the K=1 optimum violates the K=4 partition.

    Two channels are measured:

    * Hailing (Stage 1): drivers carry no intrinsic cluster, but the K=4 model
      caps assignments in cluster ``k`` at ``beta_k``.  Grouping the K=1 hailing
      matches by each rider's K=4 cluster, the excess ``sum_k max(0, n_k -
      beta_k)`` counts matches that could not be realised under the K=4 quota
      -- the Stage-1 assignment loss from clustering.

    * Pooling (Stage 2): a pooled pair couples a secondary rider with the
      primary rider sharing its driver.  Under K=4, pooling is confined within
      a cluster, so a pair is "cross-cluster" (and would be forbidden) whenever
      the two riders fall in different K=4 clusters.

    Args:
        k1_assignments: Assignments from the K=1 (global) optimum.
        k4_cr: The K=4 clustering result for the same riders.

    Returns:
        (hailing quota-excess share, pooled cross-cluster share,
         number of K=1 hailing matches, number of K=1 pooled pairs).
    """
    label_of: dict[int, int] = {}
    for k, members in enumerate(k4_cr.cluster_members):
        for rid in members:
            label_of[rid] = k
    beta = k4_cr.vehicles_per_cluster

    hailing = [a for a in k1_assignments if a.service_type == ServiceType.HAILING]
    pooled = [a for a in k1_assignments if a.service_type == ServiceType.POOLING]

    # Hailing quota excess
    counts = [0] * k4_cr.num_clusters
    for a in hailing:
        counts[label_of[a.rider_id]] += 1
    excess = sum(max(0, counts[k] - beta[k]) for k in range(k4_cr.num_clusters))
    hailing_share = excess / len(hailing) if hailing else 0.0

    # Pooled cross-cluster
    cross = 0
    for a in pooled:
        partner = a.pooling_partner_id
        if partner in label_of and label_of[partner] != label_of[a.rider_id]:
            cross += 1
    pooled_share = cross / len(pooled) if pooled else 0.0

    return hailing_share, pooled_share, len(hailing), len(pooled)


def run_study3(
    num_riders: int,
    num_drivers: int,
    num_seeds: int,
    time_limit: float,
    speed_config: SpeedConfig,
    speed_dist: SpeedDistribution,
) -> list[Study3Record]:
    """Compare K=4 vs K=1 and decompose the cross-cluster loss."""
    config = make_config(num_riders, num_drivers)
    records: list[Study3Record] = []

    for rep in range(num_seeds):
        seed = BASE_SEED + rep
        riders, drivers, distances = build_instance(config, speed_config, seed)

        cr1 = make_cluster_result(riders, 1, num_drivers)
        cr4 = make_cluster_result(riders, DEFAULT_K, num_drivers)

        out1 = run_integrated_on_cluster(
            cr1, riders, drivers, distances, speed_dist, time_limit,
        )
        out4 = run_integrated_on_cluster(
            cr4, riders, drivers, distances, speed_dist, time_limit,
        )

        hail_share, pool_share, n_hail, n_pool = decompose_cross_cluster(
            out1.assignments, cr4,
        )

        fulfillment_loss_pp = (out1.fulfillment_rate - out4.fulfillment_rate) * 100.0
        revenue_loss_pct = (
            (out1.realized_revenue - out4.realized_revenue)
            / out1.realized_revenue * 100.0
            if out1.realized_revenue > 0 else 0.0
        )
        solve_ratio = (
            out1.solve_time / out4.solve_time if out4.solve_time > 0 else 0.0
        )

        records.append(Study3Record(
            seed=seed,
            k1_fulfillment=out1.fulfillment_rate,
            k1_cancellation=out1.cancellation_rate,
            k1_revenue_rate=out1.revenue_rate,
            k1_realized_revenue=out1.realized_revenue,
            k1_pooling_rate=out1.pooling_rate,
            k1_solve_time=out1.solve_time,
            k1_num_matched=out1.num_matched,
            k1_num_pooled=out1.num_pooled,
            k4_fulfillment=out4.fulfillment_rate,
            k4_cancellation=out4.cancellation_rate,
            k4_revenue_rate=out4.revenue_rate,
            k4_realized_revenue=out4.realized_revenue,
            k4_pooling_rate=out4.pooling_rate,
            k4_solve_time=out4.solve_time,
            fulfillment_loss_pp=fulfillment_loss_pp,
            revenue_loss_pct=revenue_loss_pct,
            solve_time_ratio=solve_ratio,
            hailing_quota_excess_share=hail_share,
            pooled_cross_cluster_share=pool_share,
            num_hailing_k1=n_hail,
            num_pooled_k1=n_pool,
        ))
        logger.info(
            "[S3] seed=%d floss=%.1fpp revloss=%.1f%% t_ratio=%.1f "
            "hail_excess=%.2f pool_cross=%.2f",
            seed, fulfillment_loss_pp, revenue_loss_pct, solve_ratio,
            hail_share, pool_share,
        )
    return records


# ===========================================================================
# Output helpers
# ===========================================================================

def write_records_csv(records: list, filepath: str) -> None:
    """Write a list of dataclass records to CSV (one row each)."""
    if not records:
        return
    rows = [asdict(r) for r in records]
    write_dicts_csv(rows, filepath)


def write_dicts_csv(rows: list[dict], filepath: str) -> None:
    """Write a list of flat dicts to CSV, using the first row's keys as header."""
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(filepath, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    logger.info("Wrote %d rows -> %s", len(rows), filepath)


def write_json(obj: dict, filepath: str) -> None:
    """Write *obj* to JSON with pretty indentation."""
    with open(filepath, "w") as fh:
        json.dump(obj, fh, indent=2, default=str)
    logger.info("Wrote JSON -> %s", filepath)


# ---------------------------------------------------------------------------
# Aggregation into summary dicts
# ---------------------------------------------------------------------------

def aggregate_study1(records: list[Study1Record]) -> list[dict]:
    """Aggregate Study 1 records into per-(scale, K) mean/std rows."""
    keys = sorted({(r.scale, r.num_clusters) for r in records})
    out = []
    for scale, k in keys:
        subset = [r for r in records if r.scale == scale and r.num_clusters == k]
        row = {"scale": scale, "num_clusters": k, "n_seeds": len(subset)}
        for metric in (
            "fulfillment_rate", "cancellation_rate", "revenue_rate",
            "realized_revenue", "detour_distance", "pooling_rate",
            "solve_time", "mip_gap",
        ):
            mean, std = mean_std([getattr(r, metric) for r in subset])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
        out.append(row)
    return out


def aggregate_study2(records: list[Study2Record]) -> list[dict]:
    """Aggregate Study 2 records into per-rule mean/std rows."""
    rules = ["proportional", "equal", "optimized"]
    out = []
    for rule in rules:
        subset = [r for r in records if r.rule == rule]
        if not subset:
            continue
        row = {"rule": rule, "n_seeds": len(subset)}
        for metric in (
            "fulfillment_rate", "cancellation_rate", "revenue_rate",
            "realized_revenue", "pooling_rate", "solve_time", "num_evaluations",
        ):
            mean, std = mean_std([getattr(r, metric) for r in subset])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
        out.append(row)
    return out


def aggregate_study2_gaps(records: list[Study2Record]) -> dict:
    """Paired mean/std gaps of proportional and equal vs optimized, per seed."""
    by_seed: dict[int, dict[str, Study2Record]] = {}
    for r in records:
        by_seed.setdefault(r.seed, {})[r.rule] = r

    prop_ful_gap, prop_rev_gap = [], []
    eq_ful_gap, eq_rev_gap = [], []
    for seed, rules in by_seed.items():
        if not {"proportional", "equal", "optimized"} <= set(rules):
            continue
        opt = rules["optimized"]
        prop = rules["proportional"]
        eq = rules["equal"]
        prop_ful_gap.append((opt.fulfillment_rate - prop.fulfillment_rate) * 100.0)
        eq_ful_gap.append((opt.fulfillment_rate - eq.fulfillment_rate) * 100.0)
        prop_rev_gap.append(
            (opt.realized_revenue - prop.realized_revenue)
            / opt.realized_revenue * 100.0 if opt.realized_revenue > 0 else 0.0
        )
        eq_rev_gap.append(
            (opt.realized_revenue - eq.realized_revenue)
            / opt.realized_revenue * 100.0 if opt.realized_revenue > 0 else 0.0
        )

    def pack(values: list[float]) -> dict:
        mean, std = mean_std(values)
        return {"mean": mean, "std": std, "max": (max(values) if values else 0.0)}

    return {
        "optimized_minus_proportional_fulfillment_pp": pack(prop_ful_gap),
        "optimized_minus_equal_fulfillment_pp": pack(eq_ful_gap),
        "optimized_minus_proportional_revenue_pct": pack(prop_rev_gap),
        "optimized_minus_equal_revenue_pct": pack(eq_rev_gap),
    }


def aggregate_study3(records: list[Study3Record]) -> dict:
    """Aggregate Study 3 records into a summary dict of mean/std."""
    out: dict = {"n_seeds": len(records)}
    for metric in (
        "k1_fulfillment", "k4_fulfillment", "k1_cancellation", "k4_cancellation",
        "k1_realized_revenue", "k4_realized_revenue", "k1_pooling_rate",
        "k4_pooling_rate", "k1_solve_time", "k4_solve_time",
        "fulfillment_loss_pp", "revenue_loss_pct", "solve_time_ratio",
        "hailing_quota_excess_share", "pooled_cross_cluster_share",
    ):
        mean, std = mean_std([getattr(r, metric) for r in records])
        out[f"{metric}_mean"] = mean
        out[f"{metric}_std"] = std
    return out


def aggregate_cut_map(cut_map: dict[float, list[int]], scale: str) -> list[dict]:
    """Aggregate the cut-height -> K mapping into mean/std rows."""
    out = []
    for height in sorted(cut_map.keys()):
        ks = cut_map[height]
        mean, std = mean_std([float(k) for k in ks])
        out.append({
            "scale": scale, "cut_height": height,
            "k_mean": mean, "k_std": std,
            "k_min": min(ks) if ks else 0, "k_max": max(ks) if ks else 0,
        })
    return out


# ===========================================================================
# Figures
# ===========================================================================

def make_figures(
    study1_agg: list[dict], study3_summary: dict, fig_dir: str,
) -> None:
    """Produce publication-quality PDF figures for Studies 1 and 3."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        logger.warning("matplotlib unavailable, skipping figures: %s", exc)
        return

    os.makedirs(fig_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})

    scales = sorted({row["scale"] for row in study1_agg})
    if study1_agg:
        # Figure 1: fulfillment & solve time vs K (twin axes) per scale
        for scale in scales:
            rows = sorted(
                [r for r in study1_agg if r["scale"] == scale],
                key=lambda r: r["num_clusters"],
            )
            ks = [r["num_clusters"] for r in rows]
            ful = [r["fulfillment_rate_mean"] * 100 for r in rows]
            ful_err = [r["fulfillment_rate_std"] * 100 for r in rows]
            tsolve = [r["solve_time_mean"] for r in rows]
            fig, ax1 = plt.subplots(figsize=(6.2, 4.2))
            ax1.errorbar(ks, ful, yerr=ful_err, marker="o", color="#1f77b4",
                         capsize=3, label="Fulfillment rate")
            ax1.set_xlabel("Number of clusters $K$")
            ax1.set_ylabel("Fulfillment rate (%)", color="#1f77b4")
            ax1.tick_params(axis="y", labelcolor="#1f77b4")
            ax2 = ax1.twinx()
            ax2.plot(ks, tsolve, marker="s", color="#d62728",
                     label="Solve time")
            ax2.set_ylabel("Solve time (s)", color="#d62728")
            ax2.tick_params(axis="y", labelcolor="#d62728")
            ax2.grid(False)
            ax1.axvline(DEFAULT_K, ls="--", color="grey", alpha=0.7)
            fig.suptitle(f"K sensitivity ({scale})")
            fig.tight_layout()
            path = os.path.join(fig_dir, f"study1_K_sensitivity_{scale}.pdf")
            fig.savefig(path, bbox_inches="tight")
            plt.close(fig)
            logger.info("Figure -> %s", path)

        # Figure 2: detour & pooling vs K
        for scale in scales:
            rows = sorted(
                [r for r in study1_agg if r["scale"] == scale],
                key=lambda r: r["num_clusters"],
            )
            ks = [r["num_clusters"] for r in rows]
            detour = [r["detour_distance_mean"] for r in rows]
            pooling = [r["pooling_rate_mean"] * 100 for r in rows]
            fig, ax1 = plt.subplots(figsize=(6.2, 4.2))
            ax1.plot(ks, detour, marker="o", color="#2ca02c",
                     label="Detour distance")
            ax1.set_xlabel("Number of clusters $K$")
            ax1.set_ylabel("Avg detour distance (km)", color="#2ca02c")
            ax1.tick_params(axis="y", labelcolor="#2ca02c")
            ax2 = ax1.twinx()
            ax2.plot(ks, pooling, marker="s", color="#9467bd",
                     label="Pooling rate")
            ax2.set_ylabel("Pooling rate (%)", color="#9467bd")
            ax2.tick_params(axis="y", labelcolor="#9467bd")
            ax2.grid(False)
            ax1.axvline(DEFAULT_K, ls="--", color="grey", alpha=0.7)
            fig.suptitle(f"Detour & pooling vs $K$ ({scale})")
            fig.tight_layout()
            path = os.path.join(fig_dir, f"study1_detour_pooling_{scale}.pdf")
            fig.savefig(path, bbox_inches="tight")
            plt.close(fig)
            logger.info("Figure -> %s", path)


# ===========================================================================
# Environment logging
# ===========================================================================

def log_environment(outdir: str, extra: dict) -> None:
    """Write an environment.json capturing versions, seeds and config."""
    env = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "base_seed": BASE_SEED,
        "mip_gap": MIP_GAP,
        "match_area": MATCH_AREA,
        "order_area": ORDER_AREA,
        "trip_range": [MIN_TRIP, MAX_TRIP],
        "patience_range": PATIENCE_RANGE,
        "discount_factor": DISCOUNT_FACTOR,
        "k_grid": list(K_GRID),
        "default_k": DEFAULT_K,
    }
    env.update(extra)
    try:
        import gurobipy as gp
        env["gurobi_version"] = str(gp.gurobi.version())
    except Exception:
        env["gurobi_version"] = "unavailable"
    try:
        import scipy
        env["scipy_version"] = scipy.__version__
    except Exception:
        env["scipy_version"] = "unavailable"
    write_json(env, os.path.join(outdir, "environment.json"))


# ===========================================================================
# Main
# ===========================================================================

def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Clustering sensitivity study")
    parser.add_argument("--study", choices=["1", "2", "3", "all"], default="all")
    parser.add_argument("--scale", action="store_true",
                        help="Also run the N=100,M=70 scale (Study 1 only).")
    parser.add_argument("--seeds", type=int, default=None,
                        help="Override the number of seeds.")
    parser.add_argument("--outdir", default=OUTPUT_DIR)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    os.makedirs(args.outdir, exist_ok=True)
    fig_dir = os.path.join(args.outdir, "figs")
    os.makedirs(fig_dir, exist_ok=True)

    speed_config = SpeedConfig.default_10pt()
    speed_dist = SpeedDistribution.default_10pt()

    base_n, base_m, base_seeds, base_tl = SCALE_BASE
    if args.seeds is not None:
        base_seeds = args.seeds

    log_environment(args.outdir, {
        "run_study": args.study, "run_scale": args.scale,
        "base_scale": {"N": base_n, "M": base_m, "seeds": base_seeds,
                       "time_limit": base_tl},
        "large_scale": {"N": SCALE_LARGE[0], "M": SCALE_LARGE[1],
                        "seeds": SCALE_LARGE[2], "time_limit": SCALE_LARGE[3]},
    })

    study1_agg: list[dict] = []
    study3_summary: dict = {}
    t_start = time.perf_counter()

    # ---------------------------------------------------------------- Study 1
    if args.study in ("1", "all"):
        logger.info("=== STUDY 1: K sensitivity (N=%d) ===", base_n)
        recs, cut_map = run_study1_scale(
            base_n, base_m, base_seeds, base_tl, f"N{base_n}",
            speed_config, speed_dist,
        )
        write_records_csv(recs, os.path.join(args.outdir, "study1_raw_base.csv"))
        agg = aggregate_study1(recs)
        study1_agg.extend(agg)
        write_json({"aggregated": agg}, os.path.join(args.outdir, "study1_agg_base.json"))
        cut_rows = aggregate_cut_map(cut_map, f"N{base_n}")
        write_dicts_csv(
            cut_rows,
            os.path.join(args.outdir, "study1_cutheight_map_base.csv"),
        )

        if args.scale:
            ln, lm, lseeds, ltl = SCALE_LARGE
            if args.seeds is not None:
                lseeds = args.seeds
            logger.info("=== STUDY 1: K sensitivity scale (N=%d) ===", ln)
            recs_l, cut_map_l = run_study1_scale(
                ln, lm, lseeds, ltl, f"N{ln}", speed_config, speed_dist,
            )
            write_records_csv(recs_l, os.path.join(args.outdir, "study1_raw_large.csv"))
            agg_l = aggregate_study1(recs_l)
            study1_agg.extend(agg_l)
            write_json({"aggregated": agg_l},
                       os.path.join(args.outdir, "study1_agg_large.json"))
            write_dicts_csv(
                aggregate_cut_map(cut_map_l, f"N{ln}"),
                os.path.join(args.outdir, "study1_cutheight_map_large.csv"),
            )
        write_dicts_csv(study1_agg,
                        os.path.join(args.outdir, "study1_aggregated.csv"))

    # ---------------------------------------------------------------- Study 2
    if args.study in ("2", "all"):
        logger.info("=== STUDY 2: allocation rule (N=%d, K=%d) ===", base_n, DEFAULT_K)
        recs2 = run_study2(base_n, base_m, base_seeds, base_tl,
                           speed_config, speed_dist)
        write_records_csv(recs2, os.path.join(args.outdir, "study2_raw.csv"))
        agg2 = aggregate_study2(recs2)
        gaps2 = aggregate_study2_gaps(recs2)
        write_dicts_csv(agg2,
                        os.path.join(args.outdir, "study2_aggregated.csv"))
        write_json({"aggregated": agg2, "paired_gaps": gaps2},
                   os.path.join(args.outdir, "study2_summary.json"))

    # ---------------------------------------------------------------- Study 3
    if args.study in ("3", "all"):
        logger.info("=== STUDY 3: cross-cluster loss (N=%d) ===", base_n)
        recs3 = run_study3(base_n, base_m, base_seeds, base_tl,
                           speed_config, speed_dist)
        write_records_csv(recs3, os.path.join(args.outdir, "study3_raw.csv"))
        study3_summary = aggregate_study3(recs3)
        write_json({"summary": study3_summary},
                   os.path.join(args.outdir, "study3_summary.json"))

    # ---------------------------------------------------------------- Figures
    if study1_agg or study3_summary:
        make_figures(study1_agg, study3_summary, fig_dir)

    elapsed = time.perf_counter() - t_start
    logger.info("All requested studies finished in %.1fs", elapsed)
    write_json({"total_runtime_seconds": elapsed},
               os.path.join(args.outdir, f"runtime_{args.study}.json"))


if __name__ == "__main__":
    main()
