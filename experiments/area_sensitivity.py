"""Area-size sensitivity experiment for ride-pooling optimization.

Addresses Reviewer R2-MC2 (operational realism): the paper uses a 3x3 km
matching area.  This experiment tests how model performance changes as the
geographic area scales up, holding demand density fixed.

Configuration:
  - Area sizes: 3x3 (baseline), 5x5, 7x7, 10x10 km
  - Fixed: N=50 riders, M=35 drivers, K=4 clusters, 10 replications
  - Models: Integrated, GreedyFeasible, Greedy, OnlyHail
  - order_area scales proportionally (5x match_area, matching paper defaults)
  - min/max trip distances scale proportionally with match_area

Reported metrics: fulfillment rate (p), cancellation rate (c),
pooling rate (q), solve time.

Usage::

    cd /mnt/c/Users/21410/workspace/paper9_Ride_Pooling
    python -m experiments.area_sensitivity
"""

from __future__ import annotations

import csv
import json
import logging
import os
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import InstanceConfig, SpeedConfig
from src.instance_generator import generate_static_instance
from src.speed_distribution import SpeedDistribution
from src.dispatch.single_epoch import run_single_epoch
from src.evaluation.metrics import compute_epoch_metrics

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BASE_SEED: int = 42
NUM_REPLICATIONS: int = 10
MIP_GAP: float = 1e-4
TIME_LIMIT: float = 300.0

NUM_RIDERS: int = 50
NUM_DRIVERS: int = 35
CLUSTER_COUNT: int = 4

MODEL_TYPES: list[str] = ["Integrated", "GreedyFeasible", "Greedy", "OnlyHail"]

# Area configurations: (match_side_km, order_side_km, min_trip_km, max_trip_km)
# Baseline: 3km match => 15km order, min_trip=3, max_trip=15
# Scaling factor = match_side / 3.0
AREA_CONFIGS: list[tuple[float, float, float, float]] = [
    (3.0, 15.0, 3.0, 15.0),    # baseline
    (5.0, 25.0, 5.0, 25.0),    # 5x5
    (7.0, 35.0, 7.0, 35.0),    # 7x7
    (10.0, 50.0, 10.0, 50.0),  # 10x10
]

OUTPUT_DIR: str = str(PROJECT_ROOT / "results" / "area_sensitivity")


# ---------------------------------------------------------------------------
# Instance config factory
# ---------------------------------------------------------------------------

def make_instance_config(
    match_side: float,
    order_side: float,
    min_trip_distance: float,
    max_trip_distance: float,
) -> InstanceConfig:
    """Create an InstanceConfig with the given area dimensions.

    All other parameters match the paper defaults (N=50, M=35, K=4).

    Args:
        match_side: Side length of the square matching area (km).
        order_side: Side length of the square order/destination area (km).
        min_trip_distance: Minimum Euclidean trip distance (km).
        max_trip_distance: Maximum Euclidean trip distance (km).

    Returns:
        An InstanceConfig for a static single-epoch instance.
    """
    return InstanceConfig(
        num_riders=NUM_RIDERS,
        num_drivers=NUM_DRIVERS,
        time_horizon=1.0,
        opt_interval=1.0,
        rider_arrival_rate=float(NUM_RIDERS),
        driver_arrival_rate=float(NUM_DRIVERS),
        match_area=(match_side, match_side),
        order_area=(order_side, order_side),
        min_trip_distance=min_trip_distance,
        max_trip_distance=max_trip_distance,
        patience_range=(1.0, 10.0),
        discount_factor=0.85,
        cluster_count=CLUSTER_COUNT,
        driver_distribution="uniform",
        avg_travel_speed=4.13,
        base_fee=14.0,
        time_fee=0.7,
        distance_fee=2.3,
        driver_wait_time=5.0,
    )


# ---------------------------------------------------------------------------
# Single-configuration runner
# ---------------------------------------------------------------------------

@dataclass
class ReplicationResult:
    """Raw results from a single replication."""
    replication: int
    seed: int
    model_type: str
    match_side: float
    order_side: float
    fulfillment_rate: float
    cancellation_rate: float
    pooling_rate: float
    solve_time: float
    total_orders: int
    total_fulfilled: int
    total_cancelled: int
    total_matched: int
    num_pooled_orders: int
    mip_gap: float


def run_single_config(
    match_side: float,
    order_side: float,
    min_trip_distance: float,
    max_trip_distance: float,
    model_type: str,
    num_replications: int,
    base_seed: int,
    speed_config: SpeedConfig,
    speed_dist: SpeedDistribution,
) -> list[ReplicationResult]:
    """Run all replications for a single (area, model) configuration.

    Args:
        match_side: Side length of the matching area (km).
        order_side: Side length of the order area (km).
        min_trip_distance: Minimum trip distance (km).
        max_trip_distance: Maximum trip distance (km).
        model_type: Dispatch model identifier.
        num_replications: Number of independent replications.
        base_seed: Starting seed; replication r uses seed base_seed + r.
        speed_config: SpeedConfig for instance generation.
        speed_dist: SpeedDistribution for the dispatch model.

    Returns:
        List of ReplicationResult, one per replication.
    """
    instance_config = make_instance_config(
        match_side, order_side, min_trip_distance, max_trip_distance,
    )
    results: list[ReplicationResult] = []

    for rep in range(num_replications):
        seed = base_seed + rep
        rng = np.random.default_rng(seed)

        riders, drivers = generate_static_instance(instance_config, speed_config, rng)

        epoch_result = run_single_epoch(
            model_type=model_type,
            riders=riders,
            drivers=drivers,
            cluster_count=CLUSTER_COUNT,
            match_time=0.0,
            speed_dist=speed_dist,
            epoch_index=0,
            mip_gap=MIP_GAP,
            time_limit=TIME_LIMIT,
        )

        metrics = compute_epoch_metrics(
            assignments=epoch_result.assignments,
            riders=riders,
            active_rider_ids=list(riders.keys()),
        )

        results.append(ReplicationResult(
            replication=rep,
            seed=seed,
            model_type=model_type,
            match_side=match_side,
            order_side=order_side,
            fulfillment_rate=metrics.fulfillment_rate,
            cancellation_rate=metrics.cancellation_rate,
            pooling_rate=metrics.pooling_rate,
            solve_time=epoch_result.solve_time,
            total_orders=metrics.total_orders,
            total_fulfilled=metrics.total_fulfilled,
            total_cancelled=metrics.total_cancelled,
            total_matched=metrics.total_matched,
            num_pooled_orders=metrics.num_pooled_orders,
            mip_gap=epoch_result.mip_gap,
        ))

    return results


# ---------------------------------------------------------------------------
# Aggregation helpers
# ---------------------------------------------------------------------------

@dataclass
class AggregatedResult:
    """Mean and std over replications for a single configuration."""
    model_type: str
    match_side: float
    order_side: float
    fulfillment_rate_mean: float
    fulfillment_rate_std: float
    cancellation_rate_mean: float
    cancellation_rate_std: float
    pooling_rate_mean: float
    pooling_rate_std: float
    solve_time_mean: float
    solve_time_std: float


def aggregate_replications(rep_results: list[ReplicationResult]) -> AggregatedResult:
    """Compute mean and standard deviation over replications.

    Args:
        rep_results: List of ReplicationResult from a single configuration.

    Returns:
        AggregatedResult with mean and std for all key metrics.
    """
    fulfillment = np.array([r.fulfillment_rate for r in rep_results])
    cancellation = np.array([r.cancellation_rate for r in rep_results])
    pooling = np.array([r.pooling_rate for r in rep_results])
    solve_time = np.array([r.solve_time for r in rep_results])

    return AggregatedResult(
        model_type=rep_results[0].model_type,
        match_side=rep_results[0].match_side,
        order_side=rep_results[0].order_side,
        fulfillment_rate_mean=float(np.mean(fulfillment)),
        fulfillment_rate_std=float(np.std(fulfillment, ddof=1)),
        cancellation_rate_mean=float(np.mean(cancellation)),
        cancellation_rate_std=float(np.std(cancellation, ddof=1)),
        pooling_rate_mean=float(np.mean(pooling)),
        pooling_rate_std=float(np.std(pooling, ddof=1)),
        solve_time_mean=float(np.mean(solve_time)),
        solve_time_std=float(np.std(solve_time, ddof=1)),
    )


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def save_raw_results(
    results: list[ReplicationResult],
    filepath: str,
) -> None:
    """Save per-replication results to CSV.

    Args:
        results: List of ReplicationResult objects.
        filepath: Output CSV file path.
    """
    if not results:
        return

    fieldnames = [
        "replication", "seed", "model_type", "match_side", "order_side",
        "fulfillment_rate", "cancellation_rate", "pooling_rate", "solve_time",
        "total_orders", "total_fulfilled", "total_cancelled", "total_matched",
        "num_pooled_orders", "mip_gap",
    ]
    with open(filepath, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow({
                "replication": result.replication,
                "seed": result.seed,
                "model_type": result.model_type,
                "match_side": f"{result.match_side:.1f}",
                "order_side": f"{result.order_side:.1f}",
                "fulfillment_rate": f"{result.fulfillment_rate:.4f}",
                "cancellation_rate": f"{result.cancellation_rate:.4f}",
                "pooling_rate": f"{result.pooling_rate:.4f}",
                "solve_time": f"{result.solve_time:.4f}",
                "total_orders": result.total_orders,
                "total_fulfilled": result.total_fulfilled,
                "total_cancelled": result.total_cancelled,
                "total_matched": result.total_matched,
                "num_pooled_orders": result.num_pooled_orders,
                "mip_gap": f"{result.mip_gap:.6f}",
            })


def save_aggregated_results(
    agg_results: list[AggregatedResult],
    filepath: str,
) -> None:
    """Save aggregated (mean +/- std) results to CSV.

    Args:
        agg_results: List of AggregatedResult objects.
        filepath: Output CSV file path.
    """
    fieldnames = [
        "model_type", "match_side", "order_side",
        "fulfillment_rate_mean", "fulfillment_rate_std",
        "cancellation_rate_mean", "cancellation_rate_std",
        "pooling_rate_mean", "pooling_rate_std",
        "solve_time_mean", "solve_time_std",
    ]
    with open(filepath, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for agg in agg_results:
            writer.writerow({
                "model_type": agg.model_type,
                "match_side": f"{agg.match_side:.1f}",
                "order_side": f"{agg.order_side:.1f}",
                "fulfillment_rate_mean": f"{agg.fulfillment_rate_mean:.4f}",
                "fulfillment_rate_std": f"{agg.fulfillment_rate_std:.4f}",
                "cancellation_rate_mean": f"{agg.cancellation_rate_mean:.4f}",
                "cancellation_rate_std": f"{agg.cancellation_rate_std:.4f}",
                "pooling_rate_mean": f"{agg.pooling_rate_mean:.4f}",
                "pooling_rate_std": f"{agg.pooling_rate_std:.4f}",
                "solve_time_mean": f"{agg.solve_time_mean:.4f}",
                "solve_time_std": f"{agg.solve_time_std:.4f}",
            })


def print_summary_table(
    agg_results: list[AggregatedResult],
) -> None:
    """Print a formatted summary table to stdout, grouped by model type.

    Args:
        agg_results: List of AggregatedResult objects.
    """
    # Group by model type
    model_types_seen: list[str] = []
    for agg in agg_results:
        if agg.model_type not in model_types_seen:
            model_types_seen.append(agg.model_type)

    print(f"\n{'=' * 100}")
    print(f"Area Sensitivity Experiment: N={NUM_RIDERS}, M={NUM_DRIVERS}, "
          f"K={CLUSTER_COUNT}, {NUM_REPLICATIONS} replications")
    print(f"{'=' * 100}")

    for model_type in model_types_seen:
        model_results = [a for a in agg_results if a.model_type == model_type]
        print(f"\n--- {model_type} ---")
        header = (
            f"{'Area':>10s}  "
            f"{'p (%)':>12s}  {'c (%)':>12s}  {'q (%)':>12s}  "
            f"{'time (s)':>14s}"
        )
        print(header)
        print("-" * 75)

        for agg in model_results:
            area_label = f"{agg.match_side:.0f}x{agg.match_side:.0f}"
            row = (
                f"{area_label:>10s}  "
                f"{agg.fulfillment_rate_mean * 100:5.1f}+/-{agg.fulfillment_rate_std * 100:4.1f}  "
                f"{agg.cancellation_rate_mean * 100:5.1f}+/-{agg.cancellation_rate_std * 100:4.1f}  "
                f"{agg.pooling_rate_mean * 100:5.1f}+/-{agg.pooling_rate_std * 100:4.1f}  "
                f"{agg.solve_time_mean:6.2f}+/-{agg.solve_time_std:6.2f}"
            )
            print(row)

    print("-" * 75)

    # Cross-model comparison table (pivot: rows = area, columns = model)
    print(f"\n{'=' * 100}")
    print("Cross-Model Comparison: Fulfillment Rate (%)")
    print(f"{'=' * 100}")

    area_sides = sorted(set(a.match_side for a in agg_results))
    header_parts = [f"{'Area':>10s}"]
    for mt in model_types_seen:
        header_parts.append(f"{mt:>18s}")
    print("  ".join(header_parts))
    print("-" * (12 + 20 * len(model_types_seen)))

    for side in area_sides:
        area_label = f"{side:.0f}x{side:.0f}"
        row_parts = [f"{area_label:>10s}"]
        for mt in model_types_seen:
            match = [a for a in agg_results
                     if a.model_type == mt and a.match_side == side]
            if match:
                val = match[0].fulfillment_rate_mean * 100
                std = match[0].fulfillment_rate_std * 100
                row_parts.append(f"{val:5.1f}+/-{std:4.1f}")
            else:
                row_parts.append(f"{'N/A':>18s}")
        print("  ".join(row_parts))

    print(f"\n{'=' * 100}")
    print("Cross-Model Comparison: Cancellation Rate (%)")
    print(f"{'=' * 100}")
    print("  ".join(header_parts))
    print("-" * (12 + 20 * len(model_types_seen)))

    for side in area_sides:
        area_label = f"{side:.0f}x{side:.0f}"
        row_parts = [f"{area_label:>10s}"]
        for mt in model_types_seen:
            match = [a for a in agg_results
                     if a.model_type == mt and a.match_side == side]
            if match:
                val = match[0].cancellation_rate_mean * 100
                std = match[0].cancellation_rate_std * 100
                row_parts.append(f"{val:5.1f}+/-{std:4.1f}")
            else:
                row_parts.append(f"{'N/A':>18s}")
        print("  ".join(row_parts))

    print("-" * (12 + 20 * len(model_types_seen)))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the full area sensitivity experiment."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Log environment
    env_info = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "base_seed": BASE_SEED,
        "num_replications": NUM_REPLICATIONS,
        "num_riders": NUM_RIDERS,
        "num_drivers": NUM_DRIVERS,
        "cluster_count": CLUSTER_COUNT,
        "model_types": MODEL_TYPES,
        "area_configs": [
            {"match_side": a[0], "order_side": a[1],
             "min_trip": a[2], "max_trip": a[3]}
            for a in AREA_CONFIGS
        ],
        "mip_gap": MIP_GAP,
        "time_limit": TIME_LIMIT,
    }
    try:
        import gurobipy as gp
        env_info["gurobi_version"] = str(gp.gurobi.version())
    except Exception:
        env_info["gurobi_version"] = "unavailable"

    env_path = os.path.join(OUTPUT_DIR, "environment.json")
    with open(env_path, "w") as fh:
        json.dump(env_info, fh, indent=2, default=str)
    logger.info("Environment info saved to %s", env_path)

    # Initialize speed config and distribution
    speed_config = SpeedConfig.default_10pt()
    speed_dist = SpeedDistribution.default_10pt()

    # ==================================================================
    # Run all (area, model) combinations
    # ==================================================================
    all_raw: list[ReplicationResult] = []
    all_agg: list[AggregatedResult] = []

    total_configs = len(AREA_CONFIGS) * len(MODEL_TYPES)
    config_idx = 0

    for match_side, order_side, min_trip, max_trip in AREA_CONFIGS:
        for model_type in MODEL_TYPES:
            config_idx += 1
            logger.info(
                "[%d/%d] Area=%dx%d, Model=%s",
                config_idx, total_configs,
                int(match_side), int(match_side), model_type,
            )

            rep_results = run_single_config(
                match_side=match_side,
                order_side=order_side,
                min_trip_distance=min_trip,
                max_trip_distance=max_trip,
                model_type=model_type,
                num_replications=NUM_REPLICATIONS,
                base_seed=BASE_SEED,
                speed_config=speed_config,
                speed_dist=speed_dist,
            )
            all_raw.extend(rep_results)
            all_agg.append(aggregate_replications(rep_results))

            # Log progress
            agg = all_agg[-1]
            logger.info(
                "  => p=%.1f%%, c=%.1f%%, q=%.1f%%, t=%.2fs",
                agg.fulfillment_rate_mean * 100,
                agg.cancellation_rate_mean * 100,
                agg.pooling_rate_mean * 100,
                agg.solve_time_mean,
            )

    # ==================================================================
    # Save results
    # ==================================================================
    save_raw_results(all_raw, os.path.join(OUTPUT_DIR, "raw_results.csv"))
    save_aggregated_results(all_agg, os.path.join(OUTPUT_DIR, "aggregated_results.csv"))

    # Print summary
    print_summary_table(all_agg)

    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
