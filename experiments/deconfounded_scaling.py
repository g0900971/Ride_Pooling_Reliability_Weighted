"""Deconfounded scaling experiment for ride-pooling optimization.

Addresses Reviewer R3-MC6: the original scalability study (Table 5) varies N,
K, and M simultaneously, confounding their effects.  This experiment isolates:

  Panel A -- Effect of N:  Fix K=4, M/N=0.7, vary N in {30, 50, 100, 150, 200}.
  Panel B -- Effect of K:  Fix N=100, M=70, vary K in {2, 4, 6, 8, 10}.

Each configuration uses 10 replications with static instances (all arrivals at
time 0), Model_Integrated only.  We report fulfillment rate (p), cancellation
rate (c), pooling rate (q), and solve time, then compute the scaling exponent
alpha from log-log regression of solve_time vs N.

Usage::

    cd /mnt/c/Users/21410/workspace/paper9_Ride_Pooling
    python -m experiments.deconfounded_scaling
"""

from __future__ import annotations

import csv
import json
import logging
import math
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
MODEL_TYPE: str = "Integrated"
MIP_GAP: float = 1e-4
TIME_LIMIT: float = 300.0

OUTPUT_DIR: str = str(PROJECT_ROOT / "results" / "deconfounded_scaling")

# Panel A: vary N, fix K=4, M/N=0.7
PANEL_A_N_VALUES: list[int] = [30, 50, 100, 150, 200]
PANEL_A_K: int = 4
PANEL_A_MN_RATIO: float = 0.7

# Panel B: vary K, fix N=100, M=70
PANEL_B_K_VALUES: list[int] = [2, 4, 6, 8, 10]
PANEL_B_N: int = 100
PANEL_B_M: int = 70


# ---------------------------------------------------------------------------
# Instance config factory
# ---------------------------------------------------------------------------

def make_instance_config(
    num_riders: int,
    num_drivers: int,
    cluster_count: int,
) -> InstanceConfig:
    """Create an InstanceConfig with the given N, M, K and standard defaults.

    All other parameters match the paper defaults (Table 3 / static variant).

    Args:
        num_riders: Number of riders |I|.
        num_drivers: Number of drivers |J|.
        cluster_count: Number of spatial clusters for order batching.

    Returns:
        An InstanceConfig for a static single-epoch instance.
    """
    return InstanceConfig(
        num_riders=num_riders,
        num_drivers=num_drivers,
        time_horizon=1.0,
        opt_interval=1.0,
        rider_arrival_rate=float(num_riders),
        driver_arrival_rate=float(num_drivers),
        match_area=(3.0, 3.0),
        order_area=(15.0, 15.0),
        min_trip_distance=3.0,
        max_trip_distance=15.0,
        patience_range=(1.0, 10.0),
        discount_factor=0.85,
        cluster_count=cluster_count,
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
    num_riders: int
    num_drivers: int
    cluster_count: int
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
    num_riders: int,
    num_drivers: int,
    cluster_count: int,
    num_replications: int,
    base_seed: int,
    speed_config: SpeedConfig,
    speed_dist: SpeedDistribution,
) -> list[ReplicationResult]:
    """Run all replications for a single (N, M, K) configuration.

    Args:
        num_riders: Number of riders.
        num_drivers: Number of drivers.
        cluster_count: Number of clusters.
        num_replications: Number of independent replications.
        base_seed: Starting seed; replication r uses seed base_seed + r.
        speed_config: SpeedConfig for instance generation.
        speed_dist: SpeedDistribution for the dispatch model.

    Returns:
        List of ReplicationResult, one per replication.
    """
    instance_config = make_instance_config(num_riders, num_drivers, cluster_count)
    results: list[ReplicationResult] = []

    for rep in range(num_replications):
        seed = base_seed + rep
        rng = np.random.default_rng(seed)

        riders, drivers = generate_static_instance(instance_config, speed_config, rng)

        epoch_result = run_single_epoch(
            model_type=MODEL_TYPE,
            riders=riders,
            drivers=drivers,
            cluster_count=cluster_count,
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
            num_riders=num_riders,
            num_drivers=num_drivers,
            cluster_count=cluster_count,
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
    num_riders: int
    num_drivers: int
    cluster_count: int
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
        num_riders=rep_results[0].num_riders,
        num_drivers=rep_results[0].num_drivers,
        cluster_count=rep_results[0].cluster_count,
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
# Scaling exponent computation
# ---------------------------------------------------------------------------

def compute_scaling_exponent(
    n_values: list[int],
    solve_times: list[float],
) -> tuple[float, float, float]:
    """Compute scaling exponent via log-log OLS regression.

    Fits  log(solve_time) = alpha * log(N) + beta  by ordinary least squares.

    Args:
        n_values: List of problem sizes N.
        solve_times: Corresponding mean solve times.

    Returns:
        Tuple (alpha, beta, r_squared) where alpha is the scaling exponent,
        beta is the intercept, and r_squared is the coefficient of determination.
    """
    log_n = np.log(np.array(n_values, dtype=np.float64))
    log_t = np.log(np.array(solve_times, dtype=np.float64))

    # OLS: log_t = alpha * log_n + beta
    n_obs = len(log_n)
    mean_x = np.mean(log_n)
    mean_y = np.mean(log_t)

    ss_xy = np.sum((log_n - mean_x) * (log_t - mean_y))
    ss_xx = np.sum((log_n - mean_x) ** 2)
    ss_yy = np.sum((log_t - mean_y) ** 2)

    alpha = float(ss_xy / ss_xx) if ss_xx > 0 else 0.0
    beta = float(mean_y - alpha * mean_x)

    r_squared = float((ss_xy ** 2) / (ss_xx * ss_yy)) if ss_yy > 0 else 0.0

    return alpha, beta, r_squared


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
        "replication", "seed", "num_riders", "num_drivers", "cluster_count",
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
                "num_riders": result.num_riders,
                "num_drivers": result.num_drivers,
                "cluster_count": result.cluster_count,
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
    panel_name: str,
    agg_results: list[AggregatedResult],
    filepath: str,
) -> None:
    """Save aggregated (mean +/- std) results to CSV.

    Args:
        panel_name: Panel identifier (e.g., "A" or "B").
        agg_results: List of AggregatedResult objects.
        filepath: Output CSV file path.
    """
    fieldnames = [
        "panel", "num_riders", "num_drivers", "cluster_count",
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
                "panel": panel_name,
                "num_riders": agg.num_riders,
                "num_drivers": agg.num_drivers,
                "cluster_count": agg.cluster_count,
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
    panel_name: str,
    varying_param: str,
    agg_results: list[AggregatedResult],
) -> None:
    """Print a formatted summary table to stdout.

    Args:
        panel_name: Panel identifier for the header.
        varying_param: Name of the parameter being varied (e.g., "N" or "K").
        agg_results: List of AggregatedResult objects, one per configuration.
    """
    print(f"\n{'=' * 90}")
    print(f"Panel {panel_name}: Effect of {varying_param} (Model_Integrated, {NUM_REPLICATIONS} replications)")
    print(f"{'=' * 90}")

    header = (
        f"{'N':>5s}  {'M':>5s}  {'K':>3s}  "
        f"{'p (%)':>10s}  {'c (%)':>10s}  {'q (%)':>10s}  "
        f"{'time (s)':>12s}"
    )
    print(header)
    print("-" * 90)

    for agg in agg_results:
        row = (
            f"{agg.num_riders:5d}  {agg.num_drivers:5d}  {agg.cluster_count:3d}  "
            f"{agg.fulfillment_rate_mean * 100:5.1f}+/-{agg.fulfillment_rate_std * 100:4.1f}  "
            f"{agg.cancellation_rate_mean * 100:5.1f}+/-{agg.cancellation_rate_std * 100:4.1f}  "
            f"{agg.pooling_rate_mean * 100:5.1f}+/-{agg.pooling_rate_std * 100:4.1f}  "
            f"{agg.solve_time_mean:6.2f}+/-{agg.solve_time_std:5.2f}"
        )
        print(row)

    print("-" * 90)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the full deconfounded scaling experiment."""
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
        "model_type": MODEL_TYPE,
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
    # Panel A: Vary N, fix K=4, M/N=0.7
    # ==================================================================
    logger.info("=" * 60)
    logger.info("Panel A: Vary N, fix K=%d, M/N=%.1f", PANEL_A_K, PANEL_A_MN_RATIO)
    logger.info("=" * 60)

    all_panel_a_raw: list[ReplicationResult] = []
    panel_a_agg: list[AggregatedResult] = []

    for n_val in PANEL_A_N_VALUES:
        m_val = int(round(n_val * PANEL_A_MN_RATIO))
        logger.info("  N=%d, M=%d, K=%d", n_val, m_val, PANEL_A_K)

        rep_results = run_single_config(
            num_riders=n_val,
            num_drivers=m_val,
            cluster_count=PANEL_A_K,
            num_replications=NUM_REPLICATIONS,
            base_seed=BASE_SEED,
            speed_config=speed_config,
            speed_dist=speed_dist,
        )
        all_panel_a_raw.extend(rep_results)
        panel_a_agg.append(aggregate_replications(rep_results))

    # Save Panel A results
    save_raw_results(all_panel_a_raw, os.path.join(OUTPUT_DIR, "panel_a_raw.csv"))
    save_aggregated_results("A", panel_a_agg, os.path.join(OUTPUT_DIR, "panel_a_aggregated.csv"))

    # Print Panel A summary
    print_summary_table("A", "N (fix K=4, M/N=0.7)", panel_a_agg)

    # Compute scaling exponent
    n_values_for_regression = [agg.num_riders for agg in panel_a_agg]
    solve_times_for_regression = [agg.solve_time_mean for agg in panel_a_agg]

    # Filter out zero or negative solve times (shouldn't happen, but guard)
    valid_pairs = [
        (n, t) for n, t in zip(n_values_for_regression, solve_times_for_regression)
        if t > 0
    ]
    if len(valid_pairs) >= 2:
        valid_n, valid_t = zip(*valid_pairs)
        alpha, beta, r_squared = compute_scaling_exponent(list(valid_n), list(valid_t))
        print(f"\nScaling exponent (log-log OLS):  alpha = {alpha:.3f}")
        print(f"  Intercept (log scale):         beta  = {beta:.3f}")
        print(f"  R-squared:                     R2    = {r_squared:.4f}")
        print(f"  Interpretation: solve_time ~ O(N^{alpha:.2f})")

        scaling_info = {
            "alpha": alpha,
            "beta": beta,
            "r_squared": r_squared,
            "n_values": list(valid_n),
            "solve_times": list(valid_t),
        }
        scaling_path = os.path.join(OUTPUT_DIR, "scaling_exponent.json")
        with open(scaling_path, "w") as fh:
            json.dump(scaling_info, fh, indent=2)
        logger.info("Scaling exponent saved to %s", scaling_path)
    else:
        print("\nWARNING: Insufficient valid data points to compute scaling exponent.")
        alpha = float("nan")

    # ==================================================================
    # Panel B: Vary K, fix N=100, M=70
    # ==================================================================
    logger.info("=" * 60)
    logger.info("Panel B: Vary K, fix N=%d, M=%d", PANEL_B_N, PANEL_B_M)
    logger.info("=" * 60)

    all_panel_b_raw: list[ReplicationResult] = []
    panel_b_agg: list[AggregatedResult] = []

    for k_val in PANEL_B_K_VALUES:
        logger.info("  N=%d, M=%d, K=%d", PANEL_B_N, PANEL_B_M, k_val)

        rep_results = run_single_config(
            num_riders=PANEL_B_N,
            num_drivers=PANEL_B_M,
            cluster_count=k_val,
            num_replications=NUM_REPLICATIONS,
            base_seed=BASE_SEED,
            speed_config=speed_config,
            speed_dist=speed_dist,
        )
        all_panel_b_raw.extend(rep_results)
        panel_b_agg.append(aggregate_replications(rep_results))

    # Save Panel B results
    save_raw_results(all_panel_b_raw, os.path.join(OUTPUT_DIR, "panel_b_raw.csv"))
    save_aggregated_results("B", panel_b_agg, os.path.join(OUTPUT_DIR, "panel_b_aggregated.csv"))

    # Print Panel B summary
    print_summary_table("B", "K (fix N=100, M=70)", panel_b_agg)

    # ==================================================================
    # Final summary
    # ==================================================================
    print(f"\n{'=' * 90}")
    print("Results saved to:", OUTPUT_DIR)
    print(f"{'=' * 90}")


if __name__ == "__main__":
    main()
