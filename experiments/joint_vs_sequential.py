"""Experiment: Joint vs Sequential (Integrated) dispatch comparison.

Runs both the sequential two-stage Integrated model and the joint Stage 1+2
model on the same small instances (N=30, M=20, K=4) across 30 replications
to measure the "price of myopia" -- how much performance is lost by
optimizing stages sequentially rather than jointly.

Output:
    - Per-replication metrics for both models
    - Summary statistics (mean, std, min, max)
    - Price of myopia = (Joint_metric - Integrated_metric) / Joint_metric

Usage:
    python experiments/joint_vs_sequential.py [--replications 30] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import InstanceConfig, SpeedConfig, default_instance_config
from src.data_types import MetricsResult, ServiceType
from src.instance_generator import generate_static_instance
from src.speed_distribution import SpeedDistribution
from src.dispatch.single_epoch import run_single_epoch
from src.evaluation.metrics import compute_epoch_metrics

logger = logging.getLogger(__name__)


def setup_logging(level: int = logging.INFO) -> None:
    """Configure logging for the experiment."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def compute_metrics_from_epoch(
    epoch_result,
    riders: dict,
) -> dict:
    """Compute metrics from a single epoch result.

    Args:
        epoch_result: EpochResult from dispatch.
        riders: All riders in the instance.

    Returns:
        Dictionary with key metrics.
    """
    assignments = epoch_result.assignments
    active_rider_ids = sorted(riders.keys())
    metrics = compute_epoch_metrics(assignments, riders, active_rider_ids)

    return {
        "total_orders": metrics.total_orders,
        "total_matched": metrics.total_matched,
        "total_fulfilled": metrics.total_fulfilled,
        "total_cancelled": metrics.total_cancelled,
        "total_unmatched": metrics.total_unmatched,
        "fulfillment_rate": metrics.fulfillment_rate,
        "cancellation_rate": metrics.cancellation_rate,
        "revenue_rate": metrics.revenue_rate,
        "num_pooled_orders": metrics.num_pooled_orders,
        "pooling_rate": metrics.pooling_rate,
        "solve_time": epoch_result.solve_time,
        "mip_gap": epoch_result.mip_gap,
    }


def run_experiment(
    num_replications: int = 30,
    base_seed: int = 42,
    num_riders: int = 30,
    num_drivers: int = 20,
    cluster_count: int = 4,
    time_limit: float = 300.0,
    mip_gap: float = 1e-4,
) -> dict:
    """Run joint vs sequential experiment.

    Args:
        num_replications: Number of independent replications.
        base_seed: Starting random seed.
        num_riders: Number of riders per instance.
        num_drivers: Number of drivers per instance.
        cluster_count: Number of spatial clusters.
        time_limit: Solver time limit per MIP (seconds).
        mip_gap: MIP optimality gap tolerance.

    Returns:
        Dictionary containing per-replication results and summary statistics.
    """
    instance_config = InstanceConfig(
        num_riders=num_riders,
        num_drivers=num_drivers,
        time_horizon=30.1,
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
    )

    speed_config = SpeedConfig.default_10pt()
    speed_dist = SpeedDistribution(
        speed_levels=speed_config.speed_levels,
        cdf_values=speed_config.cdf_values,
    )

    model_types = ["Integrated", "Joint"]

    # Storage for per-replication results
    results: dict[str, list[dict]] = {mt: [] for mt in model_types}
    failed_reps: list[int] = []

    logger.info(
        "Starting experiment: N=%d, M=%d, K=%d, replications=%d, seed=%d",
        num_riders, num_drivers, cluster_count, num_replications, base_seed,
    )

    for rep in range(num_replications):
        seed = base_seed + rep
        rng = np.random.default_rng(seed)

        # Generate the same instance for both models
        riders, drivers = generate_static_instance(instance_config, speed_config, rng)

        logger.info("--- Replication %d/%d (seed=%d) ---", rep + 1, num_replications, seed)

        for model_type in model_types:
            try:
                epoch_result = run_single_epoch(
                    model_type=model_type,
                    riders=riders,
                    drivers=drivers,
                    cluster_count=cluster_count,
                    match_time=0.0,
                    speed_dist=speed_dist,
                    epoch_index=0,
                    mip_gap=mip_gap,
                    time_limit=time_limit,
                )

                metrics = compute_metrics_from_epoch(epoch_result, riders)
                metrics["seed"] = seed
                metrics["replication"] = rep
                results[model_type].append(metrics)

                logger.info(
                    "  %s: fulfilled=%d/%d (%.1f%%), cancelled=%d (%.1f%%), "
                    "pooled=%d, solve_time=%.3fs",
                    model_type,
                    metrics["total_fulfilled"],
                    metrics["total_orders"],
                    metrics["fulfillment_rate"] * 100,
                    metrics["total_cancelled"],
                    metrics["cancellation_rate"] * 100,
                    metrics["num_pooled_orders"],
                    metrics["solve_time"],
                )

            except Exception as exc:
                logger.error(
                    "  %s FAILED on rep %d (seed=%d): %s",
                    model_type, rep, seed, exc,
                )
                if rep not in failed_reps:
                    failed_reps.append(rep)

    # --- Summary statistics ---
    summary = {}
    for model_type in model_types:
        reps = results[model_type]
        if not reps:
            continue

        n = len(reps)
        ff = [r["fulfillment_rate"] for r in reps]
        cc = [r["cancellation_rate"] for r in reps]
        pp = [r["pooling_rate"] for r in reps]
        rr = [r["revenue_rate"] for r in reps]
        st = [r["solve_time"] for r in reps]
        matched = [r["total_matched"] for r in reps]
        fulfilled = [r["total_fulfilled"] for r in reps]
        cancelled = [r["total_cancelled"] for r in reps]
        pooled = [r["num_pooled_orders"] for r in reps]

        summary[model_type] = {
            "n_replications": n,
            "fulfillment_rate_mean": float(np.mean(ff)),
            "fulfillment_rate_std": float(np.std(ff)),
            "cancellation_rate_mean": float(np.mean(cc)),
            "cancellation_rate_std": float(np.std(cc)),
            "pooling_rate_mean": float(np.mean(pp)),
            "pooling_rate_std": float(np.std(pp)),
            "revenue_rate_mean": float(np.mean(rr)),
            "revenue_rate_std": float(np.std(rr)),
            "solve_time_mean": float(np.mean(st)),
            "solve_time_std": float(np.std(st)),
            "solve_time_max": float(np.max(st)),
            "avg_matched": float(np.mean(matched)),
            "avg_fulfilled": float(np.mean(fulfilled)),
            "avg_cancelled": float(np.mean(cancelled)),
            "avg_pooled": float(np.mean(pooled)),
        }

    # --- Price of myopia ---
    price_of_myopia = {}
    if "Integrated" in summary and "Joint" in summary:
        s_int = summary["Integrated"]
        s_jnt = summary["Joint"]

        for metric_key in ["fulfillment_rate_mean", "revenue_rate_mean"]:
            joint_val = s_jnt[metric_key]
            int_val = s_int[metric_key]
            if joint_val > 0:
                pom = (joint_val - int_val) / joint_val
            else:
                pom = 0.0
            price_of_myopia[metric_key] = {
                "joint": joint_val,
                "integrated": int_val,
                "price_of_myopia": pom,
                "price_of_myopia_pct": pom * 100,
            }

        # Also compute absolute differences
        price_of_myopia["fulfillment_diff_pp"] = (
            s_jnt["fulfillment_rate_mean"] - s_int["fulfillment_rate_mean"]
        ) * 100  # percentage points
        price_of_myopia["cancellation_diff_pp"] = (
            s_int["cancellation_rate_mean"] - s_jnt["cancellation_rate_mean"]
        ) * 100
        price_of_myopia["solve_time_ratio"] = (
            s_jnt["solve_time_mean"] / s_int["solve_time_mean"]
            if s_int["solve_time_mean"] > 0 else float("inf")
        )

    return {
        "config": {
            "num_riders": num_riders,
            "num_drivers": num_drivers,
            "cluster_count": cluster_count,
            "num_replications": num_replications,
            "base_seed": base_seed,
            "time_limit": time_limit,
            "mip_gap": mip_gap,
        },
        "per_replication": results,
        "summary": summary,
        "price_of_myopia": price_of_myopia,
        "failed_replications": failed_reps,
    }


def print_results(results: dict) -> None:
    """Print formatted results to stdout."""
    print("\n" + "=" * 72)
    print("JOINT vs SEQUENTIAL (INTEGRATED) COMPARISON")
    print("=" * 72)

    config = results["config"]
    print(f"\nInstance: N={config['num_riders']}, M={config['num_drivers']}, "
          f"K={config['cluster_count']}")
    print(f"Replications: {config['num_replications']}, "
          f"Base seed: {config['base_seed']}")

    print("\n" + "-" * 72)
    print(f"{'Metric':<30} {'Integrated':>18} {'Joint':>18}")
    print("-" * 72)

    summary = results["summary"]
    if "Integrated" in summary and "Joint" in summary:
        s_int = summary["Integrated"]
        s_jnt = summary["Joint"]

        rows = [
            ("Fulfillment rate (%)",
             f"{s_int['fulfillment_rate_mean']*100:.1f} +/- {s_int['fulfillment_rate_std']*100:.1f}",
             f"{s_jnt['fulfillment_rate_mean']*100:.1f} +/- {s_jnt['fulfillment_rate_std']*100:.1f}"),
            ("Cancellation rate (%)",
             f"{s_int['cancellation_rate_mean']*100:.1f} +/- {s_int['cancellation_rate_std']*100:.1f}",
             f"{s_jnt['cancellation_rate_mean']*100:.1f} +/- {s_jnt['cancellation_rate_std']*100:.1f}"),
            ("Revenue rate (%)",
             f"{s_int['revenue_rate_mean']*100:.1f} +/- {s_int['revenue_rate_std']*100:.1f}",
             f"{s_jnt['revenue_rate_mean']*100:.1f} +/- {s_jnt['revenue_rate_std']*100:.1f}"),
            ("Pooling rate (%)",
             f"{s_int['pooling_rate_mean']*100:.1f} +/- {s_int['pooling_rate_std']*100:.1f}",
             f"{s_jnt['pooling_rate_mean']*100:.1f} +/- {s_jnt['pooling_rate_std']*100:.1f}"),
            ("Avg matched",
             f"{s_int['avg_matched']:.1f}",
             f"{s_jnt['avg_matched']:.1f}"),
            ("Avg fulfilled",
             f"{s_int['avg_fulfilled']:.1f}",
             f"{s_jnt['avg_fulfilled']:.1f}"),
            ("Avg cancelled",
             f"{s_int['avg_cancelled']:.1f}",
             f"{s_jnt['avg_cancelled']:.1f}"),
            ("Avg pooled",
             f"{s_int['avg_pooled']:.1f}",
             f"{s_jnt['avg_pooled']:.1f}"),
            ("Solve time (s)",
             f"{s_int['solve_time_mean']:.3f} +/- {s_int['solve_time_std']:.3f}",
             f"{s_jnt['solve_time_mean']:.3f} +/- {s_jnt['solve_time_std']:.3f}"),
            ("Max solve time (s)",
             f"{s_int['solve_time_max']:.3f}",
             f"{s_jnt['solve_time_max']:.3f}"),
        ]

        for label, val_int, val_jnt in rows:
            print(f"{label:<30} {val_int:>18} {val_jnt:>18}")

    print("\n" + "-" * 72)
    print("PRICE OF MYOPIA")
    print("-" * 72)

    pom = results.get("price_of_myopia", {})
    if "fulfillment_rate_mean" in pom:
        ff = pom["fulfillment_rate_mean"]
        print(f"  Fulfillment: Joint={ff['joint']*100:.1f}%, "
              f"Integrated={ff['integrated']*100:.1f}%, "
              f"PoM={ff['price_of_myopia_pct']:.2f}%")

    if "revenue_rate_mean" in pom:
        rr = pom["revenue_rate_mean"]
        print(f"  Revenue:     Joint={rr['joint']*100:.1f}%, "
              f"Integrated={rr['integrated']*100:.1f}%, "
              f"PoM={rr['price_of_myopia_pct']:.2f}%")

    if "fulfillment_diff_pp" in pom:
        print(f"  Fulfillment gap: {pom['fulfillment_diff_pp']:.2f} pp")

    if "cancellation_diff_pp" in pom:
        print(f"  Cancellation gap: {pom['cancellation_diff_pp']:.2f} pp "
              "(positive = Integrated has higher cancellation)")

    if "solve_time_ratio" in pom:
        print(f"  Solve time ratio (Joint/Integrated): {pom['solve_time_ratio']:.1f}x")

    if results["failed_replications"]:
        print(f"\n  WARNING: {len(results['failed_replications'])} failed replications: "
              f"{results['failed_replications']}")

    print("=" * 72)


def main() -> None:
    """Parse arguments and run the experiment."""
    parser = argparse.ArgumentParser(
        description="Joint vs Sequential dispatch comparison experiment",
    )
    parser.add_argument(
        "--replications", type=int, default=30,
        help="Number of replications (default: 30)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Base random seed (default: 42)",
    )
    parser.add_argument(
        "--num-riders", type=int, default=30,
        help="Number of riders per instance (default: 30)",
    )
    parser.add_argument(
        "--num-drivers", type=int, default=20,
        help="Number of drivers per instance (default: 20)",
    )
    parser.add_argument(
        "--clusters", type=int, default=4,
        help="Number of clusters (default: 4)",
    )
    parser.add_argument(
        "--time-limit", type=float, default=300.0,
        help="Solver time limit per MIP in seconds (default: 300)",
    )
    parser.add_argument(
        "--output-dir", type=str,
        default=str(PROJECT_ROOT / "results" / "joint_vs_sequential"),
        help="Output directory for results",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable debug logging",
    )
    args = parser.parse_args()

    setup_logging(logging.DEBUG if args.verbose else logging.INFO)

    # Run experiment
    t_start = time.perf_counter()
    results = run_experiment(
        num_replications=args.replications,
        base_seed=args.seed,
        num_riders=args.num_riders,
        num_drivers=args.num_drivers,
        cluster_count=args.clusters,
        time_limit=args.time_limit,
    )
    t_total = time.perf_counter() - t_start

    results["total_experiment_time_s"] = t_total

    # Print results
    print_results(results)
    print(f"\nTotal experiment time: {t_total:.1f}s")

    # Save results to JSON
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"joint_vs_sequential_N{args.num_riders}_M{args.num_drivers}_K{args.clusters}_R{args.replications}.json"

    with open(output_file, "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"Results saved to: {output_file}")


if __name__ == "__main__":
    main()
