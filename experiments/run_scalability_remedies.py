"""Scalability remedies experiment for N=500 (Experiment 5).

Tests two remedies to reduce solve time below the 60s real-time target:
  (i)  Increase K (clusters) beyond 12: K=16, K=20
  (ii) Impose solver time limit of 60s (instead of 300s)

The baseline is N=500, M=350, K=12, time_limit=300s (paper Table 6: ~188.6s).
All configurations use the Integrated model with static single-epoch setup.

Usage:
    # Full run (10 replications, seeds 42-51)
    python experiments/run_scalability_remedies.py

    # Quick smoke test (2 reps)
    python experiments/run_scalability_remedies.py --quick

    # Custom replications
    python experiments/run_scalability_remedies.py --num-reps 5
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
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ExperimentConfig, InstanceConfig, SpeedConfig
from src.data_types import MetricsResult
from src.instance_generator import generate_static_instance
from src.speed_distribution import SpeedDistribution
from src.dispatch.single_epoch import run_single_epoch
from src.evaluation.metrics import compute_epoch_metrics

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration definitions
# ---------------------------------------------------------------------------

REMEDY_CONFIGS = [
    # (label, N, M, K, time_limit) -- each tested with num_reps replications
    ("baseline_K12_TL300", 500, 350, 12, 300.0),
    ("remedy_i_K16_TL300", 500, 350, 16, 300.0),
    ("remedy_i_K20_TL300", 500, 350, 20, 300.0),
    ("remedy_ii_K12_TL60", 500, 350, 12, 60.0),
    ("both_K16_TL60",      500, 350, 16, 60.0),
]


def _make_instance(
    num_riders: int,
    num_drivers: int,
    cluster_count: int,
) -> InstanceConfig:
    """Build a static single-epoch instance matching the scalability study.

    All parameters match the paper's scalability study (Table 6) except for
    cluster_count which varies across remedy configurations.

    Args:
        num_riders: Number of riders |I|.
        num_drivers: Number of drivers |J|.
        cluster_count: Number of spatial clusters K.

    Returns:
        An InstanceConfig with paper-standard parameters.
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
# Experiment runner
# ---------------------------------------------------------------------------

def run_scalability_remedies(
    num_reps: int,
    base_seed: int,
    output_dir: str,
) -> str:
    """Run all scalability remedy configurations.

    For each configuration, runs num_reps replications of the Integrated model
    on static N=500 instances with varying K and time_limit settings.

    Args:
        num_reps: Number of replications per configuration.
        base_seed: Starting seed; replication r uses seed base_seed + r.
        output_dir: Directory for raw result CSV.

    Returns:
        Path to the saved CSV file.
    """
    speed_config = SpeedConfig.default_10pt()
    speed_dist = SpeedDistribution(
        speed_levels=speed_config.speed_levels,
        cdf_values=speed_config.cdf_values,
    )

    all_results: list[dict] = []
    total_combos = len(REMEDY_CONFIGS) * num_reps
    combo_count = 0

    for config_label, num_riders, num_drivers, cluster_count, solver_time_limit in REMEDY_CONFIGS:
        instance_config = _make_instance(num_riders, num_drivers, cluster_count)

        logger.info("")
        logger.info("=" * 60)
        logger.info(
            "CONFIG: %s (N=%d, M=%d, K=%d, TL=%.0fs) -- %d reps",
            config_label, num_riders, num_drivers, cluster_count,
            solver_time_limit, num_reps,
        )
        logger.info("=" * 60)

        config_start = time.time()

        for rep in range(num_reps):
            seed = base_seed + rep
            rng = np.random.default_rng(seed)
            combo_count += 1

            logger.info(
                "[%d/%d] %s, rep=%d/%d, seed=%d",
                combo_count, total_combos, config_label,
                rep + 1, num_reps, seed,
            )

            # Generate instance (same seed -> same instance across configs)
            riders, drivers = generate_static_instance(
                instance_config, speed_config, rng,
            )

            # Run Integrated model
            rep_start = time.time()
            epoch_result = run_single_epoch(
                model_type="Integrated",
                riders=riders,
                drivers=drivers,
                cluster_count=instance_config.cluster_count,
                match_time=0.0,
                speed_dist=speed_dist,
                epoch_index=0,
                mip_gap=1e-4,
                time_limit=solver_time_limit,
                rng=np.random.default_rng(seed + 10000),
            )
            rep_elapsed = time.time() - rep_start

            # Compute metrics
            metrics = compute_epoch_metrics(
                assignments=epoch_result.assignments,
                riders=riders,
                active_rider_ids=list(riders.keys()),
            )

            row = {
                "study": "exp5_scalability_remedies",
                "config_label": config_label,
                "num_riders": num_riders,
                "num_drivers": num_drivers,
                "cluster_count": cluster_count,
                "solver_time_limit": solver_time_limit,
                "replication": rep,
                "seed": seed,
                "model_type": "Integrated",
                "solve_time": epoch_result.solve_time,
                "mip_gap": epoch_result.mip_gap,
                "wall_time": rep_elapsed,
            }
            for field_name in [
                "total_orders", "total_matched", "total_fulfilled",
                "total_cancelled", "total_unmatched",
                "fulfillment_rate", "cancellation_rate", "revenue_rate",
                "avg_pickup_distance", "avg_pickup_time",
                "avg_trip_distance", "avg_detour_distance", "avg_detour_time",
                "num_pooled_orders", "pooling_rate",
            ]:
                row[field_name] = getattr(metrics, field_name, 0.0)

            all_results.append(row)

            logger.info(
                "  -> solve=%.2fs, fulfill=%.1f%%, cancel=%.1f%%, pool=%.1f%%, gap=%.4f",
                epoch_result.solve_time,
                metrics.fulfillment_rate * 100,
                metrics.cancellation_rate * 100,
                metrics.pooling_rate * 100,
                epoch_result.mip_gap,
            )

        config_elapsed = time.time() - config_start
        logger.info(
            "Config %s done in %.1f sec (%.1f min)",
            config_label, config_elapsed, config_elapsed / 60.0,
        )

    # Save results
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, "exp5_scalability_remedies_results.csv")

    if all_results:
        fieldnames = list(all_results[0].keys())
        with open(filepath, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)

    logger.info("")
    logger.info("Saved %d rows to %s", len(all_results), filepath)
    return filepath


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def print_summary_table(csv_path: str) -> None:
    """Read results CSV and print a formatted summary table.

    Groups by config_label and computes mean/std for key metrics across
    replications.

    Args:
        csv_path: Path to the results CSV file.
    """
    import csv as csv_mod
    from collections import defaultdict

    with open(csv_path, "r") as f:
        reader = csv_mod.DictReader(f)
        rows = list(reader)

    if not rows:
        logger.warning("No results to summarize.")
        return

    # Group by config_label
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["config_label"]].append(row)

    # Print header
    print("")
    print("=" * 120)
    print("SCALABILITY REMEDIES SUMMARY (N=500, M=350, Integrated Model)")
    print("=" * 120)
    print(
        f"{'Config':<25s} {'K':>3s} {'TL(s)':>6s} {'Reps':>4s}  "
        f"{'Solve(s)':>12s}  {'Fulfill(%)':>14s}  "
        f"{'Cancel(%)':>14s}  {'Pool(%)':>14s}  {'MIP Gap':>10s}"
    )
    print("-" * 120)

    # Ordered output matching REMEDY_CONFIGS order
    config_order = [label for label, *_ in REMEDY_CONFIGS]
    for label in config_order:
        if label not in groups:
            continue
        group_rows = groups[label]
        n_reps = len(group_rows)
        cluster_count = group_rows[0]["cluster_count"]
        time_limit = group_rows[0]["solver_time_limit"]

        solve_times = [float(r["solve_time"]) for r in group_rows]
        fulfill_rates = [float(r["fulfillment_rate"]) * 100 for r in group_rows]
        cancel_rates = [float(r["cancellation_rate"]) * 100 for r in group_rows]
        pool_rates = [float(r["pooling_rate"]) * 100 for r in group_rows]
        mip_gaps = [float(r["mip_gap"]) for r in group_rows]

        print(
            f"{label:<25s} {cluster_count:>3s} {time_limit:>6s} {n_reps:>4d}  "
            f"{np.mean(solve_times):>5.1f} ({np.std(solve_times):>5.1f})  "
            f"{np.mean(fulfill_rates):>5.2f} ({np.std(fulfill_rates):>5.2f})  "
            f"{np.mean(cancel_rates):>5.2f} ({np.std(cancel_rates):>5.2f})  "
            f"{np.mean(pool_rates):>5.2f} ({np.std(pool_rates):>5.2f})  "
            f"{np.mean(mip_gaps):>10.6f}"
        )

    print("=" * 120)
    print("")

    # Print interpretation
    baseline_rows = groups.get("baseline_K12_TL300", [])
    if baseline_rows:
        baseline_solve = np.mean([float(r["solve_time"]) for r in baseline_rows])
        print(f"Baseline (K=12, TL=300s) mean solve time: {baseline_solve:.1f}s")
        print(f"Target: <60s for real-time dispatch feasibility.")
        print("")

        for label in config_order[1:]:
            if label not in groups:
                continue
            remedy_rows = groups[label]
            remedy_solve = np.mean([float(r["solve_time"]) for r in remedy_rows])
            remedy_fulfill = np.mean([float(r["fulfillment_rate"]) * 100 for r in remedy_rows])
            remedy_gap = np.mean([float(r["mip_gap"]) for r in remedy_rows])
            speedup = baseline_solve / remedy_solve if remedy_solve > 0 else float("inf")
            print(
                f"  {label}: solve={remedy_solve:.1f}s "
                f"({speedup:.1f}x speedup), fulfill={remedy_fulfill:.2f}%, "
                f"avg gap={remedy_gap:.6f}"
            )

    print("")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Command-line arguments (defaults to sys.argv[1:]).

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(
        description="Scalability remedies experiment for N=500 ride-pooling dispatch.",
    )
    parser.add_argument("--num-reps", type=int, default=10)
    parser.add_argument("--quick", action="store_true", help="Use 2 reps for smoke testing.")
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument(
        "--output-dir", type=str, default="results/raw/exp5_scalability_remedies",
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    """Main entry point for the scalability remedies experiment.

    Args:
        argv: Command-line arguments (defaults to sys.argv[1:]).
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    args = parse_args(argv)
    num_reps = 2 if args.quick else args.num_reps

    # Log environment
    logger.info("=" * 70)
    logger.info("Experiment 5: Scalability Remedies for N=500")
    logger.info("  Replications: %d (seeds %d-%d)", num_reps, args.base_seed, args.base_seed + num_reps - 1)
    logger.info("  Output: %s", args.output_dir)
    logger.info("  Configurations: %d", len(REMEDY_CONFIGS))
    for label, n, m, k, tl in REMEDY_CONFIGS:
        logger.info("    %s: N=%d, M=%d, K=%d, TL=%.0fs", label, n, m, k, tl)
    logger.info("=" * 70)

    # Log versions
    logger.info("Python: %s", sys.version)
    logger.info("Platform: %s", platform.platform())
    logger.info("NumPy: %s", np.__version__)
    try:
        import gurobipy as gp
        logger.info("Gurobi: %s", gp.gurobi.version())
    except Exception:
        logger.info("Gurobi: unavailable")

    overall_start = time.time()

    csv_path = run_scalability_remedies(
        num_reps=num_reps,
        base_seed=args.base_seed,
        output_dir=args.output_dir,
    )

    overall_elapsed = time.time() - overall_start

    logger.info("")
    logger.info("=" * 70)
    logger.info(
        "EXPERIMENT COMPLETE: %.1f sec (%.1f min)",
        overall_elapsed, overall_elapsed / 60.0,
    )
    logger.info("Results: %s", csv_path)
    logger.info("=" * 70)

    # Print summary table
    print_summary_table(csv_path)

    # Save environment info
    env_info = {
        "experiment": "exp5_scalability_remedies",
        "python_version": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "num_reps": num_reps,
        "base_seed": args.base_seed,
        "total_wall_time_sec": overall_elapsed,
        "configurations": [
            {"label": label, "N": n, "M": m, "K": k, "time_limit": tl}
            for label, n, m, k, tl in REMEDY_CONFIGS
        ],
    }
    try:
        import gurobipy as gp
        env_info["gurobi_version"] = str(gp.gurobi.version())
    except Exception:
        env_info["gurobi_version"] = "unavailable"

    env_path = os.path.join(args.output_dir, "exp5_environment.json")
    with open(env_path, "w") as f:
        json.dump(env_info, f, indent=2, default=str)
    logger.info("Environment info saved to %s", env_path)


if __name__ == "__main__":
    main()
