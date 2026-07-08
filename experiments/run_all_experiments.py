"""Master experiment runner for the ride-pooling dispatch system.

Runs all three experiments (clustering, benchmark, scalability) across
multiple parameter combinations with configurable replications.

Usage:
    # Quick smoke test (2 replications)
    python experiments/run_all_experiments.py --quick --exp 1

    # Run experiment 2 with default 30 replications
    python experiments/run_all_experiments.py --exp 2

    # Run all experiments with 10 replications
    python experiments/run_all_experiments.py --exp all --num-reps 10

    # Run experiment 3 with custom output directory
    python experiments/run_all_experiments.py --exp 3 --output-dir results/custom
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ExperimentConfig, InstanceConfig, SpeedConfig
from experiments.run_experiment import (
    run_static_experiment,
    run_rolling_experiment,
    save_results,
    log_environment_info,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Instance config factories
# ---------------------------------------------------------------------------

def _make_static_instance(
    num_riders: int,
    num_drivers: int,
    cluster_count: int,
) -> InstanceConfig:
    """Build an InstanceConfig for a static (single-epoch) experiment.

    Static experiments use time_horizon == opt_interval (no rolling horizon).
    The arrival rates are set equal to the counts since only one epoch is
    generated.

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


def _make_rolling_instance(
    num_riders: int,
    num_drivers: int,
    cluster_count: int,
    time_horizon: float = 30.1,
    opt_interval: float = 1.0,
) -> InstanceConfig:
    """Build an InstanceConfig for a rolling-horizon experiment.

    Rolling experiments use time_horizon > opt_interval, with Poisson
    arrivals generating dynamic rider/driver streams.

    Args:
        num_riders: Expected number of riders (Poisson rate target).
        num_drivers: Expected number of drivers.
        cluster_count: Number of spatial clusters K.
        time_horizon: Total simulation horizon in minutes.
        opt_interval: Dispatch epoch length in minutes.

    Returns:
        An InstanceConfig with paper-standard parameters.
    """
    return InstanceConfig(
        num_riders=num_riders,
        num_drivers=num_drivers,
        time_horizon=time_horizon,
        opt_interval=opt_interval,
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
# Experiment definitions
# ---------------------------------------------------------------------------

def run_exp1_clustering(
    num_reps: int,
    output_dir: str,
    base_seed: int = 42,
) -> list[str]:
    """Experiment 1: Clustering / Order Batching (Table 3).

    Static single-epoch experiment using the Integrated model only.
    Tests the effect of cluster count K on dispatch performance.

    Configurations:
        - N=30, M=20, K in {1, 2, 4, 6}
        - N=50, M=35, K in {1, 2, 4, 6}

    Args:
        num_reps: Number of replications per configuration.
        output_dir: Base output directory for result CSVs.
        base_seed: Starting seed (replication r uses seed base_seed + r).

    Returns:
        List of file paths to saved result CSVs.
    """
    speed = SpeedConfig.default_10pt()
    output_path = f"{output_dir}/exp1_clustering"

    configurations = [
        # (num_riders, num_drivers, cluster_count)
        (30, 20, 1),
        (30, 20, 2),
        (30, 20, 4),
        (30, 20, 6),
        (50, 35, 1),
        (50, 35, 2),
        (50, 35, 4),
        (50, 35, 6),
    ]

    saved_files: list[str] = []
    total_configs = len(configurations)

    for config_idx, (num_riders, num_drivers, cluster_count) in enumerate(configurations, 1):
        config_label = f"N{num_riders}_M{num_drivers}_K{cluster_count}"
        experiment_name = f"exp1_{config_label}"

        logger.info(
            "=== Exp1 Config %d/%d: %s (%d reps) ===",
            config_idx, total_configs, config_label, num_reps,
        )

        config = ExperimentConfig(
            experiment_name=experiment_name,
            instance=_make_static_instance(num_riders, num_drivers, cluster_count),
            speed=speed,
            model_types=["Integrated"],
            num_replications=num_reps,
            base_seed=base_seed,
            mip_gap=1e-4,
            time_limit=300.0,
            output_dir=output_path,
            saa_scenarios=50,
            cc_alpha=0.80,
        )

        config_start = time.time()
        results = run_static_experiment(config)
        config_elapsed = time.time() - config_start

        filepath = save_results(results, output_path, experiment_name)
        saved_files.append(filepath)

        logger.info(
            "  Config %s done: %d rows, %.1f sec",
            config_label, len(results), config_elapsed,
        )

    return saved_files


def run_exp2_benchmark(
    num_reps: int,
    output_dir: str,
    base_seed: int = 42,
) -> list[str]:
    """Experiment 2: Benchmark Comparison (Tables 4-5).

    Rolling-horizon experiment comparing six dispatch models.

    Configuration: N=150, M=100, T=30.1 min, dt=1.0 min, K=4.
    Models: Integrated, OnlyHail, Greedy, GreedyFeasible, SAA, Deterministic.

    Args:
        num_reps: Number of replications.
        output_dir: Base output directory for result CSVs.
        base_seed: Starting seed.

    Returns:
        List of file paths to saved result CSVs.
    """
    speed = SpeedConfig.default_10pt()
    output_path = f"{output_dir}/exp2_benchmark"

    model_types = ["Integrated", "OnlyHail", "Greedy", "GreedyFeasible", "SAA", "Deterministic"]
    experiment_name = "exp2_benchmark_N150_M100"

    logger.info(
        "=== Exp2 Benchmark: N=150, M=100, K=4, models=%s (%d reps) ===",
        model_types, num_reps,
    )

    config = ExperimentConfig(
        experiment_name=experiment_name,
        instance=_make_rolling_instance(
            num_riders=150,
            num_drivers=100,
            cluster_count=4,
            time_horizon=30.1,
            opt_interval=1.0,
        ),
        speed=speed,
        model_types=model_types,
        num_replications=num_reps,
        base_seed=base_seed,
        mip_gap=1e-4,
        time_limit=300.0,
        output_dir=output_path,
        saa_scenarios=50,
        cc_alpha=0.80,
    )

    config_start = time.time()
    results = run_rolling_experiment(config)
    config_elapsed = time.time() - config_start

    filepath = save_results(results, output_path, experiment_name)

    logger.info(
        "  Exp2 done: %d rows, %.1f sec",
        len(results), config_elapsed,
    )

    return [filepath]


def run_exp3_scalability(
    num_reps: int,
    output_dir: str,
    base_seed: int = 42,
) -> list[str]:
    """Experiment 3: Scalability Study.

    Static single-epoch experiment testing all six dispatch models
    at increasing problem sizes.

    Configurations:
        - N=50,  M=35,  K=4
        - N=100, M=70,  K=6
        - N=200, M=140, K=8
        - N=500, M=350, K=12

    Args:
        num_reps: Number of replications per configuration.
        output_dir: Base output directory for result CSVs.
        base_seed: Starting seed.

    Returns:
        List of file paths to saved result CSVs.
    """
    speed = SpeedConfig.default_10pt()
    output_path = f"{output_dir}/exp3_scalability"

    configurations = [
        # (num_riders, num_drivers, cluster_count)
        (50, 35, 4),
        (100, 70, 6),
        (200, 140, 8),
        (500, 350, 12),
    ]

    model_types = ["Integrated", "OnlyHail", "Greedy", "GreedyFeasible", "SAA", "Deterministic"]
    saved_files: list[str] = []
    total_configs = len(configurations)

    for config_idx, (num_riders, num_drivers, cluster_count) in enumerate(configurations, 1):
        config_label = f"N{num_riders}_M{num_drivers}_K{cluster_count}"
        experiment_name = f"exp3_{config_label}"

        logger.info(
            "=== Exp3 Config %d/%d: %s, models=%s (%d reps) ===",
            config_idx, total_configs, config_label, model_types, num_reps,
        )

        config = ExperimentConfig(
            experiment_name=experiment_name,
            instance=_make_static_instance(num_riders, num_drivers, cluster_count),
            speed=speed,
            model_types=model_types,
            num_replications=num_reps,
            base_seed=base_seed,
            mip_gap=1e-4,
            time_limit=600.0,
            output_dir=output_path,
            saa_scenarios=50,
            cc_alpha=0.80,
        )

        config_start = time.time()
        results = run_static_experiment(config)
        config_elapsed = time.time() - config_start

        filepath = save_results(results, output_path, experiment_name)
        saved_files.append(filepath)

        logger.info(
            "  Config %s done: %d rows, %.1f sec",
            config_label, len(results), config_elapsed,
        )

    return saved_files


def run_exp4_rolling_scalability(
    num_reps: int,
    output_dir: str,
    base_seed: int = 42,
) -> list[str]:
    """Experiment 4: Rolling-Horizon Scalability Study.

    Rolling-horizon experiment testing Integrated model
    at increasing problem sizes to measure computational scalability.

    Configurations:
        - N=150,  M=100,  K=4   (baseline, same as exp2)
        - N=300,  M=200,  K=6
        - N=500,  M=350,  K=8
        - N=1000, M=700,  K=12

    Args:
        num_reps: Number of replications per configuration.
        output_dir: Base output directory for result CSVs.
        base_seed: Starting seed.

    Returns:
        List of file paths to saved result CSVs.
    """
    speed = SpeedConfig.default_10pt()
    output_path = f"{output_dir}/exp4_rolling_scalability"

    configurations = [
        # (num_riders, num_drivers, cluster_count)
        (150, 100, 4),
        (300, 200, 6),
        (500, 350, 8),
        (1000, 700, 12),
    ]

    model_types = ["Integrated"]
    saved_files: list[str] = []
    total_configs = len(configurations)

    for config_idx, (num_riders, num_drivers, cluster_count) in enumerate(configurations, 1):
        config_label = f"N{num_riders}_M{num_drivers}_K{cluster_count}"
        experiment_name = f"exp4_{config_label}"

        logger.info(
            "=== Exp4 Config %d/%d: %s, models=%s (%d reps) ===",
            config_idx, total_configs, config_label, model_types, num_reps,
        )

        config = ExperimentConfig(
            experiment_name=experiment_name,
            instance=_make_rolling_instance(
                num_riders=num_riders,
                num_drivers=num_drivers,
                cluster_count=cluster_count,
                time_horizon=30.1,
                opt_interval=1.0,
            ),
            speed=speed,
            model_types=model_types,
            num_replications=num_reps,
            base_seed=base_seed,
            mip_gap=1e-4,
            time_limit=600.0,
            output_dir=output_path,
            saa_scenarios=50,
            cc_alpha=0.80,
        )

        config_start = time.time()
        results = run_rolling_experiment(config)
        config_elapsed = time.time() - config_start

        filepath = save_results(results, output_path, experiment_name)
        saved_files.append(filepath)

        logger.info(
            "  Config %s done: %d rows, %.1f sec",
            config_label, len(results), config_elapsed,
        )

    return saved_files


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    Args:
        argv: Command-line arguments (defaults to sys.argv[1:]).

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(
        description="Master experiment runner for ride-pooling dispatch.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python experiments/run_all_experiments.py --quick --exp 1\n"
            "  python experiments/run_all_experiments.py --exp 2 --num-reps 10\n"
            "  python experiments/run_all_experiments.py --exp all\n"
        ),
    )
    parser.add_argument(
        "--exp",
        type=str,
        choices=["1", "2", "3", "4", "all"],
        required=True,
        help="Which experiment to run: 1=clustering, 2=benchmark, 3=scalability, 4=rolling-scalability, all=all four.",
    )
    parser.add_argument(
        "--num-reps",
        type=int,
        default=30,
        help="Number of replications per configuration (default: 30).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smoke test mode: override num_reps to 2.",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=42,
        help="Base random seed (default: 42). Replication r uses seed base_seed + r.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/raw",
        help="Base output directory for result CSVs (default: results/raw).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Main entry point for the master experiment runner.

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
    mode_label = "QUICK (smoke test)" if args.quick else f"FULL ({num_reps} reps)"

    logger.info("=" * 70)
    logger.info("Ride-Pooling Master Experiment Runner")
    logger.info("  Mode:       %s", mode_label)
    logger.info("  Experiment: %s", args.exp)
    logger.info("  Reps:       %d", num_reps)
    logger.info("  Base seed:  %d", args.base_seed)
    logger.info("  Output dir: %s", args.output_dir)
    logger.info("=" * 70)

    # Log environment info using a dummy config (just for version logging)
    dummy_config = ExperimentConfig(
        experiment_name="env_check",
        instance=_make_static_instance(10, 5, 2),
        speed=SpeedConfig.default_10pt(),
        model_types=["Integrated"],
        num_replications=1,
        base_seed=42,
    )
    log_environment_info(dummy_config)

    experiments_to_run: list[str] = []
    if args.exp == "all":
        experiments_to_run = ["1", "2", "3", "4"]
    else:
        experiments_to_run = [args.exp]

    all_saved_files: list[str] = []
    overall_start = time.time()

    for exp_id in experiments_to_run:
        exp_start = time.time()

        if exp_id == "1":
            logger.info("")
            logger.info("=" * 70)
            logger.info("EXPERIMENT 1: Clustering (Table 3)")
            logger.info("=" * 70)
            files = run_exp1_clustering(
                num_reps=num_reps,
                output_dir=args.output_dir,
                base_seed=args.base_seed,
            )
            all_saved_files.extend(files)

        elif exp_id == "2":
            logger.info("")
            logger.info("=" * 70)
            logger.info("EXPERIMENT 2: Benchmark Comparison (Tables 4-5)")
            logger.info("=" * 70)
            files = run_exp2_benchmark(
                num_reps=num_reps,
                output_dir=args.output_dir,
                base_seed=args.base_seed,
            )
            all_saved_files.extend(files)

        elif exp_id == "3":
            logger.info("")
            logger.info("=" * 70)
            logger.info("EXPERIMENT 3: Scalability Study")
            logger.info("=" * 70)
            files = run_exp3_scalability(
                num_reps=num_reps,
                output_dir=args.output_dir,
                base_seed=args.base_seed,
            )
            all_saved_files.extend(files)

        elif exp_id == "4":
            logger.info("")
            logger.info("=" * 70)
            logger.info("EXPERIMENT 4: Rolling-Horizon Scalability Study")
            logger.info("=" * 70)
            files = run_exp4_rolling_scalability(
                num_reps=num_reps,
                output_dir=args.output_dir,
                base_seed=args.base_seed,
            )
            all_saved_files.extend(files)

        exp_elapsed = time.time() - exp_start
        logger.info(
            "  Experiment %s completed in %.1f sec (%.1f min)",
            exp_id, exp_elapsed, exp_elapsed / 60.0,
        )

    overall_elapsed = time.time() - overall_start

    # Summary
    logger.info("")
    logger.info("=" * 70)
    logger.info("ALL EXPERIMENTS COMPLETE")
    logger.info("  Total wall time: %.1f sec (%.1f min)", overall_elapsed, overall_elapsed / 60.0)
    logger.info("  Files saved:")
    for filepath in all_saved_files:
        logger.info("    %s", filepath)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
