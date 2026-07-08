"""Sensitivity analysis experiment runner for the ride-pooling dispatch system.

Runs three sensitivity studies requested by reviewers:
  1. Discount factor (theta): varies pooling discount in {0.70, 0.75, 0.80, 0.85, 0.90, 0.95}
  2. Patience threshold (tau_i): varies patience range
  3. Demand-supply ratio (M/N): varies number of drivers

All use static (single-epoch) instances with N=50, M=35 (base), K=4.

Usage:
    # Quick smoke test (2 reps)
    python experiments/run_sensitivity.py --quick --study all

    # Run discount factor sensitivity with 30 reps
    python experiments/run_sensitivity.py --study discount --num-reps 30

    # Run all sensitivity studies
    python experiments/run_sensitivity.py --study all
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
import time
from dataclasses import replace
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
# Base instance config
# ---------------------------------------------------------------------------

def _base_instance(
    num_riders: int = 50,
    num_drivers: int = 35,
    cluster_count: int = 4,
    discount_factor: float = 0.85,
    patience_range: tuple[float, float] = (1.0, 10.0),
) -> InstanceConfig:
    """Build a static single-epoch instance for sensitivity analysis."""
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
        patience_range=patience_range,
        discount_factor=discount_factor,
        cluster_count=cluster_count,
        driver_distribution="uniform",
        avg_travel_speed=4.13,
    )


# ---------------------------------------------------------------------------
# Core sensitivity runner
# ---------------------------------------------------------------------------

def run_sensitivity_sweep(
    study_name: str,
    param_name: str,
    param_values: list,
    param_labels: list[str] | None,
    instance_factory,
    model_types: list[str],
    speed_config: SpeedConfig,
    num_reps: int,
    base_seed: int,
    output_dir: str,
    dro_epsilon: float = 0.10,
) -> str:
    """Run a parameter sweep and save results.

    Args:
        study_name: e.g. "exp4_discount"
        param_name: Name of the parameter being varied.
        param_values: List of parameter values to test.
        param_labels: Optional display labels for each value.
        instance_factory: Callable(param_value) -> InstanceConfig.
        model_types: List of model type identifiers.
        speed_config: Speed distribution config.
        num_reps: Number of replications per (param_value, model) combo.
        base_seed: Base random seed.
        output_dir: Output directory.
        dro_epsilon: Epsilon for DRO model (if used).

    Returns:
        Path to saved CSV file.
    """
    speed_dist = SpeedDistribution(
        speed_levels=speed_config.speed_levels,
        cdf_values=speed_config.cdf_values,
    )

    all_results: list[dict] = []

    if param_labels is None:
        param_labels = [str(v) for v in param_values]

    total_combos = len(param_values) * len(model_types) * num_reps
    combo_count = 0

    for val_idx, param_val in enumerate(param_values):
        label = param_labels[val_idx]
        instance_config = instance_factory(param_val)

        for rep in range(num_reps):
            seed = base_seed + rep
            rng = np.random.default_rng(seed)

            riders, drivers = generate_static_instance(
                instance_config, speed_config, rng,
            )

            for model_type in model_types:
                combo_count += 1
                logger.info(
                    "[%d/%d] %s=%s, rep=%d, model=%s",
                    combo_count, total_combos, param_name, label, rep + 1, model_type,
                )

                epoch_result = run_single_epoch(
                    model_type=model_type,
                    riders=riders,
                    drivers=drivers,
                    cluster_count=instance_config.cluster_count,
                    match_time=0.0,
                    speed_dist=speed_dist,
                    epoch_index=0,
                    mip_gap=1e-4,
                    time_limit=300.0,
                    rng=np.random.default_rng(seed + 10000),
                    saa_scenarios=50,
                    cc_alpha=0.80,
                    dro_epsilon=dro_epsilon,
                )

                metrics = compute_epoch_metrics(
                    assignments=epoch_result.assignments,
                    riders=riders,
                    active_rider_ids=list(riders.keys()),
                )

                row = {
                    "study": study_name,
                    "param_name": param_name,
                    "param_value": str(param_val),
                    "param_label": label,
                    "replication": rep,
                    "seed": seed,
                    "model_type": model_type,
                    "num_riders": instance_config.num_riders,
                    "num_drivers": instance_config.num_drivers,
                    "cluster_count": instance_config.cluster_count,
                    "solve_time": epoch_result.solve_time,
                    "mip_gap": epoch_result.mip_gap,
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

    # Save results
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, f"{study_name}_results.csv")

    if all_results:
        fieldnames = list(all_results[0].keys())
        with open(filepath, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)

    logger.info("Saved %d rows to %s", len(all_results), filepath)
    return filepath


# ---------------------------------------------------------------------------
# Study definitions
# ---------------------------------------------------------------------------

def run_discount_sensitivity(
    num_reps: int, output_dir: str, base_seed: int = 42,
) -> str:
    """Study 1: Discount factor theta in {0.70, 0.75, 0.80, 0.85, 0.90, 0.95}."""
    values = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    return run_sensitivity_sweep(
        study_name="exp4_discount",
        param_name="discount_factor",
        param_values=values,
        param_labels=[f"{v:.2f}" for v in values],
        instance_factory=lambda v: _base_instance(discount_factor=v),
        model_types=["Integrated", "Greedy", "SAA"],
        speed_config=SpeedConfig.default_10pt(),
        num_reps=num_reps,
        base_seed=base_seed,
        output_dir=output_dir,
    )


def run_patience_sensitivity(
    num_reps: int, output_dir: str, base_seed: int = 42,
) -> str:
    """Study 2: Patience range variations."""
    values = [(1.0, 3.0), (1.0, 5.0), (1.0, 7.0), (1.0, 10.0), (3.0, 10.0), (5.0, 10.0)]
    labels = ["[1,3]", "[1,5]", "[1,7]", "[1,10]", "[3,10]", "[5,10]"]
    return run_sensitivity_sweep(
        study_name="exp4_patience",
        param_name="patience_range",
        param_values=values,
        param_labels=labels,
        instance_factory=lambda v: _base_instance(patience_range=v),
        model_types=["Integrated", "Greedy", "SAA"],
        speed_config=SpeedConfig.default_10pt(),
        num_reps=num_reps,
        base_seed=base_seed,
        output_dir=output_dir,
    )


def run_supply_ratio_sensitivity(
    num_reps: int, output_dir: str, base_seed: int = 42,
) -> str:
    """Study 3: Demand-supply ratio M/N by varying M with fixed N=50."""
    driver_counts = [20, 25, 30, 35, 40, 45]
    labels = [f"M/N={m/50:.1f}" for m in driver_counts]
    return run_sensitivity_sweep(
        study_name="exp4_supply_ratio",
        param_name="num_drivers",
        param_values=driver_counts,
        param_labels=labels,
        instance_factory=lambda m: _base_instance(num_drivers=m),
        model_types=["Integrated", "Greedy", "SAA"],
        speed_config=SpeedConfig.default_10pt(),
        num_reps=num_reps,
        base_seed=base_seed,
        output_dir=output_dir,
    )


def run_dro_epsilon_sensitivity(
    num_reps: int, output_dir: str, base_seed: int = 42,
) -> str:
    """Study 4: DRO epsilon in {0.00, 0.05, 0.10, 0.15, 0.20, 0.25}."""
    values = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25]
    return run_sensitivity_sweep(
        study_name="exp4_dro_epsilon",
        param_name="dro_epsilon",
        param_values=values,
        param_labels=[f"{v:.2f}" for v in values],
        instance_factory=lambda v: _base_instance(),
        model_types=["DRO"],
        speed_config=SpeedConfig.default_10pt(),
        num_reps=num_reps,
        base_seed=base_seed,
        output_dir=output_dir,
        dro_epsilon=0.10,  # Will be overridden per value below
    )


# Override for DRO epsilon since it's not an instance param
def _run_dro_epsilon_sweep(
    num_reps: int, output_dir: str, base_seed: int = 42,
) -> str:
    """Study 4: DRO epsilon sweep (special handling since epsilon is model param)."""
    speed_config = SpeedConfig.default_10pt()
    speed_dist = SpeedDistribution(
        speed_levels=speed_config.speed_levels,
        cdf_values=speed_config.cdf_values,
    )

    epsilon_values = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25]
    instance_config = _base_instance()
    all_results: list[dict] = []

    total = len(epsilon_values) * num_reps
    count = 0

    for eps in epsilon_values:
        for rep in range(num_reps):
            seed = base_seed + rep
            rng = np.random.default_rng(seed)
            riders, drivers = generate_static_instance(instance_config, speed_config, rng)

            count += 1
            logger.info("[%d/%d] epsilon=%.2f, rep=%d", count, total, eps, rep + 1)

            epoch_result = run_single_epoch(
                model_type="DRO",
                riders=riders,
                drivers=drivers,
                cluster_count=instance_config.cluster_count,
                match_time=0.0,
                speed_dist=speed_dist,
                epoch_index=0,
                mip_gap=1e-4,
                time_limit=300.0,
                rng=np.random.default_rng(seed + 10000),
                dro_epsilon=eps,
            )

            metrics = compute_epoch_metrics(
                assignments=epoch_result.assignments,
                riders=riders,
                active_rider_ids=list(riders.keys()),
            )

            row = {
                "study": "exp4_dro_epsilon",
                "param_name": "dro_epsilon",
                "param_value": f"{eps:.2f}",
                "param_label": f"eps={eps:.2f}",
                "replication": rep,
                "seed": seed,
                "model_type": "DRO",
                "num_riders": instance_config.num_riders,
                "num_drivers": instance_config.num_drivers,
                "cluster_count": instance_config.cluster_count,
                "solve_time": epoch_result.solve_time,
                "mip_gap": epoch_result.mip_gap,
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

    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, "exp4_dro_epsilon_results.csv")
    if all_results:
        fieldnames = list(all_results[0].keys())
        with open(filepath, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)

    logger.info("Saved %d rows to %s", len(all_results), filepath)
    return filepath


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Sensitivity analysis experiments for ride-pooling dispatch.",
    )
    parser.add_argument(
        "--study",
        choices=["discount", "patience", "supply", "dro", "all"],
        required=True,
        help="Which sensitivity study to run.",
    )
    parser.add_argument("--num-reps", type=int, default=30)
    parser.add_argument("--quick", action="store_true", help="Use 2 reps.")
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument(
        "--output-dir", type=str, default="results/raw/exp4_sensitivity",
    )
    return parser.parse_args(argv)


def main(argv=None):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    args = parse_args(argv)
    num_reps = 2 if args.quick else args.num_reps

    studies = []
    if args.study == "all":
        studies = ["discount", "patience", "supply", "dro"]
    else:
        studies = [args.study]

    saved_files = []
    overall_start = time.time()

    for study in studies:
        logger.info("=" * 60)
        logger.info("SENSITIVITY STUDY: %s (%d reps)", study, num_reps)
        logger.info("=" * 60)

        t0 = time.time()

        if study == "discount":
            f = run_discount_sensitivity(num_reps, args.output_dir, args.base_seed)
        elif study == "patience":
            f = run_patience_sensitivity(num_reps, args.output_dir, args.base_seed)
        elif study == "supply":
            f = run_supply_ratio_sensitivity(num_reps, args.output_dir, args.base_seed)
        elif study == "dro":
            f = _run_dro_epsilon_sweep(num_reps, args.output_dir, args.base_seed)
        else:
            raise ValueError(f"Unknown study: {study}")

        elapsed = time.time() - t0
        saved_files.append(f)
        logger.info("  Study '%s' done in %.1f sec", study, elapsed)

    overall_elapsed = time.time() - overall_start
    logger.info("")
    logger.info("=" * 60)
    logger.info("ALL SENSITIVITY STUDIES COMPLETE (%.1f sec)", overall_elapsed)
    for f in saved_files:
        logger.info("  %s", f)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
