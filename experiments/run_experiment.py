"""Generic experiment runner for the ride-pooling dispatch system.

Loads a config, generates instances, runs replications, saves results.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ExperimentConfig, load_config, SpeedConfig
from src.data_types import MetricsResult, ServiceType
from src.instance_generator import generate_static_instance, generate_rolling_instance
from src.speed_distribution import SpeedDistribution
from src.dispatch.single_epoch import run_single_epoch
from src.dispatch.rolling_horizon import run_rolling_horizon
from src.evaluation.metrics import compute_epoch_metrics

logger = logging.getLogger(__name__)


def log_environment_info(config: ExperimentConfig) -> dict:
    """Log and return hardware/software environment info for reproducibility."""
    info = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "numpy_version": np.__version__,
    }
    try:
        import gurobipy as gp
        info["gurobi_version"] = gp.gurobi.version()
    except Exception:
        info["gurobi_version"] = "unavailable"

    try:
        import sklearn
        info["sklearn_version"] = sklearn.__version__
    except Exception:
        info["sklearn_version"] = "unavailable"

    info["experiment_name"] = config.experiment_name
    info["base_seed"] = config.base_seed
    info["num_replications"] = config.num_replications
    info["mip_gap"] = config.mip_gap
    info["time_limit"] = config.time_limit

    logger.info("Environment: %s", json.dumps(info, indent=2, default=str))
    return info


def run_static_experiment(config: ExperimentConfig) -> list[dict]:
    """Run a static (single-epoch) experiment with multiple replications.

    Used for clustering experiments (Table 3 equivalent).
    """
    speed_dist = SpeedDistribution(
        speed_levels=config.speed.speed_levels,
        cdf_values=config.speed.cdf_values,
    )

    all_results = []

    for rep in range(config.num_replications):
        seed = config.base_seed + rep
        rng = np.random.default_rng(seed)

        # Generate instance
        riders, drivers = generate_static_instance(
            config.instance, config.speed, rng,
        )

        for model_type in config.model_types:
            logger.info(
                "Rep %d/%d, model=%s, seed=%d",
                rep + 1, config.num_replications, model_type, seed,
            )

            # Run single-epoch dispatch
            epoch_result = run_single_epoch(
                model_type=model_type,
                riders=riders,
                drivers=drivers,
                cluster_count=config.instance.cluster_count,
                match_time=0.0,
                speed_dist=speed_dist,
                epoch_index=0,
                mip_gap=config.mip_gap,
                time_limit=config.time_limit,
                rng=np.random.default_rng(seed + 10000),  # Separate rng for SAA
                saa_scenarios=config.saa_scenarios,
                cc_alpha=config.cc_alpha,
                dro_epsilon=config.dro_epsilon,
            )

            # Compute metrics
            metrics = compute_epoch_metrics(
                assignments=epoch_result.assignments,
                riders=riders,
                active_rider_ids=list(riders.keys()),
            )

            result_row = {
                "experiment": config.experiment_name,
                "replication": rep,
                "seed": seed,
                "model_type": model_type,
                "num_riders": config.instance.num_riders,
                "num_drivers": config.instance.num_drivers,
                "cluster_count": config.instance.cluster_count,
                "solve_time": epoch_result.solve_time,
                "mip_gap": epoch_result.mip_gap,
            }
            # Add all metrics
            for field_name in [
                "total_orders", "total_matched", "total_fulfilled",
                "total_cancelled", "total_unmatched",
                "fulfillment_rate", "cancellation_rate", "revenue_rate",
                "avg_pickup_distance", "avg_pickup_time",
                "avg_trip_distance", "avg_detour_distance", "avg_detour_time",
                "num_pooled_orders", "pooling_rate",
            ]:
                result_row[field_name] = getattr(metrics, field_name, 0.0)

            all_results.append(result_row)

    return all_results


def run_rolling_experiment(config: ExperimentConfig) -> list[dict]:
    """Run a rolling-horizon experiment with multiple replications.

    Used for benchmark comparisons (Tables 4-5 equivalent).
    """
    speed_dist = SpeedDistribution(
        speed_levels=config.speed.speed_levels,
        cdf_values=config.speed.cdf_values,
    )

    all_results = []

    for rep in range(config.num_replications):
        seed = config.base_seed + rep
        rng = np.random.default_rng(seed)

        # Generate rolling-horizon instance
        riders, drivers, events = generate_rolling_instance(
            config.instance, config.speed, rng,
        )

        for model_type in config.model_types:
            logger.info(
                "Rep %d/%d, model=%s, seed=%d, N=%d, M=%d",
                rep + 1, config.num_replications, model_type, seed,
                len(riders), len(drivers),
            )

            sim_result = run_rolling_horizon(
                model_type=model_type,
                riders=riders,
                drivers=drivers,
                arrival_events=events,
                speed_dist=speed_dist,
                config=config.instance,
                mip_gap=config.mip_gap,
                time_limit=config.time_limit,
                rng=np.random.default_rng(seed + 10000),
                saa_scenarios=config.saa_scenarios,
                cc_alpha=config.cc_alpha,
                dro_epsilon=config.dro_epsilon,
            )

            # Compute simulation-level metrics directly from all
            # assignments, using len(riders) as the true denominator so
            # that riders who expired without ever being matched are
            # counted (fixes the old bug where only matched riders
            # appeared in total_orders).
            all_assignments = [
                a for er in sim_result.epoch_results for a in er.assignments
            ]
            matched_rider_ids = {a.rider_id for a in all_assignments}
            fulfilled_rider_ids = {
                a.rider_id for a in all_assignments if a.on_time
            }

            total_arrivals = len(riders)
            total_matched = len(matched_rider_ids)
            total_fulfilled = len(fulfilled_rider_ids)
            total_cancelled = total_matched - total_fulfilled
            total_expired = total_arrivals - total_matched

            fulfillment_rate = (
                total_fulfilled / total_arrivals if total_arrivals > 0 else 0.0
            )
            cancellation_rate = (
                total_cancelled / total_matched if total_matched > 0 else 0.0
            )
            matched_fulfillment_rate = (
                total_fulfilled / total_matched if total_matched > 0 else 0.0
            )

            # Revenue rate: fulfilled revenue / total order revenue
            total_order_revenue = sum(r.reward for r in riders.values())
            fulfilled_revenue = sum(
                riders[rid].reward for rid in fulfilled_rider_ids
            )
            revenue_rate = (
                fulfilled_revenue / total_order_revenue
                if total_order_revenue > 0.0 else 0.0
            )

            # Average pickup distance/time over matched assignments
            if all_assignments:
                avg_pickup_distance = (
                    sum(a.pickup_distance for a in all_assignments)
                    / len(all_assignments)
                )
                avg_pickup_time = (
                    sum(a.pickup_time for a in all_assignments)
                    / len(all_assignments)
                )
            else:
                avg_pickup_distance = 0.0
                avg_pickup_time = 0.0

            # Average trip distance for matched riders
            if matched_rider_ids:
                avg_trip_distance = (
                    sum(riders[rid].trip_distance for rid in matched_rider_ids)
                    / total_matched
                )
            else:
                avg_trip_distance = 0.0

            # Detour metrics
            hailing_asgn = [
                a for a in all_assignments
                if a.service_type == ServiceType.HAILING
            ]
            pooled_asgn = [
                a for a in all_assignments
                if a.service_type == ServiceType.POOLING
            ]
            num_pooled_orders = len(pooled_asgn)
            pooling_rate = (
                num_pooled_orders / total_matched if total_matched > 0 else 0.0
            )

            avg_hailing_pu = (
                sum(a.pickup_distance for a in hailing_asgn) / len(hailing_asgn)
                if hailing_asgn else 0.0
            )
            if pooled_asgn:
                avg_pooled_pu = (
                    sum(a.pickup_distance for a in pooled_asgn) / num_pooled_orders
                )
                avg_detour_distance = avg_pooled_pu - avg_hailing_pu
            else:
                avg_detour_distance = 0.0
            avg_detour_time = 0.0

            result_row = {
                "experiment": config.experiment_name,
                "replication": rep,
                "seed": seed,
                "model_type": model_type,
                "num_riders": len(riders),
                "num_drivers": len(drivers),
                "cluster_count": config.instance.cluster_count,
                "total_solve_time": sim_result.total_solve_time,
                "num_epochs": len(sim_result.epoch_results),
                "total_orders": total_arrivals,
                "total_matched": total_matched,
                "total_fulfilled": total_fulfilled,
                "total_cancelled": total_cancelled,
                "total_unmatched": total_expired,
                "fulfillment_rate": fulfillment_rate,
                "matched_fulfillment_rate": matched_fulfillment_rate,
                "cancellation_rate": cancellation_rate,
                "revenue_rate": revenue_rate,
                "avg_pickup_distance": avg_pickup_distance,
                "avg_pickup_time": avg_pickup_time,
                "avg_trip_distance": avg_trip_distance,
                "avg_detour_distance": avg_detour_distance,
                "avg_detour_time": avg_detour_time,
                "num_pooled_orders": num_pooled_orders,
                "pooling_rate": pooling_rate,
            }

            all_results.append(result_row)

    return all_results


def save_results(results: list[dict], output_dir: str, experiment_name: str) -> str:
    """Save results to CSV."""
    import csv

    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, f"{experiment_name}_results.csv")

    if not results:
        logger.warning("No results to save")
        return filepath

    fieldnames = list(results[0].keys())
    with open(filepath, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    logger.info("Results saved to %s (%d rows)", filepath, len(results))
    return filepath


def run_experiment(config_path: str) -> str:
    """Main entry point: load config, run experiment, save results.

    Returns path to the results CSV.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    config = load_config(config_path)
    env_info = log_environment_info(config)

    # Save environment info
    output_dir = config.output_dir
    os.makedirs(output_dir, exist_ok=True)
    env_path = os.path.join(output_dir, f"{config.experiment_name}_env.json")
    with open(env_path, "w") as f:
        json.dump(env_info, f, indent=2, default=str)

    # Determine experiment type based on time_horizon
    if config.instance.time_horizon > config.instance.opt_interval:
        results = run_rolling_experiment(config)
    else:
        results = run_static_experiment(config)

    return save_results(results, output_dir, config.experiment_name)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python run_experiment.py <config.yaml>")
        sys.exit(1)

    result_path = run_experiment(sys.argv[1])
    print(f"Done. Results at: {result_path}")
