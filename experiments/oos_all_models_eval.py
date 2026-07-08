"""Out-of-sample Monte Carlo evaluation across ALL model types.

Addresses reviewer concern C3: Model_Deterministic's in-sample evaluation
uses the same E[V] for both optimization and on_time checking, producing a
tautologically zero cancellation rate.  This script evaluates every model's
assignments under stochastic speed draws from the true empirical CDF.

Protocol:
    - Static instances: N=50, M=35, K=4 (baseline)
    - 30 replications, each with a different seed
    - For each replication, generate ONE instance, solve ALL model types
    - For each model's assignments, evaluate OOS with 1000 MC speed draws
    - Report both in-sample and OOS metrics side by side

Usage::

    python experiments/oos_all_models_eval.py
    python experiments/oos_all_models_eval.py --num-replications 5
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import InstanceConfig, SpeedConfig
from src.evaluation.oos_evaluation import evaluate_assignments_oos
from src.instance_generator import generate_static_instance
from src.speed_distribution import SpeedDistribution
from src.dispatch.single_epoch import run_single_epoch

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OOSAllModelsConfig:
    num_riders: int = 50
    num_drivers: int = 35
    cluster_count: int = 4
    num_replications: int = 30
    num_oos_scenarios: int = 1000
    base_seed: int = 42
    mip_gap: float = 1e-4
    time_limit: float = 120.0
    saa_scenarios: int = 50
    cc_alpha: float = 0.80
    dro_epsilon: float = 0.10
    model_types: tuple[str, ...] = (
        "Integrated", "Deterministic", "OnlyHail",
        "Greedy", "GreedyFeasible", "SAA",
    )
    output_dir: str = "results/oos_all_models"


def _build_instance_config(config: OOSAllModelsConfig) -> InstanceConfig:
    return InstanceConfig(
        num_riders=config.num_riders,
        num_drivers=config.num_drivers,
        time_horizon=1.0,
        opt_interval=1.0,
        rider_arrival_rate=float(config.num_riders),
        driver_arrival_rate=float(config.num_drivers),
        match_area=(3.0, 3.0),
        order_area=(15.0, 15.0),
        min_trip_distance=3.0,
        max_trip_distance=15.0,
        patience_range=(1.0, 10.0),
        discount_factor=0.85,
        cluster_count=config.cluster_count,
        driver_distribution="uniform",
        avg_travel_speed=4.13,
        base_fee=14.0,
        time_fee=0.7,
        distance_fee=2.3,
        driver_wait_time=5.0,
    )


def run_single_replication(
    instance_config: InstanceConfig,
    speed_config: SpeedConfig,
    stochastic_speed_dist: SpeedDistribution,
    config: OOSAllModelsConfig,
    seed: int,
) -> list[dict]:
    """Generate one instance, solve all models, evaluate OOS."""
    rng = np.random.default_rng(seed)
    match_time = 0.0

    riders, drivers = generate_static_instance(instance_config, speed_config, rng)
    active_rider_ids = list(riders.keys())
    results = []

    for model_type in config.model_types:
        logger.info("  Model: %-16s (seed=%d)", model_type, seed)

        epoch_result = run_single_epoch(
            model_type=model_type,
            riders=riders,
            drivers=drivers,
            cluster_count=config.cluster_count,
            match_time=match_time,
            speed_dist=stochastic_speed_dist,
            epoch_index=0,
            mip_gap=config.mip_gap,
            time_limit=config.time_limit,
            rng=np.random.default_rng(seed + 10_000),
            saa_scenarios=config.saa_scenarios,
            cc_alpha=config.cc_alpha,
            dro_epsilon=config.dro_epsilon,
        )

        # OOS evaluation: always use the stochastic distribution
        oos_rng = np.random.default_rng(seed + 200_000)
        oos_result = evaluate_assignments_oos(
            assignments=epoch_result.assignments,
            riders=riders,
            active_rider_ids=active_rider_ids,
            speed_dist=stochastic_speed_dist,
            match_time=match_time,
            num_scenarios=config.num_oos_scenarios,
            rng=oos_rng,
        )

        results.append({
            "seed": seed,
            "model_type": model_type,
            "insample_fulfillment": oos_result.insample_fulfillment_rate,
            "insample_cancellation": oos_result.insample_cancellation_rate,
            "oos_fulfillment": oos_result.oos_fulfillment_rate,
            "oos_cancellation": oos_result.oos_cancellation_rate,
            "num_matched": oos_result.num_assignments,
            "num_pooled": sum(
                1 for a in epoch_result.assignments
                if a.service_type.value == "pooling"
            ),
            "solve_time": epoch_result.solve_time,
        })

    return results


def run_experiment(config: OOSAllModelsConfig) -> list[dict]:
    instance_config = _build_instance_config(config)
    speed_config = SpeedConfig.default_10pt()
    stochastic_speed_dist = SpeedDistribution(
        speed_levels=speed_config.speed_levels,
        cdf_values=speed_config.cdf_values,
    )

    all_results: list[dict] = []
    for rep in range(config.num_replications):
        seed = config.base_seed + rep
        logger.info("Replication %d/%d (seed=%d)", rep + 1, config.num_replications, seed)

        rep_results = run_single_replication(
            instance_config, speed_config, stochastic_speed_dist, config, seed,
        )
        for row in rep_results:
            row["replication"] = rep
        all_results.extend(rep_results)

    return all_results


def format_summary(results: list[dict], model_types: tuple[str, ...]) -> str:
    lines = [
        "=" * 100,
        "OUT-OF-SAMPLE EVALUATION: ALL MODELS",
        "=" * 100, "",
        f"{'Model':<18s}  {'IS_p':>8s}  {'IS_c':>8s}  "
        f"{'OOS_p':>8s}  {'OOS_c':>8s}  "
        f"{'dp':>8s}  {'dc':>8s}  "
        f"{'Matched':>7s}  {'Pooled':>6s}  {'Time':>8s}",
        "-" * 100,
    ]

    for mt in model_types:
        rows = [r for r in results if r["model_type"] == mt]
        if not rows:
            continue
        is_p = np.mean([r["insample_fulfillment"] for r in rows])
        is_c = np.mean([r["insample_cancellation"] for r in rows])
        oos_p = np.mean([r["oos_fulfillment"] for r in rows])
        oos_c = np.mean([r["oos_cancellation"] for r in rows])
        matched = np.mean([r["num_matched"] for r in rows])
        pooled = np.mean([r["num_pooled"] for r in rows])
        t = np.mean([r["solve_time"] for r in rows])

        lines.append(
            f"{mt:<18s}  {is_p:8.2%}  {is_c:8.2%}  "
            f"{oos_p:8.2%}  {oos_c:8.2%}  "
            f"{oos_p - is_p:+8.2%}  {oos_c - is_c:+8.2%}  "
            f"{matched:7.1f}  {pooled:6.1f}  {t:8.3f}s"
        )

    lines.extend(["", "=" * 100])
    return "\n".join(lines)


def save_results(results: list[dict], output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "oos_all_models_results.csv")
    if not results:
        return csv_path
    fieldnames = [
        "replication", "seed", "model_type",
        "insample_fulfillment", "insample_cancellation",
        "oos_fulfillment", "oos_cancellation",
        "num_matched", "num_pooled", "solve_time",
    ]
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    logger.info("Results saved to %s (%d rows)", csv_path, len(results))
    return csv_path


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(description="Cross-model OOS evaluation")
    parser.add_argument("--num-replications", type=int, default=30)
    parser.add_argument("--num-scenarios", type=int, default=1000)
    parser.add_argument("--num-riders", type=int, default=50)
    parser.add_argument("--num-drivers", type=int, default=35)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--time-limit", type=float, default=120.0)
    parser.add_argument("--output-dir", type=str, default="results/oos_all_models")
    parser.add_argument(
        "--models", nargs="+",
        default=["Integrated", "Deterministic", "OnlyHail",
                 "Greedy", "GreedyFeasible", "SAA"],
    )
    args = parser.parse_args()

    config = OOSAllModelsConfig(
        num_riders=args.num_riders,
        num_drivers=args.num_drivers,
        num_replications=args.num_replications,
        num_oos_scenarios=args.num_scenarios,
        base_seed=args.base_seed,
        time_limit=args.time_limit,
        model_types=tuple(args.models),
        output_dir=args.output_dir,
    )

    output_dir = os.path.join(str(PROJECT_ROOT), config.output_dir)

    logger.info("Config: N=%d, M=%d, reps=%d, scenarios=%d, models=%s",
                config.num_riders, config.num_drivers, config.num_replications,
                config.num_oos_scenarios, list(config.model_types))

    t_start = time.perf_counter()
    results = run_experiment(config)
    t_total = time.perf_counter() - t_start

    print(format_summary(results, config.model_types))
    print(f"\nTotal runtime: {t_total:.1f}s")

    save_results(results, output_dir)

    meta = {k: getattr(config, k) for k in config.__dataclass_fields__}
    meta["model_types"] = list(meta["model_types"])
    meta["total_runtime_seconds"] = t_total
    meta_path = os.path.join(output_dir, "oos_config.json")
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)

    report_path = os.path.join(output_dir, "oos_report.txt")
    with open(report_path, "w") as fh:
        fh.write(format_summary(results, config.model_types))

    logger.info("Done. Total time: %.1fs", t_total)


if __name__ == "__main__":
    main()
