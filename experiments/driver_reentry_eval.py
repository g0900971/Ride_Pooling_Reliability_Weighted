#!/usr/bin/env python3
"""Compare rolling-horizon performance with and without driver re-entry.

Addresses reviewer comment R2-MC3 (no driver re-entry) and helps
investigate C2 (GreedyFeasible dominance in rolling-horizon).

Usage:
    python -m experiments.driver_reentry_eval --num-replications 10
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

# Ensure project root on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import InstanceConfig, SpeedConfig, default_instance_config
from src.instance_generator import generate_rolling_instance
from src.speed_distribution import SpeedDistribution
from src.dispatch.rolling_horizon import run_rolling_horizon
from src.data_types import ServiceType

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def run_single_replication(
    seed: int,
    config: InstanceConfig,
    speed_config: SpeedConfig,
    speed_dist: SpeedDistribution,
    model_types: list[str],
    reentry_modes: list[bool],
) -> list[dict]:
    """Run one replication for all model_type x reentry_mode combinations."""
    rng = np.random.default_rng(seed)
    riders, drivers, events = generate_rolling_instance(config, speed_config, rng)
    all_rider_ids = list(riders.keys())

    results = []
    for model_type in model_types:
        for reentry in reentry_modes:
            rng_run = np.random.default_rng(seed + 1000)
            t0 = time.perf_counter()
            sim = run_rolling_horizon(
                model_type=model_type,
                riders=riders,
                drivers=drivers,
                arrival_events=events,
                speed_dist=speed_dist,
                config=config,
                rng=rng_run,
                driver_reentry=reentry,
            )
            elapsed = time.perf_counter() - t0

            # Compute metrics (simulation-level, matching run_experiment.py)
            all_assignments = [
                a for er in sim.epoch_results for a in er.assignments
            ]
            matched_ids = {a.rider_id for a in all_assignments}
            fulfilled_ids = {a.rider_id for a in all_assignments if a.on_time}
            total_arrivals = len(riders)
            total_matched = len(matched_ids)
            total_fulfilled = len(fulfilled_ids)
            total_cancelled = total_matched - total_fulfilled
            fulfillment_rate = total_fulfilled / total_arrivals if total_arrivals > 0 else 0.0
            cancellation_rate = total_cancelled / total_matched if total_matched > 0 else 0.0
            num_pooled = sum(1 for a in all_assignments if a.service_type == ServiceType.POOLING)

            results.append({
                "seed": seed,
                "model": model_type,
                "reentry": reentry,
                "fulfillment": fulfillment_rate,
                "cancellation": cancellation_rate,
                "matched": total_matched,
                "fulfilled": total_fulfilled,
                "cancelled": total_cancelled,
                "orders": total_arrivals,
                "pooled": num_pooled,
                "time": elapsed,
            })
            label = "reentry" if reentry else "no-reentry"
            logger.info(
                f"  {model_type:20s} ({label:10s}, seed={seed}): "
                f"p={fulfillment_rate:.1%}, c={cancellation_rate:.1%}, "
                f"matched={total_matched}, pooled={num_pooled}"
            )

    return results


def main():
    parser = argparse.ArgumentParser(description="Driver re-entry evaluation")
    parser.add_argument("--num-replications", type=int, default=10)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--num-riders", type=int, default=30)
    parser.add_argument("--num-drivers", type=int, default=20)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["Integrated", "IntegratedTight", "GreedyFeasible", "Greedy", "OnlyHail"],
    )
    parser.add_argument("--output-dir", type=str, default="results/driver_reentry")
    args = parser.parse_args()

    config = InstanceConfig(
        num_riders=args.num_riders,
        num_drivers=args.num_drivers,
        time_horizon=30.1,
        opt_interval=1.0,
        rider_arrival_rate=float(args.num_riders),
        driver_arrival_rate=float(args.num_drivers),
        match_area=(3.0, 3.0),
        order_area=(15.0, 15.0),
        min_trip_distance=3.0,
        max_trip_distance=15.0,
        patience_range=(1.0, 10.0),
        discount_factor=0.85,
        cluster_count=4,
    )
    speed_config = SpeedConfig.default_10pt()
    speed_dist = SpeedDistribution.default_10pt()

    reentry_modes = [False, True]

    os.makedirs(args.output_dir, exist_ok=True)
    all_results = []

    t_total_start = time.perf_counter()
    for rep in range(args.num_replications):
        seed = args.base_seed + rep
        logger.info(f"Replication {rep+1}/{args.num_replications} (seed={seed})")
        rep_results = run_single_replication(
            seed=seed,
            config=config,
            speed_config=speed_config,
            speed_dist=speed_dist,
            model_types=args.models,
            reentry_modes=reentry_modes,
        )
        all_results.extend(rep_results)
    t_total = time.perf_counter() - t_total_start

    # Save CSV
    csv_path = os.path.join(args.output_dir, "driver_reentry_results.csv")
    fieldnames = list(all_results[0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)
    logger.info(f"Results saved to {csv_path} ({len(all_results)} rows)")

    # Summary table
    print("\n" + "=" * 100)
    print("DRIVER RE-ENTRY COMPARISON")
    print("=" * 100)
    print(f"\n{'Model':<20s} {'Reentry':<10s} {'p':>8s} {'c':>8s} {'Matched':>8s} {'Pooled':>8s} {'Time':>10s}")
    print("-" * 100)

    for model in args.models:
        for reentry in reentry_modes:
            rows = [r for r in all_results if r["model"] == model and r["reentry"] == reentry]
            if not rows:
                continue
            avg_p = np.mean([r["fulfillment"] for r in rows])
            avg_c = np.mean([r["cancellation"] for r in rows])
            avg_matched = np.mean([r["matched"] for r in rows])
            avg_pooled = np.mean([r["pooled"] for r in rows])
            avg_time = np.mean([r["time"] for r in rows])
            label = "Yes" if reentry else "No"
            print(
                f"{model:<20s} {label:<10s} {avg_p:>7.2%} {avg_c:>7.2%} "
                f"{avg_matched:>8.1f} {avg_pooled:>8.1f} {avg_time:>9.3f}s"
            )
        print()

    print("=" * 100)
    print(f"\nTotal runtime: {t_total:.1f}s")


if __name__ == "__main__":
    main()
