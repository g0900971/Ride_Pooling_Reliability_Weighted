"""MC2c: K-validation for rolling-horizon setting.

Sweeps K=1,2,4,6 with N=150, M=100, T=30min, Integrated model only,
30 replications per K value.
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from experiments.run_experiment import (
    ExperimentConfig,
    run_rolling_experiment,
)
from src.config import InstanceConfig, SpeedConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


def _make_rolling_instance(
    num_riders: int,
    num_drivers: int,
    cluster_count: int,
    time_horizon: float = 30.1,
    opt_interval: float = 1.0,
) -> InstanceConfig:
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


def main():
    num_reps = 30
    base_seed = 42
    speed = SpeedConfig.default_10pt()
    output_dir = str(PROJECT_ROOT / "results" / "raw" / "exp_k_validation")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    k_values = [1, 2, 4, 6]
    model_types = ["Integrated"]

    all_results = []
    total_start = time.time()

    for k in k_values:
        logger.info("=" * 60)
        logger.info("K=%d: N=150, M=100, Integrated, %d reps", k, num_reps)
        logger.info("=" * 60)

        config = ExperimentConfig(
            experiment_name=f"k_validation_K{k}",
            instance=_make_rolling_instance(
                num_riders=150,
                num_drivers=100,
                cluster_count=k,
                time_horizon=30.1,
                opt_interval=1.0,
            ),
            speed=speed,
            model_types=model_types,
            num_replications=num_reps,
            base_seed=base_seed,
            mip_gap=1e-4,
            time_limit=300.0,
            output_dir=output_dir,
            saa_scenarios=50,
            cc_alpha=0.80,
        )

        k_start = time.time()
        results = run_rolling_experiment(config)
        k_elapsed = time.time() - k_start

        for r in results:
            r["K"] = k
        all_results.extend(results)

        logger.info("K=%d done in %.1fs (%d results)", k, k_elapsed, len(results))

    # Save combined results
    df = pd.DataFrame(all_results)
    out_file = f"{output_dir}/k_validation_results.csv"
    df.to_csv(out_file, index=False)
    logger.info("Saved %d rows to %s", len(df), out_file)

    # Print summary
    print("\n" + "=" * 70)
    print("K-Validation Summary (N=150, M=100, rolling horizon, 30 reps)")
    print("=" * 70)
    summary = df.groupby("K").agg(
        p_mean=("fulfillment_rate", lambda x: f"{x.mean()*100:.1f}"),
        p_std=("fulfillment_rate", lambda x: f"{x.std()*100:.1f}"),
        c_mean=("cancellation_rate", lambda x: f"{x.mean()*100:.1f}"),
        c_std=("cancellation_rate", lambda x: f"{x.std()*100:.1f}"),
        q_mean=("pooling_rate", lambda x: f"{x.mean()*100:.1f}"),
        q_std=("pooling_rate", lambda x: f"{x.std()*100:.1f}"),
        t_mean=("solve_time", lambda x: f"{x.mean():.3f}"),
        t_std=("solve_time", lambda x: f"{x.std():.3f}"),
    ).reset_index()

    print(f"{'K':>3}  {'p (%)':>12}  {'c (%)':>12}  {'q (%)':>12}  {'t (s)':>14}")
    print("-" * 60)
    for _, row in summary.iterrows():
        print(
            f"{row['K']:>3}  "
            f"{row['p_mean']:>5} ({row['p_std']:>4})  "
            f"{row['c_mean']:>5} ({row['c_std']:>4})  "
            f"{row['q_mean']:>5} ({row['q_std']:>4})  "
            f"{row['t_mean']:>6} ({row['t_std']:>5})"
        )

    total_elapsed = time.time() - total_start
    print(f"\nTotal wall time: {total_elapsed:.0f}s ({total_elapsed/60:.1f}min)")


if __name__ == "__main__":
    main()
