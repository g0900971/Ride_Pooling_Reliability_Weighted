"""mC3: N=500 scalability remedies with 30 replications.

Tests K=12 (baseline), K=16, K=20 at N=500, M=350, static single-epoch,
Integrated model only. Also tests K=12 with 60s time limit.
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
    run_static_experiment,
)
from src.config import InstanceConfig, SpeedConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


def _make_static_instance(
    num_riders: int,
    num_drivers: int,
    cluster_count: int,
) -> InstanceConfig:
    return InstanceConfig(
        num_riders=num_riders,
        num_drivers=num_drivers,
        time_horizon=1.0,
        opt_interval=1.0,
        rider_arrival_rate=0.0,
        driver_arrival_rate=0.0,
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
    output_dir = str(PROJECT_ROOT / "results" / "raw" / "exp_n500_remedies")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Configurations: (K, time_limit, label)
    configurations = [
        (12, 300.0, "K12_baseline"),
        (16, 300.0, "K16"),
        (20, 300.0, "K20"),
        (12, 60.0, "K12_timelimit60"),
        (16, 60.0, "K16_timelimit60"),
    ]

    all_results = []
    total_start = time.time()

    for k, tl, label in configurations:
        logger.info("=" * 60)
        logger.info(
            "N=500, M=350, K=%d, time_limit=%.0fs, label=%s, %d reps",
            k, tl, label, num_reps,
        )
        logger.info("=" * 60)

        config = ExperimentConfig(
            experiment_name=f"n500_remedy_{label}",
            instance=_make_static_instance(500, 350, k),
            speed=speed,
            model_types=["Integrated"],
            num_replications=num_reps,
            base_seed=base_seed,
            mip_gap=1e-4,
            time_limit=tl,
            output_dir=output_dir,
            saa_scenarios=50,
            cc_alpha=0.80,
        )

        start = time.time()
        results = run_static_experiment(config)
        elapsed = time.time() - start

        for r in results:
            r["K"] = k
            r["time_limit"] = tl
            r["config_label"] = label
        all_results.extend(results)

        logger.info("%s done in %.1fs (%d results)", label, elapsed, len(results))

    # Save combined results
    df = pd.DataFrame(all_results)
    out_file = f"{output_dir}/n500_remedies_results.csv"
    df.to_csv(out_file, index=False)
    logger.info("Saved %d rows to %s", len(df), out_file)

    # Print summary
    print("\n" + "=" * 70)
    print("N=500 Scalability Remedies Summary (30 reps, Integrated model)")
    print("=" * 70)
    for label_val in df["config_label"].unique():
        sub = df[df["config_label"] == label_val]
        p = sub["fulfillment_rate"]
        t = sub["solve_time"]
        g = sub["mip_gap"] if "mip_gap" in sub.columns else None
        print(
            f"  {label_val:>20}: "
            f"p={p.mean()*100:.1f}% ({p.std()*100:.1f}), "
            f"t={t.mean():.1f}s ({t.std():.1f}), "
            f"gap={g.mean():.4f}" if g is not None else ""
        )

    total_elapsed = time.time() - total_start
    print(f"\nTotal wall time: {total_elapsed:.0f}s ({total_elapsed/3600:.1f}h)")


if __name__ == "__main__":
    main()
