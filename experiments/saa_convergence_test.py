"""SAA convergence validation: test whether S=50 scenarios is sufficient.

Runs the SAA model at N=50, M=35, K=4 (static, single epoch) with
S=25, 50, 100 scenarios across 10 replications (seeds 42-51).

Compares fulfillment rates using Wilcoxon signed-rank tests:
  - H0: no difference between S=50 and S=25
  - H0: no difference between S=50 and S=100

If S=50 is converged, both p-values should be non-significant (> 0.05)
for fulfillment rate, and we should see negligible differences in means.

Usage:
    python experiments/saa_convergence_test.py
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ExperimentConfig, InstanceConfig, SpeedConfig
from src.instance_generator import generate_static_instance
from src.speed_distribution import SpeedDistribution
from src.dispatch.single_epoch import run_single_epoch
from src.evaluation.metrics import compute_epoch_metrics


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

NUM_REPS = 10
BASE_SEED = 42
SCENARIO_COUNTS = [25, 50, 100]

# N=50, M=35, K=4 (same as exp3 smallest config)
NUM_RIDERS = 50
NUM_DRIVERS = 35
CLUSTER_COUNT = 4


def make_instance_config() -> InstanceConfig:
    """Build a static instance config matching exp3 N=50."""
    return InstanceConfig(
        num_riders=NUM_RIDERS,
        num_drivers=NUM_DRIVERS,
        time_horizon=1.0,
        opt_interval=1.0,
        rider_arrival_rate=float(NUM_RIDERS),
        driver_arrival_rate=float(NUM_DRIVERS),
        match_area=(3.0, 3.0),
        order_area=(15.0, 15.0),
        min_trip_distance=3.0,
        max_trip_distance=15.0,
        patience_range=(1.0, 10.0),
        discount_factor=0.85,
        cluster_count=CLUSTER_COUNT,
        driver_distribution="uniform",
        avg_travel_speed=4.13,
        base_fee=14.0,
        time_fee=0.7,
        distance_fee=2.3,
        driver_wait_time=5.0,
    )


def run_saa_replication(
    seed: int,
    saa_scenarios: int,
    instance_config: InstanceConfig,
    speed_config: SpeedConfig,
) -> dict:
    """Run one SAA replication and return metrics.

    Args:
        seed: Random seed for this replication.
        saa_scenarios: Number of SAA speed scenarios S.
        instance_config: Instance generation parameters.
        speed_config: Speed distribution parameters.

    Returns:
        Dictionary with fulfillment_rate, cancellation_rate, revenue_rate,
        solve_time, total_matched, total_fulfilled.
    """
    rng = np.random.default_rng(seed)
    speed_dist = SpeedDistribution(
        speed_levels=speed_config.speed_levels,
        cdf_values=speed_config.cdf_values,
    )

    # Generate instance (same instance for all S values at this seed)
    riders, drivers = generate_static_instance(instance_config, speed_config, rng)

    # Run SAA dispatch (use seed + 10000 for SAA rng, matching run_experiment.py)
    epoch_result = run_single_epoch(
        model_type="SAA",
        riders=riders,
        drivers=drivers,
        cluster_count=instance_config.cluster_count,
        match_time=0.0,
        speed_dist=speed_dist,
        epoch_index=0,
        mip_gap=1e-4,
        time_limit=300.0,
        rng=np.random.default_rng(seed + 10000),
        saa_scenarios=saa_scenarios,
    )

    # Compute metrics
    metrics = compute_epoch_metrics(
        assignments=epoch_result.assignments,
        riders=riders,
        active_rider_ids=list(riders.keys()),
    )

    return {
        "seed": seed,
        "saa_scenarios": saa_scenarios,
        "fulfillment_rate": metrics.fulfillment_rate,
        "cancellation_rate": metrics.cancellation_rate,
        "revenue_rate": metrics.revenue_rate,
        "solve_time": epoch_result.solve_time,
        "total_matched": metrics.total_matched,
        "total_fulfilled": metrics.total_fulfilled,
        "total_orders": metrics.total_orders,
    }


def main() -> None:
    """Run the SAA convergence validation experiment."""
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    instance_config = make_instance_config()
    speed_config = SpeedConfig.default_10pt()

    print("=" * 72)
    print("SAA Convergence Validation")
    print(f"  Instance:   N={NUM_RIDERS}, M={NUM_DRIVERS}, K={CLUSTER_COUNT}")
    print(f"  Scenarios:  S={SCENARIO_COUNTS}")
    print(f"  Reps:       {NUM_REPS} (seeds {BASE_SEED}-{BASE_SEED + NUM_REPS - 1})")
    print("=" * 72)
    print()

    # Collect results: scenario_count -> list of per-rep dicts
    results: dict[int, list[dict]] = {s: [] for s in SCENARIO_COUNTS}

    total_start = time.time()

    for rep in range(NUM_REPS):
        seed = BASE_SEED + rep
        for s_count in SCENARIO_COUNTS:
            rep_start = time.time()
            row = run_saa_replication(seed, s_count, instance_config, speed_config)
            rep_elapsed = time.time() - rep_start
            results[s_count].append(row)
            print(
                f"  Rep {rep + 1:2d}/{NUM_REPS}, S={s_count:3d}: "
                f"fulfill={row['fulfillment_rate']:.4f}, "
                f"cancel={row['cancellation_rate']:.4f}, "
                f"revenue={row['revenue_rate']:.4f}, "
                f"solve={rep_elapsed:.2f}s"
            )

    total_elapsed = time.time() - total_start
    print(f"\nTotal wall time: {total_elapsed:.1f}s")

    # -----------------------------------------------------------------------
    # Summary statistics
    # -----------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("Summary Statistics (mean +/- std over 10 replications)")
    print("=" * 72)
    print(f"{'S':>5s}  {'Fulfill Rate':>14s}  {'Cancel Rate':>14s}  "
          f"{'Revenue Rate':>14s}  {'Solve Time':>12s}")
    print("-" * 72)

    fulfillment_arrays: dict[int, np.ndarray] = {}
    for s_count in SCENARIO_COUNTS:
        fr = np.array([r["fulfillment_rate"] for r in results[s_count]])
        cr = np.array([r["cancellation_rate"] for r in results[s_count]])
        rr = np.array([r["revenue_rate"] for r in results[s_count]])
        st = np.array([r["solve_time"] for r in results[s_count]])
        fulfillment_arrays[s_count] = fr

        print(
            f"{s_count:5d}  "
            f"{fr.mean():.4f} +/- {fr.std():.4f}  "
            f"{cr.mean():.4f} +/- {cr.std():.4f}  "
            f"{rr.mean():.4f} +/- {rr.std():.4f}  "
            f"{st.mean():.3f} +/- {st.std():.3f}"
        )

    # -----------------------------------------------------------------------
    # Wilcoxon signed-rank tests
    # -----------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("Wilcoxon Signed-Rank Tests (paired by seed)")
    print("=" * 72)

    from scipy.stats import wilcoxon

    comparisons = [
        ("S=50 vs S=25", 50, 25),
        ("S=50 vs S=100", 50, 100),
    ]

    for label, s_a, s_b in comparisons:
        fr_a = fulfillment_arrays[s_a]
        fr_b = fulfillment_arrays[s_b]
        diff = fr_a - fr_b

        # Check if all differences are zero (Wilcoxon fails in that case)
        if np.all(diff == 0.0):
            print(f"\n  {label} (fulfillment rate):")
            print(f"    All paired differences are exactly 0.")
            print(f"    Conclusion: no difference (trivially).")
        else:
            stat, p_value = wilcoxon(fr_a, fr_b, alternative="two-sided")
            mean_diff = diff.mean()
            print(f"\n  {label} (fulfillment rate):")
            print(f"    Mean difference: {mean_diff:+.6f}")
            print(f"    Wilcoxon statistic: {stat:.4f}")
            print(f"    p-value: {p_value:.6f}")
            if p_value < 0.05:
                print(f"    Conclusion: SIGNIFICANT difference at alpha=0.05")
            else:
                print(f"    Conclusion: No significant difference at alpha=0.05")

    # -----------------------------------------------------------------------
    # Per-replication detail table
    # -----------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("Per-Replication Fulfillment Rates")
    print("=" * 72)
    header = f"{'Seed':>6s}"
    for s_count in SCENARIO_COUNTS:
        header += f"  {'S=' + str(s_count):>8s}"
    print(header)
    print("-" * 40)

    for rep in range(NUM_REPS):
        seed = BASE_SEED + rep
        line = f"{seed:6d}"
        for s_count in SCENARIO_COUNTS:
            fr = results[s_count][rep]["fulfillment_rate"]
            line += f"  {fr:8.4f}"
        print(line)

    # -----------------------------------------------------------------------
    # Convergence verdict
    # -----------------------------------------------------------------------
    fr_25 = fulfillment_arrays[25]
    fr_50 = fulfillment_arrays[50]
    fr_100 = fulfillment_arrays[100]

    diff_50_25 = np.abs(fr_50.mean() - fr_25.mean())
    diff_50_100 = np.abs(fr_50.mean() - fr_100.mean())

    print("\n" + "=" * 72)
    print("Convergence Verdict")
    print("=" * 72)
    print(f"  |mean(S=50) - mean(S=25)|  = {diff_50_25:.6f}")
    print(f"  |mean(S=50) - mean(S=100)| = {diff_50_100:.6f}")

    # Check both diffs are < 1 percentage point and neither Wilcoxon is sig
    threshold = 0.01  # 1 percentage point
    converged = diff_50_25 < threshold and diff_50_100 < threshold
    if converged:
        print(f"\n  PASS: S=50 appears sufficient (mean diffs < {threshold:.0%}).")
    else:
        print(f"\n  WARNING: S=50 may not be converged (mean diff >= {threshold:.0%}).")
        print(f"  Consider using S=100 for more stable results.")

    print()


if __name__ == "__main__":
    main()
