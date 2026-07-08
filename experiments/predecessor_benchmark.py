"""Reviewer-3 major-comment-2 benchmark: Model_Predecessor vs. the paper models.

Runs the rolling-horizon benchmark (Tables 4-5 setting: T=30 min, 1-min epochs)
adding Model_Predecessor -- the Rong, Sun, Zhang & He (2024) satisficing
one-to-one matcher plus a naive pooling add-on -- as a fourth benchmark
alongside Model_Integrated, Model_Greedy and Model_Hailing (OnlyHail).

All four models are evaluated on the SAME per-seed instances (generated once
per replication seed inside ``run_rolling_experiment``) so the comparison is
paired and directly comparable.  The sweep varies:

  * demand-supply ratio      (num_riders / num_drivers),
  * rider patience window     ([1, 10] and [1, 5] minutes), and
  * driver spatial distribution (uniform / uneven),

mirroring the paper's Tables 4-5 experimental design.

Outputs (written under ``results/revision2/predecessor_benchmark/``):
  * ``predecessor_benchmark_raw.csv``     -- one row per (setting, seed, model)
  * ``predecessor_benchmark_summary.csv`` -- means over seeds per setting/model
  * ``predecessor_benchmark_env.json``    -- environment + run parameters
  * ``predecessor_benchmark_run.log``     -- human-readable run log / summary

Usage::

    python experiments/predecessor_benchmark.py                 # full sweep, 10 seeds
    python experiments/predecessor_benchmark.py --num-reps 3    # quick subset
    python experiments/predecessor_benchmark.py --quick         # 1 tiny setting, 2 seeds
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ExperimentConfig, InstanceConfig, SpeedConfig
from experiments.run_experiment import run_rolling_experiment

logger = logging.getLogger(__name__)

# Four benchmarks under comparison.  "Predecessor" is the new model.
MODEL_TYPES = ["Predecessor", "Integrated", "Greedy", "OnlyHail"]

# Metrics reported for every (setting, model), matching the existing pipeline.
SUMMARY_METRICS = [
    "fulfillment_rate",
    "matched_fulfillment_rate",
    "cancellation_rate",
    "revenue_rate",
    "avg_pickup_distance",
    "avg_detour_distance",
    "pooling_rate",
    "num_pooled_orders",
    "total_matched",
    "total_solve_time",
]


@dataclass(frozen=True)
class Setting:
    """One experimental cell of the sweep."""

    num_riders: int
    num_drivers: int
    patience: tuple[float, float]
    driver_distribution: str

    @property
    def label(self) -> str:
        pat = f"p{int(self.patience[0])}-{int(self.patience[1])}"
        ratio = self.num_riders / self.num_drivers
        return (
            f"N{self.num_riders}_M{self.num_drivers}_r{ratio:.2f}_"
            f"{pat}_{self.driver_distribution}"
        )


def build_settings(num_riders: int, quick: bool) -> list[Setting]:
    """Construct the sweep grid (Tables 4-5 design)."""
    if quick:
        return [Setting(num_riders, num_riders * 2 // 3, (1.0, 10.0), "uniform")]

    # Demand-supply ratios via the number of drivers at fixed demand.
    driver_counts = [
        int(round(num_riders / 1.25)),  # ratio 1.25
        int(round(num_riders / 1.50)),  # ratio 1.50
        int(round(num_riders / 2.00)),  # ratio 2.00
    ]
    patience_windows = [(1.0, 10.0), (1.0, 5.0)]
    distributions = ["uniform", "uneven"]

    settings: list[Setting] = []
    for num_drivers in driver_counts:
        for patience in patience_windows:
            for dist in distributions:
                settings.append(
                    Setting(num_riders, num_drivers, patience, dist)
                )
    return settings


def make_instance_config(setting: Setting, cluster_count: int) -> InstanceConfig:
    """Rolling-horizon instance config for a sweep cell (paper standard params)."""
    return InstanceConfig(
        num_riders=setting.num_riders,
        num_drivers=setting.num_drivers,
        time_horizon=30.1,
        opt_interval=1.0,
        rider_arrival_rate=float(setting.num_riders),
        driver_arrival_rate=float(setting.num_drivers),
        match_area=(3.0, 3.0),
        order_area=(15.0, 15.0),
        min_trip_distance=3.0,
        max_trip_distance=15.0,
        patience_range=setting.patience,
        discount_factor=0.85,
        cluster_count=cluster_count,
        driver_distribution=setting.driver_distribution,
        avg_travel_speed=4.13,
        base_fee=14.0,
        time_fee=0.7,
        distance_fee=2.3,
        driver_wait_time=5.0,
    )


def environment_info(num_reps: int, base_seed: int, settings: list[Setting]) -> dict:
    """Collect environment + run parameters for reproducibility."""
    info: dict = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "num_replications": num_reps,
        "base_seed": base_seed,
        "seeds": [base_seed + r for r in range(num_reps)],
        "model_types": MODEL_TYPES,
        "num_settings": len(settings),
        "settings": [s.label for s in settings],
        "predecessor_definition": (
            "Rong et al. (2024) satisficing one-to-one matching (global "
            "probability-weighted bipartite assignment, no clustering, no "
            "pooling awareness) followed by a naive distance-greedy pooling "
            "add-on accepting a secondary rider iff both primary and secondary "
            "pickups are on time under the driver's median (nominal) speed."
        ),
    }
    try:
        import gurobipy as gp

        info["gurobi_version"] = ".".join(str(v) for v in gp.gurobi.version())
    except Exception:  # pragma: no cover
        info["gurobi_version"] = "unavailable"
    try:
        import sklearn

        info["sklearn_version"] = sklearn.__version__
    except Exception:  # pragma: no cover
        info["sklearn_version"] = "unavailable"
    return info


def run_sweep(
    settings: list[Setting],
    num_reps: int,
    base_seed: int,
    cluster_count: int,
    mip_gap: float,
    time_limit: float,
) -> list[dict]:
    """Run every setting for all models and return tagged per-replication rows."""
    all_rows: list[dict] = []
    for idx, setting in enumerate(settings, 1):
        logger.info(
            "=== Setting %d/%d: %s (models=%s, reps=%d) ===",
            idx, len(settings), setting.label, MODEL_TYPES, num_reps,
        )
        config = ExperimentConfig(
            experiment_name=f"predecessor_{setting.label}",
            instance=make_instance_config(setting, cluster_count),
            speed=SpeedConfig.default_10pt(),
            model_types=MODEL_TYPES,
            num_replications=num_reps,
            base_seed=base_seed,
            mip_gap=mip_gap,
            time_limit=time_limit,
        )
        t0 = time.perf_counter()
        rows = run_rolling_experiment(config)
        logger.info("  done in %.1fs (%d rows)", time.perf_counter() - t0, len(rows))

        for row in rows:
            row["setting"] = setting.label
            row["demand_supply_ratio"] = setting.num_riders / setting.num_drivers
            row["patience_min"] = setting.patience[0]
            row["patience_max"] = setting.patience[1]
            row["driver_distribution"] = setting.driver_distribution
        all_rows.extend(rows)
    return all_rows


def summarize(rows: list[dict]) -> list[dict]:
    """Aggregate raw rows into per-(setting, model) means over seeds."""
    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        key = (row["setting"], row["model_type"])
        grouped.setdefault(key, []).append(row)

    summary: list[dict] = []
    for (setting, model), group in sorted(grouped.items()):
        out = {
            "setting": setting,
            "model_type": model,
            "num_seeds": len(group),
            "demand_supply_ratio": group[0]["demand_supply_ratio"],
            "patience_min": group[0]["patience_min"],
            "patience_max": group[0]["patience_max"],
            "driver_distribution": group[0]["driver_distribution"],
        }
        for metric in SUMMARY_METRICS:
            values = [float(r.get(metric, 0.0)) for r in group]
            out[f"{metric}_mean"] = statistics.fmean(values)
            out[f"{metric}_std"] = (
                statistics.pstdev(values) if len(values) > 1 else 0.0
            )
        summary.append(out)
    return summary


def save_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Wrote %s (%d rows)", path, len(rows))


def format_report(summary: list[dict]) -> str:
    """Build a compact human-readable comparison table (means over seeds)."""
    lines = [
        "=" * 118,
        "MODEL_PREDECESSOR BENCHMARK - rolling horizon (T=30 min, 1-min epochs), means over seeds",
        "=" * 118,
        f"{'Setting':<34s} {'Model':<12s} {'Fulfil':>7s} {'MFulf':>7s} "
        f"{'Cancel':>7s} {'Revenue':>7s} {'PickupD':>7s} {'Detour':>7s} "
        f"{'Pool%':>6s} {'Time(s)':>8s}",
        "-" * 118,
    ]
    last_setting = None
    for row in summary:
        if last_setting is not None and row["setting"] != last_setting:
            lines.append("-" * 118)
        last_setting = row["setting"]
        lines.append(
            f"{row['setting']:<34s} {row['model_type']:<12s} "
            f"{row['fulfillment_rate_mean']:>7.3f} "
            f"{row['matched_fulfillment_rate_mean']:>7.3f} "
            f"{row['cancellation_rate_mean']:>7.3f} "
            f"{row['revenue_rate_mean']:>7.3f} "
            f"{row['avg_pickup_distance_mean']:>7.3f} "
            f"{row['avg_detour_distance_mean']:>7.3f} "
            f"{row['pooling_rate_mean']:>6.3f} "
            f"{row['total_solve_time_mean']:>8.3f}"
        )
    lines.append("=" * 118)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-riders", type=int, default=150)
    parser.add_argument("--num-reps", type=int, default=10)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--cluster-count", type=int, default=4)
    parser.add_argument("--mip-gap", type=float, default=1e-4)
    parser.add_argument("--time-limit", type=float, default=300.0)
    parser.add_argument("--quick", action="store_true",
                        help="One tiny setting, override reps to 2.")
    parser.add_argument(
        "--output-dir", type=str,
        default=str(PROJECT_ROOT / "results" / "revision2" / "predecessor_benchmark"),
    )
    args = parser.parse_args(argv)

    num_reps = 2 if args.quick else args.num_reps
    settings = build_settings(args.num_riders, args.quick)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Predecessor benchmark: %d settings x %d seeds x %d models",
                len(settings), num_reps, len(MODEL_TYPES))

    env = environment_info(num_reps, args.base_seed, settings)
    (output_dir / "predecessor_benchmark_env.json").write_text(
        json.dumps(env, indent=2, default=str)
    )

    t_start = time.perf_counter()
    rows = run_sweep(
        settings, num_reps, args.base_seed, args.cluster_count,
        args.mip_gap, args.time_limit,
    )
    total_time = time.perf_counter() - t_start

    summary = summarize(rows)
    save_csv(rows, output_dir / "predecessor_benchmark_raw.csv")
    save_csv(summary, output_dir / "predecessor_benchmark_summary.csv")

    report = format_report(summary)
    print(report)
    print(f"\nTotal runtime: {total_time:.1f}s")

    log_text = (
        f"Predecessor benchmark run\n"
        f"total_runtime_seconds: {total_time:.1f}\n"
        f"settings: {len(settings)}  seeds: {num_reps}  "
        f"base_seed: {args.base_seed}\n\n"
        f"{json.dumps(env, indent=2, default=str)}\n\n{report}\n"
    )
    (output_dir / "predecessor_benchmark_run.log").write_text(log_text)
    logger.info("Done. Outputs in %s", output_dir)


if __name__ == "__main__":
    main()
