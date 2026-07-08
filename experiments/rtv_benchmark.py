"""Reviewer-1 / Reviewer-3 benchmark: Model_RTV (Alonso-Mora et al. 2017)
versus our two-stage Model_Integrated.

This script answers two reviewer requests directly:

  * Reviewer 1 ("a comparison with Alonso-Mora et al. (2017) is absolutely
    crucial"), and
  * Reviewer 3 ("... at least for smaller instances. If the RTV benchmark does
    not scale, that itself is useful evidence and can help justify the paper's
    decomposition approach").

It runs a **static single-epoch** comparison on **paired instances** (every
model sees the identical generated instance per seed) and reports both
in-sample and **out-of-sample** (OOS) metrics.  RTV plans deterministically at
the expected speed E[V]; the fair yardstick is therefore to re-evaluate every
model's committed assignment under 1000 random speed draws from the empirical
CDF (identical Monte-Carlo methodology as the paper's other benchmarks).

Two experiments:

1. ``quality``  -- N in {30, 50}, M = 0.7N, patience [1, 10].  Compares
   Model_RTV, Model_Integrated (two-stage, K=4) and K=1 Integrated (no
   clustering) on OOS fulfillment / cancellation / revenue, pooling rate and
   solve time.
2. ``scalability`` -- N in {50, 100, 200, 400, 800}, M = 0.7N.  Measures RTV
   RV+RTV graph-construction time and ILP solve time versus the two-stage total
   time, and records RTV graph sizes (RV edges, feasible trips).  A 300 s
   budget is imposed on graph construction and on each solve; any timeout is
   recorded precisely as a scalability result.

Outputs (under ``results/revision2/rtv/``):
  * ``rtv_quality_raw.csv`` / ``rtv_quality_summary.csv``
  * ``rtv_scalability_raw.csv`` / ``rtv_scalability_summary.csv``
  * ``rtv_benchmark_env.json``
  * ``rtv_benchmark_run.log``

Usage::

    python experiments/rtv_benchmark.py                     # full run
    python experiments/rtv_benchmark.py --quality-seeds 20  # quality only detail
    python experiments/rtv_benchmark.py --quick             # fast smoke run
    python experiments/rtv_benchmark.py --only quality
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
from typing import Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import InstanceConfig, SpeedConfig
from src.data_types import Assignment, Driver, Rider, ServiceType
from src.distances import compute_all_distances
from src.evaluation.oos_evaluation import evaluate_assignments_oos
from src.instance_generator import generate_static_instance
from src.speed_distribution import SpeedDistribution
from src.models.rtv_model import run_rtv_dispatch
from src.dispatch.single_epoch import run_single_epoch

logger = logging.getLogger(__name__)

DISCOUNT = 0.85
OOS_SCENARIOS = 1000
DEFAULT_TIME_LIMIT = 300.0


# ---------------------------------------------------------------------------
# Instance configuration
# ---------------------------------------------------------------------------

def make_instance_config(num_riders: int, num_drivers: int) -> InstanceConfig:
    """Static-instance config with the paper's standard spatial/pricing params.

    Patience is fixed to [1, 10] minutes and the driver distribution is uniform,
    matching the quality/scalability comparison specification.
    """
    return InstanceConfig(
        num_riders=num_riders,
        num_drivers=num_drivers,
        time_horizon=30.1,
        opt_interval=1.0,
        rider_arrival_rate=float(num_riders),
        driver_arrival_rate=float(num_drivers),
        match_area=(3.0, 3.0),
        order_area=(15.0, 15.0),
        min_trip_distance=3.0,
        max_trip_distance=15.0,
        patience_range=(1.0, 10.0),
        discount_factor=DISCOUNT,
        cluster_count=4,
        driver_distribution="uniform",
        avg_travel_speed=4.13,
        base_fee=14.0,
        time_fee=0.7,
        distance_fee=2.3,
        driver_wait_time=5.0,
    )


# ---------------------------------------------------------------------------
# Out-of-sample metric computation (shared across all models)
# ---------------------------------------------------------------------------

def _pooled_driver_ids(assignments: list[Assignment]) -> set[int]:
    """Drivers carrying two riders (a pooled trip), whose fares are discounted.

    A driver is pooled if it has any POOLING assignment or if any of its
    assignments references a pooling partner.
    """
    pooled: set[int] = set()
    for a in assignments:
        if a.service_type == ServiceType.POOLING or a.pooling_partner_id != -1:
            pooled.add(a.driver_id)
    return pooled


def compute_oos_summary(
    assignments: list[Assignment],
    riders: dict[int, Rider],
    active_rider_ids: list[int],
    speed_dist: SpeedDistribution,
    match_time: float,
    oos_seed: int,
    num_scenarios: int = OOS_SCENARIOS,
) -> dict:
    """Evaluate an assignment out-of-sample under stochastic speeds.

    On-time flags are drawn with :func:`evaluate_assignments_oos` (the repo's
    established Monte-Carlo methodology, applied identically to every model so
    the comparison is fair).  Revenue is the expected realised fare under the
    OOS on-time rates, applying the ``theta`` pooled-fare discount to BOTH
    riders of any pooled trip and the full fare to solo riders.

    Args:
        assignments: Committed assignments from a model.
        riders: Mapping rider_id -> Rider.
        active_rider_ids: Rider IDs requesting service this epoch.
        speed_dist: Stochastic empirical speed distribution.
        match_time: Dispatch time (minutes).
        oos_seed: Seed for the Monte-Carlo draws (shared across models per
            instance for a paired comparison).
        num_scenarios: Number of speed draws per assignment.

    Returns:
        Dictionary of OOS metrics (fulfillment, cancellation, revenue rate,
        pooling rate, counts).
    """
    total_orders = len(active_rider_ids)
    total_revenue = sum(riders[rid].reward for rid in active_rider_ids)

    oos = evaluate_assignments_oos(
        assignments=assignments,
        riders=riders,
        active_rider_ids=active_rider_ids,
        speed_dist=speed_dist,
        match_time=match_time,
        num_scenarios=num_scenarios,
        rng=np.random.default_rng(oos_seed),
    )

    pooled_drivers = _pooled_driver_ids(assignments)
    num_pooled = sum(1 for a in assignments if a.service_type == ServiceType.POOLING)
    num_matched = len({a.rider_id for a in assignments})

    # Expected realised revenue = sum_a P(on-time)_a * fare_a.
    realised_revenue = 0.0
    for a, rate in zip(assignments, oos.per_assignment_oos_rate):
        base = riders[a.rider_id].reward
        fare = DISCOUNT * base if a.driver_id in pooled_drivers else base
        realised_revenue += rate * fare

    revenue_rate = realised_revenue / total_revenue if total_revenue > 0 else 0.0

    return {
        "num_orders": total_orders,
        "num_matched": num_matched,
        "num_pooled": num_pooled,
        "pooling_rate": num_pooled / num_matched if num_matched > 0 else 0.0,
        "oos_fulfillment_rate": oos.oos_fulfillment_rate,
        "oos_cancellation_rate": oos.oos_cancellation_rate,
        "oos_fulfilled": oos.oos_fulfilled,
        "insample_cancellation_rate": oos.insample_cancellation_rate,
        "revenue_rate": revenue_rate,
        "realised_revenue": realised_revenue,
        "avg_pickup_distance": (
            float(np.mean([a.pickup_distance for a in assignments]))
            if assignments else 0.0
        ),
    }


# ---------------------------------------------------------------------------
# Per-instance model runners
# ---------------------------------------------------------------------------

def _speed_config_from(speed: SpeedDistribution) -> SpeedConfig:
    """Build the SpeedConfig the instance generator needs from a distribution."""
    return SpeedConfig(
        speed_levels=speed.speed_levels.tolist(),
        cdf_values=speed.cdf_values.tolist(),
        speed_pmf=speed.pmf.tolist(),
    )


# Memory-safety caps for the RTV pipeline on a ~15 GB machine.  Above these
# thresholds the trip enumeration / assignment ILP is recorded as a scalability
# failure rather than being built (which would exhaust RAM).  See rtv_model.py.
MAX_TRIPS = 3_000_000
MAX_TRIP_VARS = 1_200_000


def run_rtv_on_instance(
    riders: dict[int, Rider],
    drivers: dict[int, Driver],
    speed: SpeedDistribution,
    time_limit: float,
    mip_gap: float,
    graph_time_limit: float = DEFAULT_TIME_LIMIT,
) -> tuple[list[Assignment], dict, float]:
    """Run Model_RTV, returning (assignments, stats, wall_time)."""
    distances = compute_all_distances(riders, drivers)
    t0 = time.perf_counter()
    assignments, stats = run_rtv_dispatch(
        riders=riders,
        drivers=drivers,
        distances=distances,
        speed_dist=speed,
        match_time=0.0,
        discount=DISCOUNT,
        time_limit=time_limit,
        graph_time_limit=graph_time_limit,
        mip_gap=mip_gap,
        max_trips=MAX_TRIPS,
        max_trip_vars=MAX_TRIP_VARS,
    )
    wall = time.perf_counter() - t0
    return assignments, stats, wall


def run_integrated_on_instance(
    riders: dict[int, Rider],
    drivers: dict[int, Driver],
    speed: SpeedDistribution,
    cluster_count: int,
    time_limit: float,
    mip_gap: float,
) -> tuple[list[Assignment], float, float]:
    """Run our two-stage Model_Integrated (the canonical pipeline).

    Uses the project's ``run_single_epoch`` controller (read-only) with the
    given cluster count (K=4 for the proposed model, K=1 for no clustering).

    Returns:
        ``(assignments, solve_time, mip_gap)``.
    """
    epoch = run_single_epoch(
        model_type="Integrated",
        riders=riders,
        drivers=drivers,
        cluster_count=cluster_count,
        match_time=0.0,
        speed_dist=speed,
        mip_gap=mip_gap,
        time_limit=time_limit,
    )
    return epoch.assignments, epoch.solve_time, epoch.mip_gap


# ---------------------------------------------------------------------------
# Experiment 1: solution quality
# ---------------------------------------------------------------------------

QUALITY_MODELS = ["RTV", "Integrated_K4", "Integrated_K1"]


def run_quality_experiment(
    num_riders_list: list[int],
    num_seeds: int,
    base_seed: int,
    mip_gap: float,
    time_limit: float,
) -> list[dict]:
    """Paired-instance quality comparison (Experiment 1 + 3)."""
    rows: list[dict] = []
    speed = SpeedDistribution.default_10pt()
    speed_cfg = _speed_config_from(speed)

    for num_riders in num_riders_list:
        num_drivers = int(round(0.7 * num_riders))
        cfg = make_instance_config(num_riders, num_drivers)
        logger.info(
            "=== QUALITY N=%d M=%d, %d seeds ===", num_riders, num_drivers, num_seeds
        )
        for rep in range(num_seeds):
            seed = base_seed + rep
            rng = np.random.default_rng(seed)
            riders, drivers = generate_static_instance(cfg, speed_cfg, rng)
            active_ids = sorted(riders.keys())
            oos_seed = 900_000 + seed  # shared across models -> paired OOS

            # --- Model_RTV ---
            rtv_asg, rtv_stats, rtv_wall = run_rtv_on_instance(
                riders, drivers, speed, time_limit, mip_gap
            )
            rtv_metrics = compute_oos_summary(
                rtv_asg, riders, active_ids, speed, 0.0, oos_seed
            )
            rows.append(_quality_row(
                num_riders, num_drivers, seed, "RTV", rtv_metrics,
                solve_time=rtv_stats["solve_time"],
                graph_time=rtv_stats["graph_time"],
                ilp_time=rtv_stats["ilp_runtime"],
                num_trips=rtv_stats["num_trips"],
                planned_objective=rtv_stats["objective"],
            ))

            # --- Model_Integrated K=4 ---
            k4_asg, k4_time, _ = run_integrated_on_instance(
                riders, drivers, speed, 4, time_limit, mip_gap
            )
            k4_metrics = compute_oos_summary(
                k4_asg, riders, active_ids, speed, 0.0, oos_seed
            )
            rows.append(_quality_row(
                num_riders, num_drivers, seed, "Integrated_K4", k4_metrics,
                solve_time=k4_time, graph_time=0.0, ilp_time=0.0,
                num_trips=0, planned_objective=0.0,
            ))

            # --- Model_Integrated K=1 (no clustering) ---
            k1_asg, k1_time, _ = run_integrated_on_instance(
                riders, drivers, speed, 1, time_limit, mip_gap
            )
            k1_metrics = compute_oos_summary(
                k1_asg, riders, active_ids, speed, 0.0, oos_seed
            )
            rows.append(_quality_row(
                num_riders, num_drivers, seed, "Integrated_K1", k1_metrics,
                solve_time=k1_time, graph_time=0.0, ilp_time=0.0,
                num_trips=0, planned_objective=0.0,
            ))

            logger.info(
                "  seed %d: RTV ful=%.3f can=%.3f rev=%.3f t=%.2fs | "
                "K4 ful=%.3f can=%.3f rev=%.3f t=%.2fs",
                seed, rtv_metrics["oos_fulfillment_rate"],
                rtv_metrics["oos_cancellation_rate"], rtv_metrics["revenue_rate"],
                rtv_stats["solve_time"], k4_metrics["oos_fulfillment_rate"],
                k4_metrics["oos_cancellation_rate"], k4_metrics["revenue_rate"], k4_time,
            )
    return rows


def _quality_row(
    num_riders: int, num_drivers: int, seed: int, model: str, metrics: dict,
    solve_time: float, graph_time: float, ilp_time: float,
    num_trips: int, planned_objective: float,
) -> dict:
    return {
        "num_riders": num_riders,
        "num_drivers": num_drivers,
        "seed": seed,
        "model": model,
        "oos_fulfillment_rate": metrics["oos_fulfillment_rate"],
        "oos_cancellation_rate": metrics["oos_cancellation_rate"],
        "revenue_rate": metrics["revenue_rate"],
        "pooling_rate": metrics["pooling_rate"],
        "num_matched": metrics["num_matched"],
        "num_pooled": metrics["num_pooled"],
        "avg_pickup_distance": metrics["avg_pickup_distance"],
        "solve_time": solve_time,
        "graph_time": graph_time,
        "ilp_time": ilp_time,
        "num_trips": num_trips,
        "planned_objective": planned_objective,
    }


# ---------------------------------------------------------------------------
# Experiment 2: scalability
# ---------------------------------------------------------------------------

# Per-N seed schedule: large instances are expensive (both RTV enumeration and
# the two-stage dense-cluster MIPs), so fewer replications are run there.  A
# flat override is available via --scalability-seeds.
_SCALABILITY_SEED_SCHEDULE = {50: 5, 100: 5, 200: 3, 400: 3, 800: 3}


def run_scalability_experiment(
    num_riders_list: list[int],
    base_seed: int,
    mip_gap: float,
    rtv_time_limit: float,
    twostage_time_limit: float,
    flat_seeds: Optional[int] = None,
) -> list[dict]:
    """RTV vs two-stage scalability (Experiment 2).

    Args:
        num_riders_list: Instance sizes N.
        base_seed: First seed; replication r uses base_seed + r.
        mip_gap: Relative MIP gap tolerance.
        rtv_time_limit: Budget (s) for RTV graph construction and the ILP.
        twostage_time_limit: Per-stage budget (s) for the two-stage pipeline
            (kept modest so the large-N comparison remains bounded; a hit is
            recorded via ``twostage_mip_gap`` / ``twostage_hit_limit``).
        flat_seeds: If given, overrides the per-N seed schedule.
    """
    rows: list[dict] = []
    speed = SpeedDistribution.default_10pt()
    speed_cfg = _speed_config_from(speed)

    for num_riders in num_riders_list:
        num_drivers = int(round(0.7 * num_riders))
        num_seeds = flat_seeds or _SCALABILITY_SEED_SCHEDULE.get(num_riders, 3)
        cfg = make_instance_config(num_riders, num_drivers)
        logger.info(
            "=== SCALABILITY N=%d M=%d, %d seeds ===", num_riders, num_drivers, num_seeds
        )
        for rep in range(num_seeds):
            seed = base_seed + rep
            rng = np.random.default_rng(seed)
            riders, drivers = generate_static_instance(cfg, speed_cfg, rng)

            # --- RTV ---
            _, rtv_stats, rtv_wall = run_rtv_on_instance(
                riders, drivers, speed, rtv_time_limit, mip_gap,
                graph_time_limit=rtv_time_limit,
            )

            # --- Two-stage Integrated K=4 (total time) ---
            _, k4_time, k4_gap = run_integrated_on_instance(
                riders, drivers, speed, 4, twostage_time_limit, mip_gap
            )

            rows.append({
                "num_riders": num_riders,
                "num_drivers": num_drivers,
                "seed": seed,
                "rtv_graph_time": rtv_stats["graph_time"],
                "rtv_rv_time": rtv_stats["rv_time"],
                "rtv_rtv_time": rtv_stats["rtv_time"],
                "rtv_ilp_time": rtv_stats["ilp_runtime"],
                "rtv_total_time": rtv_stats["solve_time"],
                "rtv_num_rv_edges": rtv_stats["num_rv_rider_vehicle"],
                "rtv_num_rr_edges": rtv_stats["num_rv_rider_rider"],
                "rtv_num_trips": rtv_stats["num_trips"],
                "rtv_num_trips_size2": rtv_stats["num_trips_size2"],
                "rtv_num_matched": rtv_stats["num_matched"],
                "rtv_mip_gap": rtv_stats["mip_gap"],
                "rtv_status": rtv_stats["status"],
                "rtv_graph_timed_out": rtv_stats["graph_timed_out"],
                "rtv_vehicles_processed": rtv_stats["vehicles_processed"],
                "rtv_failed": (
                    rtv_stats["graph_timed_out"]
                    or rtv_stats["status"] in {"trip_limit_exceeded", "no_solution"}
                ),
                "twostage_total_time": k4_time,
                "twostage_mip_gap": k4_gap,
                "twostage_hit_limit": k4_gap > mip_gap + 1e-9,
            })
            logger.info(
                "  seed %d: RTV graph=%.2fs ilp=%.2fs trips=%d status=%s "
                "(timeout=%s) | two-stage=%.2fs gap=%.4f",
                seed, rtv_stats["graph_time"], rtv_stats["ilp_runtime"],
                rtv_stats["num_trips"], rtv_stats["status"],
                rtv_stats["graph_timed_out"], k4_time, k4_gap,
            )
    return rows


# ---------------------------------------------------------------------------
# Summaries & reporting
# ---------------------------------------------------------------------------

def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = statistics.fmean(values)
    std = statistics.pstdev(values) if len(values) > 1 else 0.0
    return mean, std


def summarize_quality(rows: list[dict]) -> list[dict]:
    metrics = [
        "oos_fulfillment_rate", "oos_cancellation_rate", "revenue_rate",
        "pooling_rate", "num_matched", "num_pooled", "avg_pickup_distance",
        "solve_time", "graph_time", "ilp_time", "num_trips",
    ]
    grouped: dict[tuple[int, str], list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["num_riders"], row["model"]), []).append(row)

    summary: list[dict] = []
    for (num_riders, model), group in sorted(grouped.items()):
        out = {
            "num_riders": num_riders,
            "num_drivers": group[0]["num_drivers"],
            "model": model,
            "num_seeds": len(group),
        }
        for metric in metrics:
            mean, std = _mean_std([float(r[metric]) for r in group])
            out[f"{metric}_mean"] = mean
            out[f"{metric}_std"] = std
        summary.append(out)
    return summary


def summarize_scalability(rows: list[dict]) -> list[dict]:
    metrics = [
        "rtv_graph_time", "rtv_ilp_time", "rtv_total_time",
        "rtv_num_rv_edges", "rtv_num_rr_edges", "rtv_num_trips",
        "rtv_num_trips_size2", "rtv_num_matched", "twostage_total_time",
    ]
    grouped: dict[int, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["num_riders"], []).append(row)

    summary: list[dict] = []
    for num_riders, group in sorted(grouped.items()):
        out = {
            "num_riders": num_riders,
            "num_drivers": group[0]["num_drivers"],
            "num_seeds": len(group),
            "rtv_failures": sum(1 for r in group if r["rtv_failed"]),
            "rtv_graph_timeouts": sum(1 for r in group if r["rtv_graph_timed_out"]),
            "rtv_trip_limit_exceeded": sum(
                1 for r in group if r["rtv_status"] == "trip_limit_exceeded"
            ),
            "rtv_ilp_time_limit_hits": sum(
                1 for r in group if r["rtv_status"] == "time_limit"
            ),
            "twostage_limit_hits": sum(1 for r in group if r["twostage_hit_limit"]),
            "rtv_status_mode": max(
                {r["rtv_status"] for r in group},
                key=lambda s: sum(1 for r in group if r["rtv_status"] == s),
            ),
        }
        for metric in metrics:
            mean, std = _mean_std([float(r[metric]) for r in group])
            out[f"{metric}_mean"] = mean
            out[f"{metric}_std"] = std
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


def format_quality_report(summary: list[dict]) -> str:
    lines = [
        "=" * 104,
        "MODEL_RTV QUALITY (static single-epoch, paired instances, OOS over "
        f"{OOS_SCENARIOS} speed draws) - mean(std)",
        "=" * 104,
        f"{'N':>4s} {'Model':<14s} {'OOS_Fulfil':>16s} {'OOS_Cancel':>16s} "
        f"{'Revenue':>16s} {'Pool%':>13s} {'Solve(s)':>14s}",
        "-" * 104,
    ]
    last_n = None
    for row in summary:
        if last_n is not None and row["num_riders"] != last_n:
            lines.append("-" * 104)
        last_n = row["num_riders"]
        lines.append(
            f"{row['num_riders']:>4d} {row['model']:<14s} "
            f"{row['oos_fulfillment_rate_mean']:>7.3f}({row['oos_fulfillment_rate_std']:.3f}) "
            f"{row['oos_cancellation_rate_mean']:>7.3f}({row['oos_cancellation_rate_std']:.3f}) "
            f"{row['revenue_rate_mean']:>7.3f}({row['revenue_rate_std']:.3f}) "
            f"{row['pooling_rate_mean']:>5.3f}({row['pooling_rate_std']:.3f}) "
            f"{row['solve_time_mean']:>6.2f}({row['solve_time_std']:.2f})"
        )
    lines.append("=" * 104)
    return "\n".join(lines)


def format_scalability_report(summary: list[dict]) -> str:
    lines = [
        "=" * 118,
        "MODEL_RTV SCALABILITY (static single-epoch, M=0.7N) - mean(std); "
        "budget 300s per graph/solve",
        "=" * 118,
        f"{'N':>4s} {'M':>4s} {'RTV_graph(s)':>16s} {'RTV_ilp(s)':>15s} "
        f"{'#RVedges':>13s} {'#trips':>16s} {'TwoStage(s)':>15s} "
        f"{'RTVfail':>8s} {'RTVstatus':>16s}",
        "-" * 118,
    ]
    for row in summary:
        lines.append(
            f"{row['num_riders']:>4d} {row['num_drivers']:>4d} "
            f"{row['rtv_graph_time_mean']:>7.2f}({row['rtv_graph_time_std']:.2f}) "
            f"{row['rtv_ilp_time_mean']:>6.2f}({row['rtv_ilp_time_std']:.2f}) "
            f"{row['rtv_num_rv_edges_mean']:>8.0f}({row['rtv_num_rv_edges_std']:.0f}) "
            f"{row['rtv_num_trips_mean']:>10.0f}({row['rtv_num_trips_std']:.0f}) "
            f"{row['twostage_total_time_mean']:>7.2f}({row['twostage_total_time_std']:.2f}) "
            f"{row['rtv_failures']:>3d}/{row['num_seeds']:<3d} "
            f"{row['rtv_status_mode']:>16s}"
        )
    lines.append("=" * 118)
    return "\n".join(lines)


def environment_info(args: argparse.Namespace) -> dict:
    info: dict = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "discount_theta": DISCOUNT,
        "oos_scenarios": OOS_SCENARIOS,
        "quality_seeds": args.quality_seeds,
        "scalability_seeds": args.scalability_seeds,
        "base_seed": args.base_seed,
        "time_limit": args.time_limit,
        "mip_gap": args.mip_gap,
        "quality_num_riders": args.quality_num_riders,
        "scalability_num_riders": args.scalability_num_riders,
        "rtv_reference": "Alonso-Mora, Samaranayake, Wallar, Frazzoli, Rus (2017), PNAS 114(3):462-467",
        "rtv_adaptations": (
            "capacity 2 (size-1 + size-2 trips only); pickup-time patience "
            "feasibility only (no in-vehicle detour bound); both pickup "
            "orderings checked at deterministic E[V]; benefit = full fare solo, "
            "theta*(r_a+r_b) pooled; set-packing assignment ILP (<=1 trip/veh, "
            "<=1 trip/rider, unassigned allowed); no rebalancing; static single "
            "epoch. OOS re-evaluation over 1000 empirical-CDF speed draws."
        ),
    }
    try:
        import gurobipy as gp
        info["gurobi_version"] = ".".join(str(v) for v in gp.gurobi.version())
    except Exception:  # pragma: no cover
        info["gurobi_version"] = "unavailable"
    return info


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: Optional[list[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality-seeds", type=int, default=20)
    parser.add_argument("--scalability-seeds", type=int, default=None,
                        help="Flat override of the per-N seed schedule.")
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--mip-gap", type=float, default=1e-4)
    parser.add_argument("--time-limit", type=float, default=DEFAULT_TIME_LIMIT,
                        help="RTV graph/ILP budget and quality-run per-stage budget (s).")
    parser.add_argument("--twostage-time-limit", type=float, default=60.0,
                        help="Per-stage budget (s) for the two-stage pipeline in "
                             "the scalability probe.")
    parser.add_argument("--quality-num-riders", type=int, nargs="+", default=[30, 50])
    parser.add_argument("--scalability-num-riders", type=int, nargs="+",
                        default=[50, 100, 200, 400, 800])
    parser.add_argument("--only", choices=["quality", "scalability"], default=None)
    parser.add_argument("--quick", action="store_true",
                        help="Tiny smoke run: 2 seeds, N in {30}/{50,100}.")
    parser.add_argument(
        "--output-dir", type=str,
        default=str(PROJECT_ROOT / "results" / "revision2" / "rtv"),
    )
    args = parser.parse_args(argv)

    if args.quick:
        args.quality_seeds = 2
        args.scalability_seeds = 2
        args.quality_num_riders = [30]
        args.scalability_num_riders = [50, 100]
        args.twostage_time_limit = 30.0

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    env = environment_info(args)
    (output_dir / "rtv_benchmark_env.json").write_text(
        json.dumps(env, indent=2, default=str)
    )

    report_parts: list[str] = []
    t_start = time.perf_counter()

    if args.only in (None, "quality"):
        q_rows = run_quality_experiment(
            args.quality_num_riders, args.quality_seeds, args.base_seed,
            args.mip_gap, args.time_limit,
        )
        q_summary = summarize_quality(q_rows)
        save_csv(q_rows, output_dir / "rtv_quality_raw.csv")
        save_csv(q_summary, output_dir / "rtv_quality_summary.csv")
        q_report = format_quality_report(q_summary)
        print(q_report)
        report_parts.append(q_report)

    if args.only in (None, "scalability"):
        s_rows = run_scalability_experiment(
            args.scalability_num_riders, args.base_seed, args.mip_gap,
            rtv_time_limit=args.time_limit,
            twostage_time_limit=args.twostage_time_limit,
            flat_seeds=args.scalability_seeds,
        )
        s_summary = summarize_scalability(s_rows)
        save_csv(s_rows, output_dir / "rtv_scalability_raw.csv")
        save_csv(s_summary, output_dir / "rtv_scalability_summary.csv")
        s_report = format_scalability_report(s_summary)
        print(s_report)
        report_parts.append(s_report)

    total_time = time.perf_counter() - t_start
    print(f"\nTotal runtime: {total_time:.1f}s")

    log_text = (
        f"RTV benchmark run\n"
        f"total_runtime_seconds: {total_time:.1f}\n\n"
        f"{json.dumps(env, indent=2, default=str)}\n\n"
        + "\n\n".join(report_parts) + "\n"
    )
    (output_dir / "rtv_benchmark_run.log").write_text(log_text)
    logger.info("Done. Outputs in %s", output_dir)


if __name__ == "__main__":
    main()
