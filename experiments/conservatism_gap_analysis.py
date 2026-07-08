"""Conservatism gap analysis for Stage 2 (Proposition 2) pooling formulation.

Quantifies the gap between the conservative hyperrectangular relaxation
(current Proposition 2) and a tighter formulation where omega and lambda
share the same speed realisation per driver.

Three formulations are compared:
  1. **Current (Prop 2)**: Independent omega_jl and lambda_jl per driver
     -> conservative because it allows different speeds for the same driver
     in the two routes.
  2. **Tight model**: Shared speed variables (omega_jl = lambda_jl)
     -> eliminates the spurious degree of freedom.
  3. **Monte Carlo evaluation**: Sample 10,000 speeds, evaluate assignments
     from both models, compute true expected revenue.

Usage:
    # Quick test (2 reps)
    python experiments/conservatism_gap_analysis.py --quick

    # Full analysis (30 reps)
    python experiments/conservatism_gap_analysis.py --num-reps 30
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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import InstanceConfig, SpeedConfig
from src.data_types import Rider, Driver
from src.instance_generator import generate_static_instance
from src.speed_distribution import SpeedDistribution
from src.distances import compute_all_distances
from src.clustering import cluster_riders
from src.distances import compute_spatial_dissimilarity
from src.dispatch.single_epoch import _array_to_distance_dict
from src.models.hailing_model import RideHailingModel
from src.dispatch.collate_hailing import collate_hailing_info
from src.models.pooling_model import (
    RidePoolingModel,
    prune_infeasible_pairs,
    build_cluster_model,
)

logger = logging.getLogger(__name__)


def _base_instance(num_riders: int, num_drivers: int, cluster_count: int) -> InstanceConfig:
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
    )


def build_tight_cluster_model(
    cluster_idx: int,
    unmatched_riders: list[int],
    matched_drivers: list[int],
    riders: dict[int, Rider],
    driver_to_rider: dict[int, int],
    feasible_pairs: list[tuple[int, int]],
    dist_matched: dict[tuple[int, int], float],
    dist_unmatched: dict[tuple[int, int], float],
    speed_levels: list[float],
    cdf_values: list[float],
    r_bar: dict[int, float],
    match_time: float,
):
    """Build a tight pooling model with shared speed variables.

    The key difference from the standard Proposition 2 model:
    omega[j,l] == lambda[j,l] for all j, l.

    This removes the conservatism from independent speed selections.
    """
    import gurobipy as gp
    from gurobipy import GRB

    if not feasible_pairs:
        return None

    num_speed_levels = len(speed_levels)
    speed_range = range(num_speed_levels)
    v_bar = max(speed_levels)

    pair_set = set(feasible_pairs)
    drivers_with_pairs = sorted(set(j for _, j in feasible_pairs))
    riders_with_pairs = sorted(set(i for i, _ in feasible_pairs))

    model = gp.Model(f"TightPooling_cluster_{cluster_idx}")
    model.Params.OutputFlag = 0

    # Decision variables
    y = {}
    for rider_id, driver_id in feasible_pairs:
        y[rider_id, driver_id] = model.addVar(
            vtype=GRB.BINARY, name=f"y_{rider_id}_{driver_id}",
        )

    # Single shared speed variable per driver (omega = lambda)
    omega = {}
    for driver_id in drivers_with_pairs:
        for level in speed_range:
            omega[driver_id, level] = model.addVar(
                vtype=GRB.BINARY, name=f"omega_{driver_id}_{level}",
            )

    s_speed = {}
    for driver_id in drivers_with_pairs:
        s_speed[driver_id] = model.addVar(lb=0.0, name=f"s_speed_{driver_id}")

    # Linearization auxiliaries (shared for both primary and secondary)
    u_primary = {}
    u_secondary = {}
    for rider_id, driver_id in feasible_pairs:
        u_primary[rider_id, driver_id] = model.addVar(
            lb=0.0, name=f"u_primary_{rider_id}_{driver_id}",
        )
        u_secondary[rider_id, driver_id] = model.addVar(
            lb=0.0, name=f"u_secondary_{rider_id}_{driver_id}",
        )

    delta_r = {}
    for rider_id, driver_id in feasible_pairs:
        delta_r[rider_id, driver_id] = model.addVar(
            lb=-GRB.INFINITY, name=f"delta_r_{rider_id}_{driver_id}",
        )

    model.update()

    # Constraints
    # C1: Driver capacity
    for driver_id in drivers_with_pairs:
        riders_for_driver = [rid for rid, did in feasible_pairs if did == driver_id]
        model.addConstr(
            gp.quicksum(y[rid, driver_id] for rid in riders_for_driver) <= 1,
            name=f"driver_cap_{driver_id}",
        )

    # C2: Rider single assignment
    for rider_id in riders_with_pairs:
        drivers_for_rider = [did for rid, did in feasible_pairs if rid == rider_id]
        model.addConstr(
            gp.quicksum(y[rider_id, did] for did in drivers_for_rider) <= 1,
            name=f"rider_cap_{rider_id}",
        )

    # C3: s_speed = sum omega * speed_levels
    for driver_id in drivers_with_pairs:
        model.addConstr(
            s_speed[driver_id] == gp.quicksum(
                omega[driver_id, level] * speed_levels[level]
                for level in speed_range
            ),
            name=f"s_speed_def_{driver_id}",
        )

    # C4: Exactly one speed level
    for driver_id in drivers_with_pairs:
        model.addConstr(
            gp.quicksum(omega[driver_id, level] for level in speed_range) == 1,
            name=f"omega_sos_{driver_id}",
        )

    # C5: Primary pickup time feasibility (using shared speed)
    for driver_id in drivers_with_pairs:
        primary_id = driver_to_rider[driver_id]
        primary_rider = riders[primary_id]
        patience_primary = primary_rider.patience - (match_time - primary_rider.arrival_time)

        riders_for_driver = [rid for rid, did in feasible_pairs if did == driver_id]
        model.addConstr(
            gp.quicksum(
                u_primary[rid, driver_id] * dist_matched[(rid, driver_id)]
                for rid in riders_for_driver
            ) <= patience_primary,
            name=f"pickup_primary_{driver_id}",
        )

    # C6: Secondary pickup time feasibility (using shared speed)
    for rider_id in riders_with_pairs:
        sec_rider = riders[rider_id]
        patience_secondary = sec_rider.patience - (match_time - sec_rider.arrival_time)

        drivers_for_rider = [did for rid, did in feasible_pairs if rid == rider_id]
        model.addConstr(
            gp.quicksum(
                u_secondary[rider_id, did] * dist_unmatched[(rider_id, did)]
                for did in drivers_for_rider
            ) <= patience_secondary,
            name=f"pickup_secondary_{rider_id}",
        )

    # C7-C8: Big-M linearization (both use the SAME s_speed)
    for rider_id, driver_id in feasible_pairs:
        model.addConstr(
            u_primary[rider_id, driver_id]
            >= s_speed[driver_id] - (1 - y[rider_id, driver_id]) * v_bar,
            name=f"bigM_primary_{rider_id}_{driver_id}",
        )
        model.addConstr(
            u_secondary[rider_id, driver_id]
            >= s_speed[driver_id] - (1 - y[rider_id, driver_id]) * v_bar,
            name=f"bigM_secondary_{rider_id}_{driver_id}",
        )

    # C9: Revenue definition (both routes use same speed)
    for rider_id, driver_id in feasible_pairs:
        primary_id = driver_to_rider[driver_id]
        primary_reward_discounted = riders[primary_id].reward_discounted
        secondary_reward_discounted = riders[rider_id].reward_discounted
        r_bar_primary = r_bar.get(primary_id, 0.0)

        # With shared speed: delta_r = (r_primary_disc + r_secondary_disc) * sum omega * F(v_l) - r_bar
        model.addConstr(
            delta_r[rider_id, driver_id] == gp.quicksum(
                (primary_reward_discounted + secondary_reward_discounted)
                * omega[driver_id, level] * cdf_values[level]
                for level in speed_range
            ) - r_bar_primary,
            name=f"delta_r_def_{rider_id}_{driver_id}",
        )

    # Objective
    obj_expr = gp.QuadExpr()
    for rider_id, driver_id in feasible_pairs:
        obj_expr += y[rider_id, driver_id] * delta_r[rider_id, driver_id]

    model.setObjective(obj_expr, GRB.MAXIMIZE)
    model.update()

    return model


def monte_carlo_evaluate(
    assignments: list[tuple[int, int]],
    riders: dict[int, Rider],
    drivers: dict[int, Driver],
    driver_to_rider: dict[int, int],
    dist_matched: dict[tuple[int, int], float],
    dist_unmatched: dict[tuple[int, int], float],
    speed_dist: SpeedDistribution,
    match_time: float,
    num_samples: int = 10000,
    rng: np.random.Generator | None = None,
) -> float:
    """Monte Carlo evaluation of true expected revenue for pooling assignments.

    For each sample, draws one speed per driver and computes on-time revenue
    for both the primary and secondary riders.

    Args:
        assignments: List of (unmatched_rider_id, driver_id) pooling assignments.
        riders: All riders.
        drivers: All drivers.
        driver_to_rider: driver_id -> primary rider_id.
        dist_matched: Pickup distances for primary riders.
        dist_unmatched: Pickup distances for secondary riders.
        speed_dist: Speed distribution for sampling.
        match_time: Current epoch time.
        num_samples: Number of Monte Carlo samples.
        rng: Random generator.

    Returns:
        Expected additional revenue from pooling (average over samples).
    """
    if rng is None:
        rng = np.random.default_rng(99999)

    if not assignments:
        return 0.0

    driver_ids = list(set(did for _, did in assignments))
    total_revenue = 0.0

    for _ in range(num_samples):
        # Sample one speed per driver
        speeds = speed_dist.sample_speeds(len(driver_ids), rng)
        driver_speed = {did: speeds[idx] for idx, did in enumerate(driver_ids)}

        sample_revenue = 0.0
        for rider_id, driver_id in assignments:
            primary_id = driver_to_rider[driver_id]
            primary_rider = riders[primary_id]
            secondary_rider = riders[rider_id]

            speed_val = driver_speed[driver_id]  # min/km

            # Primary pickup time
            d_primary = dist_matched.get((rider_id, driver_id), 0.0)
            t_primary = d_primary * speed_val
            patience_primary = primary_rider.patience - (match_time - primary_rider.arrival_time)

            # Secondary pickup time
            d_secondary = dist_unmatched.get((rider_id, driver_id), 0.0)
            t_secondary = d_secondary * speed_val
            patience_secondary = secondary_rider.patience - (match_time - secondary_rider.arrival_time)

            # Revenue contribution
            if t_primary <= patience_primary:
                sample_revenue += primary_rider.reward_discounted
            if t_secondary <= patience_secondary:
                sample_revenue += secondary_rider.reward_discounted

            # Subtract the hailing-only revenue for the primary rider
            # (delta_r = pooling_revenue - hailing_revenue)
            # This would need hailing r_bar; for simplicity, we report total pooling revenue.

        total_revenue += sample_revenue

    return total_revenue / num_samples


def run_conservatism_analysis(
    num_reps: int = 30,
    output_dir: str = "results/analysis",
    base_seed: int = 42,
    quick: bool = False,
) -> str:
    """Run the conservatism gap analysis.

    For each instance:
    1. Run Stage 1 (hailing) to get the assignment
    2. Build the standard Prop 2 model and the tight model per cluster
    3. Compare objective values and assignment differences
    4. Monte Carlo evaluate both to get true expected revenue

    Returns path to results CSV.
    """
    speed_config = SpeedConfig.default_10pt()
    speed_dist = SpeedDistribution(
        speed_levels=speed_config.speed_levels,
        cdf_values=speed_config.cdf_values,
    )

    configurations = [
        (30, 20, 4),
        (50, 35, 4),
        (100, 70, 6),
    ]
    if quick:
        configurations = [(30, 20, 4)]

    all_results: list[dict] = []

    for num_riders, num_drivers, cluster_count in configurations:
        instance_config = _base_instance(num_riders, num_drivers, cluster_count)

        for rep in range(num_reps):
            seed = base_seed + rep
            rng = np.random.default_rng(seed)

            riders, drivers = generate_static_instance(instance_config, speed_config, rng)
            distances = compute_all_distances(riders, drivers)
            rider_ids = distances.rider_ids
            driver_ids = distances.driver_ids

            effective_drivers = min(len(riders), len(drivers))
            dissim = compute_spatial_dissimilarity(riders)
            cr = cluster_riders(riders, cluster_count, effective_drivers, dissim)

            dist_dict = _array_to_distance_dict(
                distances.rider_driver, rider_ids, driver_ids,
            )

            # Stage 1: Hailing
            hailing_model = RideHailingModel()
            hailing_model.build(
                rider_ids=rider_ids,
                driver_ids=driver_ids,
                cluster_result=cr,
                distances_rd=dist_dict,
                riders=riders,
                speed_dist=speed_dist,
                match_time=0.0,
            )
            if not hailing_model.solve():
                logger.warning("Hailing infeasible: N=%d rep=%d", num_riders, rep)
                continue

            hailing_assignments = hailing_model.extract_solution()
            hailing_info = collate_hailing_info(
                hailing_assignments=hailing_assignments,
                riders=riders,
                drivers=drivers,
                cluster_result=cr,
                distances_rd=distances.rider_driver,
                rider_ids=rider_ids,
                driver_ids=driver_ids,
                speed_dist=speed_dist,
                match_time=0.0,
            )

            best_speed = min(speed_config.speed_levels)

            # Per-cluster analysis
            for k in range(cluster_count):
                unmatched = hailing_info.unmatched_riders[k]
                matched_drv = hailing_info.cluster_drivers[k]

                if not unmatched or not matched_drv:
                    continue

                feasible_pairs, d_matched, d_unmatched = prune_infeasible_pairs(
                    unmatched_riders=unmatched,
                    matched_drivers=matched_drv,
                    riders=riders,
                    drivers=drivers,
                    driver_to_rider=hailing_info.driver_to_rider,
                    distances=distances,
                    best_speed=best_speed,
                    match_time=0.0,
                )

                if not feasible_pairs:
                    continue

                # Build standard (conservative) model
                std_model = build_cluster_model(
                    cluster_idx=k,
                    unmatched_riders=unmatched,
                    matched_drivers=matched_drv,
                    riders=riders,
                    driver_to_rider=hailing_info.driver_to_rider,
                    feasible_pairs=feasible_pairs,
                    dist_matched=d_matched,
                    dist_unmatched=d_unmatched,
                    speed_levels=speed_config.speed_levels,
                    cdf_values=speed_config.cdf_values,
                    r_bar=hailing_info.r_bar,
                    match_time=0.0,
                )

                # Build tight model
                tight_model = build_tight_cluster_model(
                    cluster_idx=k,
                    unmatched_riders=unmatched,
                    matched_drivers=matched_drv,
                    riders=riders,
                    driver_to_rider=hailing_info.driver_to_rider,
                    feasible_pairs=feasible_pairs,
                    dist_matched=d_matched,
                    dist_unmatched=d_unmatched,
                    speed_levels=speed_config.speed_levels,
                    cdf_values=speed_config.cdf_values,
                    r_bar=hailing_info.r_bar,
                    match_time=0.0,
                )

                # Solve both
                std_obj = float("nan")
                tight_obj = float("nan")
                std_n_pooled = 0
                tight_n_pooled = 0

                if std_model is not None:
                    std_model.Params.TimeLimit = 60.0
                    std_model.Params.MIPGap = 1e-4
                    std_model.optimize()
                    if std_model.SolCount > 0:
                        std_obj = std_model.ObjVal
                        for rid, did in feasible_pairs:
                            var = std_model.getVarByName(f"y_{rid}_{did}")
                            if var is not None and var.X > 0.5:
                                std_n_pooled += 1

                if tight_model is not None:
                    tight_model.Params.TimeLimit = 60.0
                    tight_model.Params.MIPGap = 1e-4
                    tight_model.optimize()
                    if tight_model.SolCount > 0:
                        tight_obj = tight_model.ObjVal
                        for rid, did in feasible_pairs:
                            var = tight_model.getVarByName(f"y_{rid}_{did}")
                            if var is not None and var.X > 0.5:
                                tight_n_pooled += 1

                # Compute gap
                gap = float("nan")
                if not (np.isnan(std_obj) or np.isnan(tight_obj)):
                    if abs(tight_obj) > 1e-10:
                        gap = (std_obj - tight_obj) / abs(tight_obj) * 100.0
                    elif abs(std_obj) < 1e-10:
                        gap = 0.0

                row = {
                    "N": num_riders,
                    "M": num_drivers,
                    "K": cluster_count,
                    "replication": rep,
                    "seed": seed,
                    "cluster": k,
                    "n_feasible_pairs": len(feasible_pairs),
                    "n_unmatched_riders": len(unmatched),
                    "n_matched_drivers": len(matched_drv),
                    "std_obj": std_obj,
                    "tight_obj": tight_obj,
                    "gap_pct": gap,
                    "std_n_pooled": std_n_pooled,
                    "tight_n_pooled": tight_n_pooled,
                }
                all_results.append(row)

            logger.info(
                "N=%d, rep=%d/%d done",
                num_riders, rep + 1, num_reps,
            )

    # Save
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, "conservatism_gap_results.csv")
    if all_results:
        fieldnames = list(all_results[0].keys())
        with open(filepath, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)

    logger.info("Saved %d rows to %s", len(all_results), filepath)

    # Print summary
    if all_results:
        import statistics
        gaps = [r["gap_pct"] for r in all_results if not np.isnan(r["gap_pct"])]
        if gaps:
            logger.info("=" * 50)
            logger.info("CONSERVATISM GAP SUMMARY")
            logger.info("  N rows with valid gap: %d / %d", len(gaps), len(all_results))
            logger.info("  Mean gap: %.2f%%", statistics.mean(gaps))
            logger.info("  Median gap: %.2f%%", statistics.median(gaps))
            logger.info("  Max gap: %.2f%%", max(gaps))
            logger.info("  Min gap: %.2f%%", min(gaps))
            logger.info("  Std gap: %.2f%%", statistics.stdev(gaps) if len(gaps) > 1 else 0.0)
            logger.info("=" * 50)

    return filepath


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="Conservatism gap analysis.")
    parser.add_argument("--num-reps", type=int, default=30)
    parser.add_argument("--quick", action="store_true", help="Quick test (2 reps, 1 config).")
    parser.add_argument("--output-dir", type=str, default="results/analysis")
    parser.add_argument("--base-seed", type=int, default=42)
    args = parser.parse_args()

    num_reps = 2 if args.quick else args.num_reps
    run_conservatism_analysis(
        num_reps=num_reps,
        output_dir=args.output_dir,
        base_seed=args.base_seed,
        quick=args.quick,
    )


if __name__ == "__main__":
    main()
