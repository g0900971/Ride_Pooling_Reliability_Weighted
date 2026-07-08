"""Out-of-sample evaluation of predicted on-time probabilities.

Addresses the referee suggestion: after solving the MIP using empirical speed
CDFs, simulate actual pick-up times using a held-out set of speed realizations
and evaluate whether the planned on-time probabilities (phi_ij) are realized.

Experiment:
    - N=50 riders, M=35 drivers, K=4 clusters (baseline static instance)
    - 30 replications, each with a different seed
    - For each replication:
        1. Solve the Integrated model (Stage 1 hailing + Stage 2 pooling)
        2. For each matched hailing pair (i, j), record phi_ij
        3. Generate 1000 held-out speed scenarios from the same empirical CDF
        4. For each scenario, evaluate d_ij * v_j <= tau_i for each pair
        5. Compute realized on-time rate = fraction of scenarios where on-time
    - Aggregate results and report:
        - Mean predicted phi_ij vs mean realized on-time rate
        - Spearman rank correlation between predicted and realized
        - Calibration gap (predicted - realized)
        - Per-pair analysis (binned calibration)
"""

from __future__ import annotations

import csv
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import stats as scipy_stats

# Project setup
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import InstanceConfig, SpeedConfig
from src.data_types import Assignment, Rider, ServiceType
from src.distances import compute_all_distances, compute_spatial_dissimilarity
from src.instance_generator import generate_static_instance
from src.speed_distribution import SpeedDistribution
from src.clustering import cluster_riders
from src.dispatch.single_epoch import run_single_epoch, _array_to_distance_dict
from src.models.hailing_model import RideHailingModel, compute_phi_dict
from src.models.pooling_model import RidePoolingModel
from src.dispatch.collate_hailing import collate_hailing_info

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OutOfSampleConfig:
    """Configuration for the out-of-sample evaluation experiment."""
    num_riders: int = 50
    num_drivers: int = 35
    cluster_count: int = 4
    num_replications: int = 30
    num_holdout_scenarios: int = 1000
    base_seed: int = 42
    mip_gap: float = 1e-4
    time_limit: float = 60.0
    output_dir: str = "results/out_of_sample"


# ---------------------------------------------------------------------------
# Core evaluation logic (pure functions, independently testable)
# ---------------------------------------------------------------------------

@dataclass
class MatchedPairInfo:
    """Information about a matched rider-driver pair from Stage 1."""
    rider_id: int
    driver_id: int
    pickup_distance: float
    remaining_patience: float
    predicted_phi: float
    service_type: str  # "hailing" or "pooling"


def extract_hailing_pair_info(
    hailing_assignments: list[Assignment],
    riders: dict[int, Rider],
    phi_dict: dict[tuple[int, int], float],
    match_time: float,
) -> list[MatchedPairInfo]:
    """Extract predicted phi values for each hailing-matched pair.

    Args:
        hailing_assignments: Stage 1 assignments.
        riders: All riders.
        phi_dict: Precomputed phi values from the hailing model.
        match_time: Current epoch time.

    Returns:
        List of MatchedPairInfo for each hailing-matched pair.
    """
    pairs = []
    for assignment in hailing_assignments:
        rider = riders[assignment.rider_id]
        remaining_patience = rider.patience - (match_time - rider.arrival_time)
        predicted_phi = phi_dict.get(
            (assignment.rider_id, assignment.driver_id), 0.0
        )
        pairs.append(MatchedPairInfo(
            rider_id=assignment.rider_id,
            driver_id=assignment.driver_id,
            pickup_distance=assignment.pickup_distance,
            remaining_patience=remaining_patience,
            predicted_phi=predicted_phi,
            service_type="hailing",
        ))
    return pairs


def simulate_on_time_rates(
    pairs: list[MatchedPairInfo],
    speed_dist: SpeedDistribution,
    num_scenarios: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate realized on-time rates for each pair across held-out scenarios.

    For each scenario, sample a speed v from the empirical CDF, then check
    whether d_ij * v <= tau_i for each pair.

    Args:
        pairs: List of matched pairs with distance and patience info.
        speed_dist: Speed distribution for sampling held-out speeds.
        num_scenarios: Number of held-out scenarios to simulate.
        rng: Random generator for reproducibility.

    Returns:
        Array of shape (num_pairs,) with realized on-time rate for each pair.
    """
    num_pairs = len(pairs)
    if num_pairs == 0:
        return np.array([], dtype=np.float64)

    # Sample speed scenarios: (num_scenarios,) -- one speed per scenario
    # Each scenario draws a fresh speed realization for every driver
    # Since drivers share the same empirical CDF in the paper, we sample
    # independently for each pair in each scenario.
    speed_samples = speed_dist.sample_speeds(
        num_scenarios * num_pairs, rng
    ).reshape(num_scenarios, num_pairs)  # (S, P)

    # Build distance and patience arrays: (P,)
    distances = np.array([p.pickup_distance for p in pairs], dtype=np.float64)
    patience_vals = np.array([p.remaining_patience for p in pairs], dtype=np.float64)

    # Compute travel times: (S, P) = (S, P) * (P,)
    travel_times = speed_samples * distances[np.newaxis, :]

    # Check on-time: (S, P)
    on_time_indicators = travel_times <= patience_vals[np.newaxis, :]

    # Realized on-time rate per pair: mean across scenarios
    realized_rates = on_time_indicators.mean(axis=0)  # (P,)

    return realized_rates


def compute_calibration_stats(
    predicted: np.ndarray,
    realized: np.ndarray,
) -> dict[str, float]:
    """Compute calibration statistics between predicted and realized rates.

    Args:
        predicted: Array of predicted on-time probabilities.
        realized: Array of realized on-time rates.

    Returns:
        Dictionary with calibration statistics.
    """
    if len(predicted) == 0:
        return {
            "num_pairs": 0,
            "mean_predicted": float("nan"),
            "mean_realized": float("nan"),
            "calibration_gap": float("nan"),
            "spearman_rho": float("nan"),
            "spearman_pvalue": float("nan"),
            "rmse": float("nan"),
            "mae": float("nan"),
        }

    mean_predicted = float(np.mean(predicted))
    mean_realized = float(np.mean(realized))
    calibration_gap = mean_predicted - mean_realized

    # Spearman rank correlation
    if len(predicted) >= 3 and np.std(predicted) > 1e-12 and np.std(realized) > 1e-12:
        spearman_result = scipy_stats.spearmanr(predicted, realized)
        spearman_rho = float(spearman_result.correlation)
        spearman_pvalue = float(spearman_result.pvalue)
    else:
        spearman_rho = float("nan")
        spearman_pvalue = float("nan")

    # RMSE and MAE
    errors = predicted - realized
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mae = float(np.mean(np.abs(errors)))

    return {
        "num_pairs": len(predicted),
        "mean_predicted": mean_predicted,
        "mean_realized": mean_realized,
        "calibration_gap": calibration_gap,
        "spearman_rho": spearman_rho,
        "spearman_pvalue": spearman_pvalue,
        "rmse": rmse,
        "mae": mae,
    }


def compute_binned_calibration(
    predicted: np.ndarray,
    realized: np.ndarray,
    num_bins: int = 5,
) -> list[dict[str, float]]:
    """Compute binned calibration table (reliability diagram data).

    Bins pairs by predicted probability and computes mean predicted/realized
    per bin.

    Args:
        predicted: Predicted on-time probabilities.
        realized: Realized on-time rates.
        num_bins: Number of equal-width bins in [0, 1].

    Returns:
        List of dicts with bin_center, mean_predicted, mean_realized, count.
    """
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    bins = []
    for b in range(num_bins):
        low, high = bin_edges[b], bin_edges[b + 1]
        if b == num_bins - 1:
            mask = (predicted >= low) & (predicted <= high)
        else:
            mask = (predicted >= low) & (predicted < high)
        count = int(mask.sum())
        if count > 0:
            bins.append({
                "bin_center": float((low + high) / 2),
                "bin_low": float(low),
                "bin_high": float(high),
                "mean_predicted": float(np.mean(predicted[mask])),
                "mean_realized": float(np.mean(realized[mask])),
                "count": count,
                "gap": float(np.mean(predicted[mask]) - np.mean(realized[mask])),
            })
        else:
            bins.append({
                "bin_center": float((low + high) / 2),
                "bin_low": float(low),
                "bin_high": float(high),
                "mean_predicted": float("nan"),
                "mean_realized": float("nan"),
                "count": 0,
                "gap": float("nan"),
            })
    return bins


# ---------------------------------------------------------------------------
# Single-replication runner
# ---------------------------------------------------------------------------

def run_single_replication(
    instance_config: InstanceConfig,
    speed_config: SpeedConfig,
    speed_dist: SpeedDistribution,
    seed: int,
    num_holdout_scenarios: int,
    mip_gap: float,
    time_limit: float,
) -> dict:
    """Run one replication of the out-of-sample evaluation.

    Args:
        instance_config: Instance parameters.
        speed_config: Speed distribution config (for instance generation).
        speed_dist: SpeedDistribution object (for model and simulation).
        seed: Random seed for this replication.
        num_holdout_scenarios: Number of held-out scenarios.
        mip_gap: MIP gap tolerance.
        time_limit: Solver time limit (seconds).

    Returns:
        Dictionary with per-replication results.
    """
    rng = np.random.default_rng(seed)
    match_time = 0.0

    # Generate static instance
    riders, drivers = generate_static_instance(instance_config, speed_config, rng)

    # Compute distances
    distances = compute_all_distances(riders, drivers)
    rider_ids = distances.rider_ids
    driver_ids = distances.driver_ids

    # Cluster riders
    effective_drivers = min(len(riders), len(drivers))
    dissim = compute_spatial_dissimilarity(riders)
    cluster_result = cluster_riders(
        riders, instance_config.cluster_count, effective_drivers, dissim,
    )

    # ---- Stage 1: Ride-Hailing ----
    dist_dict = _array_to_distance_dict(
        distances.rider_driver, rider_ids, driver_ids,
    )
    hailing_model = RideHailingModel()
    hailing_model.build(
        rider_ids=rider_ids,
        driver_ids=driver_ids,
        cluster_result=cluster_result,
        distances_rd=dist_dict,
        riders=riders,
        speed_dist=speed_dist,
        match_time=match_time,
    )
    hailing_feasible = hailing_model.solve(
        time_limit=time_limit, mip_gap=mip_gap,
    )

    if not hailing_feasible:
        logger.warning("Replication seed=%d: hailing model infeasible", seed)
        return {"seed": seed, "status": "infeasible", "num_hailing_pairs": 0}

    hailing_assignments = hailing_model.extract_solution()
    phi_dict = hailing_model.phi_values
    hailing_stats = hailing_model.get_solve_stats()

    # Extract hailing pair info with predicted phi
    hailing_pairs = extract_hailing_pair_info(
        hailing_assignments, riders, phi_dict, match_time,
    )

    # ---- Stage 2: Ride-Pooling ----
    hailing_info = collate_hailing_info(
        hailing_assignments=hailing_assignments,
        riders=riders,
        drivers=drivers,
        cluster_result=cluster_result,
        distances_rd=distances.rider_driver,
        rider_ids=rider_ids,
        driver_ids=driver_ids,
        speed_dist=speed_dist,
        match_time=match_time,
    )

    pooling_model = RidePoolingModel()
    pooling_model.build(
        hailing_info=hailing_info,
        cluster_result=cluster_result,
        distances=distances,
        riders=riders,
        drivers=drivers,
        speed_dist=speed_dist,
        match_time=match_time,
    )
    pooling_model.solve(time_limit=time_limit, mip_gap=mip_gap)
    pooling_assignments = pooling_model.extract_solution()

    # For pooling pairs, compute predicted phi using the secondary rider's
    # pickup distance and patience
    pooling_pairs = []
    for assignment in pooling_assignments:
        rider = riders[assignment.rider_id]
        remaining_patience = rider.patience - (match_time - rider.arrival_time)
        # The pooling phi uses the secondary rider's pickup distance
        predicted_phi = speed_dist.phi(
            assignment.pickup_distance, remaining_patience,
        )
        pooling_pairs.append(MatchedPairInfo(
            rider_id=assignment.rider_id,
            driver_id=assignment.driver_id,
            pickup_distance=assignment.pickup_distance,
            remaining_patience=remaining_patience,
            predicted_phi=predicted_phi,
            service_type="pooling",
        ))

    # ---- Out-of-sample simulation ----
    # Use a separate RNG stream for held-out scenarios
    holdout_rng = np.random.default_rng(seed + 100_000)

    # Simulate for hailing pairs
    all_pairs = hailing_pairs + pooling_pairs
    realized_rates = simulate_on_time_rates(
        all_pairs, speed_dist, num_holdout_scenarios, holdout_rng,
    )

    predicted_arr = np.array([p.predicted_phi for p in all_pairs])
    calibration = compute_calibration_stats(predicted_arr, realized_rates)

    # Also compute stats separately for hailing and pooling
    n_hailing = len(hailing_pairs)
    n_pooling = len(pooling_pairs)

    hailing_calibration = compute_calibration_stats(
        predicted_arr[:n_hailing], realized_rates[:n_hailing],
    )
    pooling_calibration = compute_calibration_stats(
        predicted_arr[n_hailing:], realized_rates[n_hailing:],
    ) if n_pooling > 0 else {"num_pairs": 0}

    # Build per-pair records for detailed analysis
    pair_records = []
    for idx, pair in enumerate(all_pairs):
        pair_records.append({
            "rider_id": pair.rider_id,
            "driver_id": pair.driver_id,
            "pickup_distance": pair.pickup_distance,
            "remaining_patience": pair.remaining_patience,
            "predicted_phi": pair.predicted_phi,
            "realized_rate": float(realized_rates[idx]),
            "service_type": pair.service_type,
        })

    return {
        "seed": seed,
        "status": "optimal",
        "num_riders": len(riders),
        "num_drivers": len(drivers),
        "num_hailing_pairs": n_hailing,
        "num_pooling_pairs": n_pooling,
        "num_total_pairs": len(all_pairs),
        "solve_time": hailing_stats.get("solve_time", 0.0),
        "all_calibration": calibration,
        "hailing_calibration": hailing_calibration,
        "pooling_calibration": pooling_calibration,
        "pair_records": pair_records,
    }


# ---------------------------------------------------------------------------
# Full experiment runner
# ---------------------------------------------------------------------------

def run_out_of_sample_experiment(
    config: OutOfSampleConfig,
) -> dict:
    """Run the full out-of-sample evaluation experiment.

    Args:
        config: Experiment configuration.

    Returns:
        Dictionary with aggregated results and per-replication details.
    """
    t_start = time.perf_counter()

    # Build instance config for N=50, M=35
    instance_config = InstanceConfig(
        num_riders=config.num_riders,
        num_drivers=config.num_drivers,
        time_horizon=1.0,  # Static instance (single epoch)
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

    speed_config = SpeedConfig.default_10pt()
    speed_dist = SpeedDistribution(
        speed_levels=speed_config.speed_levels,
        cdf_values=speed_config.cdf_values,
    )

    # Run replications
    rep_results = []
    all_predicted = []
    all_realized = []
    all_pair_records = []

    for rep in range(config.num_replications):
        seed = config.base_seed + rep
        logger.info(
            "Replication %d/%d (seed=%d)",
            rep + 1, config.num_replications, seed,
        )

        result = run_single_replication(
            instance_config=instance_config,
            speed_config=speed_config,
            speed_dist=speed_dist,
            seed=seed,
            num_holdout_scenarios=config.num_holdout_scenarios,
            mip_gap=config.mip_gap,
            time_limit=config.time_limit,
        )

        rep_results.append(result)

        if result["status"] == "optimal":
            for pr in result["pair_records"]:
                all_predicted.append(pr["predicted_phi"])
                all_realized.append(pr["realized_rate"])
                pr_with_rep = dict(pr)
                pr_with_rep["replication"] = rep
                pr_with_rep["seed"] = seed
                all_pair_records.append(pr_with_rep)

    t_end = time.perf_counter()

    # Aggregate results
    predicted_arr = np.array(all_predicted)
    realized_arr = np.array(all_realized)

    overall_calibration = compute_calibration_stats(predicted_arr, realized_arr)
    binned_calibration = compute_binned_calibration(predicted_arr, realized_arr, num_bins=5)

    # Separate hailing-only and pooling-only aggregation
    hailing_mask = np.array([r["service_type"] == "hailing" for r in all_pair_records])
    pooling_mask = ~hailing_mask

    hailing_calibration = compute_calibration_stats(
        predicted_arr[hailing_mask], realized_arr[hailing_mask],
    )
    pooling_calibration = compute_calibration_stats(
        predicted_arr[pooling_mask], realized_arr[pooling_mask],
    ) if pooling_mask.sum() > 0 else {"num_pairs": 0}

    # Per-replication summary
    per_rep_summary = []
    for rep, result in enumerate(rep_results):
        if result["status"] == "optimal":
            per_rep_summary.append({
                "replication": rep,
                "seed": result["seed"],
                "num_hailing_pairs": result["num_hailing_pairs"],
                "num_pooling_pairs": result["num_pooling_pairs"],
                "mean_predicted": result["all_calibration"]["mean_predicted"],
                "mean_realized": result["all_calibration"]["mean_realized"],
                "calibration_gap": result["all_calibration"]["calibration_gap"],
                "spearman_rho": result["all_calibration"]["spearman_rho"],
                "solve_time": result["solve_time"],
            })

    return {
        "config": {
            "num_riders": config.num_riders,
            "num_drivers": config.num_drivers,
            "cluster_count": config.cluster_count,
            "num_replications": config.num_replications,
            "num_holdout_scenarios": config.num_holdout_scenarios,
            "base_seed": config.base_seed,
        },
        "overall_calibration": overall_calibration,
        "hailing_calibration": hailing_calibration,
        "pooling_calibration": pooling_calibration,
        "binned_calibration": binned_calibration,
        "per_replication": per_rep_summary,
        "total_time_seconds": t_end - t_start,
        "pair_records": all_pair_records,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def format_report(results: dict) -> str:
    """Format the experiment results into a human-readable report.

    Args:
        results: Output from run_out_of_sample_experiment.

    Returns:
        Formatted report string.
    """
    lines = []
    lines.append("=" * 72)
    lines.append("OUT-OF-SAMPLE EVALUATION OF PREDICTED ON-TIME PROBABILITIES")
    lines.append("=" * 72)
    lines.append("")

    cfg = results["config"]
    lines.append(f"Instance:  N={cfg['num_riders']}, M={cfg['num_drivers']}, "
                 f"K={cfg['cluster_count']}")
    lines.append(f"Replications: {cfg['num_replications']}")
    lines.append(f"Held-out scenarios per replication: {cfg['num_holdout_scenarios']}")
    lines.append(f"Total runtime: {results['total_time_seconds']:.1f} seconds")
    lines.append("")

    # Overall calibration
    cal = results["overall_calibration"]
    lines.append("-" * 72)
    lines.append("OVERALL CALIBRATION (all matched pairs across all replications)")
    lines.append("-" * 72)
    lines.append(f"  Total matched pairs:       {cal['num_pairs']}")
    lines.append(f"  Mean predicted phi:        {cal['mean_predicted']:.4f}")
    lines.append(f"  Mean realized on-time:     {cal['mean_realized']:.4f}")
    lines.append(f"  Calibration gap:           {cal['calibration_gap']:+.4f}")
    lines.append(f"  Spearman rho:              {cal['spearman_rho']:.4f}")
    lines.append(f"  Spearman p-value:          {cal['spearman_pvalue']:.2e}")
    lines.append(f"  RMSE:                      {cal['rmse']:.4f}")
    lines.append(f"  MAE:                       {cal['mae']:.4f}")
    lines.append("")

    # Hailing-only calibration
    hcal = results["hailing_calibration"]
    lines.append("-" * 72)
    lines.append("STAGE 1 (HAILING) CALIBRATION")
    lines.append("-" * 72)
    lines.append(f"  Hailing pairs:             {hcal['num_pairs']}")
    lines.append(f"  Mean predicted phi:        {hcal['mean_predicted']:.4f}")
    lines.append(f"  Mean realized on-time:     {hcal['mean_realized']:.4f}")
    lines.append(f"  Calibration gap:           {hcal['calibration_gap']:+.4f}")
    if not np.isnan(hcal.get("spearman_rho", float("nan"))):
        lines.append(f"  Spearman rho:              {hcal['spearman_rho']:.4f}")
    lines.append("")

    # Pooling calibration
    pcal = results["pooling_calibration"]
    if pcal.get("num_pairs", 0) > 0:
        lines.append("-" * 72)
        lines.append("STAGE 2 (POOLING) CALIBRATION")
        lines.append("-" * 72)
        lines.append(f"  Pooling pairs:             {pcal['num_pairs']}")
        lines.append(f"  Mean predicted phi:        {pcal['mean_predicted']:.4f}")
        lines.append(f"  Mean realized on-time:     {pcal['mean_realized']:.4f}")
        lines.append(f"  Calibration gap:           {pcal['calibration_gap']:+.4f}")
        if not np.isnan(pcal.get("spearman_rho", float("nan"))):
            lines.append(f"  Spearman rho:              {pcal['spearman_rho']:.4f}")
        lines.append("")

    # Binned calibration
    lines.append("-" * 72)
    lines.append("BINNED CALIBRATION (reliability diagram)")
    lines.append("-" * 72)
    lines.append(f"  {'Bin':>12s}  {'Predicted':>10s}  {'Realized':>10s}  {'Gap':>10s}  {'Count':>6s}")
    for b in results["binned_calibration"]:
        if b["count"] > 0:
            lines.append(
                f"  [{b['bin_low']:.2f}, {b['bin_high']:.2f})"
                f"  {b['mean_predicted']:10.4f}"
                f"  {b['mean_realized']:10.4f}"
                f"  {b['gap']:+10.4f}"
                f"  {b['count']:6d}"
            )
        else:
            lines.append(
                f"  [{b['bin_low']:.2f}, {b['bin_high']:.2f})"
                f"  {'---':>10s}"
                f"  {'---':>10s}"
                f"  {'---':>10s}"
                f"  {0:6d}"
            )
    lines.append("")

    # Per-replication summary
    lines.append("-" * 72)
    lines.append("PER-REPLICATION SUMMARY")
    lines.append("-" * 72)
    lines.append(f"  {'Rep':>4s}  {'Seed':>6s}  {'N_h':>4s}  {'N_p':>4s}  "
                 f"{'Pred':>7s}  {'Real':>7s}  {'Gap':>8s}  {'Rho':>7s}")
    for r in results["per_replication"]:
        rho_str = f"{r['spearman_rho']:.4f}" if not np.isnan(r["spearman_rho"]) else "N/A"
        lines.append(
            f"  {r['replication']:4d}  {r['seed']:6d}  "
            f"{r['num_hailing_pairs']:4d}  {r['num_pooling_pairs']:4d}  "
            f"{r['mean_predicted']:7.4f}  {r['mean_realized']:7.4f}  "
            f"{r['calibration_gap']:+8.4f}  {rho_str:>7s}"
        )

    # Summary statistics across replications
    if results["per_replication"]:
        gaps = [r["calibration_gap"] for r in results["per_replication"]]
        rhos = [r["spearman_rho"] for r in results["per_replication"]
                if not np.isnan(r["spearman_rho"])]
        lines.append("")
        lines.append(f"  Mean calibration gap across reps: {np.mean(gaps):+.4f} "
                     f"(std: {np.std(gaps):.4f})")
        if rhos:
            lines.append(f"  Mean Spearman rho across reps:    {np.mean(rhos):.4f} "
                         f"(std: {np.std(rhos):.4f})")
    lines.append("")

    lines.append("=" * 72)
    return "\n".join(lines)


def save_results(results: dict, output_dir: str) -> None:
    """Save experiment results to disk.

    Args:
        results: Output from run_out_of_sample_experiment.
        output_dir: Directory for output files.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Save full results as JSON (excluding pair_records for readability)
    summary = {k: v for k, v in results.items() if k != "pair_records"}
    json_path = os.path.join(output_dir, "out_of_sample_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info("Summary saved to %s", json_path)

    # Save pair-level data as CSV
    if results["pair_records"]:
        csv_path = os.path.join(output_dir, "out_of_sample_pairs.csv")
        fieldnames = list(results["pair_records"][0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results["pair_records"])
        logger.info("Pair records saved to %s (%d rows)", csv_path, len(results["pair_records"]))

    # Save human-readable report
    report = format_report(results)
    report_path = os.path.join(output_dir, "out_of_sample_report.txt")
    with open(report_path, "w") as f:
        f.write(report)
    logger.info("Report saved to %s", report_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Entry point for the out-of-sample evaluation experiment."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = OutOfSampleConfig()
    output_dir = os.path.join(str(PROJECT_ROOT), config.output_dir)

    logger.info("Starting out-of-sample evaluation experiment")
    logger.info("Config: N=%d, M=%d, K=%d, reps=%d, scenarios=%d",
                config.num_riders, config.num_drivers, config.cluster_count,
                config.num_replications, config.num_holdout_scenarios)

    results = run_out_of_sample_experiment(config)

    # Print report to stdout
    report = format_report(results)
    print(report)

    # Save to disk
    save_results(results, output_dir)

    logger.info("Experiment complete. Total time: %.1f seconds",
                results["total_time_seconds"])


if __name__ == "__main__":
    main()
