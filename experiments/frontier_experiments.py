"""Coverage-reliability frontier experiment (EJOR major revision).

Reframes the benchmark comparison as a *coverage-reliability trade-off* over a
density x patience grid, rather than a blanket-dominance claim.  The design
directly answers Reviewer 2/3: characterise WHEN the optimisation-based
``Model_Integrated`` beats the feasibility-aware greedy rule, and when the
greedy rule is competitive because it trades pooling coverage for reliability.

Design
------
* **Rolling-horizon** setting (T = 30 min, 1-min epochs), identical mechanics
  to the paper's Tables 4-5 (``run_experiment.run_rolling_experiment``).
* **Demand-density axis**: the rider Poisson arrival rate is scaled by a set of
  multipliers relative to the paper's base rate (30/T).  Driver supply is held
  fixed at the paper base (20/T), so each multiplier is a distinct
  demand-supply ratio.  Higher arrival rate => more simultaneously-pending
  riders per epoch => denser pooling opportunities.
* **Patience axis**: rider patience thresholds sampled from a set of ranges
  (tight -> loose), e.g. [1,3], [1,5], [1,10] minutes.
* For every (density, patience, seed) we generate ONE rolling instance and run
  ALL models on it (paired comparison), so cross-model differences are not
  confounded by instance noise.

Reproducibility
---------------
* Seed is an explicit parameter; replication ``r`` uses ``base_seed + r``.
* Full config + environment logged to JSON alongside results.
* Raw per-run rows and aggregated (mean/std) rows written to separate CSVs.

Usage
-----
    python experiments/frontier_experiments.py                 # full grid
    python experiments/frontier_experiments.py --num-seeds 5   # fewer seeds
    python experiments/frontier_experiments.py --plots-only    # re-plot only
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import InstanceConfig, SpeedConfig, default_instance_config
from src.data_types import Assignment, Rider, ServiceType, SimulationResult
from src.instance_generator import generate_rolling_instance
from src.speed_distribution import SpeedDistribution
from src.dispatch.rolling_horizon import run_rolling_horizon

logger = logging.getLogger(__name__)

# Model identifiers.  "GreedyFeasible" is the feasibility-aware greedy rule the
# reviewers flagged; "Greedy" is the plain distance-based heuristic; "OnlyHail"
# is ride-hailing only; "Integrated" is the proposed two-stage approach.
DEFAULT_MODELS: tuple[str, ...] = ("OnlyHail", "Integrated", "Greedy", "GreedyFeasible")

# Human-readable labels used in tables/plots.
MODEL_LABELS: dict[str, str] = {
    "OnlyHail": "Hailing",
    "Integrated": "Integrated",
    "Greedy": "Greedy",
    "GreedyFeasible": "GreedyFeasible",
}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FrontierConfig:
    """Configuration for the coverage-reliability frontier experiment.

    Args:
        density_multipliers: Rider arrival-rate multipliers relative to the
            paper base rate.  Driver supply stays fixed.
        patience_ranges: List of ``(min, max)`` patience ranges (minutes).
        model_types: Dispatch models to evaluate.
        num_seeds: Number of independent replications per grid cell.
        base_seed: Seed for replication 0 (replication r uses base_seed + r).
        base_rider_rate: Paper base rider arrival rate (arrivals per horizon).
            Anchored to the Table-4 benchmark: 150 expected riders over T.
        base_driver_rate: Paper base driver arrival rate (fixed supply).
            Anchored to the Table-4 benchmark: 100 expected drivers over T.
        cluster_count: Number of spatial clusters K (Table-4 uses 4).
        mip_gap: MIP optimality gap tolerance.
        time_limit: Solver time limit per MIP solve (seconds).
        output_dir: Directory (relative to project root) for outputs.
    """

    density_multipliers: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0)
    patience_ranges: tuple[tuple[float, float], ...] = (
        (1.0, 3.0), (1.0, 5.0), (1.0, 10.0),
    )
    model_types: tuple[str, ...] = DEFAULT_MODELS
    num_seeds: int = 20
    base_seed: int = 42
    base_rider_rate: float = 150.0
    base_driver_rate: float = 100.0
    cluster_count: int = 4
    mip_gap: float = 1e-4
    time_limit: float = 300.0
    output_dir: str = "results/revision2/frontier"


# ---------------------------------------------------------------------------
# Metrics (pure function; mirrors run_experiment.run_rolling_experiment)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RunMetrics:
    """Simulation-level metrics for one rolling-horizon run."""

    num_riders: int
    num_drivers: int
    demand_supply_ratio: float
    total_orders: int
    total_matched: int
    total_fulfilled: int
    total_cancelled: int
    num_pooled: int
    num_pooled_fulfilled: int
    fulfillment_rate: float
    match_rate: float
    matched_fulfillment_rate: float
    cancellation_rate: float
    revenue_rate: float
    pooling_rate: float
    pooled_fulfillment_rate: float
    avg_pickup_distance: float
    avg_pickup_time: float
    avg_detour_distance: float
    total_solve_time: float


def compute_run_metrics(
    sim_result: SimulationResult,
    riders: dict[int, Rider],
    num_drivers: int,
) -> RunMetrics:
    """Compute simulation-level metrics from a rolling-horizon result.

    The denominator for fulfillment/revenue is ``len(riders)`` (all arrivals),
    so riders that expired without ever being matched are counted.  This
    matches the corrected metric logic in ``run_experiment.py``.

    Args:
        sim_result: Rolling-horizon simulation output.
        riders: All riders that arrived during the horizon (keyed by ID).
        num_drivers: Number of drivers that arrived (for the supply ratio).

    Returns:
        A ``RunMetrics`` record.
    """
    all_assignments: list[Assignment] = [
        a for er in sim_result.epoch_results for a in er.assignments
    ]
    matched_ids = {a.rider_id for a in all_assignments}
    fulfilled_ids = {a.rider_id for a in all_assignments if a.on_time}

    total_arrivals = len(riders)
    total_matched = len(matched_ids)
    total_fulfilled = len(fulfilled_ids)
    total_cancelled = total_matched - total_fulfilled

    pooled = [a for a in all_assignments if a.service_type == ServiceType.POOLING]
    hailing = [a for a in all_assignments if a.service_type == ServiceType.HAILING]
    num_pooled = len(pooled)
    num_pooled_fulfilled = sum(1 for a in pooled if a.on_time)

    fulfillment_rate = total_fulfilled / total_arrivals if total_arrivals else 0.0
    match_rate = total_matched / total_arrivals if total_arrivals else 0.0
    matched_fulfillment_rate = total_fulfilled / total_matched if total_matched else 0.0
    cancellation_rate = total_cancelled / total_matched if total_matched else 0.0
    pooling_rate = num_pooled / total_matched if total_matched else 0.0
    pooled_fulfillment_rate = num_pooled_fulfilled / num_pooled if num_pooled else 0.0

    total_revenue = sum(r.reward for r in riders.values())
    fulfilled_revenue = sum(riders[rid].reward for rid in fulfilled_ids)
    revenue_rate = fulfilled_revenue / total_revenue if total_revenue > 0 else 0.0

    if all_assignments:
        avg_pickup_distance = sum(a.pickup_distance for a in all_assignments) / len(all_assignments)
        avg_pickup_time = sum(a.pickup_time for a in all_assignments) / len(all_assignments)
    else:
        avg_pickup_distance = 0.0
        avg_pickup_time = 0.0

    # Detour: extra pickup distance for pooled riders vs hailing baseline.
    avg_hailing_pu = (
        sum(a.pickup_distance for a in hailing) / len(hailing) if hailing else 0.0
    )
    if pooled:
        avg_pooled_pu = sum(a.pickup_distance for a in pooled) / num_pooled
        avg_detour_distance = avg_pooled_pu - avg_hailing_pu
    else:
        avg_detour_distance = 0.0

    return RunMetrics(
        num_riders=total_arrivals,
        num_drivers=num_drivers,
        demand_supply_ratio=total_arrivals / num_drivers if num_drivers else 0.0,
        total_orders=total_arrivals,
        total_matched=total_matched,
        total_fulfilled=total_fulfilled,
        total_cancelled=total_cancelled,
        num_pooled=num_pooled,
        num_pooled_fulfilled=num_pooled_fulfilled,
        fulfillment_rate=fulfillment_rate,
        match_rate=match_rate,
        matched_fulfillment_rate=matched_fulfillment_rate,
        cancellation_rate=cancellation_rate,
        revenue_rate=revenue_rate,
        pooling_rate=pooling_rate,
        pooled_fulfillment_rate=pooled_fulfillment_rate,
        avg_pickup_distance=avg_pickup_distance,
        avg_pickup_time=avg_pickup_time,
        avg_detour_distance=avg_detour_distance,
        total_solve_time=sim_result.total_solve_time,
    )


# ---------------------------------------------------------------------------
# Instance config per grid cell
# ---------------------------------------------------------------------------

def build_cell_instance_config(
    config: FrontierConfig,
    density_multiplier: float,
    patience_range: tuple[float, float],
) -> InstanceConfig:
    """Return the ``InstanceConfig`` for one (density, patience) grid cell.

    Demand is scaled via ``rider_arrival_rate``; driver supply is held fixed.
    """
    base = default_instance_config()
    return replace(
        base,
        num_riders=int(round(config.base_rider_rate * density_multiplier)),
        num_drivers=int(round(config.base_driver_rate)),
        rider_arrival_rate=config.base_rider_rate * density_multiplier,
        driver_arrival_rate=config.base_driver_rate,
        cluster_count=config.cluster_count,
        patience_range=patience_range,
    )


# ---------------------------------------------------------------------------
# Experiment driver
# ---------------------------------------------------------------------------

def run_frontier_experiment(config: FrontierConfig) -> list[dict]:
    """Run the full density x patience x model x seed grid.

    For each (density, patience, seed) one rolling instance is generated and
    every model is run on it (paired comparison).

    Returns:
        List of per-run result dicts (one row per model per instance).
    """
    speed_config = SpeedConfig.default_10pt()
    speed_dist = SpeedDistribution(
        speed_levels=speed_config.speed_levels,
        cdf_values=speed_config.cdf_values,
    )

    rows: list[dict] = []
    total_cells = (
        len(config.density_multipliers)
        * len(config.patience_ranges)
        * config.num_seeds
    )
    cell_idx = 0

    for density in config.density_multipliers:
        for patience in config.patience_ranges:
            instance_config = build_cell_instance_config(config, density, patience)

            for rep in range(config.num_seeds):
                cell_idx += 1
                seed = config.base_seed + rep

                # One instance shared across all models (paired comparison).
                gen_rng = np.random.default_rng(seed)
                riders, drivers, events = generate_rolling_instance(
                    instance_config, speed_config, gen_rng,
                )
                logger.info(
                    "[%d/%d] density=%.1f patience=%s seed=%d N=%d M=%d",
                    cell_idx, total_cells, density, patience, seed,
                    len(riders), len(drivers),
                )

                for model_type in config.model_types:
                    # Fresh solver rng per model, deterministic in the seed.
                    solver_rng = np.random.default_rng(seed + 10_000)
                    sim_result = run_rolling_horizon(
                        model_type=model_type,
                        riders=riders,
                        drivers=drivers,
                        arrival_events=events,
                        speed_dist=speed_dist,
                        config=instance_config,
                        mip_gap=config.mip_gap,
                        time_limit=config.time_limit,
                        rng=solver_rng,
                    )
                    metrics = compute_run_metrics(sim_result, riders, len(drivers))

                    row = {
                        "density_multiplier": density,
                        "patience_min": patience[0],
                        "patience_max": patience[1],
                        "patience_label": f"[{int(patience[0])},{int(patience[1])}]",
                        "seed": seed,
                        "replication": rep,
                        "model_type": model_type,
                        "model_label": MODEL_LABELS.get(model_type, model_type),
                    }
                    row.update(asdict(metrics))
                    rows.append(row)

    return rows


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

_METRIC_FIELDS: tuple[str, ...] = (
    "num_riders", "num_drivers", "demand_supply_ratio",
    "total_matched", "total_fulfilled", "total_cancelled",
    "num_pooled", "num_pooled_fulfilled",
    "fulfillment_rate", "match_rate", "matched_fulfillment_rate", "cancellation_rate",
    "revenue_rate", "pooling_rate", "pooled_fulfillment_rate",
    "avg_pickup_distance", "avg_pickup_time", "avg_detour_distance",
    "total_solve_time",
)


def aggregate_results(rows: list[dict]) -> list[dict]:
    """Aggregate per-run rows into mean/std per (density, patience, model) cell."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (row["density_multiplier"], row["patience_label"], row["model_type"])
        groups.setdefault(key, []).append(row)

    agg: list[dict] = []
    for (density, patience_label, model_type), cell_rows in sorted(groups.items()):
        record = {
            "density_multiplier": density,
            "patience_label": patience_label,
            "model_type": model_type,
            "model_label": MODEL_LABELS.get(model_type, model_type),
            "n_seeds": len(cell_rows),
        }
        for field_name in _METRIC_FIELDS:
            values = np.array([r[field_name] for r in cell_rows], dtype=float)
            record[f"{field_name}_mean"] = float(np.mean(values))
            record[f"{field_name}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        agg.append(record)

    return agg


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def save_csv(rows: list[dict], path: Path) -> None:
    """Write a list of dicts to CSV (fieldnames from the first row)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        logger.warning("No rows to save at %s", path)
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Saved %d rows to %s", len(rows), path)


def log_environment(config: FrontierConfig) -> dict:
    """Collect environment/config info for reproducibility."""
    info: dict = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        import gurobipy as gp
        info["gurobi_version"] = ".".join(str(v) for v in gp.gurobi.version())
    except Exception:
        info["gurobi_version"] = "unavailable"
    info["config"] = asdict(config)
    return info


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def make_plots(agg_rows: list[dict], output_dir: Path) -> list[Path]:
    """Produce the frontier and gap-heatmap figures (publication-quality PDF)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import cm

    plt.rcParams.update({
        "font.size": 11,
        "font.family": "serif",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    })

    figs_dir = output_dir / "figs"
    figs_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    densities = sorted({r["density_multiplier"] for r in agg_rows})
    patiences = sorted(
        {r["patience_label"] for r in agg_rows},
        key=lambda s: int(s.strip("[]").split(",")[1]),
    )
    models = [m for m in DEFAULT_MODELS if any(r["model_type"] == m for r in agg_rows)]

    model_style = {
        "OnlyHail": ("#4C72B0", "o", "Hailing"),
        "Integrated": ("#C44E52", "s", "Integrated"),
        "Greedy": ("#55A868", "^", "Greedy"),
        "GreedyFeasible": ("#8172B3", "D", "GreedyFeasible"),
    }

    def cell(density: float, patience: str, model: str) -> Optional[dict]:
        for r in agg_rows:
            if (r["density_multiplier"] == density
                    and r["patience_label"] == patience
                    and r["model_type"] == model):
                return r
        return None

    # ---- Figure 1: coverage-reliability frontier (one panel per patience) ----
    fig, axes = plt.subplots(
        1, len(patiences), figsize=(5.2 * len(patiences), 4.6), squeeze=False,
    )
    for ax, patience in zip(axes[0], patiences):
        for model in models:
            color, marker, label = model_style[model]
            xs, ys, xe, ye = [], [], [], []
            for density in densities:
                rec = cell(density, patience, model)
                if rec is None:
                    continue
                xs.append(rec["cancellation_rate_mean"])
                ys.append(rec["fulfillment_rate_mean"])
                xe.append(rec["cancellation_rate_std"])
                ye.append(rec["fulfillment_rate_std"])
            ax.plot(xs, ys, "-", color=color, alpha=0.55, lw=1.3, zorder=1)
            ax.errorbar(
                xs, ys, xerr=xe, yerr=ye, fmt=marker, color=color,
                label=label, markersize=7, capsize=2.5, elinewidth=0.8, zorder=2,
            )
            # Annotate density level next to each marker.
            for density, x, y in zip(densities, xs, ys):
                ax.annotate(
                    f"{density:g}x", (x, y), textcoords="offset points",
                    xytext=(4, 4), fontsize=7, color=color,
                )
        ax.set_xlabel("Cancellation rate")
        ax.set_ylabel("Fulfillment rate")
        ax.set_title(f"Patience {patience} min")
        ax.legend(fontsize=8, loc="best")
    fig.suptitle(
        "Coverage-reliability frontier (arrow of labels = demand density; "
        "supply fixed)", y=1.02, fontsize=11,
    )
    frontier_path = figs_dir / "frontier_coverage_reliability.pdf"
    fig.savefig(frontier_path)
    plt.close(fig)
    written.append(frontier_path)

    # ---- Figure 2: gap heatmaps (Integrated - GreedyFeasible) ----
    def gap_matrix(metric: str, model_a: str, model_b: str) -> np.ndarray:
        mat = np.full((len(patiences), len(densities)), np.nan)
        for i, patience in enumerate(patiences):
            for j, density in enumerate(densities):
                a = cell(density, patience, model_a)
                b = cell(density, patience, model_b)
                if a is not None and b is not None:
                    mat[i, j] = a[f"{metric}_mean"] - b[f"{metric}_mean"]
        return mat

    ref = "GreedyFeasible" if "GreedyFeasible" in models else "Greedy"
    fulfil_gap = gap_matrix("fulfillment_rate", "Integrated", ref)
    cancel_gap = gap_matrix("cancellation_rate", "Integrated", ref)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, mat, title, cmap in (
        (axes[0], fulfil_gap, f"Fulfillment gap\n(Integrated - {ref})", "RdBu"),
        (axes[1], cancel_gap, f"Cancellation gap\n(Integrated - {ref})", "RdBu_r"),
    ):
        vmax = np.nanmax(np.abs(mat)) if np.isfinite(mat).any() else 1.0
        im = ax.imshow(mat, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(densities)))
        ax.set_xticklabels([f"{d:g}x" for d in densities])
        ax.set_yticks(range(len(patiences)))
        ax.set_yticklabels(patiences)
        ax.set_xlabel("Demand density")
        ax.set_ylabel("Patience (min)")
        ax.set_title(title)
        for i in range(len(patiences)):
            for j in range(len(densities)):
                if np.isfinite(mat[i, j]):
                    ax.text(
                        j, i, f"{mat[i, j]:+.1%}", ha="center", va="center",
                        fontsize=8,
                        color="black" if abs(mat[i, j]) < 0.6 * vmax else "white",
                    )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(
        "Positive fulfillment gap / negative cancellation gap = Integrated wins",
        y=1.02, fontsize=10,
    )
    heatmap_path = figs_dir / "gap_heatmaps_integrated_vs_greedy.pdf"
    fig.savefig(heatmap_path)
    plt.close(fig)
    written.append(heatmap_path)

    # ---- Figure 3: value of pooling (Integrated - Hailing) ----
    if "OnlyHail" in models:
        pool_ful_gap = gap_matrix("fulfillment_rate", "Integrated", "OnlyHail")
        pool_rate = np.full((len(patiences), len(densities)), np.nan)
        for i, patience in enumerate(patiences):
            for j, density in enumerate(densities):
                rec = cell(density, patience, "Integrated")
                if rec is not None:
                    pool_rate[i, j] = rec["pooling_rate_mean"]

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
        for ax, mat, title, cmap, fmt in (
            (axes[0], pool_ful_gap, "Fulfillment gap\n(Integrated - Hailing)", "RdBu", "{:+.1%}"),
            (axes[1], pool_rate, "Integrated pooling rate", "viridis", "{:.1%}"),
        ):
            finite = np.isfinite(mat)
            if title.startswith("Fulfillment"):
                vmax = np.nanmax(np.abs(mat)) if finite.any() else 1.0
                im = ax.imshow(mat, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
                thresh = 0.6 * vmax
            else:
                im = ax.imshow(mat, cmap=cmap, aspect="auto")
                thresh = 0.6 * (np.nanmax(mat) if finite.any() else 1.0)
            ax.set_xticks(range(len(densities)))
            ax.set_xticklabels([f"{d:g}x" for d in densities])
            ax.set_yticks(range(len(patiences)))
            ax.set_yticklabels(patiences)
            ax.set_xlabel("Demand density")
            ax.set_ylabel("Patience (min)")
            ax.set_title(title)
            for i in range(len(patiences)):
                for j in range(len(densities)):
                    if np.isfinite(mat[i, j]):
                        ax.text(
                            j, i, fmt.format(mat[i, j]), ha="center", va="center",
                            fontsize=8,
                            color="black" if abs(mat[i, j]) < thresh else "white",
                        )
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.suptitle(
            "Where the optimization's pooling layer adds value over hailing-only",
            y=1.02, fontsize=10,
        )
        pooling_path = figs_dir / "pooling_value_integrated_vs_hailing.pdf"
        fig.savefig(pooling_path)
        plt.close(fig)
        written.append(pooling_path)

    return written


def load_aggregated(path: Path) -> list[dict]:
    """Load an aggregated CSV back into typed dicts (for --plots-only)."""
    rows: list[dict] = []
    with path.open() as fh:
        for raw in csv.DictReader(fh):
            row: dict = {}
            for k, v in raw.items():
                if k in ("patience_label", "model_type", "model_label"):
                    row[k] = v
                else:
                    row[k] = float(v)
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def format_frontier_table(agg_rows: list[dict]) -> str:
    """Human-readable aggregated table grouped by patience then density."""
    lines = ["=" * 118, "COVERAGE-RELIABILITY FRONTIER (mean over seeds)", "=" * 118]
    header = (
        f"{'pat':>7} {'dens':>5} {'model':>15} {'N':>5} {'D/S':>5} "
        f"{'match':>7} {'fulfil':>8} {'m-ful':>7} {'cancel':>7} {'rev':>7} "
        f"{'pool':>6} {'pool-ful':>8} {'pu-dist':>7} {'detour':>7} {'time':>7}"
    )
    patiences = sorted(
        {r["patience_label"] for r in agg_rows},
        key=lambda s: int(s.strip("[]").split(",")[1]),
    )
    densities = sorted({r["density_multiplier"] for r in agg_rows})
    for patience in patiences:
        lines.append("-" * 118)
        lines.append(header)
        lines.append("-" * 118)
        for density in densities:
            for model in DEFAULT_MODELS:
                rec = next(
                    (r for r in agg_rows
                     if r["density_multiplier"] == density
                     and r["patience_label"] == patience
                     and r["model_type"] == model),
                    None,
                )
                if rec is None:
                    continue
                lines.append(
                    f"{patience:>7} {density:>4g}x {MODEL_LABELS.get(model, model):>15} "
                    f"{rec['num_riders_mean']:>5.0f} "
                    f"{rec['demand_supply_ratio_mean']:>5.2f} "
                    f"{rec['match_rate_mean']:>7.1%} "
                    f"{rec['fulfillment_rate_mean']:>8.1%} "
                    f"{rec['matched_fulfillment_rate_mean']:>7.1%} "
                    f"{rec['cancellation_rate_mean']:>7.1%} "
                    f"{rec['revenue_rate_mean']:>7.1%} "
                    f"{rec['pooling_rate_mean']:>6.1%} "
                    f"{rec['pooled_fulfillment_rate_mean']:>8.1%} "
                    f"{rec['avg_pickup_distance_mean']:>7.2f} "
                    f"{rec['avg_detour_distance_mean']:>7.2f} "
                    f"{rec['total_solve_time_mean']:>6.2f}s"
                )
    lines.append("=" * 118)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    parser = argparse.ArgumentParser(description="Coverage-reliability frontier experiment")
    parser.add_argument("--num-seeds", type=int, default=10)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--time-limit", type=float, default=120.0)
    parser.add_argument(
        "--density-multipliers", type=float, nargs="+",
        default=[0.5, 1.0, 1.5, 2.0],
    )
    parser.add_argument(
        "--patience", type=float, nargs="+", action="append",
        help="A patience range as two floats, e.g. --patience 1 3 "
             "(repeatable). Defaults to [1,3] [1,5] [1,10].",
    )
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--cluster-count", type=int, default=4,
                        help="Number of spatial clusters K (Table-4 uses 4; "
                             "rolling default is 1).")
    parser.add_argument("--output-dir", type=str, default="results/revision2/frontier")
    parser.add_argument("--plots-only", action="store_true",
                        help="Skip solving; re-plot from existing aggregated CSV.")
    args = parser.parse_args()

    patience_ranges = (
        tuple((p[0], p[1]) for p in args.patience)
        if args.patience else ((1.0, 3.0), (1.0, 5.0), (1.0, 10.0))
    )

    config = FrontierConfig(
        density_multipliers=tuple(args.density_multipliers),
        patience_ranges=patience_ranges,
        model_types=tuple(args.models),
        num_seeds=args.num_seeds,
        base_seed=args.base_seed,
        cluster_count=args.cluster_count,
        time_limit=args.time_limit,
        output_dir=args.output_dir,
    )

    output_dir = PROJECT_ROOT / config.output_dir
    raw_path = output_dir / "frontier_raw.csv"
    agg_path = output_dir / "frontier_aggregated.csv"

    if args.plots_only:
        agg_rows = load_aggregated(agg_path)
        written = make_plots(agg_rows, output_dir)
        print(format_frontier_table(agg_rows))
        print("\nPlots written:")
        for path in written:
            print(f"  {path}")
        return

    logger.info(
        "Grid: %d densities x %d patiences x %d models x %d seeds = %d runs",
        len(config.density_multipliers), len(config.patience_ranges),
        len(config.model_types), config.num_seeds,
        len(config.density_multipliers) * len(config.patience_ranges)
        * len(config.model_types) * config.num_seeds,
    )

    t_start = time.perf_counter()
    rows = run_frontier_experiment(config)
    total_runtime = time.perf_counter() - t_start

    agg_rows = aggregate_results(rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    save_csv(rows, raw_path)
    save_csv(agg_rows, agg_path)

    env = log_environment(config)
    env["total_runtime_seconds"] = total_runtime
    env["num_runs"] = len(rows)
    with (output_dir / "frontier_config.json").open("w") as fh:
        json.dump(env, fh, indent=2, default=str)

    table = format_frontier_table(agg_rows)
    with (output_dir / "frontier_report.txt").open("w") as fh:
        fh.write(table)
        fh.write(f"\n\nTotal runtime: {total_runtime:.1f}s over {len(rows)} runs\n")

    written = make_plots(agg_rows, output_dir)

    print(table)
    print(f"\nTotal runtime: {total_runtime:.1f}s over {len(rows)} runs")
    print("Plots written:")
    for path in written:
        print(f"  {path}")


if __name__ == "__main__":
    main()
