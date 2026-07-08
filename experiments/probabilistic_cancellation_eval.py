"""Robustness check: probabilistic cancellation at evaluation time.

Reviewer concern (EJOR major revision, R1 + R2): the paper models cancellation
as a deterministic patience threshold ``cancel iff pickup_time > tau_i``.  R2
asks whether the conclusions survive under a *probabilistic* cancellation law
based on pickup time; R1 objects that riders should accept any ride within
their patience.

This script re-evaluates the paper's Table-4 rolling-horizon benchmark
(N=150, M=100, K=4, T=30.1 min, patience [1,10]) for four models
(Integrated, Hailing, Greedy, GreedyFeasible) under several cancellation laws.
The optimization models are **unchanged** -- they still plan against the hard
threshold.  Only the out-of-sample realized outcome changes: riders cancel
stochastically as a function of the realized pickup time (drawn from the
empirical speed CDF, the same protocol as the C3 OOS fix).

Cancellation laws:
    - hard        : 1{t > tau}                            (baseline == existing OOS)
    - logistic_s* : 1 / (1 + exp(-(t - tau) / s)), s in {0.5, 1.0, 2.0}

Outputs (results/revision2/prob_cancellation/):
    - raw_results.csv         : one row per (seed, model, law)
    - aggregated_results.csv  : mean/std over seeds per (model, law)
    - config.json / env.json  : reproducibility metadata
    - findings.txt            : ranking analysis + verdict
    - prob_cancellation_fig.pdf : fulfillment & cancellation by model x smoothing

Usage::

    python experiments/probabilistic_cancellation_eval.py
    python experiments/probabilistic_cancellation_eval.py --num-seeds 5 --smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import InstanceConfig, SpeedConfig
from src.instance_generator import generate_rolling_instance
from src.speed_distribution import SpeedDistribution
from src.dispatch.rolling_horizon import run_rolling_horizon
from src.evaluation.probabilistic_cancellation import (
    CancellationLaw,
    LawMetrics,
    build_assignment_arrays,
    default_cancellation_laws,
    evaluate_all_laws,
)

logger = logging.getLogger(__name__)

# Model type string -> display label used in the paper.
MODEL_LABELS: dict[str, str] = {
    "Integrated": "Integrated",
    "OnlyHail": "Hailing",
    "Greedy": "Greedy",
    "GreedyFeasible": "GreedyFeasible",
}


@dataclass(frozen=True)
class ProbCancelConfig:
    """Configuration for the probabilistic-cancellation robustness check."""

    num_riders: int = 150
    num_drivers: int = 100
    cluster_count: int = 4
    time_horizon: float = 30.1
    opt_interval: float = 1.0
    patience_low: float = 1.0
    patience_high: float = 10.0
    num_seeds: int = 20
    base_seed: int = 42
    num_scenarios: int = 200  # >= 200 cancellation draws per run
    smoothing_levels: tuple[float, ...] = (0.5, 1.0, 2.0)
    model_types: tuple[str, ...] = (
        "Integrated", "OnlyHail", "Greedy", "GreedyFeasible",
    )
    mip_gap: float = 1e-4
    time_limit: float = 300.0
    output_dir: str = "results/revision2/prob_cancellation"


def build_instance_config(config: ProbCancelConfig) -> InstanceConfig:
    """Build the paper's Table-4 rolling-horizon InstanceConfig."""
    return InstanceConfig(
        num_riders=config.num_riders,
        num_drivers=config.num_drivers,
        time_horizon=config.time_horizon,
        opt_interval=config.opt_interval,
        rider_arrival_rate=float(config.num_riders),
        driver_arrival_rate=float(config.num_drivers),
        match_area=(3.0, 3.0),
        order_area=(15.0, 15.0),
        min_trip_distance=3.0,
        max_trip_distance=15.0,
        patience_range=(config.patience_low, config.patience_high),
        discount_factor=0.85,
        cluster_count=config.cluster_count,
        driver_distribution="uniform",
        avg_travel_speed=4.13,
        base_fee=14.0,
        time_fee=0.7,
        distance_fee=2.3,
        driver_wait_time=5.0,
    )


def run_single_seed(
    instance_config: InstanceConfig,
    speed_config: SpeedConfig,
    speed_dist: SpeedDistribution,
    laws: list[CancellationLaw],
    config: ProbCancelConfig,
    seed: int,
) -> list[dict]:
    """Solve all models for one seed and evaluate every cancellation law.

    The same rolling-horizon instance (arrivals) is shared across models so the
    comparison is paired.  Cancellation evaluation uses a dedicated generator
    seeded deterministically from the run seed.
    """
    gen_rng = np.random.default_rng(seed)
    riders, drivers, events = generate_rolling_instance(
        instance_config, speed_config, gen_rng
    )

    rows: list[dict] = []
    for model_type in config.model_types:
        logger.info("  seed=%d model=%s", seed, model_type)
        sim_result = run_rolling_horizon(
            model_type=model_type,
            riders=riders,
            drivers=drivers,
            arrival_events=events,
            speed_dist=speed_dist,
            config=instance_config,
            mip_gap=config.mip_gap,
            time_limit=config.time_limit,
            rng=np.random.default_rng(seed + 10_000),
        )

        arrays = build_assignment_arrays(sim_result.epoch_results, riders)

        # Dedicated, reproducible RNG for the cancellation evaluation.
        eval_rng = np.random.default_rng(seed + 200_000)
        law_metrics = evaluate_all_laws(
            arrays, speed_dist, laws, config.num_scenarios, eval_rng
        )

        for law in laws:
            m: LawMetrics = law_metrics[law.name]
            rows.append({
                "seed": seed,
                "model_type": model_type,
                "model_label": MODEL_LABELS[model_type],
                "law": law.name,
                "law_kind": law.kind,
                "smoothing": law.smoothing,
                "total_orders": arrays.total_orders,
                "total_matched": m.total_matched,
                "num_pooled": m.num_pooled,
                "fulfillment_rate": m.fulfillment_rate,
                "cancellation_rate": m.cancellation_rate,
                "revenue_rate": m.revenue_rate,
                "fulfillment_mc_std": m.fulfillment_rate_mc_std,
                "solve_time": sim_result.total_solve_time,
            })

    return rows


def run_experiment(config: ProbCancelConfig) -> list[dict]:
    """Run all seeds and models; return flat list of result rows."""
    instance_config = build_instance_config(config)
    speed_config = SpeedConfig.default_10pt()
    speed_dist = SpeedDistribution(
        speed_levels=speed_config.speed_levels,
        cdf_values=speed_config.cdf_values,
    )
    laws = default_cancellation_laws(config.smoothing_levels)

    all_rows: list[dict] = []
    for rep in range(config.num_seeds):
        seed = config.base_seed + rep
        logger.info("Seed %d/%d (seed=%d)", rep + 1, config.num_seeds, seed)
        all_rows.extend(
            run_single_seed(
                instance_config, speed_config, speed_dist, laws, config, seed
            )
        )
    return all_rows


# ---------------------------------------------------------------------------
# Aggregation, ranking analysis and reporting
# ---------------------------------------------------------------------------

def aggregate(rows: list[dict]) -> list[dict]:
    """Aggregate per-seed rows to mean/std over seeds per (model, law)."""
    keys = sorted({(r["model_type"], r["law"]) for r in rows})
    metrics = ["fulfillment_rate", "cancellation_rate", "revenue_rate"]
    agg: list[dict] = []
    for model_type, law in keys:
        subset = [r for r in rows if r["model_type"] == model_type and r["law"] == law]
        entry = {
            "model_type": model_type,
            "model_label": MODEL_LABELS[model_type],
            "law": law,
            "smoothing": subset[0]["smoothing"],
            "num_seeds": len(subset),
        }
        for metric in metrics:
            vals = np.array([r[metric] for r in subset], dtype=np.float64)
            entry[f"{metric}_mean"] = float(vals.mean())
            entry[f"{metric}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        agg.append(entry)
    return agg


def _ranking(agg: list[dict], law: str, metric_mean: str, higher_is_better: bool) -> list[str]:
    """Return model labels ranked (best first) for a law and metric."""
    entries = [e for e in agg if e["law"] == law]
    entries.sort(key=lambda e: e[metric_mean], reverse=higher_is_better)
    return [e["model_label"] for e in entries]


def analyze_rankings(agg: list[dict], laws: list[CancellationLaw]) -> dict:
    """Detect ranking flips and headline-gap survival across laws."""
    law_names = [law.name for law in laws]
    baseline = "hard"

    fulfillment_rank = {ln: _ranking(agg, ln, "fulfillment_rate_mean", True) for ln in law_names}
    cancellation_rank = {ln: _ranking(agg, ln, "cancellation_rate_mean", False) for ln in law_names}

    def lookup(law: str, model_label: str, metric_mean: str) -> float:
        for e in agg:
            if e["law"] == law and e["model_label"] == model_label:
                return e[metric_mean]
        return float("nan")

    # Headline gaps under each law.
    gaps = {}
    for ln in law_names:
        gaps[ln] = {
            # Integrated pooling value: Integrated vs Hailing fulfillment.
            "integrated_vs_hailing_fulfillment": (
                lookup(ln, "Integrated", "fulfillment_rate_mean")
                - lookup(ln, "Hailing", "fulfillment_rate_mean")
            ),
            # GreedyFeasible reliability advantage vs Greedy (lower cancellation).
            "greedy_minus_greedyfeasible_cancellation": (
                lookup(ln, "Greedy", "cancellation_rate_mean")
                - lookup(ln, "GreedyFeasible", "cancellation_rate_mean")
            ),
            # Integrated vs Greedy cancellation (Integrated should be lower).
            "greedy_minus_integrated_cancellation": (
                lookup(ln, "Greedy", "cancellation_rate_mean")
                - lookup(ln, "Integrated", "cancellation_rate_mean")
            ),
        }

    def flip_details(rank: dict[str, list[str]]) -> dict[str, list[str]]:
        """For each law, list the models whose rank position differs from hard."""
        details: dict[str, list[str]] = {}
        base = rank[baseline]
        for ln in law_names:
            if ln == baseline:
                continue
            moved = [m for m in base if base.index(m) != rank[ln].index(m)]
            if moved:
                details[ln] = moved
        return details

    fulfillment_flip_details = flip_details(fulfillment_rank)
    cancellation_flip_details = flip_details(cancellation_rank)
    fulfillment_flips = list(fulfillment_flip_details.keys())
    cancellation_flips = list(cancellation_flip_details.keys())

    # Top-of-podium stability: leader and top-2 set identical across all laws.
    base_full = fulfillment_rank[baseline]
    leader_stable = all(fulfillment_rank[ln][0] == base_full[0] for ln in law_names)
    top2_stable = all(
        set(fulfillment_rank[ln][:2]) == set(base_full[:2]) for ln in law_names
    )

    return {
        "fulfillment_ranking": fulfillment_rank,
        "cancellation_ranking": cancellation_rank,
        "headline_gaps": gaps,
        "fulfillment_ranking_flips_vs_hard": fulfillment_flips,
        "cancellation_ranking_flips_vs_hard": cancellation_flips,
        "fulfillment_flip_details": fulfillment_flip_details,
        "cancellation_flip_details": cancellation_flip_details,
        "fulfillment_leader_stable": leader_stable,
        "fulfillment_top2_stable": top2_stable,
    }


def format_report(
    agg: list[dict],
    analysis: dict,
    laws: list[CancellationLaw],
    config: ProbCancelConfig,
) -> str:
    law_names = [law.name for law in laws]
    model_labels = [MODEL_LABELS[m] for m in config.model_types]
    baseline = "hard"

    def lookup(law: str, model_label: str, key: str) -> float:
        for e in agg:
            if e["law"] == law and e["model_label"] == model_label:
                return e[key]
        return float("nan")

    lines: list[str] = []
    lines.append("=" * 88)
    lines.append("PROBABILISTIC CANCELLATION ROBUSTNESS CHECK (EJOR revision, R1 + R2)")
    lines.append("=" * 88)
    lines.append("")
    lines.append(
        f"Config: N={config.num_riders}, M={config.num_drivers}, K={config.cluster_count}, "
        f"T={config.time_horizon}, patience=[{config.patience_low},{config.patience_high}], "
        f"seeds={config.num_seeds}, cancel-draws/run={config.num_scenarios}"
    )
    lines.append(
        "Models plan against the hard threshold; only realized outcomes use the "
        "probabilistic law."
    )
    lines.append("")

    # Fulfillment table.
    lines.append("-" * 88)
    lines.append("FULFILLMENT RATE  (mean over seeds; higher is better)")
    lines.append("-" * 88)
    header = f"{'Model':<16s}" + "".join(f"{ln:>14s}" for ln in law_names)
    lines.append(header)
    for label in model_labels:
        row = f"{label:<16s}"
        for ln in law_names:
            row += f"{lookup(ln, label, 'fulfillment_rate_mean'):>13.1%} "
        lines.append(row.rstrip())
    lines.append("")

    # Cancellation table.
    lines.append("-" * 88)
    lines.append("CANCELLATION RATE (mean over seeds; lower is better)")
    lines.append("-" * 88)
    lines.append(header)
    for label in model_labels:
        row = f"{label:<16s}"
        for ln in law_names:
            row += f"{lookup(ln, label, 'cancellation_rate_mean'):>13.1%} "
        lines.append(row.rstrip())
    lines.append("")

    # Revenue table.
    lines.append("-" * 88)
    lines.append("REVENUE RATE      (mean over seeds; higher is better)")
    lines.append("-" * 88)
    lines.append(header)
    for label in model_labels:
        row = f"{label:<16s}"
        for ln in law_names:
            row += f"{lookup(ln, label, 'revenue_rate_mean'):>13.1%} "
        lines.append(row.rstrip())
    lines.append("")

    # Rankings.
    lines.append("-" * 88)
    lines.append("MODEL RANKING BY FULFILLMENT (best -> worst)")
    lines.append("-" * 88)
    for ln in law_names:
        lines.append(f"  {ln:<14s}: {' > '.join(analysis['fulfillment_ranking'][ln])}")
    lines.append("")
    lines.append("MODEL RANKING BY (LOW) CANCELLATION (best -> worst)")
    for ln in law_names:
        lines.append(f"  {ln:<14s}: {' > '.join(analysis['cancellation_ranking'][ln])}")
    lines.append("")

    # Headline gaps.
    lines.append("-" * 88)
    lines.append("HEADLINE GAP SURVIVAL (percentage points)")
    lines.append("-" * 88)
    lines.append(
        f"{'Law':<14s}{'Integ-Hail full':>18s}{'Greedy-GF canc':>18s}{'Greedy-Integ canc':>20s}"
    )
    for ln in law_names:
        g = analysis["headline_gaps"][ln]
        lines.append(
            f"{ln:<14s}"
            f"{g['integrated_vs_hailing_fulfillment'] * 100:>17.1f}p"
            f"{g['greedy_minus_greedyfeasible_cancellation'] * 100:>17.1f}p"
            f"{g['greedy_minus_integrated_cancellation'] * 100:>19.1f}p"
        )
    lines.append("")

    # Verdict.
    ff = analysis["fulfillment_ranking_flips_vs_hard"]
    cf = analysis["cancellation_ranking_flips_vs_hard"]
    lines.append("=" * 88)
    lines.append("VERDICT")
    lines.append("=" * 88)
    if not ff:
        lines.append("[OK] Fulfillment ranking IDENTICAL across all smoothing levels.")
    else:
        for ln in ff:
            moved = analysis["fulfillment_flip_details"][ln]
            lines.append(
                f"[~ ] Fulfillment ranking changes under {ln}: only {', '.join(moved)} "
                f"swap position(s)."
            )
    if analysis["fulfillment_leader_stable"]:
        lines.append(
            f"[OK] Fulfillment LEADER unchanged under every law "
            f"({analysis['fulfillment_ranking'][baseline][0]})."
        )
    if analysis["fulfillment_top2_stable"]:
        lines.append(
            "[OK] Fulfillment TOP-2 set unchanged under every law "
            f"({' & '.join(analysis['fulfillment_ranking'][baseline][:2])})."
        )
    if not cf:
        lines.append("[OK] Cancellation ranking IDENTICAL across all smoothing levels.")
    else:
        for ln in cf:
            moved = analysis["cancellation_flip_details"][ln]
            lines.append(
                f"[~ ] Cancellation ranking changes under {ln}: only "
                f"{', '.join(moved)} swap position(s)."
            )

    # Gap-sign survival.
    gap_ok = all(
        analysis["headline_gaps"][ln]["greedy_minus_greedyfeasible_cancellation"] >= -1e-9
        and analysis["headline_gaps"][ln]["greedy_minus_integrated_cancellation"] >= -1e-9
        for ln in law_names
    )
    if gap_ok:
        lines.append(
            "[OK] Reliability gaps keep their sign: GreedyFeasible and Integrated "
            "retain lower cancellation than Greedy under every law."
        )
    else:
        lines.append("[!!] At least one reliability gap changes sign under a smooth law.")
    lines.append("")
    lines.append(
        "NOTE on Figure 1(c): no raw data underlying total_order_cancellations.pdf "
        "was found in data/ (directory empty; only the rendered PDF/EPS exist). A "
        "distance-calibrated law (2c) is therefore SKIPPED. The logistic-in-pickup-"
        "time laws already encode the Figure-1(c) mechanism, since pickup time is "
        "proportional to pickup distance at fixed speed, so cancellation probability "
        "rises monotonically with pickup distance."
    )
    lines.append("=" * 88)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------

def save_raw(rows: list[dict], out_dir: Path) -> Path:
    path = out_dir / "raw_results.csv"
    if not rows:
        return path
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def save_aggregated(agg: list[dict], out_dir: Path) -> Path:
    path = out_dir / "aggregated_results.csv"
    if not agg:
        return path
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(agg[0].keys()))
        writer.writeheader()
        writer.writerows(agg)
    return path


def save_metadata(config: ProbCancelConfig, out_dir: Path, runtime: float) -> None:
    cfg = {k: getattr(config, k) for k in config.__dataclass_fields__}
    cfg["smoothing_levels"] = list(cfg["smoothing_levels"])
    cfg["model_types"] = list(cfg["model_types"])
    with open(out_dir / "config.json", "w") as fh:
        json.dump(cfg, fh, indent=2)

    env = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "total_runtime_seconds": runtime,
    }
    try:
        import gurobipy as gp
        env["gurobi_version"] = gp.gurobi.version()
    except Exception:
        env["gurobi_version"] = "unavailable"
    try:
        import sklearn
        env["sklearn_version"] = sklearn.__version__
    except Exception:
        env["sklearn_version"] = "unavailable"
    with open(out_dir / "env.json", "w") as fh:
        json.dump(env, fh, indent=2, default=str)


def make_figure(agg: list[dict], laws: list[CancellationLaw], config: ProbCancelConfig, out_dir: Path) -> Path:
    """Publication-quality figure: fulfillment & cancellation by model x law."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    law_names = [law.name for law in laws]
    law_display = [("hard" if l == "hard" else l.replace("logistic_s", "s=")) for l in law_names]
    model_labels = [MODEL_LABELS[m] for m in config.model_types]

    def matrix(metric_mean: str) -> np.ndarray:
        mat = np.full((len(model_labels), len(law_names)), np.nan)
        for i, label in enumerate(model_labels):
            for j, ln in enumerate(law_names):
                for e in agg:
                    if e["law"] == ln and e["model_label"] == label:
                        mat[i, j] = e[metric_mean]
        return mat

    fulfill = matrix("fulfillment_rate_mean")
    cancel = matrix("cancellation_rate_mean")
    cancel_std = matrix("cancellation_rate_std")
    fulfill_std = matrix("fulfillment_rate_std")

    plt.rcParams.update({
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    })
    colors = ["#2c7fb8", "#7fcdbb", "#f03b20", "#feb24c"]
    markers = ["o", "s", "^", "D"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    x = np.arange(len(law_names))

    for i, label in enumerate(model_labels):
        axes[0].errorbar(
            x, fulfill[i] * 100, yerr=fulfill_std[i] * 100,
            marker=markers[i], color=colors[i], label=label,
            capsize=3, linewidth=1.8, markersize=6,
        )
        axes[1].errorbar(
            x, cancel[i] * 100, yerr=cancel_std[i] * 100,
            marker=markers[i], color=colors[i], label=label,
            capsize=3, linewidth=1.8, markersize=6,
        )

    for ax, title, ylab in (
        (axes[0], "(a) Fulfillment rate", "Fulfillment rate (%)"),
        (axes[1], "(b) Cancellation rate", "Cancellation rate (%)"),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels(law_display)
        ax.set_xlabel("Cancellation law (logistic smoothing, min)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)

    axes[0].legend(loc="best", frameon=False, fontsize=9)
    fig.suptitle(
        "Robustness of model comparison to probabilistic cancellation "
        f"(N={config.num_riders}, M={config.num_drivers}, K={config.cluster_count}, "
        f"{config.num_seeds} seeds)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = out_dir / "prob_cancellation_fig.pdf"
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(out_dir / "prob_cancellation_fig.png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    parser = argparse.ArgumentParser(description="Probabilistic cancellation robustness check")
    parser.add_argument("--num-seeds", type=int, default=20)
    parser.add_argument("--num-scenarios", type=int, default=200)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--time-limit", type=float, default=300.0)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument(
        "--smoke", action="store_true",
        help="Quick smoke test (few seeds/scenarios) for validation.",
    )
    args = parser.parse_args()

    if args.smoke:
        config = ProbCancelConfig(
            num_seeds=2, num_scenarios=50, base_seed=args.base_seed,
            time_limit=args.time_limit,
        )
    else:
        config = ProbCancelConfig(
            num_seeds=args.num_seeds,
            num_scenarios=args.num_scenarios,
            base_seed=args.base_seed,
            time_limit=args.time_limit,
        )

    out_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / config.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    laws = default_cancellation_laws(config.smoothing_levels)

    logger.info(
        "Prob-cancellation check: models=%s, seeds=%d, laws=%s",
        list(config.model_types), config.num_seeds, [l.name for l in laws],
    )

    t0 = time.perf_counter()
    rows = run_experiment(config)
    runtime = time.perf_counter() - t0

    agg = aggregate(rows)
    analysis = analyze_rankings(agg, laws)
    report = format_report(agg, analysis, laws, config)

    print("\n" + report)
    print(f"\nTotal runtime: {runtime:.1f}s")

    save_raw(rows, out_dir)
    save_aggregated(agg, out_dir)
    save_metadata(config, out_dir, runtime)
    with open(out_dir / "findings.txt", "w") as fh:
        fh.write(report)
        fh.write(f"\n\nTotal runtime: {runtime:.1f}s\n")
    with open(out_dir / "ranking_analysis.json", "w") as fh:
        json.dump(analysis, fh, indent=2)
    make_figure(agg, laws, config, out_dir)

    logger.info("Done. Outputs in %s (runtime %.1fs)", out_dir, runtime)


if __name__ == "__main__":
    main()
