"""Rolling-horizon OOS comparison including Model_Predecessor (K=1).

Strengthens the paper's predecessor comparison for the EJOR revision. The claim
"Integrated beats the Predecessor benchmark out-of-sample" previously rested on
a single STATIC N=50 cell; an internal referee asked for the same comparison in
the ROLLING setting that underlies the headline Table 4 (now K=1).

For each model (Integrated, Hailing, Greedy, GreedyFeasible, Predecessor) this
script runs the rolling-horizon dispatch on paired instances and reports:
    - In-sample (IS) fulfillment/cancellation from the planner's own on_time
      flags (nominal median/expected-speed self-evaluation).
    - Out-of-sample (OOS) fulfillment/cancellation under resampled speeds from
      the empirical CDF (the hard law reproduces the rolling OOS methodology);
      logistic laws are added for completeness since they are cheap.
    - The IS -> OOS cancellation gap  Delta_c = OOS_c(hard) - IS_c.

Key comparison: Integrated vs Predecessor on OOS fulfillment and on Delta_c,
with paired Wilcoxon signed-rank p-values across seeds.

Outputs (results/revision2/prob_cancellation/rolling_oos_predecessor/):
    raw_results.csv, aggregated_results.csv, config.json, env.json, report.txt

Usage::

    python experiments/rolling_oos_predecessor_eval.py
    python experiments/rolling_oos_predecessor_eval.py --num-seeds 5 --smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import InstanceConfig, SpeedConfig
from src.instance_generator import generate_rolling_instance
from src.speed_distribution import SpeedDistribution
from src.dispatch.rolling_horizon import run_rolling_horizon
from src.evaluation.probabilistic_cancellation import (
    CancellationLaw,
    build_assignment_arrays,
    compute_insample_metrics,
    default_cancellation_laws,
    evaluate_all_laws,
)

logger = logging.getLogger(__name__)

MODEL_LABELS: dict[str, str] = {
    "Integrated": "Integrated",
    "OnlyHail": "Hailing",
    "Greedy": "Greedy",
    "GreedyFeasible": "GreedyFeasible",
    "Predecessor": "Predecessor",
}


@dataclass(frozen=True)
class RollingPredecessorConfig:
    num_riders: int = 150
    num_drivers: int = 100
    cluster_count: int = 1  # paper's headline Table 4 is now K=1
    time_horizon: float = 30.1
    opt_interval: float = 1.0
    patience_low: float = 1.0
    patience_high: float = 10.0
    num_seeds: int = 20
    base_seed: int = 42
    num_scenarios: int = 200
    smoothing_levels: tuple[float, ...] = (0.5, 1.0, 2.0)
    model_types: tuple[str, ...] = (
        "Integrated", "OnlyHail", "Greedy", "GreedyFeasible", "Predecessor",
    )
    mip_gap: float = 1e-4
    time_limit: float = 300.0
    output_dir: str = "results/revision2/prob_cancellation/rolling_oos_predecessor"


def build_instance_config(config: RollingPredecessorConfig) -> InstanceConfig:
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
    config: RollingPredecessorConfig,
    seed: int,
) -> list[dict]:
    """Solve every model on one paired instance; report IS and OOS metrics."""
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

        insample = compute_insample_metrics(sim_result.epoch_results, riders)
        arrays = build_assignment_arrays(sim_result.epoch_results, riders)
        eval_rng = np.random.default_rng(seed + 200_000)
        law_metrics = evaluate_all_laws(
            arrays, speed_dist, laws, config.num_scenarios, eval_rng
        )

        oos_hard = law_metrics["hard"]
        for law in laws:
            m = law_metrics[law.name]
            delta_c = m.cancellation_rate - insample.cancellation_rate
            rows.append({
                "seed": seed,
                "model_type": model_type,
                "model_label": MODEL_LABELS[model_type],
                "law": law.name,
                "smoothing": law.smoothing,
                "total_orders": insample.total_orders,
                "total_matched": insample.total_matched,
                "num_pooled": m.num_pooled,
                "insample_fulfillment": insample.fulfillment_rate,
                "insample_cancellation": insample.cancellation_rate,
                "oos_fulfillment": m.fulfillment_rate,
                "oos_cancellation": m.cancellation_rate,
                "delta_cancellation": delta_c,
                "oos_revenue": m.revenue_rate,
                "solve_time": sim_result.total_solve_time,
            })

    return rows


def run_experiment(config: RollingPredecessorConfig) -> list[dict]:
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


def aggregate(rows: list[dict]) -> list[dict]:
    keys = sorted({(r["model_type"], r["law"]) for r in rows})
    metrics = [
        "insample_fulfillment", "insample_cancellation",
        "oos_fulfillment", "oos_cancellation", "delta_cancellation",
        "oos_revenue",
    ]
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


def _paired_series(rows: list[dict], model_type: str, law: str, metric: str) -> dict[int, float]:
    return {
        r["seed"]: r[metric]
        for r in rows
        if r["model_type"] == model_type and r["law"] == law
    }


def _wilcoxon_paired(
    a: dict[int, float], b: dict[int, float]
) -> tuple[float, float, float]:
    """Return (median diff a-b, wilcoxon stat, p-value) over shared seeds."""
    seeds = sorted(set(a) & set(b))
    da = np.array([a[s] for s in seeds])
    db = np.array([b[s] for s in seeds])
    diff = da - db
    median_diff = float(np.median(diff))
    if np.allclose(diff, 0.0):
        return median_diff, 0.0, 1.0
    stat, pval = wilcoxon(da, db)  # two-sided
    return median_diff, float(stat), float(pval)


def analyze_integrated_vs_predecessor(rows: list[dict], law: str = "hard") -> dict:
    """Paired Wilcoxon: Integrated vs Predecessor on OOS fulfillment and Delta_c."""
    result: dict[str, dict] = {}
    for metric, better in (
        ("oos_fulfillment", "higher"),
        ("delta_cancellation", "lower"),
        ("oos_cancellation", "lower"),
    ):
        integ = _paired_series(rows, "Integrated", law, metric)
        pred = _paired_series(rows, "Predecessor", law, metric)
        median_diff, stat, pval = _wilcoxon_paired(integ, pred)
        result[metric] = {
            "law": law,
            "better_when": better,
            "integrated_mean": float(np.mean(list(integ.values()))),
            "predecessor_mean": float(np.mean(list(pred.values()))),
            "median_diff_integrated_minus_predecessor": median_diff,
            "wilcoxon_stat": stat,
            "wilcoxon_p": pval,
            "n_pairs": len(set(integ) & set(pred)),
        }
    return result


def format_report(
    agg: list[dict],
    stats: dict,
    laws: list[CancellationLaw],
    config: RollingPredecessorConfig,
) -> str:
    model_labels = [MODEL_LABELS[m] for m in config.model_types]

    def lookup(law: str, label: str, key: str) -> float:
        for e in agg:
            if e["law"] == law and e["model_label"] == label:
                return e[key]
        return float("nan")

    lines: list[str] = []
    lines.append("=" * 92)
    lines.append("ROLLING-HORIZON OOS COMPARISON WITH MODEL_PREDECESSOR (EJOR revision)")
    lines.append("=" * 92)
    lines.append("")
    lines.append(
        f"Config: N={config.num_riders}, M={config.num_drivers}, K={config.cluster_count} "
        f"(headline Table 4 setting), T={config.time_horizon}, "
        f"patience=[{config.patience_low},{config.patience_high}], seeds={config.num_seeds}, "
        f"cancel-draws/run={config.num_scenarios}"
    )
    lines.append(
        "IS = planner's own on_time (nominal speed); OOS = resampled empirical "
        "speeds (hard law). Delta_c = OOS_c(hard) - IS_c."
    )
    lines.append("")

    # Main IS-vs-OOS table under the hard law.
    lines.append("-" * 92)
    lines.append("HARD LAW (rolling OOS): in-sample vs out-of-sample")
    lines.append("-" * 92)
    lines.append(
        f"{'Model':<16s}{'IS p':>10s}{'IS c':>10s}{'OOS p':>10s}"
        f"{'OOS c':>10s}{'Delta_c':>12s}"
    )
    for label in model_labels:
        lines.append(
            f"{label:<16s}"
            f"{lookup('hard', label, 'insample_fulfillment_mean'):>9.1%} "
            f"{lookup('hard', label, 'insample_cancellation_mean'):>9.1%} "
            f"{lookup('hard', label, 'oos_fulfillment_mean'):>9.1%} "
            f"{lookup('hard', label, 'oos_cancellation_mean'):>9.1%} "
            f"{lookup('hard', label, 'delta_cancellation_mean') * 100:>+10.1f}p"
        )
    lines.append("")

    # OOS cancellation across laws (robustness of the predecessor comparison).
    law_names = [l.name for l in laws]
    lines.append("-" * 92)
    lines.append("OOS CANCELLATION across cancellation laws")
    lines.append("-" * 92)
    header = f"{'Model':<16s}" + "".join(f"{ln:>15s}" for ln in law_names)
    lines.append(header)
    for label in model_labels:
        row = f"{label:<16s}"
        for ln in law_names:
            row += f"{lookup(ln, label, 'oos_cancellation_mean'):>14.1%} "
        lines.append(row.rstrip())
    lines.append("")
    lines.append("OOS FULFILLMENT across cancellation laws")
    lines.append(header)
    for label in model_labels:
        row = f"{label:<16s}"
        for ln in law_names:
            row += f"{lookup(ln, label, 'oos_fulfillment_mean'):>14.1%} "
        lines.append(row.rstrip())
    lines.append("")

    # Wilcoxon verdict.
    lines.append("=" * 92)
    lines.append("INTEGRATED vs PREDECESSOR (paired Wilcoxon signed-rank, hard law)")
    lines.append("=" * 92)
    for metric, human in (
        ("oos_fulfillment", "OOS fulfillment (higher is better)"),
        ("oos_cancellation", "OOS cancellation (lower is better)"),
        ("delta_cancellation", "IS->OOS cancellation gap Delta_c (lower is better)"),
    ):
        s = stats[metric]
        lines.append(f"{human}:")
        lines.append(
            f"    Integrated={s['integrated_mean']:.3f}  "
            f"Predecessor={s['predecessor_mean']:.3f}  "
            f"median(Integ-Pred)={s['median_diff_integrated_minus_predecessor']:+.3f}  "
            f"W={s['wilcoxon_stat']:.1f}  p={s['wilcoxon_p']:.2e}  "
            f"(n={s['n_pairs']})"
        )
    lines.append("")

    ff = stats["oos_fulfillment"]
    dc = stats["delta_cancellation"]
    full_win = (
        ff["median_diff_integrated_minus_predecessor"] > 0 and ff["wilcoxon_p"] < 0.05
    )
    dc_win = (
        dc["median_diff_integrated_minus_predecessor"] < 0 and dc["wilcoxon_p"] < 0.05
    )
    lines.append("-" * 92)
    lines.append("VERDICT")
    lines.append("-" * 92)
    if full_win:
        lines.append(
            "[OK] Integrated has significantly HIGHER OOS fulfillment than "
            f"Predecessor in the rolling K=1 setting (p={ff['wilcoxon_p']:.2e})."
        )
    elif ff["median_diff_integrated_minus_predecessor"] > 0:
        lines.append(
            "[~ ] Integrated has higher OOS fulfillment than Predecessor but the "
            f"paired test is not significant (p={ff['wilcoxon_p']:.2e})."
        )
    else:
        lines.append(
            "[!!] Integrated does NOT exceed Predecessor on OOS fulfillment "
            f"(median diff {ff['median_diff_integrated_minus_predecessor']:+.3f})."
        )
    if dc_win:
        lines.append(
            "[OK] Integrated has a significantly SMALLER IS->OOS cancellation gap "
            f"(Delta_c) than Predecessor (p={dc['wilcoxon_p']:.2e}): it is less "
            "over-optimistic once speeds are realized."
        )
    else:
        lines.append(
            "[~ ] Integrated's IS->OOS cancellation gap is not significantly "
            f"smaller than Predecessor's (p={dc['wilcoxon_p']:.2e})."
        )
    lines.append("=" * 92)
    return "\n".join(lines)


def save_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_metadata(config: RollingPredecessorConfig, out_dir: Path, runtime: float) -> None:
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
        import scipy
        env["scipy_version"] = scipy.__version__
    except Exception:
        env["scipy_version"] = "unavailable"
    try:
        import gurobipy as gp
        env["gurobi_version"] = gp.gurobi.version()
    except Exception:
        env["gurobi_version"] = "unavailable"
    with open(out_dir / "env.json", "w") as fh:
        json.dump(env, fh, indent=2, default=str)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    parser = argparse.ArgumentParser(description="Rolling OOS predecessor comparison (K=1)")
    parser.add_argument("--num-seeds", type=int, default=20)
    parser.add_argument("--num-scenarios", type=int, default=200)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--time-limit", type=float, default=300.0)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        config = RollingPredecessorConfig(
            num_seeds=3, num_scenarios=50, base_seed=args.base_seed,
            time_limit=args.time_limit,
        )
    else:
        config = RollingPredecessorConfig(
            num_seeds=args.num_seeds,
            num_scenarios=args.num_scenarios,
            base_seed=args.base_seed,
            time_limit=args.time_limit,
        )

    out_dir = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / config.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    laws = default_cancellation_laws(config.smoothing_levels)

    logger.info(
        "Rolling OOS predecessor check (K=%d): models=%s, seeds=%d",
        config.cluster_count, list(config.model_types), config.num_seeds,
    )

    t0 = time.perf_counter()
    rows = run_experiment(config)
    runtime = time.perf_counter() - t0

    agg = aggregate(rows)
    stats = analyze_integrated_vs_predecessor(rows, law="hard")
    report = format_report(agg, stats, laws, config)

    print("\n" + report)
    print(f"\nTotal runtime: {runtime:.1f}s")

    save_csv(rows, out_dir / "raw_results.csv")
    save_csv(agg, out_dir / "aggregated_results.csv")
    save_metadata(config, out_dir, runtime)
    with open(out_dir / "report.txt", "w") as fh:
        fh.write(report)
        fh.write(f"\n\nTotal runtime: {runtime:.1f}s\n")
    with open(out_dir / "integrated_vs_predecessor_stats.json", "w") as fh:
        json.dump(stats, fh, indent=2)

    logger.info("Done. Outputs in %s (runtime %.1fs)", out_dir, runtime)


if __name__ == "__main__":
    main()
