"""Canonical Table 4 re-run with Model_Predecessor added as a seventh row.

Reproduces the manuscript's Table 4 cell exactly -- the same configuration that
``experiments/run_all_experiments.py::run_exp2_benchmark`` used to generate the
published numbers -- and appends Model_Predecessor:

    Rolling horizon, Poisson arrivals E[N]=150 riders / E[M]=100 drivers,
    T=30.1 min, 1-min epochs, K=4 clusters, patience [1, 10] min, uniform
    driver distribution, 30 replications (base seed 42, incremented per rep),
    mip_gap=1e-4, time_limit=300s, saa_scenarios=50.

Because ``run_rolling_experiment`` generates each replication's instance from
``default_rng(seed)`` *before* the model loop and hands every model a fresh
``default_rng(seed + 10000)``, adding a seventh model does NOT perturb the
instances or RNG streams seen by the other six -- their rows reproduce the
published values essentially exactly (deterministic MIPs on identical inputs).

All eight Table-4 metrics are reported per model:
    p     = fulfillment_rate
    p_m   = matched_fulfillment_rate
    c     = cancellation_rate
    r     = revenue_rate
    d_pu  = avg_pickup_distance
    d_det = avg_detour_distance
    q     = pooling_rate
    t     = total_solve_time

Outputs -> results/revision2/predecessor_benchmark/table4_canonical/
"""

from __future__ import annotations

import csv
import json
import logging
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ExperimentConfig, InstanceConfig, SpeedConfig
from experiments.run_experiment import run_rolling_experiment

logger = logging.getLogger(__name__)

# Table-4 row order: the six published models plus the new predecessor.
MODEL_ORDER = [
    "Integrated", "OnlyHail", "Greedy", "GreedyFeasible",
    "SAA", "Deterministic", "Predecessor",
]
DISPLAY_NAME = {
    "Integrated": "Integrated",
    "OnlyHail": "Hailing",
    "Greedy": "Greedy",
    "GreedyFeasible": "GreedyFeasible",
    "SAA": "SAA",
    "Deterministic": "Det(E[V])",
    "Predecessor": "Predecessor",
}

# Published Table-4 values (percent for p / c) for reproduction verification.
PUBLISHED = {
    "Integrated": {"p": 55.03, "c": 27.68},
    "OnlyHail": {"p": 52.17, "c": 21.43},
    "Greedy": {"p": 50.50, "c": 46.38},
    "GreedyFeasible": {"p": 61.43, "c": 9.36},
    "SAA": {"p": 55.44, "c": None},
    "Deterministic": {"p": 68.24, "c": None},
}

METRICS = [
    ("p", "fulfillment_rate"),
    ("p_m", "matched_fulfillment_rate"),
    ("c", "cancellation_rate"),
    ("r", "revenue_rate"),
    ("d_pu", "avg_pickup_distance"),
    ("d_det", "avg_detour_distance"),
    ("q", "pooling_rate"),
    ("t", "total_solve_time"),
]


def build_config() -> ExperimentConfig:
    """Exact exp2 (Table 4) configuration, with Predecessor appended."""
    instance = InstanceConfig(
        num_riders=150,
        num_drivers=100,
        time_horizon=30.1,
        opt_interval=1.0,
        rider_arrival_rate=150.0,
        driver_arrival_rate=100.0,
        match_area=(3.0, 3.0),
        order_area=(15.0, 15.0),
        min_trip_distance=3.0,
        max_trip_distance=15.0,
        patience_range=(1.0, 10.0),
        discount_factor=0.85,
        cluster_count=4,
        driver_distribution="uniform",
        avg_travel_speed=4.13,
        base_fee=14.0,
        time_fee=0.7,
        distance_fee=2.3,
        driver_wait_time=5.0,
    )
    return ExperimentConfig(
        experiment_name="table4_canonical_with_predecessor",
        instance=instance,
        speed=SpeedConfig.default_10pt(),
        model_types=MODEL_ORDER,
        num_replications=30,
        base_seed=42,
        mip_gap=1e-4,
        time_limit=300.0,
        saa_scenarios=50,
        cc_alpha=0.80,
    )


def summarize(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Per-model mean/std for every Table-4 metric (means over 30 seeds)."""
    per_model: dict[str, list[dict]] = {m: [] for m in MODEL_ORDER}
    for row in rows:
        per_model[row["model_type"]].append(row)

    summary: dict[str, dict[str, float]] = {}
    for model, group in per_model.items():
        stats: dict[str, float] = {"num_seeds": len(group)}
        for _, col in METRICS:
            vals = [float(r[col]) for r in group]
            stats[f"{col}_mean"] = statistics.fmean(vals)
            stats[f"{col}_std"] = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        summary[model] = stats
    return summary


def verify_reproduction(summary: dict[str, dict[str, float]], tol: float = 0.05) -> list[str]:
    """Check the six published models reproduce their Table-4 p and c values.

    Returns a list of failure descriptions (empty => all pass).  Tolerance is
    in percentage points (default 0.05 pp, i.e. essentially exact).
    """
    failures: list[str] = []
    for model, ref in PUBLISHED.items():
        got_p = summary[model]["fulfillment_rate_mean"] * 100.0
        if ref["p"] is not None and abs(got_p - ref["p"]) > tol:
            failures.append(f"{model} p: got {got_p:.2f}, published {ref['p']:.2f}")
        if ref["c"] is not None:
            got_c = summary[model]["cancellation_rate_mean"] * 100.0
            if abs(got_c - ref["c"]) > tol:
                failures.append(f"{model} c: got {got_c:.2f}, published {ref['c']:.2f}")
    return failures


def paired_wilcoxon(rows: list[dict], model_a: str, model_b: str) -> dict[str, dict]:
    """Paired Wilcoxon signed-rank test between two models across seeds.

    Rows are paired by replication seed (both models ran on the same instance).
    """
    by_seed_a = {int(r["seed"]): r for r in rows if r["model_type"] == model_a}
    by_seed_b = {int(r["seed"]): r for r in rows if r["model_type"] == model_b}
    seeds = sorted(set(by_seed_a) & set(by_seed_b))

    out: dict[str, dict] = {}
    for label, col in [("p", "fulfillment_rate"),
                       ("c", "cancellation_rate"),
                       ("q", "pooling_rate")]:
        a = np.array([float(by_seed_a[s][col]) for s in seeds])
        b = np.array([float(by_seed_b[s][col]) for s in seeds])
        diff = a - b
        if np.allclose(diff, 0.0):
            stat, pval = float("nan"), 1.0
        else:
            stat, pval = wilcoxon(a, b)
        out[label] = {
            "mean_a": float(a.mean()),
            "mean_b": float(b.mean()),
            "median_diff": float(np.median(diff)),
            "wilcoxon_stat": float(stat),
            "p_value": float(pval),
            "n_pairs": len(seeds),
        }
    return out


def save_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def format_table(summary: dict[str, dict[str, float]]) -> str:
    lines = [
        "=" * 104,
        "TABLE 4 (canonical) + Model_Predecessor  |  N=150, M=100, K=4, "
        "patience [1,10], uniform, 30 reps",
        "=" * 104,
        f"{'Model':<16s} {'p':>7s} {'p_m':>7s} {'c':>7s} {'r':>7s} "
        f"{'d_pu':>7s} {'d_det':>7s} {'q':>7s} {'t_solve':>8s}",
        "-" * 104,
    ]
    for model in MODEL_ORDER:
        s = summary[model]
        lines.append(
            f"{DISPLAY_NAME[model]:<16s} "
            f"{s['fulfillment_rate_mean']*100:>7.2f} "
            f"{s['matched_fulfillment_rate_mean']*100:>7.2f} "
            f"{s['cancellation_rate_mean']*100:>7.2f} "
            f"{s['revenue_rate_mean']*100:>7.2f} "
            f"{s['avg_pickup_distance_mean']:>7.3f} "
            f"{s['avg_detour_distance_mean']:>7.3f} "
            f"{s['pooling_rate_mean']*100:>7.2f} "
            f"{s['total_solve_time_mean']:>8.3f}"
        )
    lines.append("=" * 104)
    lines.append("p, p_m, c, r, q in %; d_pu, d_det in km; t_solve in s (per replication).")
    return "\n".join(lines)


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%H:%M:%S")
    for noisy in ("src.models.hailing_model", "src.models.pooling_model"):
        logging.getLogger(noisy).setLevel(logging.ERROR)

    out_dir = PROJECT_ROOT / "results" / "revision2" / "predecessor_benchmark" / "table4_canonical"
    out_dir.mkdir(parents=True, exist_ok=True)

    config = build_config()
    logger.info("Running canonical Table 4 with 7 models, 30 reps ...")
    t0 = time.perf_counter()
    rows = run_rolling_experiment(config)
    runtime = time.perf_counter() - t0
    logger.info("Finished in %.1fs (%d rows)", runtime, len(rows))

    summary = summarize(rows)
    failures = verify_reproduction(summary)
    wilcox = paired_wilcoxon(rows, "Predecessor", "Integrated")

    # Persist raw + summary CSVs.
    save_csv(rows, out_dir / "table4_canonical_raw.csv")
    summary_rows = []
    for model in MODEL_ORDER:
        r = {"model_type": model, "display_name": DISPLAY_NAME[model]}
        r.update(summary[model])
        summary_rows.append(r)
    save_csv(summary_rows, out_dir / "table4_canonical_summary.csv")

    env = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "config": "N=150 M=100 K=4 patience[1,10] uniform T=30.1 dt=1.0",
        "num_replications": config.num_replications,
        "base_seed": config.base_seed,
        "seeds": [config.base_seed + r for r in range(config.num_replications)],
        "model_types": MODEL_ORDER,
        "mip_gap": config.mip_gap,
        "time_limit": config.time_limit,
        "saa_scenarios": config.saa_scenarios,
        "total_runtime_seconds": runtime,
        "reproduction_check": "PASS" if not failures else "FAIL",
        "reproduction_failures": failures,
    }
    try:
        import gurobipy as gp
        env["gurobi_version"] = ".".join(str(v) for v in gp.gurobi.version())
    except Exception:
        env["gurobi_version"] = "unavailable"
    (out_dir / "table4_canonical_env.json").write_text(json.dumps(env, indent=2, default=str))

    table = format_table(summary)
    print(table)
    print()
    if failures:
        print("REPRODUCTION CHECK: FAIL")
        for f in failures:
            print("  -", f)
    else:
        print("REPRODUCTION CHECK: PASS (all six published rows reproduced within 0.05 pp)")
    print()
    print("Paired Wilcoxon signed-rank: Predecessor vs Integrated (n=30 paired seeds)")
    for label in ("p", "c", "q"):
        w = wilcox[label]
        print(f"  {label}: Pred={w['mean_a']*100:.2f}%  Integrated={w['mean_b']*100:.2f}%  "
              f"median_diff={w['median_diff']*100:+.2f}pp  W={w['wilcoxon_stat']:.1f}  "
              f"p_val={w['p_value']:.4g}")

    log_text = (
        table + "\n\n"
        + ("REPRODUCTION CHECK: PASS\n" if not failures
           else "REPRODUCTION CHECK: FAIL\n" + "\n".join(failures) + "\n")
        + "\nPaired Wilcoxon Predecessor vs Integrated:\n"
        + json.dumps(wilcox, indent=2)
        + f"\n\nTotal runtime: {runtime:.1f}s\n"
    )
    (out_dir / "table4_canonical_run.log").write_text(log_text)
    (out_dir / "wilcoxon_pred_vs_integrated.json").write_text(json.dumps(wilcox, indent=2))
    logger.info("Outputs written to %s", out_dir)


if __name__ == "__main__":
    main()
