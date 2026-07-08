"""Headline rolling-horizon benchmark table at K=1 (revised manuscript Table 4).

Same Table-4 cell as the published table but with clustering removed (K=1, a
single global cluster) for EVERY model -- the paper now reserves clustering for
large static batches only.  All seven models are run through the existing
``run_rolling_experiment`` pipeline UNCHANGED (no model logic modified):

    Integrated, Hailing (OnlyHail), Greedy, GreedyFeasible, SAA, Det(E[V]),
    Predecessor.

Cell: rolling horizon, Poisson E[N]=150 / E[M]=100, T=30.1 min, dt=1 min,
patience [1,10] min, uniform driver distribution, cluster_count=1, 30
replications (base seed 42, incremented), mip_gap=1e-4, time_limit=300s,
saa_scenarios=50.  Because instances are generated from default_rng(seed)
before the model loop and each model receives default_rng(seed+10000), all
seven models are evaluated on the SAME paired instances.

Reported per model (means and stds over 30 seeds):
    p     fulfillment_rate         p_m   matched_fulfillment_rate
    c     cancellation_rate        r     revenue_rate
    d_pu  avg_pickup_distance      d_det avg_detour_distance
    q     pooling_rate             t     total_solve_time

Also: paired Wilcoxon signed-rank (Holm-corrected across the 6 comparisons per
metric) for Integrated vs each other model on p and c.

Outputs -> results/revision2/table4_k1_final/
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

MODEL_ORDER = [
    "Integrated", "OnlyHail", "Greedy", "GreedyFeasible",
    "SAA", "Deterministic", "Predecessor",
]
DISPLAY_NAME = {
    "Integrated": "Integrated", "OnlyHail": "Hailing", "Greedy": "Greedy",
    "GreedyFeasible": "GreedyFeasible", "SAA": "SAA",
    "Deterministic": "Det(E[V])", "Predecessor": "Predecessor",
}
METRICS = [
    ("p", "fulfillment_rate"), ("p_m", "matched_fulfillment_rate"),
    ("c", "cancellation_rate"), ("r", "revenue_rate"),
    ("d_pu", "avg_pickup_distance"), ("d_det", "avg_detour_distance"),
    ("q", "pooling_rate"), ("t", "total_solve_time"),
]
PCT_METRICS = {"p", "p_m", "c", "r", "q"}  # displayed as percentages


def build_config() -> ExperimentConfig:
    instance = InstanceConfig(
        num_riders=150, num_drivers=100, time_horizon=30.1, opt_interval=1.0,
        rider_arrival_rate=150.0, driver_arrival_rate=100.0,
        match_area=(3.0, 3.0), order_area=(15.0, 15.0),
        min_trip_distance=3.0, max_trip_distance=15.0,
        patience_range=(1.0, 10.0), discount_factor=0.85,
        cluster_count=1,  # <-- K=1: no clustering
        driver_distribution="uniform", avg_travel_speed=4.13,
        base_fee=14.0, time_fee=0.7, distance_fee=2.3, driver_wait_time=5.0,
    )
    return ExperimentConfig(
        experiment_name="table4_k1_final",
        instance=instance, speed=SpeedConfig.default_10pt(),
        model_types=MODEL_ORDER, num_replications=30, base_seed=42,
        mip_gap=1e-4, time_limit=300.0, saa_scenarios=50, cc_alpha=0.80,
    )


def summarize(rows: list[dict]) -> dict[str, dict[str, float]]:
    per_model: dict[str, list[dict]] = {m: [] for m in MODEL_ORDER}
    for r in rows:
        per_model[r["model_type"]].append(r)
    out: dict[str, dict[str, float]] = {}
    for model, group in per_model.items():
        s: dict[str, float] = {"num_seeds": len(group)}
        for _, col in METRICS:
            vals = [float(r[col]) for r in group]
            s[f"{col}_mean"] = statistics.fmean(vals)
            s[f"{col}_std"] = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        out[model] = s
    return out


def holm_adjust(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjustment (monotone, capped at 1.0)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adjusted[idx] = min(1.0, running)
    return adjusted


def paired_wilcoxon_vs_integrated(rows: list[dict]) -> dict:
    """Integrated vs every other model on p and c, Holm-corrected per metric."""
    by_model_seed = {m: {} for m in MODEL_ORDER}
    for r in rows:
        by_model_seed[r["model_type"]][int(r["seed"])] = r

    others = [m for m in MODEL_ORDER if m != "Integrated"]
    result: dict[str, dict] = {}
    for label, col in [("p", "fulfillment_rate"), ("c", "cancellation_rate")]:
        raw_p, stats_stat, med_diff = {}, {}, {}
        for other in others:
            seeds = sorted(set(by_model_seed["Integrated"]) & set(by_model_seed[other]))
            xi = np.array([float(by_model_seed["Integrated"][s][col]) for s in seeds])
            xo = np.array([float(by_model_seed[other][s][col]) for s in seeds])
            diff = xi - xo
            if np.allclose(diff, 0.0):
                stat, pval = float("nan"), 1.0
            else:
                stat, pval = wilcoxon(xi, xo)
            raw_p[other] = float(pval)
            stats_stat[other] = float(stat)
            med_diff[other] = float(np.median(diff))
        adj = holm_adjust([raw_p[o] for o in others])
        result[label] = {
            other: {
                "median_diff_integrated_minus_other": med_diff[other],
                "wilcoxon_stat": stats_stat[other],
                "p_value_raw": raw_p[other],
                "p_value_holm": adj[i],
            }
            for i, other in enumerate(others)
        }
    return result


def format_table(summary: dict[str, dict[str, float]]) -> str:
    L = ["=" * 128,
         "REVISED TABLE 4 (K=1, no clustering)  |  rolling horizon, N=150, M=100, "
         "T=30.1, dt=1, patience [1,10], uniform, 30 reps",
         "=" * 128,
         f"{'Model':<15s} | {'p':>13s} {'p_m':>13s} {'c':>13s} {'r':>13s} "
         f"{'d_pu':>12s} {'d_det':>12s} {'q':>13s} {'t_solve':>12s}",
         f"{'':<15s} | {'mean±std':>13s} {'mean±std':>13s} {'mean±std':>13s} "
         f"{'mean±std':>13s} {'mean±std':>12s} {'mean±std':>12s} "
         f"{'mean±std':>13s} {'mean±std':>12s}",
         "-" * 128]
    for model in MODEL_ORDER:
        s = summary[model]
        cells = []
        for short, col in METRICS:
            mean, std = s[f"{col}_mean"], s[f"{col}_std"]
            if short in PCT_METRICS:
                cells.append(f"{mean*100:6.2f}±{std*100:5.2f}")
            elif short == "t":
                cells.append(f"{mean:6.3f}±{std:4.3f}")
            else:
                cells.append(f"{mean:6.3f}±{std:4.3f}")
        L.append(f"{DISPLAY_NAME[model]:<15s} | " + " ".join(
            f"{c:>13s}" if METRICS[i][0] not in ('d_pu', 'd_det', 't')
            else f"{c:>12s}" for i, c in enumerate(cells)))
    L += ["=" * 128,
          "p, p_m, c, r, q in % ; d_pu, d_det in km ; t_solve = total per replication (s).",
          "All seven models run at K=1 (single global cluster) on identical paired instances."]
    return "\n".join(L)


def format_wilcoxon(wil: dict) -> str:
    L = ["", "Paired Wilcoxon signed-rank, Integrated vs each model (Holm-corrected; n=30 paired seeds)",
         "positive median_diff => Integrated higher than the other model", ""]
    for label in ("p", "c"):
        L.append(f"[{label}]  {'vs Model':<16s} {'med_diff':>10s} {'p_raw':>12s} {'p_holm':>12s} {'sig(0.05)':>10s}")
        for other, d in wil[label].items():
            unit = 100.0
            sig = "yes" if d["p_value_holm"] < 0.05 else "no"
            L.append(f"     {DISPLAY_NAME[other]:<16s} "
                     f"{d['median_diff_integrated_minus_other']*unit:>+9.2f} "
                     f"{d['p_value_raw']:>12.4g} {d['p_value_holm']:>12.4g} {sig:>10s}")
        L.append("")
    return "\n".join(L)


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%H:%M:%S")
    for noisy in ("src.models.hailing_model", "src.models.pooling_model"):
        logging.getLogger(noisy).setLevel(logging.ERROR)

    out_dir = PROJECT_ROOT / "results" / "revision2" / "table4_k1_final"
    out_dir.mkdir(parents=True, exist_ok=True)

    config = build_config()
    logger.info("Running revised Table 4 at K=1: 7 models x 30 reps ...")
    t0 = time.perf_counter()
    rows = run_rolling_experiment(config)
    runtime = time.perf_counter() - t0
    logger.info("Finished in %.1fs (%d rows)", runtime, len(rows))

    summary = summarize(rows)
    wil = paired_wilcoxon_vs_integrated(rows)

    # Persist raw + summary CSV.
    with (out_dir / "table4_k1_raw.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    summ_rows = [{"model_type": m, "display_name": DISPLAY_NAME[m], **summary[m]}
                 for m in MODEL_ORDER]
    with (out_dir / "table4_k1_summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ_rows[0].keys()))
        w.writeheader(); w.writerows(summ_rows)

    table = format_table(summary)
    wtext = format_wilcoxon(wil)
    print(table)
    print(wtext)
    print(f"Total runtime: {runtime:.1f}s")

    env = {
        "python_version": sys.version, "platform": platform.platform(),
        "numpy_version": np.__version__,
        "config": "N=150 M=100 K=1 patience[1,10] uniform T=30.1 dt=1.0",
        "num_replications": 30, "base_seed": 42,
        "seeds": [42 + r for r in range(30)], "model_types": MODEL_ORDER,
        "mip_gap": 1e-4, "time_limit": 300.0, "saa_scenarios": 50,
        "total_runtime_seconds": runtime,
        "wilcoxon_integrated_vs_others_holm": wil,
    }
    try:
        import gurobipy as gp
        env["gurobi_version"] = ".".join(str(v) for v in gp.gurobi.version())
    except Exception:
        env["gurobi_version"] = "unavailable"
    (out_dir / "table4_k1_env.json").write_text(json.dumps(env, indent=2, default=str))
    (out_dir / "table4_k1_run.log").write_text(
        table + "\n" + wtext + f"\nTotal runtime: {runtime:.1f}s\n")
    (out_dir / "wilcoxon_holm.json").write_text(json.dumps(wil, indent=2))
    logger.info("Outputs written to %s", out_dir)


if __name__ == "__main__":
    main()
