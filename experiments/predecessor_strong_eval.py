"""Strong-predecessor benchmark: does pricing the reliability spillover matter?

Runs three PAIRED-instance comparisons of ``Model_Integrated`` against the two
predecessor benchmarks -- ``Model_Predecessor`` (naive median-speed pooling
add-on) and the new ``Model_PredecessorStrong`` (probability-weighted pooling
add-on WITHOUT reliability-spillover pricing).  See
:mod:`src.models.predecessor_strong_model` for the exact Step-B rule.

Scientific question
-------------------
Our Stage-2 model accepts a pooling match only if it prices the spillover:
``pi_ij = theta*r_p*phi_dagger + theta*r_i*phi_ddagger - r_bar_p >= 0``.
PredecessorStrong is the strongest natural Rong-et-al. extension that applies
the same on-time-probability weighting to the pooling leg but OMITS the
``- r_bar_p`` netting (and the ``phi_dagger`` primary term).  If pricing the
spillover matters, Integrated should beat PredecessorStrong; the mechanism
should surface as elevated PredecessorStrong cancellations (decomposed into
primary vs secondary riders).  A tie is a legitimate, reported finding.

Three settings (all on paired seeds so every comparison is per-instance)
------------------------------------------------------------------------
1. ``table4``     -- rolling K=1 headline cell (N=150/M=100, T=30.1,
                     patience[1,10], 30 seeds base 42).  In-sample metrics
                     p, p_m, c, r, q + IS/OOS primary-vs-secondary cancellation.
2. ``rolling_oos``-- rolling K=1, hard law, 20 seeds, 200 cancellation draws.
                     IS vs OOS p and c, Delta_c, primary-vs-secondary OOS c.
3. ``static_oos`` -- static EC.9-style N=50/M=35/K=1, 30 reps, 1000 draws.
                     IS vs OOS p and c, primary-vs-secondary OOS c.

For every setting a paired Wilcoxon signed-rank test (Holm-corrected across the
three metrics p, c, q) compares Integrated vs PredecessorStrong.

Outputs -> results/revision2/predecessor_strong/

Usage::

    python experiments/predecessor_strong_eval.py                 # all three, full
    python experiments/predecessor_strong_eval.py --setting table4
    python experiments/predecessor_strong_eval.py --smoke         # tiny, fast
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
from scipy.stats import wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import InstanceConfig, SpeedConfig
from src.data_types import ServiceType
from src.instance_generator import (
    generate_rolling_instance,
    generate_static_instance,
)
from src.speed_distribution import SpeedDistribution
from src.dispatch.rolling_horizon import run_rolling_horizon
from src.dispatch.single_epoch import run_single_epoch
from src.evaluation.probabilistic_cancellation import (
    AssignmentArrays,
    CancellationLaw,
    build_assignment_arrays,
    compute_insample_metrics,
    evaluate_law_on_arrays,
)

logger = logging.getLogger(__name__)

MODELS = ("Integrated", "Predecessor", "PredecessorStrong")
DISPLAY = {
    "Integrated": "Integrated",
    "Predecessor": "Predecessor",
    "PredecessorStrong": "PredStrong",
}
HARD_LAW = CancellationLaw(name="hard", kind="hard")


# ===========================================================================
# Shared helpers
# ===========================================================================

def _instance_config(
    num_riders: int,
    num_drivers: int,
    time_horizon: float,
    cluster_count: int,
    patience: tuple[float, float],
) -> InstanceConfig:
    return InstanceConfig(
        num_riders=num_riders,
        num_drivers=num_drivers,
        time_horizon=time_horizon,
        opt_interval=1.0,
        rider_arrival_rate=float(num_riders),
        driver_arrival_rate=float(num_drivers),
        match_area=(3.0, 3.0),
        order_area=(15.0, 15.0),
        min_trip_distance=3.0,
        max_trip_distance=15.0,
        patience_range=patience,
        discount_factor=0.85,
        cluster_count=cluster_count,
        driver_distribution="uniform",
        avg_travel_speed=4.13,
        base_fee=14.0,
        time_fee=0.7,
        distance_fee=2.3,
        driver_wait_time=5.0,
    )


def _insample_from_assignments(all_assignments: list, riders: dict) -> dict:
    """In-sample metrics computed exactly like run_rolling_experiment.

    Splits cancellation into PRIMARY (hailing) vs SECONDARY (pooling) riders --
    the key mechanism readout: unpriced spillover should elevate the pooling
    (and, via route protection, primarily the *secondary*) cancellation.
    """
    matched = {a.rider_id for a in all_assignments}
    fulfilled = {a.rider_id for a in all_assignments if a.on_time}

    hail = [a for a in all_assignments if a.service_type == ServiceType.HAILING]
    pool = [a for a in all_assignments if a.service_type == ServiceType.POOLING]
    hail_on = sum(1 for a in hail if a.on_time)
    pool_on = sum(1 for a in pool if a.on_time)

    total_orders = len(riders)
    total_matched = len(matched)
    total_fulfilled = len(fulfilled)
    total_order_revenue = sum(r.reward for r in riders.values())
    fulfilled_revenue = sum(riders[rid].reward for rid in fulfilled)

    return {
        "total_orders": total_orders,
        "total_matched": total_matched,
        "num_primary": len(hail),
        "num_secondary": len(pool),
        "p": total_fulfilled / total_orders if total_orders else 0.0,
        "p_m": total_fulfilled / total_matched if total_matched else 0.0,
        "c": (total_matched - total_fulfilled) / total_matched if total_matched else 0.0,
        "r": fulfilled_revenue / total_order_revenue if total_order_revenue else 0.0,
        "q": len(pool) / total_matched if total_matched else 0.0,
        "c_primary": (len(hail) - hail_on) / len(hail) if hail else 0.0,
        "c_secondary": (len(pool) - pool_on) / len(pool) if pool else 0.0,
    }


def _subset_arrays(arrays: AssignmentArrays, mask: np.ndarray) -> AssignmentArrays:
    """Build an AssignmentArrays over a boolean mask (for group-wise OOS)."""
    return AssignmentArrays(
        pickup_distance=arrays.pickup_distance[mask],
        remaining_patience=arrays.remaining_patience[mask],
        reward=arrays.reward[mask],
        is_pooling=arrays.is_pooling[mask],
        total_orders=int(mask.sum()),
        total_order_revenue=float(arrays.reward[mask].sum()),
    )


def _oos_hard(
    arrays: AssignmentArrays,
    speed_dist: SpeedDistribution,
    num_scenarios: int,
    rng: np.random.Generator,
) -> dict:
    """Hard-law OOS metrics with a primary-vs-secondary cancellation split."""
    overall = evaluate_law_on_arrays(arrays, speed_dist, HARD_LAW, num_scenarios, rng)
    mask = arrays.is_pooling
    prim = _subset_arrays(arrays, ~mask)
    sec = _subset_arrays(arrays, mask)
    c_primary = (
        evaluate_law_on_arrays(prim, speed_dist, HARD_LAW, num_scenarios, rng).cancellation_rate
        if prim.pickup_distance.size else 0.0
    )
    c_secondary = (
        evaluate_law_on_arrays(sec, speed_dist, HARD_LAW, num_scenarios, rng).cancellation_rate
        if sec.pickup_distance.size else 0.0
    )
    return {
        "oos_p": overall.fulfillment_rate,
        "oos_c": overall.cancellation_rate,
        "oos_c_primary": c_primary,
        "oos_c_secondary": c_secondary,
        "num_pooled": overall.num_pooled,
        "total_matched": overall.total_matched,
    }


def _holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def _paired_wilcoxon(
    per_seed: dict[str, dict[int, dict]],
    metrics: list[str],
    better: dict[str, str],
    ref: str = "Integrated",
    other: str = "PredecessorStrong",
) -> dict:
    """Paired Wilcoxon ref-vs-other on each metric, Holm-corrected across them."""
    seeds = sorted(set(per_seed[ref]) & set(per_seed[other]))
    raw_p, stat_v, med = {}, {}, {}
    for metric in metrics:
        a = np.array([per_seed[ref][s][metric] for s in seeds], dtype=np.float64)
        b = np.array([per_seed[other][s][metric] for s in seeds], dtype=np.float64)
        diff = a - b
        if np.allclose(diff, 0.0):
            stat_v[metric], raw_p[metric] = float("nan"), 1.0
        else:
            st, pv = wilcoxon(a, b)
            stat_v[metric], raw_p[metric] = float(st), float(pv)
        med[metric] = float(np.median(diff))
    adj = _holm([raw_p[m] for m in metrics])
    return {
        metric: {
            "better_when": better[metric],
            f"{ref}_mean": float(np.mean([per_seed[ref][s][metric] for s in seeds])),
            f"{other}_mean": float(np.mean([per_seed[other][s][metric] for s in seeds])),
            "median_diff_ref_minus_other": med[metric],
            "wilcoxon_stat": stat_v[metric],
            "p_value_raw": raw_p[metric],
            "p_value_holm": adj[i],
            "n_pairs": len(seeds),
        }
        for i, metric in enumerate(metrics)
    }


def _mean_std(rows: list[dict], key: str) -> tuple[float, float]:
    vals = [float(r[key]) for r in rows]
    return statistics.fmean(vals), (statistics.pstdev(vals) if len(vals) > 1 else 0.0)


# ===========================================================================
# Setting 1: Table-4 rolling K=1 cell (in-sample) + IS/OOS decomposition
# ===========================================================================

def run_table4(num_seeds: int, base_seed: int, num_scenarios: int,
               time_limit: float) -> tuple[list[dict], dict, dict]:
    cfg = _instance_config(150, 100, 30.1, 1, (1.0, 10.0))
    speed_config = SpeedConfig.default_10pt()
    speed_dist = SpeedDistribution(speed_config.speed_levels, speed_config.cdf_values)

    rows: list[dict] = []
    per_seed: dict[str, dict[int, dict]] = {m: {} for m in MODELS}

    for rep in range(num_seeds):
        seed = base_seed + rep
        riders, drivers, events = generate_rolling_instance(
            cfg, speed_config, np.random.default_rng(seed))
        logger.info("[table4] seed %d/%d (seed=%d)", rep + 1, num_seeds, seed)
        for model in MODELS:
            sim = run_rolling_horizon(
                model_type=model, riders=riders, drivers=drivers,
                arrival_events=events, speed_dist=speed_dist, config=cfg,
                time_limit=time_limit, rng=np.random.default_rng(seed + 10_000),
            )
            all_asgn = [a for er in sim.epoch_results for a in er.assignments]
            ins = _insample_from_assignments(all_asgn, riders)
            arrays = build_assignment_arrays(sim.epoch_results, riders)
            oos = _oos_hard(arrays, speed_dist, num_scenarios,
                            np.random.default_rng(seed + 200_000))
            rec = {
                "setting": "table4", "seed": seed, "model": model,
                "solve_time": sim.total_solve_time, **ins,
                "oos_p": oos["oos_p"], "oos_c": oos["oos_c"],
                "oos_c_primary": oos["oos_c_primary"],
                "oos_c_secondary": oos["oos_c_secondary"],
            }
            rows.append(rec)
            per_seed[model][seed] = rec

    metrics = ["p", "c", "q"]
    better = {"p": "higher", "c": "lower", "q": "n/a"}
    wil = _paired_wilcoxon(per_seed, metrics, better)
    summary = _summarize_setting(rows, [
        "p", "p_m", "c", "r", "q", "c_primary", "c_secondary",
        "oos_p", "oos_c", "oos_c_primary", "oos_c_secondary", "solve_time",
    ])
    return rows, summary, wil


# ===========================================================================
# Setting 2: rolling K=1 out-of-sample (hard law)
# ===========================================================================

def run_rolling_oos(num_seeds: int, base_seed: int, num_scenarios: int,
                    time_limit: float) -> tuple[list[dict], dict, dict]:
    cfg = _instance_config(150, 100, 30.1, 1, (1.0, 10.0))
    speed_config = SpeedConfig.default_10pt()
    speed_dist = SpeedDistribution(speed_config.speed_levels, speed_config.cdf_values)

    rows: list[dict] = []
    per_seed: dict[str, dict[int, dict]] = {m: {} for m in MODELS}

    for rep in range(num_seeds):
        seed = base_seed + rep
        riders, drivers, events = generate_rolling_instance(
            cfg, speed_config, np.random.default_rng(seed))
        logger.info("[rolling_oos] seed %d/%d (seed=%d)", rep + 1, num_seeds, seed)
        for model in MODELS:
            sim = run_rolling_horizon(
                model_type=model, riders=riders, drivers=drivers,
                arrival_events=events, speed_dist=speed_dist, config=cfg,
                time_limit=time_limit, rng=np.random.default_rng(seed + 10_000),
            )
            ins = compute_insample_metrics(sim.epoch_results, riders)
            arrays = build_assignment_arrays(sim.epoch_results, riders)
            oos = _oos_hard(arrays, speed_dist, num_scenarios,
                            np.random.default_rng(seed + 200_000))
            q = oos["num_pooled"] / oos["total_matched"] if oos["total_matched"] else 0.0
            rec = {
                "setting": "rolling_oos", "seed": seed, "model": model,
                "is_p": ins.fulfillment_rate, "is_c": ins.cancellation_rate,
                "oos_p": oos["oos_p"], "oos_c": oos["oos_c"],
                "delta_c": oos["oos_c"] - ins.cancellation_rate,
                "oos_c_primary": oos["oos_c_primary"],
                "oos_c_secondary": oos["oos_c_secondary"],
                "q": q, "solve_time": sim.total_solve_time,
            }
            rows.append(rec)
            per_seed[model][seed] = rec

    metrics = ["oos_p", "oos_c", "q"]
    better = {"oos_p": "higher", "oos_c": "lower", "q": "n/a"}
    wil = _paired_wilcoxon(per_seed, metrics, better)
    summary = _summarize_setting(rows, [
        "is_p", "is_c", "oos_p", "oos_c", "delta_c",
        "oos_c_primary", "oos_c_secondary", "q", "solve_time",
    ])
    return rows, summary, wil


# ===========================================================================
# Setting 3: static EC.9-style out-of-sample (N=50, M=35, K=1)
# ===========================================================================

def run_static_oos(num_reps: int, base_seed: int, num_scenarios: int,
                   time_limit: float) -> tuple[list[dict], dict, dict]:
    cfg = _instance_config(50, 35, 1.0, 1, (1.0, 10.0))
    speed_config = SpeedConfig.default_10pt()
    speed_dist = SpeedDistribution(speed_config.speed_levels, speed_config.cdf_values)

    rows: list[dict] = []
    per_seed: dict[str, dict[int, dict]] = {m: {} for m in MODELS}

    for rep in range(num_reps):
        seed = base_seed + rep
        riders, drivers = generate_static_instance(
            cfg, speed_config, np.random.default_rng(seed))
        logger.info("[static_oos] rep %d/%d (seed=%d)", rep + 1, num_reps, seed)
        for model in MODELS:
            epoch = run_single_epoch(
                model_type=model, riders=riders, drivers=drivers,
                cluster_count=1, match_time=0.0, speed_dist=speed_dist,
                epoch_index=0, time_limit=time_limit,
                rng=np.random.default_rng(seed + 10_000),
            )
            ins = compute_insample_metrics([epoch], riders)
            arrays = build_assignment_arrays([epoch], riders)
            oos = _oos_hard(arrays, speed_dist, num_scenarios,
                            np.random.default_rng(seed + 200_000))
            q = oos["num_pooled"] / oos["total_matched"] if oos["total_matched"] else 0.0
            rec = {
                "setting": "static_oos", "seed": seed, "model": model,
                "is_p": ins.fulfillment_rate, "is_c": ins.cancellation_rate,
                "oos_p": oos["oos_p"], "oos_c": oos["oos_c"],
                "delta_c": oos["oos_c"] - ins.cancellation_rate,
                "oos_c_primary": oos["oos_c_primary"],
                "oos_c_secondary": oos["oos_c_secondary"],
                "q": q, "solve_time": epoch.solve_time,
            }
            rows.append(rec)
            per_seed[model][seed] = rec

    metrics = ["oos_p", "oos_c", "q"]
    better = {"oos_p": "higher", "oos_c": "lower", "q": "n/a"}
    wil = _paired_wilcoxon(per_seed, metrics, better)
    summary = _summarize_setting(rows, [
        "is_p", "is_c", "oos_p", "oos_c", "delta_c",
        "oos_c_primary", "oos_c_secondary", "q", "solve_time",
    ])
    return rows, summary, wil


# ===========================================================================
# Summaries / reporting / IO
# ===========================================================================

def _summarize_setting(rows: list[dict], metric_keys: list[str]) -> dict:
    out: dict[str, dict[str, float]] = {}
    for model in MODELS:
        group = [r for r in rows if r["model"] == model]
        s: dict[str, float] = {"num_seeds": len(group)}
        for key in metric_keys:
            if group and key in group[0]:
                mean, std = _mean_std(group, key)
                s[f"{key}_mean"], s[f"{key}_std"] = mean, std
        out[model] = s
    return out


def _fmt_wilcoxon(wil: dict, title: str) -> list[str]:
    lines = [f"Paired Wilcoxon, Integrated vs PredStrong (Holm across {len(wil)} metrics): {title}",
             f"  {'metric':<12s}{'Integ':>10s}{'PredStr':>10s}{'med(I-P)':>12s}"
             f"{'p_raw':>11s}{'p_holm':>11s}{'sig':>6s}{'better':>8s}"]
    for metric, d in wil.items():
        sig = "yes" if d["p_value_holm"] < 0.05 else "no"
        lines.append(
            f"  {metric:<12s}{d['Integrated_mean']:>10.4f}"
            f"{d['PredecessorStrong_mean']:>10.4f}"
            f"{d['median_diff_ref_minus_other']:>+12.4f}"
            f"{d['p_value_raw']:>11.3g}{d['p_value_holm']:>11.3g}"
            f"{sig:>6s}{d['better_when']:>8s}")
    return lines


def _fmt_table4(summary: dict) -> list[str]:
    L = ["=" * 104,
         "SETTING 1 -- TABLE-4 ROLLING K=1 (N=150,M=100,T=30.1,patience[1,10]) : IN-SAMPLE",
         "=" * 104,
         f"{'Model':<12s}{'p':>9s}{'p_m':>9s}{'c':>9s}{'r':>9s}{'q':>9s}"
         f"{'c_prim':>9s}{'c_sec':>9s}{'t(s)':>9s}"]
    for m in MODELS:
        s = summary[m]
        L.append(f"{DISPLAY[m]:<12s}"
                 f"{s['p_mean']*100:>8.2f}%{s['p_m_mean']*100:>8.2f}%"
                 f"{s['c_mean']*100:>8.2f}%{s['r_mean']*100:>8.2f}%"
                 f"{s['q_mean']*100:>8.2f}%{s['c_primary_mean']*100:>8.2f}%"
                 f"{s['c_secondary_mean']*100:>8.2f}%{s['solve_time_mean']:>9.2f}")
    L.append("-" * 104)
    L.append("OOS (hard-law) cancellation decomposition on the same instances:")
    L.append(f"{'Model':<12s}{'oos_p':>9s}{'oos_c':>9s}{'oos_cPrim':>11s}{'oos_cSec':>11s}")
    for m in MODELS:
        s = summary[m]
        L.append(f"{DISPLAY[m]:<12s}"
                 f"{s['oos_p_mean']*100:>8.2f}%{s['oos_c_mean']*100:>8.2f}%"
                 f"{s['oos_c_primary_mean']*100:>10.2f}%{s['oos_c_secondary_mean']*100:>10.2f}%")
    return L


def _fmt_oos_setting(summary: dict, title: str) -> list[str]:
    L = ["=" * 104, title, "=" * 104,
         f"{'Model':<12s}{'IS p':>9s}{'IS c':>9s}{'OOS p':>9s}{'OOS c':>9s}"
         f"{'Delta_c':>10s}{'oos_cP':>9s}{'oos_cS':>9s}{'q':>9s}"]
    for m in MODELS:
        s = summary[m]
        L.append(f"{DISPLAY[m]:<12s}"
                 f"{s['is_p_mean']*100:>8.2f}%{s['is_c_mean']*100:>8.2f}%"
                 f"{s['oos_p_mean']*100:>8.2f}%{s['oos_c_mean']*100:>8.2f}%"
                 f"{s['delta_c_mean']*100:>+9.2f}p"
                 f"{s['oos_c_primary_mean']*100:>8.2f}%{s['oos_c_secondary_mean']*100:>8.2f}%"
                 f"{s['q_mean']*100:>8.2f}%")
    return L


def _write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _summary_rows(summary: dict, setting: str) -> list[dict]:
    return [{"setting": setting, "model": m, "display": DISPLAY[m], **summary[m]}
            for m in MODELS]


# ===========================================================================
# Main
# ===========================================================================

def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%H:%M:%S")
    for noisy in ("src.models.hailing_model", "src.models.pooling_model",
                  "gurobipy"):
        logging.getLogger(noisy).setLevel(logging.ERROR)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", choices=["table4", "rolling_oos",
                                              "static_oos", "all"], default="all")
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--time-limit", type=float, default=300.0)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--smoke", action="store_true",
                        help="Tiny fast run (few seeds/draws) for validation.")
    args = parser.parse_args()

    out_dir = (Path(args.output_dir) if args.output_dir
               else PROJECT_ROOT / "results" / "revision2" / "predecessor_strong")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        params = {
            "table4": dict(num_seeds=3, num_scenarios=50),
            "rolling_oos": dict(num_seeds=3, num_scenarios=50),
            "static_oos": dict(num_reps=3, num_scenarios=100),
        }
    else:
        params = {
            "table4": dict(num_seeds=30, num_scenarios=200),
            "rolling_oos": dict(num_seeds=20, num_scenarios=200),
            "static_oos": dict(num_reps=30, num_scenarios=1000),
        }

    settings = (["table4", "rolling_oos", "static_oos"]
                if args.setting == "all" else [args.setting])

    all_raw: list[dict] = []
    all_summary_rows: list[dict] = []
    wilcoxons: dict[str, dict] = {}
    report: list[str] = []
    t0 = time.perf_counter()

    if "table4" in settings:
        rows, summ, wil = run_table4(
            base_seed=args.base_seed, time_limit=args.time_limit,
            **params["table4"])
        all_raw += rows
        all_summary_rows += _summary_rows(summ, "table4")
        wilcoxons["table4"] = wil
        report += _fmt_table4(summ) + [""] + _fmt_wilcoxon(wil, "table4 (IS p,c,q)") + ["", ""]

    if "rolling_oos" in settings:
        rows, summ, wil = run_rolling_oos(
            base_seed=args.base_seed, time_limit=args.time_limit,
            **params["rolling_oos"])
        all_raw += rows
        all_summary_rows += _summary_rows(summ, "rolling_oos")
        wilcoxons["rolling_oos"] = wil
        report += _fmt_oos_setting(
            summ, "SETTING 2 -- ROLLING K=1 OUT-OF-SAMPLE (hard law, 200 draws)")
        report += [""] + _fmt_wilcoxon(wil, "rolling_oos (OOS p,c,q)") + ["", ""]

    if "static_oos" in settings:
        rows, summ, wil = run_static_oos(
            base_seed=args.base_seed, time_limit=args.time_limit,
            **params["static_oos"])
        all_raw += rows
        all_summary_rows += _summary_rows(summ, "static_oos")
        wilcoxons["static_oos"] = wil
        report += _fmt_oos_setting(
            summ, "SETTING 3 -- STATIC EC.9 OOS (N=50,M=35,K=1, 1000 draws)")
        report += [""] + _fmt_wilcoxon(wil, "static_oos (OOS p,c,q)") + ["", ""]

    runtime = time.perf_counter() - t0
    report_text = "\n".join(report) + f"\nTotal runtime: {runtime:.1f}s\n"
    print("\n" + report_text)

    _write_csv(all_raw, out_dir / "predecessor_strong_raw.csv")
    _write_csv(all_summary_rows, out_dir / "predecessor_strong_summary.csv")
    (out_dir / "wilcoxon.json").write_text(json.dumps(wilcoxons, indent=2))
    (out_dir / "report.txt").write_text(report_text)

    config = {
        "settings_run": settings, "base_seed": args.base_seed,
        "time_limit": args.time_limit, "smoke": args.smoke, "params": params,
        "models": list(MODELS),
        "step_b_strong_rule": (
            "Process unmatched riders in ascending id. For each, among Step-A "
            "drivers with an empty second seat, compute phi_ddagger = "
            "F_j(tau_i_remaining / d_ddagger) on the primary-first shared route "
            "(d_ddagger = d(driver,primary)+d(primary,secondary)); admissible iff "
            "phi_ddagger>0; assign to the driver maximising theta*r_i*phi_ddagger "
            "(== reward_discounted*phi_ddagger); accept iff that best score>0. NO "
            "phi_dagger primary term, NO -r_bar_p netting, NO primary feasibility "
            "check. Each driver takes at most one secondary."),
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))

    env = {
        "python_version": sys.version, "platform": platform.platform(),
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
        env["gurobi_version"] = ".".join(str(v) for v in gp.gurobi.version())
    except Exception:
        env["gurobi_version"] = "unavailable"
    (out_dir / "env.json").write_text(json.dumps(env, indent=2, default=str))

    logger.info("Done. Outputs in %s (runtime %.1fs)", out_dir, runtime)


if __name__ == "__main__":
    main()
