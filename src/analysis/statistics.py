"""Statistical analysis utilities for ride-pooling experiment results.

Computes summary statistics (mean, std, confidence intervals) and paired
statistical tests (Wilcoxon signed-rank, paired t-test) across replications.
"""

from __future__ import annotations

import dataclasses
from itertools import combinations

import numpy as np
from scipy import stats as sp_stats

from src.data_types import MetricsResult


# Fields of MetricsResult that are numeric (float or int) and meaningful
# for aggregation.  We discover them once at import time via introspection.
_NUMERIC_FIELD_NAMES: list[str] = [
    f.name
    for f in dataclasses.fields(MetricsResult)
    if f.type in ("int", "float")
]


def _get_numeric_field_names() -> list[str]:
    """Return the list of numeric field names in MetricsResult.

    Exposed for testability so callers can verify which fields are included.
    """
    return list(_NUMERIC_FIELD_NAMES)


def extract_metric_values(
    metrics_list: list[MetricsResult],
    metric_name: str,
) -> list[float]:
    """Extract a single metric's values from a list of MetricsResult.

    Args:
        metrics_list: One MetricsResult per replication.
        metric_name: Name of the field to extract (must be a valid field).

    Returns:
        List of float values, one per replication.

    Raises:
        ValueError: If *metric_name* is not a field of MetricsResult.
    """
    valid_names = {f.name for f in dataclasses.fields(MetricsResult)}
    if metric_name not in valid_names:
        raise ValueError(
            f"Unknown metric '{metric_name}'. "
            f"Valid names: {sorted(valid_names)}"
        )
    return [float(getattr(m, metric_name)) for m in metrics_list]


def compute_summary_statistics(
    metrics_list: list[MetricsResult],
    metric_names: list[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Compute mean, std, and 95% CI for each metric across replications.

    If *metric_names* is ``None``, computes for all numeric fields of
    :class:`MetricsResult`.

    The confidence interval uses the t-distribution:
        mean +/- t_{n-1, 0.975} * std / sqrt(n)

    For a single replication (n=1) the std is 0 and the CI collapses to the
    point estimate (lower = upper = mean).

    Args:
        metrics_list: One MetricsResult per replication. Must be non-empty.
        metric_names: Subset of field names to compute. If None, uses all
            numeric fields.

    Returns:
        Mapping from metric name to a dict with keys:
        ``"mean"``, ``"std"``, ``"ci_lower"``, ``"ci_upper"``, ``"n"``.

    Raises:
        ValueError: If *metrics_list* is empty or a requested metric name
            is invalid.
    """
    if not metrics_list:
        raise ValueError("metrics_list must be non-empty.")

    if metric_names is None:
        metric_names = _NUMERIC_FIELD_NAMES

    result: dict[str, dict[str, float]] = {}
    n = len(metrics_list)

    for name in metric_names:
        values = extract_metric_values(metrics_list, name)
        arr = np.array(values, dtype=np.float64)
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1)) if n > 1 else 0.0

        if n > 1:
            t_crit = float(sp_stats.t.ppf(0.975, df=n - 1))
            margin = t_crit * std / np.sqrt(n)
        else:
            margin = 0.0

        result[name] = {
            "mean": mean,
            "std": std,
            "ci_lower": mean - margin,
            "ci_upper": mean + margin,
            "n": float(n),
        }

    return result


def paired_wilcoxon_test(
    values_a: list[float],
    values_b: list[float],
    alternative: str = "two-sided",
    alpha: float = 0.05,
) -> dict[str, float]:
    """Wilcoxon signed-rank test for paired samples.

    Args:
        values_a: Metric values from model A (one per replication).
        values_b: Metric values from model B (same length).
        alternative: One of ``"two-sided"``, ``"less"``, ``"greater"``.
        alpha: Significance level.

    Returns:
        Dict with ``"statistic"``, ``"p_value"``, ``"significant"``
        (1.0 if p < alpha, else 0.0).

    Raises:
        ValueError: If the two lists differ in length or are empty.
    """
    if len(values_a) != len(values_b):
        raise ValueError(
            f"Lengths differ: {len(values_a)} vs {len(values_b)}"
        )
    if len(values_a) == 0:
        raise ValueError("Input lists must be non-empty.")

    arr_a = np.array(values_a, dtype=np.float64)
    arr_b = np.array(values_b, dtype=np.float64)

    # If all differences are zero, Wilcoxon is undefined -- return p=1.
    if np.allclose(arr_a, arr_b):
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "significant": 0.0,
        }

    stat_result = sp_stats.wilcoxon(arr_a, arr_b, alternative=alternative)
    p_value = float(stat_result.pvalue)
    return {
        "statistic": float(stat_result.statistic),
        "p_value": p_value,
        "significant": 1.0 if p_value < alpha else 0.0,
    }


def paired_t_test(
    values_a: list[float],
    values_b: list[float],
    alpha: float = 0.05,
) -> dict[str, float]:
    """Paired t-test for two matched samples.

    Args:
        values_a: Metric values from model A (one per replication).
        values_b: Metric values from model B (same length).
        alpha: Significance level.

    Returns:
        Dict with ``"statistic"``, ``"p_value"``, ``"significant"``
        (1.0 if p < alpha, else 0.0).

    Raises:
        ValueError: If the two lists differ in length or are empty.
    """
    if len(values_a) != len(values_b):
        raise ValueError(
            f"Lengths differ: {len(values_a)} vs {len(values_b)}"
        )
    if len(values_a) == 0:
        raise ValueError("Input lists must be non-empty.")

    stat_result = sp_stats.ttest_rel(values_a, values_b)
    p_value = float(stat_result.pvalue)
    return {
        "statistic": float(stat_result.statistic),
        "p_value": p_value,
        "significant": 1.0 if p_value < alpha else 0.0,
    }


def all_pairwise_comparisons(
    model_results: dict[str, list[MetricsResult]],
    metric_names: list[str],
) -> list[dict]:
    """Run Wilcoxon signed-rank tests for all model pairs and all metrics.

    Model pairs are ordered lexicographically so that (A, B) appears once.

    Args:
        model_results: Mapping from model name to list of MetricsResult
            (one per replication). All lists must have the same length.
        metric_names: Which metrics to compare.

    Returns:
        List of dicts, each with:
        ``"model_a"``, ``"model_b"``, ``"metric"``, ``"p_value"``,
        ``"significant"`` (bool).
    """
    model_names = sorted(model_results.keys())
    results: list[dict] = []

    for model_a, model_b in combinations(model_names, 2):
        for metric in metric_names:
            vals_a = extract_metric_values(model_results[model_a], metric)
            vals_b = extract_metric_values(model_results[model_b], metric)
            test_result = paired_wilcoxon_test(vals_a, vals_b)
            results.append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "metric": metric,
                    "p_value": test_result["p_value"],
                    "significant": test_result["significant"] == 1.0,
                }
            )

    return results
