"""Tests for src.analysis.statistics module.

Covers:
- extract_metric_values: correct extraction, invalid field
- compute_summary_statistics: known values, single replication, subset of metrics
- paired_wilcoxon_test: identical, clearly different, length mismatch
- paired_t_test: identical, clearly different, length mismatch
- all_pairwise_comparisons: 3 models x 2 metrics
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats as sp_stats

from src.data_types import MetricsResult
from src.analysis.statistics import (
    extract_metric_values,
    compute_summary_statistics,
    paired_wilcoxon_test,
    paired_t_test,
    all_pairwise_comparisons,
    _get_numeric_field_names,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_metrics(**kwargs) -> MetricsResult:
    """Create a MetricsResult with specified overrides."""
    return MetricsResult(**kwargs)


def _make_metrics_list(
    fulfillment_rates: list[float],
    avg_pickup_distances: list[float] | None = None,
) -> list[MetricsResult]:
    """Build a list of MetricsResult with controlled field values."""
    if avg_pickup_distances is None:
        avg_pickup_distances = [0.0] * len(fulfillment_rates)
    return [
        _make_metrics(
            fulfillment_rate=fr,
            avg_pickup_distance=apd,
        )
        for fr, apd in zip(fulfillment_rates, avg_pickup_distances)
    ]


# ===================================================================
# extract_metric_values
# ===================================================================

class TestExtractMetricValues:
    """Tests for extract_metric_values."""

    def test_extracts_correct_values(self):
        metrics = _make_metrics_list([0.8, 0.9, 0.85])
        values = extract_metric_values(metrics, "fulfillment_rate")
        assert values == pytest.approx([0.8, 0.9, 0.85])

    def test_extracts_integer_field(self):
        metrics = [
            _make_metrics(total_orders=100),
            _make_metrics(total_orders=200),
        ]
        values = extract_metric_values(metrics, "total_orders")
        assert values == pytest.approx([100.0, 200.0])

    def test_invalid_field_raises(self):
        metrics = [_make_metrics()]
        with pytest.raises(ValueError, match="Unknown metric"):
            extract_metric_values(metrics, "nonexistent_field")

    def test_empty_list_returns_empty(self):
        values = extract_metric_values([], "fulfillment_rate")
        assert values == []


# ===================================================================
# compute_summary_statistics
# ===================================================================

class TestComputeSummaryStatistics:
    """Tests for compute_summary_statistics."""

    def test_known_mean_and_std(self):
        """3 replications with known values: mean=0.85, std computed."""
        rates = [0.8, 0.85, 0.9]
        metrics = _make_metrics_list(rates)
        result = compute_summary_statistics(metrics, ["fulfillment_rate"])

        assert "fulfillment_rate" in result
        stats = result["fulfillment_rate"]
        assert stats["mean"] == pytest.approx(np.mean(rates))
        assert stats["std"] == pytest.approx(np.std(rates, ddof=1))
        assert stats["n"] == 3.0

    def test_ci_width_with_known_values(self):
        """Verify CI = mean +/- t * std / sqrt(n)."""
        rates = [0.8, 0.85, 0.9]
        n = len(rates)
        mean = np.mean(rates)
        std = np.std(rates, ddof=1)
        t_crit = sp_stats.t.ppf(0.975, df=n - 1)
        expected_margin = t_crit * std / np.sqrt(n)

        metrics = _make_metrics_list(rates)
        result = compute_summary_statistics(metrics, ["fulfillment_rate"])
        stats = result["fulfillment_rate"]

        assert stats["ci_lower"] == pytest.approx(mean - expected_margin)
        assert stats["ci_upper"] == pytest.approx(mean + expected_margin)

    def test_single_replication_degenerate_ci(self):
        """With n=1: std=0, CI collapses to point estimate."""
        metrics = _make_metrics_list([0.75])
        result = compute_summary_statistics(metrics, ["fulfillment_rate"])
        stats = result["fulfillment_rate"]

        assert stats["mean"] == pytest.approx(0.75)
        assert stats["std"] == pytest.approx(0.0)
        assert stats["ci_lower"] == pytest.approx(0.75)
        assert stats["ci_upper"] == pytest.approx(0.75)
        assert stats["n"] == 1.0

    def test_all_numeric_fields_when_none(self):
        """When metric_names is None, all numeric fields are computed."""
        metrics = [_make_metrics(), _make_metrics()]
        result = compute_summary_statistics(metrics, metric_names=None)

        numeric_fields = _get_numeric_field_names()
        assert set(result.keys()) == set(numeric_fields)

    def test_empty_list_raises(self):
        with pytest.raises(ValueError, match="non-empty"):
            compute_summary_statistics([], ["fulfillment_rate"])

    def test_two_replications(self):
        """Two replications: verify CI uses t with df=1."""
        rates = [0.7, 0.9]
        n = 2
        mean = 0.8
        std = np.std(rates, ddof=1)
        t_crit = sp_stats.t.ppf(0.975, df=1)
        margin = t_crit * std / np.sqrt(n)

        metrics = _make_metrics_list(rates)
        result = compute_summary_statistics(metrics, ["fulfillment_rate"])
        stats = result["fulfillment_rate"]

        assert stats["mean"] == pytest.approx(mean)
        assert stats["ci_lower"] == pytest.approx(mean - margin)
        assert stats["ci_upper"] == pytest.approx(mean + margin)

    def test_ci_symmetric_around_mean(self):
        """CI should be symmetric: mean - ci_lower == ci_upper - mean."""
        rates = [0.6, 0.7, 0.8, 0.9, 1.0]
        metrics = _make_metrics_list(rates)
        result = compute_summary_statistics(metrics, ["fulfillment_rate"])
        stats = result["fulfillment_rate"]

        lower_gap = stats["mean"] - stats["ci_lower"]
        upper_gap = stats["ci_upper"] - stats["mean"]
        assert lower_gap == pytest.approx(upper_gap)


# ===================================================================
# paired_wilcoxon_test
# ===================================================================

class TestPairedWilcoxonTest:
    """Tests for paired_wilcoxon_test."""

    def test_identical_samples_not_significant(self):
        """Identical values should yield p=1, not significant."""
        values = [0.8, 0.85, 0.9, 0.75, 0.88]
        result = paired_wilcoxon_test(values, values)
        assert result["p_value"] == pytest.approx(1.0)
        assert result["significant"] == 0.0

    def test_clearly_different_samples(self):
        """Strongly separated samples should be significant."""
        vals_a = [0.1, 0.15, 0.12, 0.11, 0.13, 0.14, 0.10, 0.12, 0.11, 0.13]
        vals_b = [0.9, 0.95, 0.92, 0.91, 0.93, 0.94, 0.90, 0.92, 0.91, 0.93]
        result = paired_wilcoxon_test(vals_a, vals_b)
        assert result["p_value"] < 0.05
        assert result["significant"] == 1.0

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="Lengths differ"):
            paired_wilcoxon_test([0.1, 0.2], [0.3])

    def test_empty_input_raises(self):
        with pytest.raises(ValueError, match="non-empty"):
            paired_wilcoxon_test([], [])

    def test_alternative_less(self):
        """One-sided test: a < b consistently."""
        vals_a = [0.1, 0.2, 0.15, 0.12, 0.18, 0.11, 0.13, 0.14, 0.16, 0.17]
        vals_b = [0.9, 0.8, 0.85, 0.82, 0.88, 0.81, 0.83, 0.84, 0.86, 0.87]
        result = paired_wilcoxon_test(vals_a, vals_b, alternative="less")
        assert result["p_value"] < 0.05


# ===================================================================
# paired_t_test
# ===================================================================

class TestPairedTTest:
    """Tests for paired_t_test."""

    def test_identical_samples_p_is_nan_or_one(self):
        """Identical values: t-stat is 0 or NaN, p is NaN or 1."""
        values = [0.8, 0.85, 0.9, 0.75, 0.88]
        result = paired_t_test(values, values)
        # scipy returns nan for identical paired t-test; we accept nan or 1.0
        assert math.isnan(result["p_value"]) or result["p_value"] == pytest.approx(1.0)

    def test_clearly_different_significant(self):
        """Strongly separated paired samples."""
        vals_a = [0.1, 0.15, 0.12, 0.11, 0.13, 0.14, 0.10, 0.12, 0.11, 0.13]
        vals_b = [0.9, 0.95, 0.92, 0.91, 0.93, 0.94, 0.90, 0.92, 0.91, 0.93]
        result = paired_t_test(vals_a, vals_b)
        assert result["p_value"] < 0.001
        assert result["significant"] == 1.0

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="Lengths differ"):
            paired_t_test([0.1], [0.2, 0.3])

    def test_empty_input_raises(self):
        with pytest.raises(ValueError, match="non-empty"):
            paired_t_test([], [])


# ===================================================================
# all_pairwise_comparisons
# ===================================================================

class TestAllPairwiseComparisons:
    """Tests for all_pairwise_comparisons."""

    def test_three_models_two_metrics(self):
        """3 models * C(3,2)=3 pairs * 2 metrics = 6 comparison rows."""
        n_reps = 10
        rng = np.random.default_rng(42)

        model_results = {
            "Greedy": [
                _make_metrics(
                    fulfillment_rate=0.6 + rng.normal(0, 0.01),
                    avg_pickup_distance=2.0 + rng.normal(0, 0.05),
                )
                for _ in range(n_reps)
            ],
            "Hailing": [
                _make_metrics(
                    fulfillment_rate=0.75 + rng.normal(0, 0.01),
                    avg_pickup_distance=1.5 + rng.normal(0, 0.05),
                )
                for _ in range(n_reps)
            ],
            "Pooling": [
                _make_metrics(
                    fulfillment_rate=0.85 + rng.normal(0, 0.01),
                    avg_pickup_distance=1.8 + rng.normal(0, 0.05),
                )
                for _ in range(n_reps)
            ],
        }

        comparisons = all_pairwise_comparisons(
            model_results, ["fulfillment_rate", "avg_pickup_distance"]
        )

        # 3 pairs * 2 metrics = 6 rows
        assert len(comparisons) == 6

        # Each row has the expected keys
        for row in comparisons:
            assert "model_a" in row
            assert "model_b" in row
            assert "metric" in row
            assert "p_value" in row
            assert "significant" in row

    def test_pairs_are_lexicographic(self):
        """Model pairs should appear in sorted order."""
        model_results = {
            "Z_Model": _make_metrics_list([0.5] * 5),
            "A_Model": _make_metrics_list([0.6] * 5),
        }
        comparisons = all_pairwise_comparisons(
            model_results, ["fulfillment_rate"]
        )
        assert len(comparisons) == 1
        assert comparisons[0]["model_a"] == "A_Model"
        assert comparisons[0]["model_b"] == "Z_Model"

    def test_identical_models_not_significant(self):
        """Two models with identical results should not be significant."""
        shared = _make_metrics_list([0.7, 0.75, 0.8, 0.72, 0.78])
        model_results = {
            "Model_A": shared,
            "Model_B": shared,
        }
        comparisons = all_pairwise_comparisons(
            model_results, ["fulfillment_rate"]
        )
        assert len(comparisons) == 1
        assert comparisons[0]["significant"] is False

    def test_single_model_returns_empty(self):
        """A single model produces no pairs."""
        model_results = {
            "Only": _make_metrics_list([0.8, 0.85]),
        }
        comparisons = all_pairwise_comparisons(
            model_results, ["fulfillment_rate"]
        )
        assert comparisons == []


# ===================================================================
# _get_numeric_field_names (internal, tested for safety)
# ===================================================================

class TestNumericFieldNames:
    """Verify the auto-discovered numeric fields match MetricsResult."""

    def test_contains_expected_fields(self):
        names = _get_numeric_field_names()
        expected_subset = [
            "total_orders",
            "fulfillment_rate",
            "avg_pickup_distance",
            "total_solve_time",
            "pooling_rate",
        ]
        for field in expected_subset:
            assert field in names, f"{field} missing from numeric fields"

    def test_no_non_numeric_fields(self):
        """All returned names should be valid MetricsResult fields."""
        names = _get_numeric_field_names()
        valid = {f.name for f in __import__("dataclasses").fields(MetricsResult)}
        for name in names:
            assert name in valid
