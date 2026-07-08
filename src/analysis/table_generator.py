"""LaTeX table generation for ride-pooling experiment results.

Generates publication-ready tables matching the paper's formatting conventions.
Each generator produces a complete LaTeX ``tabular`` environment string that
can be pasted directly into the manuscript or written to a ``.tex`` file.
"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# Value formatting helpers
# ---------------------------------------------------------------------------

def format_value(
    value: float,
    std: float | None = None,
    fmt: str = ".2f",
    bold: bool = False,
) -> str:
    """Format a numeric value with optional std and bold emphasis.

    Args:
        value: The point estimate.
        std: Standard deviation (if provided, appended in parentheses).
        fmt: Python format specifier for both value and std.
        bold: If True, wraps the value portion in ``\\textbf{}``.

    Returns:
        Formatted string, e.g. ``"0.85 (0.03)"`` or ``"\\textbf{0.85} (0.03)"``.
    """
    val_str = f"{value:{fmt}}"
    if bold:
        val_str = f"\\textbf{{{val_str}}}"
    if std is not None:
        std_str = f"{std:{fmt}}"
        return f"{val_str} ({std_str})"
    return val_str


def _format_cell(
    stats: dict[str, float],
    fmt: str = ".2f",
    bold: bool = False,
) -> str:
    """Format a summary-statistics dict (with 'mean' and 'std') as a cell."""
    return format_value(stats["mean"], std=stats["std"], fmt=fmt, bold=bold)


# ---------------------------------------------------------------------------
# Standard metrics used in tables
# ---------------------------------------------------------------------------

_CLUSTERING_METRICS: list[tuple[str, str, str]] = [
    ("fulfillment_rate", "Fulfillment Rate", ".2%"),
    ("cancellation_rate", "Cancellation Rate", ".2%"),
    ("revenue_rate", "Revenue Rate", ".2%"),
    ("avg_pickup_distance", "Avg Pickup Dist (km)", ".2f"),
    ("avg_detour_distance", "Avg Detour Dist (km)", ".2f"),
    ("total_solve_time", "Solve Time (s)", ".2f"),
]

_BENCHMARK_METRICS: list[tuple[str, str, str]] = [
    ("fulfillment_rate", "Fulfillment Rate", ".2%"),
    ("cancellation_rate", "Cancellation Rate", ".2%"),
    ("revenue_rate", "Revenue Rate", ".2%"),
    ("avg_pickup_distance", "Avg Pickup Dist (km)", ".2f"),
    ("avg_detour_distance", "Avg Detour Dist (km)", ".2f"),
    ("pooling_rate", "Pooling Rate", ".2%"),
    ("total_solve_time", "Solve Time (s)", ".2f"),
]

_SCALABILITY_METRICS: list[tuple[str, str, str]] = [
    ("total_solve_time", "Solve Time (s)", ".2f"),
    ("fulfillment_rate", "Fulfillment Rate", ".2%"),
    ("pooling_rate", "Pooling Rate", ".2%"),
]


# ---------------------------------------------------------------------------
# Table generators
# ---------------------------------------------------------------------------

def generate_clustering_table(
    results: dict[tuple[int, int, int], dict[str, dict[str, float]]],
) -> str:
    """Generate a LaTeX table for clustering experiment results.

    Args:
        results: Mapping from ``(num_riders, num_drivers, num_clusters)``
            to the output of :func:`compute_summary_statistics`.

    Returns:
        Complete LaTeX table environment string.
    """
    # Sort keys for deterministic output
    keys = sorted(results.keys())

    num_metric_cols = len(_CLUSTERING_METRICS)
    col_spec = "rrr" + "r" * num_metric_cols

    lines: list[str] = []
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")
    lines.append("\\caption{Effect of clustering on dispatch performance.}")
    lines.append("\\label{tab:clustering}")
    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append("\\toprule")

    # Header row
    header_parts = ["$N$", "$M$", "$K$"]
    header_parts += [label for _, label, _ in _CLUSTERING_METRICS]
    lines.append(" & ".join(header_parts) + " \\\\")
    lines.append("\\midrule")

    # Data rows
    for key in keys:
        n_riders, n_drivers, n_clusters = key
        stats = results[key]
        row_parts = [str(n_riders), str(n_drivers), str(n_clusters)]
        for field_name, _, fmt in _CLUSTERING_METRICS:
            if field_name in stats:
                row_parts.append(_format_cell(stats[field_name], fmt=fmt))
            else:
                row_parts.append("--")
        lines.append(" & ".join(row_parts) + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    return "\n".join(lines)


def generate_benchmark_table(
    results: dict[tuple[int, int, str], dict[str, dict[str, float]]],
) -> str:
    """Generate a LaTeX table for benchmark model comparison.

    Args:
        results: Mapping from ``(num_riders, num_drivers, model_type)``
            to the output of :func:`compute_summary_statistics`.

    Returns:
        Complete LaTeX table environment string.
    """
    keys = sorted(results.keys())

    num_metric_cols = len(_BENCHMARK_METRICS)
    col_spec = "rrl" + "r" * num_metric_cols

    lines: list[str] = []
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")
    lines.append("\\caption{Model comparison across dispatch strategies.}")
    lines.append("\\label{tab:benchmark}")
    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append("\\toprule")

    # Header row
    header_parts = ["$N$", "$M$", "Model"]
    header_parts += [label for _, label, _ in _BENCHMARK_METRICS]
    lines.append(" & ".join(header_parts) + " \\\\")
    lines.append("\\midrule")

    # Group by (N, M) with midrules between groups
    prev_nm: tuple[int, int] | None = None
    for key in keys:
        n_riders, n_drivers, model_type = key
        current_nm = (n_riders, n_drivers)
        if prev_nm is not None and current_nm != prev_nm:
            lines.append("\\midrule")
        prev_nm = current_nm

        stats = results[key]
        row_parts = [str(n_riders), str(n_drivers), model_type]
        for field_name, _, fmt in _BENCHMARK_METRICS:
            if field_name in stats:
                row_parts.append(_format_cell(stats[field_name], fmt=fmt))
            else:
                row_parts.append("--")
        lines.append(" & ".join(row_parts) + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    return "\n".join(lines)


def generate_scalability_table(
    results: dict[int, dict[str, dict[str, float]]],
) -> str:
    """Generate a LaTeX table showing scalability vs. problem size.

    Args:
        results: Mapping from ``num_riders`` to the output of
            :func:`compute_summary_statistics`.

    Returns:
        Complete LaTeX table environment string.
    """
    keys = sorted(results.keys())

    num_metric_cols = len(_SCALABILITY_METRICS)
    col_spec = "r" + "r" * num_metric_cols

    lines: list[str] = []
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")
    lines.append("\\caption{Scalability: solve time vs.\\ problem size.}")
    lines.append("\\label{tab:scalability}")
    lines.append(f"\\begin{{tabular}}{{{col_spec}}}")
    lines.append("\\toprule")

    # Header
    header_parts = ["$N$"]
    header_parts += [label for _, label, _ in _SCALABILITY_METRICS]
    lines.append(" & ".join(header_parts) + " \\\\")
    lines.append("\\midrule")

    # Data rows
    for n_riders in keys:
        stats = results[n_riders]
        row_parts = [str(n_riders)]
        for field_name, _, fmt in _SCALABILITY_METRICS:
            if field_name in stats:
                row_parts.append(_format_cell(stats[field_name], fmt=fmt))
            else:
                row_parts.append("--")
        lines.append(" & ".join(row_parts) + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    return "\n".join(lines)
