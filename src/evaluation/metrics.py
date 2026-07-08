"""Performance metrics for the ride-pooling dispatch system.

Pure functions to compute per-epoch and simulation-level metrics from
assignment results.  All functions are stateless and independently testable.
"""

from __future__ import annotations

from src.data_types import Assignment, MetricsResult, Rider, ServiceType


def compute_epoch_metrics(
    assignments: list[Assignment],
    riders: dict[int, Rider],
    active_rider_ids: list[int],
) -> MetricsResult:
    """Compute per-epoch performance metrics from assignments.

    Metrics computed:
    - total_orders: Number of riders requesting service (len(active_rider_ids)).
    - total_matched: Number of unique rider_ids in assignments.
    - total_fulfilled: Number of assignments where on_time is True.
    - total_cancelled: total_matched - total_fulfilled (matched but late).
    - total_unmatched: total_orders - total_matched.
    - fulfillment_rate: total_fulfilled / total_orders (0 if no orders).
    - cancellation_rate: total_cancelled / total_matched (0 if no matched).
    - revenue_rate: sum(r_i for fulfilled) / sum(r_i for all orders) (0 if
      total revenue is zero).
    - avg_pickup_distance: Mean pickup_distance over matched assignments.
    - avg_pickup_time: Mean pickup_time over matched assignments.
    - avg_trip_distance: Mean trip_distance over matched riders.
    - avg_detour_distance: 0.0 (placeholder, computed externally for pooling).
    - avg_detour_time: 0.0 (placeholder).
    - num_pooled_orders: Count of assignments with service_type == POOLING.
    - pooling_rate: num_pooled_orders / total_matched (0 if no matched).

    Args:
        assignments: List of Assignment objects from the dispatch model.
        riders: Mapping rider_id -> Rider dataclass (must include all riders
            in active_rider_ids).
        active_rider_ids: List of rider IDs that requested service this epoch.

    Returns:
        MetricsResult with all computed fields.
    """
    total_orders = len(active_rider_ids)

    if total_orders == 0:
        return MetricsResult()

    # Deduplicate riders in assignments (a rider should appear at most once,
    # but guard against duplicates defensively)
    matched_rider_ids = _unique_matched_rider_ids(assignments)
    total_matched = len(matched_rider_ids)

    # Fulfilled = matched AND on-time
    fulfilled_assignments = [a for a in assignments if a.on_time]
    fulfilled_rider_ids = _unique_matched_rider_ids(fulfilled_assignments)
    total_fulfilled = len(fulfilled_rider_ids)

    total_cancelled = total_matched - total_fulfilled
    total_unmatched = total_orders - total_matched

    # Rates
    fulfillment_rate = total_fulfilled / total_orders if total_orders > 0 else 0.0
    cancellation_rate = total_cancelled / total_matched if total_matched > 0 else 0.0

    # Revenue rate: fulfilled revenue / total order revenue
    total_order_revenue = sum(riders[rid].reward for rid in active_rider_ids)
    fulfilled_revenue = sum(
        riders[rid].reward for rid in fulfilled_rider_ids
    )
    revenue_rate = (
        fulfilled_revenue / total_order_revenue
        if total_order_revenue > 0.0
        else 0.0
    )

    # Average pickup distance and time (over matched assignments)
    if total_matched > 0:
        avg_pickup_distance = sum(a.pickup_distance for a in assignments) / total_matched
        avg_pickup_time = sum(a.pickup_time for a in assignments) / total_matched
    else:
        avg_pickup_distance = 0.0
        avg_pickup_time = 0.0

    # Average trip distance for matched riders
    if total_matched > 0:
        avg_trip_distance = sum(
            riders[rid].trip_distance for rid in matched_rider_ids
        ) / total_matched
    else:
        avg_trip_distance = 0.0

    # Pooling metrics
    pooled_assignments = [a for a in assignments if a.service_type == ServiceType.POOLING]
    num_pooled_orders = len(pooled_assignments)
    pooling_rate = num_pooled_orders / total_matched if total_matched > 0 else 0.0

    # Detour metrics: for pooled riders, their pickup distance is typically
    # longer than a direct hailing assignment would be.  We compute the
    # average extra pickup distance for pooled riders compared to the average
    # hailing pickup distance in this epoch.
    hailing_assignments = [a for a in assignments if a.service_type == ServiceType.HAILING]
    avg_hailing_pickup_dist = (
        sum(a.pickup_distance for a in hailing_assignments) / len(hailing_assignments)
        if hailing_assignments else 0.0
    )
    avg_hailing_pickup_time = (
        sum(a.pickup_time for a in hailing_assignments) / len(hailing_assignments)
        if hailing_assignments else 0.0
    )
    if num_pooled_orders > 0:
        avg_pooled_pickup_dist = sum(a.pickup_distance for a in pooled_assignments) / num_pooled_orders
        avg_pooled_pickup_time = sum(a.pickup_time for a in pooled_assignments) / num_pooled_orders
        avg_detour_distance = avg_pooled_pickup_dist - avg_hailing_pickup_dist
        avg_detour_time = avg_pooled_pickup_time - avg_hailing_pickup_time
    else:
        avg_detour_distance = 0.0
        avg_detour_time = 0.0

    return MetricsResult(
        total_orders=total_orders,
        total_matched=total_matched,
        total_fulfilled=total_fulfilled,
        total_cancelled=total_cancelled,
        total_unmatched=total_unmatched,
        fulfillment_rate=fulfillment_rate,
        cancellation_rate=cancellation_rate,
        revenue_rate=revenue_rate,
        avg_pickup_distance=avg_pickup_distance,
        avg_pickup_time=avg_pickup_time,
        avg_trip_distance=avg_trip_distance,
        avg_detour_distance=avg_detour_distance,
        avg_detour_time=avg_detour_time,
        num_pooled_orders=num_pooled_orders,
        pooling_rate=pooling_rate,
    )


def aggregate_simulation_metrics(
    epoch_metrics: list[MetricsResult],
) -> MetricsResult:
    """Aggregate epoch-level metrics into simulation-level totals.

    Counts (total_orders, total_matched, etc.) are summed.  Rates
    (fulfillment_rate, cancellation_rate, revenue_rate) are recomputed from
    the summed counts.  Averages (avg_pickup_distance, etc.) are weighted by
    the number of matched orders per epoch.

    Args:
        epoch_metrics: List of per-epoch MetricsResult objects.

    Returns:
        A single MetricsResult representing the aggregate over all epochs.
        Returns a default MetricsResult if the input list is empty.
    """
    if not epoch_metrics:
        return MetricsResult()

    # Sum counts
    total_orders = sum(m.total_orders for m in epoch_metrics)
    total_matched = sum(m.total_matched for m in epoch_metrics)
    total_fulfilled = sum(m.total_fulfilled for m in epoch_metrics)
    total_cancelled = sum(m.total_cancelled for m in epoch_metrics)
    total_unmatched = sum(m.total_unmatched for m in epoch_metrics)
    num_pooled_orders = sum(m.num_pooled_orders for m in epoch_metrics)
    total_solve_time = sum(m.total_solve_time for m in epoch_metrics)

    # Recompute rates from totals (not averaged)
    fulfillment_rate = total_fulfilled / total_orders if total_orders > 0 else 0.0
    cancellation_rate = total_cancelled / total_matched if total_matched > 0 else 0.0
    pooling_rate = num_pooled_orders / total_matched if total_matched > 0 else 0.0

    # Revenue rate: weighted sum across epochs
    # We need to recompute from per-epoch data since we don't store raw revenue.
    # Use order-weighted average as an approximation.
    if total_orders > 0:
        revenue_rate = sum(
            m.revenue_rate * m.total_orders for m in epoch_metrics
        ) / total_orders
    else:
        revenue_rate = 0.0

    # Weighted averages (weighted by number of matched orders)
    if total_matched > 0:
        avg_pickup_distance = sum(
            m.avg_pickup_distance * m.total_matched for m in epoch_metrics
        ) / total_matched
        avg_pickup_time = sum(
            m.avg_pickup_time * m.total_matched for m in epoch_metrics
        ) / total_matched
        avg_trip_distance = sum(
            m.avg_trip_distance * m.total_matched for m in epoch_metrics
        ) / total_matched
        avg_detour_distance = sum(
            m.avg_detour_distance * m.total_matched for m in epoch_metrics
        ) / total_matched
        avg_detour_time = sum(
            m.avg_detour_time * m.total_matched for m in epoch_metrics
        ) / total_matched
    else:
        avg_pickup_distance = 0.0
        avg_pickup_time = 0.0
        avg_trip_distance = 0.0
        avg_detour_distance = 0.0
        avg_detour_time = 0.0

    return MetricsResult(
        total_orders=total_orders,
        total_matched=total_matched,
        total_fulfilled=total_fulfilled,
        total_cancelled=total_cancelled,
        total_unmatched=total_unmatched,
        fulfillment_rate=fulfillment_rate,
        cancellation_rate=cancellation_rate,
        revenue_rate=revenue_rate,
        avg_pickup_distance=avg_pickup_distance,
        avg_pickup_time=avg_pickup_time,
        avg_trip_distance=avg_trip_distance,
        avg_detour_distance=avg_detour_distance,
        avg_detour_time=avg_detour_time,
        total_solve_time=total_solve_time,
        num_pooled_orders=num_pooled_orders,
        pooling_rate=pooling_rate,
    )


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _unique_matched_rider_ids(assignments: list[Assignment]) -> set[int]:
    """Extract the set of unique rider IDs from assignments.

    Args:
        assignments: List of Assignment objects.

    Returns:
        Set of unique rider IDs present in the assignments.
    """
    return {a.rider_id for a in assignments}
