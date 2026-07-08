"""Order clustering module for the ride-pooling dispatch system.

Wraps sklearn's AgglomerativeClustering to partition riders into spatially
cohesive groups with proportional vehicle allocation.  Used as a preprocessing
step before per-cluster dispatch optimisation.

Algorithm:
    1. Compute (or accept) an (N, N) normalised spatial dissimilarity matrix.
    2. Run agglomerative clustering with complete linkage on the precomputed
       distance matrix.
    3. Allocate vehicles proportionally to cluster sizes, adjusting to ensure
       the total equals the available fleet.
"""

from __future__ import annotations

import logging
from math import sqrt
from typing import Any

import numpy as np

from src.data_types import ClusterResult, Rider

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _euclidean(point_a: tuple[float, float], point_b: tuple[float, float]) -> float:
    """Euclidean distance between two 2-D points.

    Args:
        point_a: (x, y) coordinates of the first point.
        point_b: (x, y) coordinates of the second point.

    Returns:
        Non-negative Euclidean distance.
    """
    dx = point_a[0] - point_b[0]
    dy = point_a[1] - point_b[1]
    return sqrt(dx * dx + dy * dy)


def _allocate_vehicles(
    cluster_sizes: list[int],
    num_drivers: int,
) -> list[int]:
    """Proportionally allocate *num_drivers* vehicles across clusters.

    Each cluster receives ``round(size_k * M / N)`` vehicles, then the total
    is adjusted iteratively: surplus is removed from the largest allocation,
    deficit is added to the smallest.  Every non-empty cluster is guaranteed
    at least 1 vehicle (when enough drivers exist).

    Args:
        cluster_sizes: Number of riders in each cluster.
        num_drivers: Total available drivers (M).

    Returns:
        List of vehicle counts per cluster summing to *num_drivers*.
    """
    num_clusters = len(cluster_sizes)
    num_riders = sum(cluster_sizes)

    if num_riders == 0 or num_drivers == 0:
        return [0] * num_clusters

    # Initial proportional allocation (rounding)
    beta = [
        round(size * num_drivers / num_riders) for size in cluster_sizes
    ]

    # Guarantee at least 1 vehicle for every non-empty cluster (if possible)
    non_empty_count = sum(1 for size in cluster_sizes if size > 0)
    if num_drivers >= non_empty_count:
        for k in range(num_clusters):
            if cluster_sizes[k] > 0 and beta[k] < 1:
                beta[k] = 1

    # Adjust to ensure sum(beta) == num_drivers
    while True:
        total = sum(beta)
        if total == num_drivers:
            break
        if total > num_drivers:
            # Reduce the largest allocation by 1
            max_idx = _argmax(beta)
            beta[max_idx] -= 1
        else:
            # Increase the smallest allocation by 1
            min_idx = _argmin(beta)
            beta[min_idx] += 1

    return beta


def _argmax(values: list[int]) -> int:
    """Return the index of the maximum value (first occurrence)."""
    return max(range(len(values)), key=lambda i: values[i])


def _argmin(values: list[int]) -> int:
    """Return the index of the minimum value (first occurrence)."""
    return min(range(len(values)), key=lambda i: values[i])


def _fit_agglomerative(
    dissimilarity_matrix: np.ndarray,
    num_clusters: int,
) -> np.ndarray:
    """Run agglomerative clustering with sklearn, handling API version differences.

    Args:
        dissimilarity_matrix: (N, N) precomputed distance matrix.
        num_clusters: Desired number of clusters.

    Returns:
        (N,) array of integer cluster labels (0-indexed).
    """
    from sklearn.cluster import AgglomerativeClustering

    # sklearn >= 1.2 uses 'metric'; older versions use 'affinity'
    try:
        model = AgglomerativeClustering(
            n_clusters=num_clusters,
            metric="precomputed",
            linkage="complete",
        )
        labels = model.fit_predict(dissimilarity_matrix)
    except TypeError:
        # Fallback for sklearn < 1.2
        model = AgglomerativeClustering(
            n_clusters=num_clusters,
            affinity="precomputed",  # type: ignore[call-arg]
            linkage="complete",
        )
        labels = model.fit_predict(dissimilarity_matrix)

    return labels


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_dissimilarity_from_riders(riders: dict[int, Rider]) -> np.ndarray:
    """Compute an (N, N) normalised spatial dissimilarity matrix from rider coordinates.

    For each pair (i, j):
        dissimilarity[i, j] = d(origin_i, origin_j) + d(dest_i, dest_j)
    normalised by dividing by the global maximum (so values lie in [0, 1]).

    Rider IDs are sorted via ``sorted(riders.keys())`` so that matrix row/column
    indices correspond to the sorted order.

    Args:
        riders: Mapping rider_id -> Rider.

    Returns:
        (N, N) numpy array of normalised dissimilarities.  Returns a (0, 0)
        array when *riders* is empty, or an all-zero matrix when all riders
        share identical origin and destination.
    """
    if not riders:
        return np.empty((0, 0), dtype=np.float64)

    sorted_ids = sorted(riders.keys())
    num_riders = len(sorted_ids)

    # Build raw dissimilarity (pure Python to keep this module self-contained)
    raw = np.zeros((num_riders, num_riders), dtype=np.float64)
    for idx_i in range(num_riders):
        rider_i = riders[sorted_ids[idx_i]]
        for idx_j in range(idx_i + 1, num_riders):
            rider_j = riders[sorted_ids[idx_j]]
            dist_origin = _euclidean(rider_i.origin, rider_j.origin)
            dist_dest = _euclidean(rider_i.destination, rider_j.destination)
            value = dist_origin + dist_dest
            raw[idx_i, idx_j] = value
            raw[idx_j, idx_i] = value

    max_val = raw.max()
    if max_val == 0.0:
        return np.zeros_like(raw)

    return raw / max_val


def cluster_riders(
    riders: dict[int, Rider],
    num_clusters: int,
    num_drivers: int,
    dissimilarity_matrix: np.ndarray | None = None,
) -> ClusterResult:
    """Cluster riders using agglomerative clustering with complete linkage.

    Parameters
    ----------
    riders : dict mapping rider_id -> Rider
        All riders to be partitioned.
    num_clusters : int
        Desired number of clusters.  1 means no clustering (single group).
        Clamped to [1, len(riders)] internally.
    num_drivers : int
        Total available drivers (M), used for proportional vehicle allocation.
    dissimilarity_matrix : np.ndarray or None
        (N, N) precomputed dissimilarity matrix.  If ``None``, computed
        internally via :func:`compute_dissimilarity_from_riders`.

    Returns
    -------
    ClusterResult
        Frozen dataclass with:
        - ``num_clusters``: actual number of clusters used (after clamping).
        - ``cluster_labels``: (N,) array of cluster assignments (0-indexed),
          ordered by ``sorted(riders.keys())``.
        - ``cluster_members``: list of lists; ``cluster_members[k]`` contains
          the rider IDs assigned to cluster *k*.
        - ``vehicles_per_cluster``: ``Beta[k]`` -- proportional allocation
          summing to *num_drivers*.
        - ``indicator_matrix``: dict ``(rider_id, cluster_k) -> 0 or 1``.
    """
    sorted_ids = sorted(riders.keys())
    num_riders = len(sorted_ids)

    # ------------------------------------------------------------------
    # Fast path: single cluster (no clustering needed)
    # ------------------------------------------------------------------
    if num_clusters <= 1 or num_riders <= 1:
        actual_clusters = 1
        labels = np.zeros(num_riders, dtype=np.intp)
        cluster_members = [list(sorted_ids)]
        vehicles = [num_drivers]
        indicator = {(rid, 0): 1 for rid in sorted_ids}

        logger.debug(
            "Single-cluster fast path: %d riders, %d drivers",
            num_riders,
            num_drivers,
        )
        return ClusterResult(
            num_clusters=actual_clusters,
            cluster_labels=labels,
            cluster_members=cluster_members,
            vehicles_per_cluster=vehicles,
            indicator_matrix=indicator,
        )

    # ------------------------------------------------------------------
    # Clamp num_clusters to at most num_riders
    # ------------------------------------------------------------------
    actual_clusters = min(num_clusters, num_riders)
    if actual_clusters != num_clusters:
        logger.info(
            "Clamped num_clusters from %d to %d (num_riders=%d)",
            num_clusters,
            actual_clusters,
            num_riders,
        )

    # ------------------------------------------------------------------
    # Compute dissimilarity if not provided
    # ------------------------------------------------------------------
    if dissimilarity_matrix is None:
        dissimilarity_matrix = compute_dissimilarity_from_riders(riders)
    else:
        # Validate shape
        if dissimilarity_matrix.shape != (num_riders, num_riders):
            raise ValueError(
                f"dissimilarity_matrix shape {dissimilarity_matrix.shape} "
                f"does not match number of riders ({num_riders})."
            )

    # ------------------------------------------------------------------
    # Run agglomerative clustering
    # ------------------------------------------------------------------
    labels = _fit_agglomerative(dissimilarity_matrix, actual_clusters)

    logger.debug(
        "Agglomerative clustering: %d riders -> %d clusters",
        num_riders,
        actual_clusters,
    )

    # ------------------------------------------------------------------
    # Build cluster_members: rider IDs grouped by cluster label
    # ------------------------------------------------------------------
    cluster_members: list[list[int]] = [[] for _ in range(actual_clusters)]
    for idx, label in enumerate(labels):
        cluster_members[int(label)].append(sorted_ids[idx])

    # ------------------------------------------------------------------
    # Vehicle allocation
    # ------------------------------------------------------------------
    cluster_sizes = [len(members) for members in cluster_members]
    vehicles = _allocate_vehicles(cluster_sizes, num_drivers)

    logger.debug(
        "Vehicle allocation: sizes=%s, vehicles=%s (total=%d)",
        cluster_sizes,
        vehicles,
        sum(vehicles),
    )

    # ------------------------------------------------------------------
    # Build indicator matrix
    # ------------------------------------------------------------------
    indicator: dict[tuple[int, int], int] = {}
    member_sets = [set(members) for members in cluster_members]
    for cluster_k in range(actual_clusters):
        for rid in sorted_ids:
            indicator[(rid, cluster_k)] = 1 if rid in member_sets[cluster_k] else 0

    return ClusterResult(
        num_clusters=actual_clusters,
        cluster_labels=labels,
        cluster_members=cluster_members,
        vehicles_per_cluster=vehicles,
        indicator_matrix=indicator,
    )
