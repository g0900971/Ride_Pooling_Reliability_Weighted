"""Vectorized distance computation for the ride-pooling dispatch system.

Replaces the nested-loop distance computation (dispatch_control_flow.py lines
34-94) with fully vectorized NumPy operations using broadcasting.  All six
pairwise distance matrices are computed in a single pass from rider/driver
coordinate arrays.
"""

from __future__ import annotations

import numpy as np

from src.data_types import DistanceMatrices, Driver, Rider


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extract_coordinates(
    entities: dict[int, Rider | Driver],
    coord_field: str,
) -> tuple[list[int], np.ndarray]:
    """Extract sorted IDs and an (N, 2) coordinate array from an entity dict.

    Args:
        entities: Mapping from entity ID to Rider or Driver dataclass.
        coord_field: Attribute name holding the (x, y) tuple (e.g. "origin").

    Returns:
        A tuple of (sorted_ids, coords) where *coords* has shape (N, 2).
        If *entities* is empty, coords has shape (0, 2).
    """
    if not entities:
        return [], np.empty((0, 2), dtype=np.float64)

    sorted_ids = sorted(entities.keys())
    coords = np.array(
        [getattr(entities[eid], coord_field) for eid in sorted_ids],
        dtype=np.float64,
    )
    return sorted_ids, coords


def _pairwise_euclidean(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
) -> np.ndarray:
    """Compute the Euclidean distance matrix between two coordinate sets.

    Uses the identity ||a-b||^2 = ||a||^2 + ||b||^2 - 2*a.b which is
    both vectorised and numerically efficient.

    Args:
        coords_a: Shape (N, 2) array of (x, y) coordinates.
        coords_b: Shape (M, 2) array of (x, y) coordinates.

    Returns:
        Shape (N, M) distance matrix where entry [i, j] is the Euclidean
        distance between coords_a[i] and coords_b[j].
    """
    if coords_a.shape[0] == 0 or coords_b.shape[0] == 0:
        return np.empty((coords_a.shape[0], coords_b.shape[0]), dtype=np.float64)

    # ||a||^2 column vector, ||b||^2 row vector
    sq_a = np.sum(coords_a ** 2, axis=1, keepdims=True)  # (N, 1)
    sq_b = np.sum(coords_b ** 2, axis=1, keepdims=True)  # (M, 1)
    cross = coords_a @ coords_b.T  # (N, M)

    # Clamp to avoid tiny negative values from floating-point noise
    sq_dist = np.maximum(sq_a + sq_b.T - 2.0 * cross, 0.0)
    return np.sqrt(sq_dist)


def _self_distances(coords: np.ndarray) -> np.ndarray:
    """Compute the (N,) vector of per-row norms (origin->destination for each entity).

    This is a special case: each entity has *two* coordinate fields and we
    want the distance between them.  Caller passes an already-differenced
    array so this is just row-wise norm.

    Args:
        coords: Shape (N, 2) difference array (origin - destination).

    Returns:
        Shape (N,) array of Euclidean norms.
    """
    if coords.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    return np.linalg.norm(coords, axis=1)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_all_distances(
    riders: dict[int, Rider],
    drivers: dict[int, Driver],
) -> DistanceMatrices:
    """Compute all six distance matrices needed by dispatch models.

    Uses vectorized NumPy broadcasting -- no Python-level loops over entity
    pairs.

    Distance semantics (matching the old codebase naming):
        * rider_driver        (N, M)  d(rider_i.origin, driver_j.origin)
        * rider_rider_origin  (N, N)  d(rider_i.origin, rider_j.origin)
        * rider_rider_dest    (N, N)  d(rider_i.dest,   rider_j.dest)
        * driver_rider_dest   (M, N)  d(driver_j.origin, rider_i.dest)
        * rider_origin_to_dest(N, N)  d(rider_j.origin, rider_i.dest)
        * trip_distances       (N,)   d(rider_i.origin, rider_i.dest)

    Args:
        riders: Mapping rider_id -> Rider.
        drivers: Mapping driver_id -> Driver.

    Returns:
        A DistanceMatrices dataclass with all matrices and ordered ID lists.
    """
    rider_ids, rider_origins = _extract_coordinates(riders, "origin")
    _, rider_dests = _extract_coordinates(riders, "destination")
    driver_ids, driver_origins = _extract_coordinates(drivers, "origin")

    num_riders = len(rider_ids)
    num_drivers = len(driver_ids)

    # 1. rider_driver: (N, M) -- d(rider_i.origin, driver_j.origin)
    rider_driver = _pairwise_euclidean(rider_origins, driver_origins)

    # 2. rider_rider_origin: (N, N) -- d(rider_i.origin, rider_j.origin)
    rider_rider_origin = _pairwise_euclidean(rider_origins, rider_origins)

    # 3. rider_rider_dest: (N, N) -- d(rider_i.dest, rider_j.dest)
    rider_rider_dest = _pairwise_euclidean(rider_dests, rider_dests)

    # 4. driver_rider_dest: (M, N) -- d(driver_j.origin, rider_i.dest)
    driver_rider_dest = _pairwise_euclidean(driver_origins, rider_dests)

    # 5. rider_origin_to_dest: (N, N) -- d(rider_j.origin, rider_i.dest)
    #    Entry [i, j] = d(rider_j.origin, rider_i.dest)
    #    This is pairwise(rider_dests, rider_origins) so that
    #    result[i, j] = d(rider_dests[i], rider_origins[j])
    #                  = d(rider_i.dest, rider_j.origin)
    rider_origin_to_dest = _pairwise_euclidean(rider_dests, rider_origins)

    # 6. trip_distances: (N,) -- d(rider_i.origin, rider_i.dest)
    trip_distances = _self_distances(rider_origins - rider_dests)

    return DistanceMatrices(
        rider_driver=rider_driver,
        rider_rider_origin=rider_rider_origin,
        rider_rider_dest=rider_rider_dest,
        driver_rider_dest=driver_rider_dest,
        rider_origin_to_dest=rider_origin_to_dest,
        trip_distances=trip_distances,
        rider_ids=rider_ids,
        driver_ids=driver_ids,
    )


def compute_spatial_dissimilarity(riders: dict[int, Rider]) -> np.ndarray:
    """Compute a normalised spatial dissimilarity matrix for clustering.

    dissimilarity[i, j] = d(origin_i, origin_j) + d(dest_i, dest_j)

    normalised to [0, 1] by dividing by the global maximum (or 0 matrix if
    all riders are co-located).

    Args:
        riders: Mapping rider_id -> Rider.

    Returns:
        Shape (N, N) numpy array of normalised dissimilarities.  Returns an
        empty (0, 0) array when *riders* is empty.
    """
    if not riders:
        return np.empty((0, 0), dtype=np.float64)

    _, rider_origins = _extract_coordinates(riders, "origin")
    _, rider_dests = _extract_coordinates(riders, "destination")

    origin_dist = _pairwise_euclidean(rider_origins, rider_origins)
    dest_dist = _pairwise_euclidean(rider_dests, rider_dests)

    raw = origin_dist + dest_dist
    max_val = raw.max()

    if max_val == 0.0:
        return np.zeros_like(raw)

    return raw / max_val


def compute_pooling_distances(
    riders: dict[int, Rider],
    drivers: dict[int, Driver],
    hailing_assignments: dict[int, int],
) -> dict[str, dict[tuple[int, int, int], float]]:
    """Compute leg distances for Stage-2 pooling route evaluation.

    For every matched pair (driver_j -> primary_rider xi(j)) and every
    candidate secondary rider i, two route options exist:

    Route A -- serve primary first:
        driver_j -> xi(j).origin -> i.origin -> ...
        * pickup_primary_A  = d(driver_j.origin, xi(j).origin)
        * pickup_secondary_A = d(xi(j).origin, i.origin)

    Route B -- serve secondary first:
        driver_j -> i.origin -> xi(j).origin -> ...
        * pickup_secondary_B = d(driver_j.origin, i.origin)
        * pickup_primary_B   = d(i.origin, xi(j).origin)

    The returned dict has four keys, each mapping
    (driver_id, primary_rider_id, secondary_rider_id) -> distance.

    Args:
        riders: Mapping rider_id -> Rider.
        drivers: Mapping driver_id -> Driver.
        hailing_assignments: Mapping driver_id -> primary_rider_id (the xi
            function from Stage 1).

    Returns:
        Dictionary with keys:
            "pickup_primary_A"   : d(driver_j, xi(j).origin)
            "pickup_secondary_A" : d(xi(j).origin, candidate_i.origin)
            "pickup_secondary_B" : d(driver_j, candidate_i.origin)
            "pickup_primary_B"   : d(candidate_i.origin, xi(j).origin)
        Each value is a dict mapping (driver_id, primary_rider_id,
        secondary_rider_id) -> float distance.
    """
    result: dict[str, dict[tuple[int, int, int], float]] = {
        "pickup_primary_A": {},
        "pickup_secondary_A": {},
        "pickup_secondary_B": {},
        "pickup_primary_B": {},
    }

    if not hailing_assignments or not riders or not drivers:
        return result

    # Pre-compute the full distance matrices once
    dist_matrices = compute_all_distances(riders, drivers)

    # Build fast index lookups:  id -> position in the sorted arrays
    rider_idx = {rid: idx for idx, rid in enumerate(dist_matrices.rider_ids)}
    driver_idx = {did: idx for idx, did in enumerate(dist_matrices.driver_ids)}

    all_rider_ids = set(dist_matrices.rider_ids)
    primary_rider_ids = set(hailing_assignments.values())

    for driver_id, primary_id in hailing_assignments.items():
        if driver_id not in driver_idx or primary_id not in rider_idx:
            continue

        didx = driver_idx[driver_id]
        pidx = rider_idx[primary_id]

        # d(driver_j.origin, primary.origin) -- same for every secondary
        d_driver_primary = dist_matrices.rider_driver[pidx, didx]

        for candidate_id in all_rider_ids:
            if candidate_id == primary_id:
                continue

            cidx = rider_idx[candidate_id]
            key = (driver_id, primary_id, candidate_id)

            # Route A: driver -> primary -> secondary
            result["pickup_primary_A"][key] = float(d_driver_primary)
            result["pickup_secondary_A"][key] = float(
                dist_matrices.rider_rider_origin[pidx, cidx]
            )

            # Route B: driver -> secondary -> primary
            result["pickup_secondary_B"][key] = float(
                dist_matrices.rider_driver[cidx, didx]
            )
            result["pickup_primary_B"][key] = float(
                dist_matrices.rider_rider_origin[cidx, pidx]
            )

    return result
