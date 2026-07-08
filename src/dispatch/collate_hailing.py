"""Extract Stage 1 hailing solution info needed as input to Stage 2 pooling.

Replaces collateRideHailingInformation.py from the old codebase.
"""

from __future__ import annotations

import numpy as np

from src.data_types import (
    Assignment,
    ClusterResult,
    HailingInfo,
    Rider,
    Driver,
    ServiceType,
)
from src.speed_distribution import SpeedDistribution


def collate_hailing_info(
    hailing_assignments: list[Assignment],
    riders: dict[int, Rider],
    drivers: dict[int, Driver],
    cluster_result: ClusterResult,
    distances_rd: np.ndarray,
    rider_ids: list[int],
    driver_ids: list[int],
    speed_dist: SpeedDistribution,
    match_time: float,
) -> HailingInfo:
    """Extract hailing solution info for the pooling stage.

    Parameters
    ----------
    hailing_assignments : list of Assignment from Stage 1
    riders : dict of all riders (matched and unmatched)
    drivers : dict of all drivers
    cluster_result : clustering result
    distances_rd : (N, M) rider-driver pickup distance matrix
    rider_ids : ordered rider IDs matching distance matrix rows
    driver_ids : ordered driver IDs matching distance matrix columns
    speed_dist : speed distribution for phi computation
    match_time : current epoch time

    Returns
    -------
    HailingInfo with all fields populated for Stage 2 input.
    """
    rider_idx = {rid: i for i, rid in enumerate(rider_ids)}
    driver_idx = {did: j for j, did in enumerate(driver_ids)}

    # Build sol_hailing: rider_id -> driver_id
    sol_hailing: dict[int, int] = {}
    for a in hailing_assignments:
        sol_hailing[a.rider_id] = a.driver_id

    # Build driver_to_rider: driver_id -> rider_id (the xi function)
    driver_to_rider: dict[int, int] = {}
    for a in hailing_assignments:
        driver_to_rider[a.driver_id] = a.rider_id

    # Compute r_bar: expected revenue for each matched rider
    # r_bar[rider_id] = r_i * phi_ij
    r_bar: dict[int, float] = {}
    for a in hailing_assignments:
        rider = riders[a.rider_id]
        remaining_patience = rider.patience - (match_time - rider.arrival_time)
        i = rider_idx[a.rider_id]
        j = driver_idx[a.driver_id]
        phi_ij = speed_dist.phi(distances_rd[i, j], remaining_patience)
        r_bar[a.rider_id] = rider.reward * phi_ij

    # Build per-cluster lists
    num_clusters = cluster_result.num_clusters
    cluster_drivers: list[list[int]] = [[] for _ in range(num_clusters)]
    matched_riders: list[list[int]] = [[] for _ in range(num_clusters)]
    unmatched_riders: list[list[int]] = [[] for _ in range(num_clusters)]

    # Identify which cluster each rider belongs to
    all_rider_ids = sorted(riders.keys())
    rider_to_cluster: dict[int, int] = {}
    for k, members in enumerate(cluster_result.cluster_members):
        for rid in members:
            rider_to_cluster[rid] = k

    # Populate matched/unmatched riders per cluster
    matched_set = set(sol_hailing.keys())
    for rid in all_rider_ids:
        if rid not in rider_to_cluster:
            continue
        k = rider_to_cluster[rid]
        if rid in matched_set:
            matched_riders[k].append(rid)
        else:
            unmatched_riders[k].append(rid)

    # Populate drivers per cluster (based on which cluster their matched rider is in)
    for did, rid in driver_to_rider.items():
        if rid in rider_to_cluster:
            k = rider_to_cluster[rid]
            cluster_drivers[k].append(did)

    return HailingInfo(
        sol_hailing=sol_hailing,
        r_bar=r_bar,
        cluster_drivers=cluster_drivers,
        matched_riders=matched_riders,
        unmatched_riders=unmatched_riders,
        driver_to_rider=driver_to_rider,
    )
