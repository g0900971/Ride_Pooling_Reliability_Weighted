"""Core data structures for the ride-pooling dispatch system.

All data types are frozen dataclasses with named fields, replacing the
error-prone tuple-with-positional-index pattern from the old codebase.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


class ServiceType(str, Enum):
    HAILING = "hailing"
    POOLING = "pooling"


class RiderStatus(str, Enum):
    PENDING = "pending"
    ASSIGNED = "assigned"
    EXPIRED = "expired"
    MISSED = "missed"


class DriverStatus(str, Enum):
    PENDING = "pending"
    ASSIGNED = "assigned"
    EXPIRED = "expired"


@dataclass(frozen=True)
class Rider:
    id: int
    arrival_time: float
    patience: float  # Wait threshold (minutes)
    origin: tuple[float, float]  # (x, y) km
    destination: tuple[float, float]  # (x, y) km
    trip_distance: float  # Euclidean origin -> destination (km)
    reward: float  # Base fare
    reward_discounted: float  # Discounted fare for pooled service


@dataclass(frozen=True)
class Driver:
    id: int
    arrival_time: float
    speed: float  # Realized travel speed (min/km)
    origin: tuple[float, float]  # (x, y) km
    wait_time: float  # Max idle time (minutes)


@dataclass(frozen=True)
class ArrivalEvent:
    time: float
    entity_type: str  # "rider" or "driver"
    entity_id: int


@dataclass(frozen=True)
class Assignment:
    rider_id: int
    driver_id: int
    service_type: ServiceType
    pickup_distance: float
    pickup_time: float  # Realized or expected pickup time
    on_time: bool  # pickup_time <= patience
    cluster_id: int = -1
    pooling_partner_id: int = -1  # ID of the other rider sharing this driver


@dataclass(frozen=True)
class HailingInfo:
    """Structured output from Stage 1, used as input to Stage 2."""
    sol_hailing: dict[int, int]  # rider_id -> driver_id
    r_bar: dict[int, float]  # rider_id -> expected revenue (r_i * phi_ij)
    cluster_drivers: list[list[int]]  # cluster_k -> [driver_ids]
    matched_riders: list[list[int]]  # cluster_k -> [matched rider_ids]
    unmatched_riders: list[list[int]]  # cluster_k -> [unmatched rider_ids]
    driver_to_rider: dict[int, int]  # driver_id -> matched rider_id (xi function)


@dataclass(frozen=True)
class ClusterResult:
    num_clusters: int
    cluster_labels: np.ndarray  # (N,) cluster assignment per rider
    cluster_members: list[list[int]]  # cluster_k -> [rider_ids]
    vehicles_per_cluster: list[int]  # Beta[k]
    indicator_matrix: dict[tuple[int, int], int]  # (rider_id, cluster_k) -> 0/1

    class Config:
        arbitrary_types_allowed = True


@dataclass(frozen=True)
class DistanceMatrices:
    """All pairwise distance matrices needed by the dispatch models."""
    rider_driver: np.ndarray  # (N, M) pickup distances
    rider_rider_origin: np.ndarray  # (N, N) origin-to-origin
    rider_rider_dest: np.ndarray  # (N, N) dest-to-dest
    driver_rider_dest: np.ndarray  # (M, N) driver-origin to rider-dest
    rider_origin_to_dest: np.ndarray  # (N, N) rider_j origin to rider_i dest
    trip_distances: np.ndarray  # (N,) trip distance per rider
    rider_ids: list[int] = field(default_factory=list)  # Ordered rider IDs
    driver_ids: list[int] = field(default_factory=list)  # Ordered driver IDs

    class Config:
        arbitrary_types_allowed = True


@dataclass(frozen=True)
class EpochResult:
    epoch_index: int
    match_time: float
    assignments: list[Assignment]
    solve_time: float
    mip_gap: float = 0.0
    num_riders: int = 0
    num_drivers: int = 0


@dataclass(frozen=True)
class SimulationResult:
    config_id: str
    replication_id: int
    seed: int
    epoch_results: list[EpochResult]
    total_solve_time: float


@dataclass
class MetricsResult:
    total_orders: int = 0
    total_matched: int = 0
    total_fulfilled: int = 0
    total_cancelled: int = 0
    total_unmatched: int = 0
    fulfillment_rate: float = 0.0
    cancellation_rate: float = 0.0
    revenue_rate: float = 0.0
    avg_pickup_distance: float = 0.0
    avg_pickup_time: float = 0.0
    avg_trip_distance: float = 0.0
    avg_service_distance: float = 0.0
    avg_service_time: float = 0.0
    avg_detour_distance: float = 0.0
    avg_detour_time: float = 0.0
    avg_dispatch_wait_time: float = 0.0
    total_solve_time: float = 0.0
    num_pooled_orders: int = 0
    pooling_rate: float = 0.0
