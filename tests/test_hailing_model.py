"""Tests for the Stage 1 Ride-Hailing MIP model.

Covers:
    - compute_phi_dict helper
    - RideHailingModel build / solve / extract lifecycle
    - Small instance with known optimal
    - Trivial single rider-driver pair
    - All-infeasible case (phi=0 everywhere)
    - Assignment validity (no double-assignment)
    - extract_hailing_info structure
    - get_solve_stats keys
    - Edge cases (distance=0, patience=0)
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.data_types import (
    Assignment,
    ClusterResult,
    HailingInfo,
    Rider,
    ServiceType,
)
from src.models.hailing_model import RideHailingModel, compute_phi_dict
from src.speed_distribution import SpeedDistribution


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def speed_dist() -> SpeedDistribution:
    """Simple 3-level speed distribution for predictable phi values.

    Speeds (min/km, descending): [5, 3, 1]
    CDF (P(V <= v)):             [1.0, 0.8, 0.2]

    phi(d, tau):
      - if d*5 <= tau -> 1.0  (slowest speed feasible)
      - elif d*3 <= tau -> 0.8
      - elif d*1 <= tau -> 0.2
      - else -> 0.0
    """
    return SpeedDistribution(
        speed_levels=[5.0, 3.0, 1.0],
        cdf_values=[1.0, 0.8, 0.2],
    )


@pytest.fixture
def five_riders() -> dict[int, Rider]:
    """5 riders with varying patience and locations."""
    return {
        1: Rider(
            id=1, arrival_time=0.0, patience=5.0,
            origin=(0.5, 0.5), destination=(5.0, 5.0),
            trip_distance=6.36, reward=40.0, reward_discounted=34.0,
        ),
        2: Rider(
            id=2, arrival_time=0.0, patience=3.0,
            origin=(-0.5, 0.5), destination=(-4.0, 4.0),
            trip_distance=5.70, reward=36.0, reward_discounted=30.6,
        ),
        3: Rider(
            id=3, arrival_time=0.0, patience=15.0,
            origin=(1.0, -1.0), destination=(6.0, -6.0),
            trip_distance=7.07, reward=44.0, reward_discounted=37.4,
        ),
        4: Rider(
            id=4, arrival_time=0.0, patience=2.0,
            origin=(-1.0, -0.5), destination=(-5.0, -3.0),
            trip_distance=4.72, reward=32.0, reward_discounted=27.2,
        ),
        5: Rider(
            id=5, arrival_time=0.0, patience=20.0,
            origin=(0.0, 0.0), destination=(3.0, 4.0),
            trip_distance=5.0, reward=34.0, reward_discounted=28.9,
        ),
    }


@pytest.fixture
def three_drivers_locs() -> list[tuple[float, float]]:
    """3 driver locations."""
    return [(0.3, 0.3), (-0.8, 0.2), (0.5, -0.5)]


def _make_distances(
    rider_ids: list[int],
    driver_ids: list[int],
    riders: dict[int, Rider],
    driver_locs: list[tuple[float, float]],
) -> dict[tuple[int, int], float]:
    """Build (rider_id, driver_id) -> Euclidean distance dict."""
    distances: dict[tuple[int, int], float] = {}
    for rider_id in rider_ids:
        rx, ry = riders[rider_id].origin
        for idx, driver_id in enumerate(driver_ids):
            dx, dy = driver_locs[idx]
            distances[(rider_id, driver_id)] = math.sqrt(
                (rx - dx) ** 2 + (ry - dy) ** 2
            )
    return distances


def _make_single_cluster(rider_ids: list[int], num_drivers: int) -> ClusterResult:
    """Create a single-cluster ClusterResult."""
    indicator = {(rid, 0): 1 for rid in rider_ids}
    return ClusterResult(
        num_clusters=1,
        cluster_labels=np.zeros(len(rider_ids), dtype=np.intp),
        cluster_members=[list(rider_ids)],
        vehicles_per_cluster=[num_drivers],
        indicator_matrix=indicator,
    )


def _make_two_clusters(
    cluster_0_riders: list[int],
    cluster_1_riders: list[int],
    beta_0: int,
    beta_1: int,
) -> ClusterResult:
    """Create a two-cluster ClusterResult."""
    all_riders = cluster_0_riders + cluster_1_riders
    labels = np.array(
        [0] * len(cluster_0_riders) + [1] * len(cluster_1_riders),
        dtype=np.intp,
    )
    indicator: dict[tuple[int, int], int] = {}
    for rid in all_riders:
        indicator[(rid, 0)] = 1 if rid in cluster_0_riders else 0
        indicator[(rid, 1)] = 1 if rid in cluster_1_riders else 0
    return ClusterResult(
        num_clusters=2,
        cluster_labels=labels,
        cluster_members=[list(cluster_0_riders), list(cluster_1_riders)],
        vehicles_per_cluster=[beta_0, beta_1],
        indicator_matrix=indicator,
    )


# ===========================================================================
# Tests for compute_phi_dict
# ===========================================================================

class TestComputePhiDict:
    """Unit tests for the phi precomputation helper."""

    def test_basic_phi_values(self, speed_dist: SpeedDistribution) -> None:
        """Verify phi values for known distance/patience combinations."""
        riders = {
            1: Rider(
                id=1, arrival_time=0.0, patience=10.0,
                origin=(0.0, 0.0), destination=(5.0, 5.0),
                trip_distance=7.07, reward=40.0, reward_discounted=34.0,
            ),
        }
        distances = {(1, 101): 2.0}  # d=2.0 km

        phi = compute_phi_dict(
            rider_ids=[1],
            driver_ids=[101],
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )

        # remaining_patience = 10.0 - (0.0 - 0.0) = 10.0
        # d*5 = 10.0 <= 10.0 -> phi = 1.0  (slowest speed is feasible)
        assert phi[(1, 101)] == pytest.approx(1.0)

    def test_phi_with_remaining_patience(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Verify that match_time reduces effective patience."""
        riders = {
            1: Rider(
                id=1, arrival_time=1.0, patience=6.0,
                origin=(0.0, 0.0), destination=(5.0, 5.0),
                trip_distance=7.07, reward=40.0, reward_discounted=34.0,
            ),
        }
        distances = {(1, 101): 2.0}

        phi = compute_phi_dict(
            rider_ids=[1],
            driver_ids=[101],
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=3.0,
        )

        # remaining_patience = 6.0 - (3.0 - 1.0) = 4.0
        # d*5 = 10.0 > 4.0 -> no
        # d*3 = 6.0 > 4.0 -> no
        # d*1 = 2.0 <= 4.0 -> phi = 0.2
        assert phi[(1, 101)] == pytest.approx(0.2)

    def test_phi_zero_when_infeasible(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Phi should be 0 when even the fastest speed is too slow."""
        riders = {
            1: Rider(
                id=1, arrival_time=0.0, patience=0.5,
                origin=(0.0, 0.0), destination=(5.0, 5.0),
                trip_distance=7.07, reward=40.0, reward_discounted=34.0,
            ),
        }
        distances = {(1, 101): 2.0}

        phi = compute_phi_dict(
            rider_ids=[1],
            driver_ids=[101],
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )

        # remaining_patience = 0.5
        # d*1 = 2.0 > 0.5 -> infeasible
        assert phi[(1, 101)] == pytest.approx(0.0)

    def test_phi_one_for_zero_distance(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Phi should be 1.0 when distance is 0 (co-located)."""
        riders = {
            1: Rider(
                id=1, arrival_time=0.0, patience=1.0,
                origin=(0.0, 0.0), destination=(5.0, 5.0),
                trip_distance=7.07, reward=40.0, reward_discounted=34.0,
            ),
        }
        distances = {(1, 101): 0.0}

        phi = compute_phi_dict(
            rider_ids=[1],
            driver_ids=[101],
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )

        assert phi[(1, 101)] == pytest.approx(1.0)


# ===========================================================================
# Tests for RideHailingModel
# ===========================================================================

class TestRideHailingModelBuild:
    """Tests for model construction."""

    def test_build_creates_model(
        self,
        speed_dist: SpeedDistribution,
        five_riders: dict[int, Rider],
        three_drivers_locs: list[tuple[float, float]],
    ) -> None:
        """Model should be buildable without errors."""
        rider_ids = [1, 2, 3, 4, 5]
        driver_ids = [101, 102, 103]
        distances = _make_distances(
            rider_ids, driver_ids, five_riders, three_drivers_locs,
        )
        cluster = _make_two_clusters(
            cluster_0_riders=[1, 2, 3],
            cluster_1_riders=[4, 5],
            beta_0=2,
            beta_1=1,
        )

        model = RideHailingModel()
        model.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster,
            distances_rd=distances,
            riders=five_riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )

        assert model._is_built is True
        assert model._model is not None

    def test_build_rejects_empty_riders(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """build() should raise ValueError on empty rider list."""
        model = RideHailingModel()
        with pytest.raises(ValueError, match="non-empty"):
            model.build(
                rider_ids=[],
                driver_ids=[101],
                cluster_result=_make_single_cluster([], 1),
                distances_rd={},
                riders={},
                speed_dist=speed_dist,
                match_time=0.0,
            )

    def test_build_rejects_empty_drivers(
        self,
        speed_dist: SpeedDistribution,
        five_riders: dict[int, Rider],
    ) -> None:
        """build() should raise ValueError on empty driver list."""
        model = RideHailingModel()
        with pytest.raises(ValueError, match="non-empty"):
            model.build(
                rider_ids=[1],
                driver_ids=[],
                cluster_result=_make_single_cluster([1], 0),
                distances_rd={},
                riders=five_riders,
                speed_dist=speed_dist,
                match_time=0.0,
            )


class TestRideHailingModelSolve:
    """Tests for solve() and extract_solution()."""

    def test_solve_before_build_raises(self) -> None:
        """solve() should raise RuntimeError if build() was not called."""
        model = RideHailingModel()
        with pytest.raises(RuntimeError, match="build"):
            model.solve()

    def test_single_rider_driver_trivial(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Single rider + driver with positive phi -> must be matched."""
        rider = Rider(
            id=1, arrival_time=0.0, patience=20.0,
            origin=(0.0, 0.0), destination=(5.0, 5.0),
            trip_distance=7.07, reward=50.0, reward_discounted=42.5,
        )
        riders = {1: rider}
        rider_ids = [1]
        driver_ids = [101]
        distances = {(1, 101): 1.0}
        cluster = _make_single_cluster([1], 1)

        model = RideHailingModel()
        model.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )

        assert model.solve() is True

        assignments = model.extract_solution()
        assert len(assignments) == 1
        assert assignments[0].rider_id == 1
        assert assignments[0].driver_id == 101
        assert assignments[0].service_type == ServiceType.HAILING
        assert assignments[0].pickup_distance == pytest.approx(1.0)

    def test_all_infeasible_no_assignments(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """When all phi=0, no rider should be assigned.

        We set Beta_k = 0 so that the cluster quota constraint is feasible
        even with no assignments.
        """
        # Rider with very short patience and far-away driver
        rider = Rider(
            id=1, arrival_time=0.0, patience=0.1,
            origin=(0.0, 0.0), destination=(5.0, 5.0),
            trip_distance=7.07, reward=50.0, reward_discounted=42.5,
        )
        riders = {1: rider}
        rider_ids = [1]
        driver_ids = [101]
        distances = {(1, 101): 5.0}  # far away

        cluster = ClusterResult(
            num_clusters=1,
            cluster_labels=np.zeros(1, dtype=np.intp),
            cluster_members=[[1]],
            vehicles_per_cluster=[0],  # No vehicles required
            indicator_matrix={(1, 0): 1},
        )

        model = RideHailingModel()
        model.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )

        assert model.solve() is True
        assignments = model.extract_solution()
        assert len(assignments) == 0

    def test_five_riders_three_drivers_two_clusters(
        self,
        speed_dist: SpeedDistribution,
        five_riders: dict[int, Rider],
        three_drivers_locs: list[tuple[float, float]],
    ) -> None:
        """5 riders, 3 drivers, 2 clusters -> 3 assignments total."""
        rider_ids = [1, 2, 3, 4, 5]
        driver_ids = [101, 102, 103]
        distances = _make_distances(
            rider_ids, driver_ids, five_riders, three_drivers_locs,
        )
        cluster = _make_two_clusters(
            cluster_0_riders=[1, 2, 3],
            cluster_1_riders=[4, 5],
            beta_0=2,
            beta_1=1,
        )

        model = RideHailingModel()
        model.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster,
            distances_rd=distances,
            riders=five_riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )

        assert model.solve() is True

        assignments = model.extract_solution()
        # Beta = [2, 1] -> total 3 assignments
        assert len(assignments) == 3

        # All should be HAILING type
        for assignment in assignments:
            assert assignment.service_type == ServiceType.HAILING

    def test_no_double_assignment_riders(
        self,
        speed_dist: SpeedDistribution,
        five_riders: dict[int, Rider],
        three_drivers_locs: list[tuple[float, float]],
    ) -> None:
        """Each rider should appear at most once in assignments."""
        rider_ids = [1, 2, 3, 4, 5]
        driver_ids = [101, 102, 103]
        distances = _make_distances(
            rider_ids, driver_ids, five_riders, three_drivers_locs,
        )
        cluster = _make_two_clusters(
            cluster_0_riders=[1, 2, 3],
            cluster_1_riders=[4, 5],
            beta_0=2,
            beta_1=1,
        )

        model = RideHailingModel()
        model.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster,
            distances_rd=distances,
            riders=five_riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        model.solve()
        assignments = model.extract_solution()

        assigned_riders = [a.rider_id for a in assignments]
        assert len(assigned_riders) == len(set(assigned_riders)), (
            "Duplicate rider assignments found"
        )

    def test_no_double_assignment_drivers(
        self,
        speed_dist: SpeedDistribution,
        five_riders: dict[int, Rider],
        three_drivers_locs: list[tuple[float, float]],
    ) -> None:
        """Each driver should appear at most once in assignments."""
        rider_ids = [1, 2, 3, 4, 5]
        driver_ids = [101, 102, 103]
        distances = _make_distances(
            rider_ids, driver_ids, five_riders, three_drivers_locs,
        )
        cluster = _make_two_clusters(
            cluster_0_riders=[1, 2, 3],
            cluster_1_riders=[4, 5],
            beta_0=2,
            beta_1=1,
        )

        model = RideHailingModel()
        model.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster,
            distances_rd=distances,
            riders=five_riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        model.solve()
        assignments = model.extract_solution()

        assigned_drivers = [a.driver_id for a in assignments]
        assert len(assigned_drivers) == len(set(assigned_drivers)), (
            "Duplicate driver assignments found"
        )

    def test_cluster_quota_respected(
        self,
        speed_dist: SpeedDistribution,
        five_riders: dict[int, Rider],
        three_drivers_locs: list[tuple[float, float]],
    ) -> None:
        """Number of assignments per cluster must equal Beta_k."""
        rider_ids = [1, 2, 3, 4, 5]
        driver_ids = [101, 102, 103]
        distances = _make_distances(
            rider_ids, driver_ids, five_riders, three_drivers_locs,
        )
        cluster = _make_two_clusters(
            cluster_0_riders=[1, 2, 3],
            cluster_1_riders=[4, 5],
            beta_0=2,
            beta_1=1,
        )

        model = RideHailingModel()
        model.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster,
            distances_rd=distances,
            riders=five_riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        model.solve()
        assignments = model.extract_solution()

        # Count assignments per cluster
        cluster_counts = {0: 0, 1: 0}
        for assignment in assignments:
            cluster_counts[assignment.cluster_id] += 1

        assert cluster_counts[0] == 2, f"Cluster 0: expected 2, got {cluster_counts[0]}"
        assert cluster_counts[1] == 1, f"Cluster 1: expected 1, got {cluster_counts[1]}"

    def test_objective_value_positive(
        self,
        speed_dist: SpeedDistribution,
        five_riders: dict[int, Rider],
        three_drivers_locs: list[tuple[float, float]],
    ) -> None:
        """Objective value should be positive for feasible instances."""
        rider_ids = [1, 2, 3, 4, 5]
        driver_ids = [101, 102, 103]
        distances = _make_distances(
            rider_ids, driver_ids, five_riders, three_drivers_locs,
        )
        cluster = _make_two_clusters(
            cluster_0_riders=[1, 2, 3],
            cluster_1_riders=[4, 5],
            beta_0=2,
            beta_1=1,
        )

        model = RideHailingModel()
        model.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster,
            distances_rd=distances,
            riders=five_riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        model.solve()

        assert model.objective_value > 0.0

    def test_single_cluster_all_drivers_used(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Single cluster with Beta=M -> all M drivers must be matched."""
        riders = {
            i: Rider(
                id=i, arrival_time=0.0, patience=50.0,
                origin=(float(i), 0.0), destination=(10.0, 10.0),
                trip_distance=14.14, reward=30.0 + i, reward_discounted=25.0,
            )
            for i in range(1, 6)
        }
        rider_ids = list(riders.keys())
        driver_ids = [101, 102, 103]
        distances = {
            (i, j): 0.5  # Short distance -> high phi
            for i in rider_ids
            for j in driver_ids
        }
        cluster = _make_single_cluster(rider_ids, num_drivers=3)

        model = RideHailingModel()
        model.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        model.solve()
        assignments = model.extract_solution()

        # Beta = [3] -> exactly 3 assignments
        assert len(assignments) == 3

        # All 3 distinct drivers should be used
        assigned_drivers = {a.driver_id for a in assignments}
        assert assigned_drivers == {101, 102, 103}


class TestExtractHailingInfo:
    """Tests for extract_hailing_info()."""

    def test_hailing_info_structure(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Verify that HailingInfo has correct structure and contents."""
        riders = {
            1: Rider(
                id=1, arrival_time=0.0, patience=20.0,
                origin=(0.0, 0.0), destination=(5.0, 5.0),
                trip_distance=7.07, reward=50.0, reward_discounted=42.5,
            ),
            2: Rider(
                id=2, arrival_time=0.0, patience=20.0,
                origin=(1.0, 1.0), destination=(6.0, 6.0),
                trip_distance=7.07, reward=45.0, reward_discounted=38.0,
            ),
            3: Rider(
                id=3, arrival_time=0.0, patience=20.0,
                origin=(2.0, 2.0), destination=(7.0, 7.0),
                trip_distance=7.07, reward=40.0, reward_discounted=34.0,
            ),
        }
        rider_ids = [1, 2, 3]
        driver_ids = [101, 102]
        distances = {
            (i, j): 0.5
            for i in rider_ids
            for j in driver_ids
        }
        cluster = _make_single_cluster(rider_ids, num_drivers=2)

        model = RideHailingModel()
        model.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        model.solve()

        info = model.extract_hailing_info()

        # Type checks
        assert isinstance(info, HailingInfo)
        assert isinstance(info.sol_hailing, dict)
        assert isinstance(info.r_bar, dict)
        assert isinstance(info.cluster_drivers, list)
        assert isinstance(info.matched_riders, list)
        assert isinstance(info.unmatched_riders, list)
        assert isinstance(info.driver_to_rider, dict)

        # 2 drivers -> 2 matched pairs
        assert len(info.sol_hailing) == 2
        assert len(info.r_bar) == 2
        assert len(info.driver_to_rider) == 2

        # 3 riders, 2 matched -> 1 unmatched
        assert len(info.matched_riders[0]) == 2
        assert len(info.unmatched_riders[0]) == 1

        # All matched + unmatched = all riders
        all_in_info = set(info.matched_riders[0]) | set(info.unmatched_riders[0])
        assert all_in_info == {1, 2, 3}

        # driver_to_rider is inverse of sol_hailing
        for rider_id, driver_id in info.sol_hailing.items():
            assert info.driver_to_rider[driver_id] == rider_id

        # r_bar values should be r_i * phi_ij
        phi_vals = model.phi_values
        for rider_id, driver_id in info.sol_hailing.items():
            expected_rbar = riders[rider_id].reward * phi_vals[(rider_id, driver_id)]
            assert info.r_bar[rider_id] == pytest.approx(expected_rbar)

    def test_hailing_info_cluster_drivers(
        self,
        speed_dist: SpeedDistribution,
        five_riders: dict[int, Rider],
        three_drivers_locs: list[tuple[float, float]],
    ) -> None:
        """Cluster drivers should correspond to matched pairs."""
        rider_ids = [1, 2, 3, 4, 5]
        driver_ids = [101, 102, 103]
        distances = _make_distances(
            rider_ids, driver_ids, five_riders, three_drivers_locs,
        )
        cluster = _make_two_clusters(
            cluster_0_riders=[1, 2, 3],
            cluster_1_riders=[4, 5],
            beta_0=2,
            beta_1=1,
        )

        model = RideHailingModel()
        model.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster,
            distances_rd=distances,
            riders=five_riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        model.solve()

        info = model.extract_hailing_info()

        # Cluster 0: 2 drivers, Cluster 1: 1 driver
        assert len(info.cluster_drivers[0]) == 2
        assert len(info.cluster_drivers[1]) == 1

        # Total cluster drivers = 3
        all_cluster_drivers = info.cluster_drivers[0] + info.cluster_drivers[1]
        assert len(all_cluster_drivers) == 3
        assert len(set(all_cluster_drivers)) == 3  # No duplicates


class TestGetSolveStats:
    """Tests for get_solve_stats()."""

    def test_stats_keys_present(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """solve_stats should contain the expected keys."""
        rider = Rider(
            id=1, arrival_time=0.0, patience=20.0,
            origin=(0.0, 0.0), destination=(5.0, 5.0),
            trip_distance=7.07, reward=50.0, reward_discounted=42.5,
        )
        riders = {1: rider}
        cluster = _make_single_cluster([1], 1)

        model = RideHailingModel()
        model.build(
            rider_ids=[1],
            driver_ids=[101],
            cluster_result=cluster,
            distances_rd={(1, 101): 1.0},
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        model.solve()

        stats = model.get_solve_stats()
        expected_keys = {
            "solve_time", "mip_gap", "status", "obj_val",
            "num_vars", "num_constrs", "sol_count",
        }
        assert set(stats.keys()) == expected_keys

    def test_stats_solve_time_nonnegative(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Solve time should be non-negative."""
        rider = Rider(
            id=1, arrival_time=0.0, patience=20.0,
            origin=(0.0, 0.0), destination=(5.0, 5.0),
            trip_distance=7.07, reward=50.0, reward_discounted=42.5,
        )
        riders = {1: rider}
        cluster = _make_single_cluster([1], 1)

        model = RideHailingModel()
        model.build(
            rider_ids=[1],
            driver_ids=[101],
            cluster_result=cluster,
            distances_rd={(1, 101): 1.0},
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        model.solve()

        stats = model.get_solve_stats()
        assert stats["solve_time"] >= 0.0
        assert stats["sol_count"] >= 1

    def test_stats_before_solve_raises(self) -> None:
        """get_solve_stats() should raise if model is not built."""
        model = RideHailingModel()
        with pytest.raises(RuntimeError):
            model.get_solve_stats()


class TestEdgeCases:
    """Edge case tests."""

    def test_riders_with_zero_patience_get_no_match(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Riders whose patience has expired should not be matched."""
        rider = Rider(
            id=1, arrival_time=0.0, patience=2.0,
            origin=(0.0, 0.0), destination=(5.0, 5.0),
            trip_distance=7.07, reward=50.0, reward_discounted=42.5,
        )
        riders = {1: rider}
        # match_time=2.0, remaining_patience=0.0
        # phi = 0.0 for any positive distance
        distances = {(1, 101): 1.0}
        cluster = ClusterResult(
            num_clusters=1,
            cluster_labels=np.zeros(1, dtype=np.intp),
            cluster_members=[[1]],
            vehicles_per_cluster=[0],  # Beta=0 so feasible with no match
            indicator_matrix={(1, 0): 1},
        )

        model = RideHailingModel()
        model.build(
            rider_ids=[1],
            driver_ids=[101],
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=2.0,
        )
        model.solve()

        assignments = model.extract_solution()
        assert len(assignments) == 0

    def test_co_located_rider_driver(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Distance=0 should give phi=1.0 and optimal assignment."""
        rider = Rider(
            id=1, arrival_time=0.0, patience=1.0,
            origin=(1.0, 1.0), destination=(5.0, 5.0),
            trip_distance=5.66, reward=40.0, reward_discounted=34.0,
        )
        riders = {1: rider}
        distances = {(1, 101): 0.0}
        cluster = _make_single_cluster([1], 1)

        model = RideHailingModel()
        model.build(
            rider_ids=[1],
            driver_ids=[101],
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        model.solve()

        assignments = model.extract_solution()
        assert len(assignments) == 1
        assert assignments[0].pickup_distance == pytest.approx(0.0)
        assert assignments[0].pickup_time == pytest.approx(0.0)
        assert assignments[0].on_time is True

    def test_objective_matches_manual_calculation(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Verify objective value matches manual sum(r_i * phi_ij * x_ij)."""
        riders = {
            1: Rider(
                id=1, arrival_time=0.0, patience=20.0,
                origin=(0.0, 0.0), destination=(5.0, 5.0),
                trip_distance=7.07, reward=50.0, reward_discounted=42.5,
            ),
            2: Rider(
                id=2, arrival_time=0.0, patience=20.0,
                origin=(1.0, 0.0), destination=(6.0, 5.0),
                trip_distance=7.07, reward=60.0, reward_discounted=51.0,
            ),
        }
        rider_ids = [1, 2]
        driver_ids = [101]
        distances = {(1, 101): 0.5, (2, 101): 0.8}
        cluster = _make_single_cluster(rider_ids, num_drivers=1)

        model = RideHailingModel()
        model.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        model.solve()

        assignments = model.extract_solution()
        assert len(assignments) == 1

        # With Beta=1, exactly 1 match. Should pick rider with higher
        # r_i * phi_ij. Both phi should be 1.0 (d*5 <= 20 for both).
        # r_2=60 > r_1=50, so rider 2 should be matched.
        assert assignments[0].rider_id == 2
        assert assignments[0].driver_id == 101

        # Objective = 60 * 1.0 = 60.0
        phi_vals = model.phi_values
        matched_r = assignments[0].rider_id
        matched_d = assignments[0].driver_id
        expected_obj = riders[matched_r].reward * phi_vals[(matched_r, matched_d)]
        assert model.objective_value == pytest.approx(expected_obj)


class TestPhiProperty:
    """Tests for the phi_values property."""

    def test_phi_values_returns_copy(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """phi_values should return a copy, not the internal dict."""
        riders = {
            1: Rider(
                id=1, arrival_time=0.0, patience=20.0,
                origin=(0.0, 0.0), destination=(5.0, 5.0),
                trip_distance=7.07, reward=50.0, reward_discounted=42.5,
            ),
        }
        distances = {(1, 101): 1.0}
        cluster = _make_single_cluster([1], 1)

        model = RideHailingModel()
        model.build(
            rider_ids=[1],
            driver_ids=[101],
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )

        phi1 = model.phi_values
        phi2 = model.phi_values
        assert phi1 is not phi2
        assert phi1 == phi2


# ===========================================================================
# Integration test
# ===========================================================================

class TestIntegration:
    """Integration test with realistic data flow."""

    def test_full_lifecycle_with_clustering(self) -> None:
        """End-to-end: build riders -> cluster -> build model -> solve -> extract."""
        from src.clustering import cluster_riders

        # Create 8 riders in two natural groups
        riders = {
            1: Rider(id=1, arrival_time=0.0, patience=10.0,
                     origin=(0.5, 0.5), destination=(8.0, 8.0),
                     trip_distance=10.6, reward=45.0, reward_discounted=38.0),
            2: Rider(id=2, arrival_time=0.0, patience=10.0,
                     origin=(0.3, 0.7), destination=(7.5, 8.5),
                     trip_distance=10.4, reward=44.0, reward_discounted=37.0),
            3: Rider(id=3, arrival_time=0.0, patience=8.0,
                     origin=(0.8, 0.3), destination=(8.5, 7.5),
                     trip_distance=10.3, reward=43.0, reward_discounted=36.5),
            4: Rider(id=4, arrival_time=0.0, patience=12.0,
                     origin=(0.2, 0.9), destination=(7.0, 9.0),
                     trip_distance=10.7, reward=46.0, reward_discounted=39.0),
            # Group 2: different area
            5: Rider(id=5, arrival_time=0.0, patience=10.0,
                     origin=(-3.0, -3.0), destination=(-8.0, -8.0),
                     trip_distance=7.07, reward=40.0, reward_discounted=34.0),
            6: Rider(id=6, arrival_time=0.0, patience=10.0,
                     origin=(-2.5, -3.5), destination=(-7.5, -8.5),
                     trip_distance=7.07, reward=41.0, reward_discounted=34.8),
            7: Rider(id=7, arrival_time=0.0, patience=15.0,
                     origin=(-3.5, -2.5), destination=(-8.5, -7.5),
                     trip_distance=7.07, reward=42.0, reward_discounted=35.7),
            8: Rider(id=8, arrival_time=0.0, patience=15.0,
                     origin=(-2.8, -3.2), destination=(-7.8, -8.2),
                     trip_distance=7.07, reward=39.0, reward_discounted=33.0),
        }

        num_drivers = 5
        rider_ids = sorted(riders.keys())
        driver_ids = list(range(101, 101 + num_drivers))

        # Cluster into 2 groups
        cluster_result = cluster_riders(
            riders=riders,
            num_clusters=2,
            num_drivers=num_drivers,
        )
        assert cluster_result.num_clusters == 2
        assert sum(cluster_result.vehicles_per_cluster) == num_drivers

        # Driver locations (some near each group)
        driver_locs = [
            (0.1, 0.1),    # Near group 1
            (0.4, 0.6),    # Near group 1
            (-2.0, -2.0),  # Near group 2
            (-3.0, -3.5),  # Near group 2
            (0.0, 0.0),    # Central
        ]

        distances = _make_distances(rider_ids, driver_ids, riders, driver_locs)

        speed_dist = SpeedDistribution(
            speed_levels=[5.0, 3.0, 1.0],
            cdf_values=[1.0, 0.8, 0.2],
        )

        model = RideHailingModel()
        model.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster_result,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )

        assert model.solve() is True

        # Extract assignments
        assignments = model.extract_solution()
        assert len(assignments) == num_drivers  # All drivers matched (Beta sums to M)

        # Verify no duplicates
        assigned_riders = [a.rider_id for a in assignments]
        assigned_drivers = [a.driver_id for a in assignments]
        assert len(set(assigned_riders)) == len(assigned_riders)
        assert len(set(assigned_drivers)) == len(assigned_drivers)

        # Extract hailing info for Stage 2
        info = model.extract_hailing_info()
        assert len(info.sol_hailing) == num_drivers
        assert len(info.r_bar) == num_drivers

        # Matched + unmatched in each cluster should cover all riders
        all_matched = []
        all_unmatched = []
        for k in range(cluster_result.num_clusters):
            all_matched.extend(info.matched_riders[k])
            all_unmatched.extend(info.unmatched_riders[k])
        assert set(all_matched) | set(all_unmatched) == set(rider_ids)
        assert set(all_matched) & set(all_unmatched) == set()  # No overlap

        # Stats
        stats = model.get_solve_stats()
        assert stats["solve_time"] >= 0.0
        assert stats["obj_val"] > 0.0
        assert stats["status"] == 2  # GRB.OPTIMAL
