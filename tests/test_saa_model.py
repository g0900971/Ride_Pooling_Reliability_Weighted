"""Tests for the SAA (Sample Average Approximation) benchmark dispatch model.

Covers:
    - compute_phi_saa helper (deterministic seed, convergence to CDF phi)
    - SAADispatchModel build / solve / extract lifecycle
    - S=1 scenario: valid deterministic solution
    - S=1000: phi_saa converges to CDF-based phi
    - Assignment validity (no double-assignment of riders or drivers)
    - get_solve_stats keys
    - Small instance (5 riders, 3 drivers)
    - Edge cases (distance=0, patience=0, all infeasible)
    - Integration test with clustering
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.data_types import (
    Assignment,
    ClusterResult,
    Rider,
    ServiceType,
)
from src.models.saa_model import SAADispatchModel, compute_phi_saa
from src.models.hailing_model import compute_phi_dict
from src.speed_distribution import SpeedDistribution


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def speed_dist() -> SpeedDistribution:
    """Simple 3-level speed distribution for predictable phi values.

    Speeds (min/km, descending): [5, 3, 1]
    CDF (P(V <= v)):             [1.0, 0.8, 0.2]
    PMF:                         [0.2, 0.6, 0.2]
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
# Tests for compute_phi_saa
# ===========================================================================

class TestComputePhiSaa:
    """Unit tests for the SAA phi computation helper."""

    def test_phi_saa_in_valid_range(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """All phi_saa values must be in [0, 1]."""
        riders = {
            1: Rider(
                id=1, arrival_time=0.0, patience=10.0,
                origin=(0.0, 0.0), destination=(5.0, 5.0),
                trip_distance=7.07, reward=40.0, reward_discounted=34.0,
            ),
        }
        distances = {(1, 101): 2.0}
        rng = np.random.default_rng(42)

        phi_saa = compute_phi_saa(
            rider_ids=[1],
            driver_ids=[101],
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
            num_scenarios=100,
            rng=rng,
        )

        assert 0.0 <= phi_saa[(1, 101)] <= 1.0

    def test_phi_saa_one_for_zero_distance(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Co-located rider and driver should always give phi_saa = 1.0."""
        riders = {
            1: Rider(
                id=1, arrival_time=0.0, patience=1.0,
                origin=(0.0, 0.0), destination=(5.0, 5.0),
                trip_distance=7.07, reward=40.0, reward_discounted=34.0,
            ),
        }
        distances = {(1, 101): 0.0}
        rng = np.random.default_rng(42)

        phi_saa = compute_phi_saa(
            rider_ids=[1],
            driver_ids=[101],
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
            num_scenarios=50,
            rng=rng,
        )

        assert phi_saa[(1, 101)] == pytest.approx(1.0)

    def test_phi_saa_zero_for_zero_patience(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Zero remaining patience with positive distance -> phi_saa = 0.0."""
        riders = {
            1: Rider(
                id=1, arrival_time=0.0, patience=0.0,
                origin=(0.0, 0.0), destination=(5.0, 5.0),
                trip_distance=7.07, reward=40.0, reward_discounted=34.0,
            ),
        }
        distances = {(1, 101): 2.0}
        rng = np.random.default_rng(42)

        phi_saa = compute_phi_saa(
            rider_ids=[1],
            driver_ids=[101],
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
            num_scenarios=50,
            rng=rng,
        )

        assert phi_saa[(1, 101)] == pytest.approx(0.0)

    def test_phi_saa_zero_when_infeasible(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """When even fastest speed cannot meet patience, phi_saa must be 0."""
        # Fastest speed = 1 min/km, distance=5 km -> travel_time = 5 min
        # patience = 0.5 min -> always infeasible
        riders = {
            1: Rider(
                id=1, arrival_time=0.0, patience=0.5,
                origin=(0.0, 0.0), destination=(5.0, 5.0),
                trip_distance=7.07, reward=40.0, reward_discounted=34.0,
            ),
        }
        distances = {(1, 101): 5.0}
        rng = np.random.default_rng(42)

        phi_saa = compute_phi_saa(
            rider_ids=[1],
            driver_ids=[101],
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
            num_scenarios=100,
            rng=rng,
        )

        assert phi_saa[(1, 101)] == pytest.approx(0.0)

    def test_phi_saa_one_when_always_feasible(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """When slowest speed meets patience, phi_saa must be 1.0."""
        # Slowest speed = 5 min/km, distance=1 km -> travel_time = 5 min
        # patience = 50 min -> always feasible
        riders = {
            1: Rider(
                id=1, arrival_time=0.0, patience=50.0,
                origin=(0.0, 0.0), destination=(5.0, 5.0),
                trip_distance=7.07, reward=40.0, reward_discounted=34.0,
            ),
        }
        distances = {(1, 101): 1.0}
        rng = np.random.default_rng(42)

        phi_saa = compute_phi_saa(
            rider_ids=[1],
            driver_ids=[101],
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
            num_scenarios=100,
            rng=rng,
        )

        assert phi_saa[(1, 101)] == pytest.approx(1.0)

    def test_phi_saa_reproducible_with_same_seed(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Same seed should produce identical phi_saa values."""
        riders = {
            1: Rider(
                id=1, arrival_time=0.0, patience=6.0,
                origin=(0.0, 0.0), destination=(5.0, 5.0),
                trip_distance=7.07, reward=40.0, reward_discounted=34.0,
            ),
        }
        distances = {(1, 101): 1.5}

        rng1 = np.random.default_rng(123)
        phi1 = compute_phi_saa(
            rider_ids=[1], driver_ids=[101], distances_rd=distances,
            riders=riders, speed_dist=speed_dist, match_time=0.0,
            num_scenarios=50, rng=rng1,
        )

        rng2 = np.random.default_rng(123)
        phi2 = compute_phi_saa(
            rider_ids=[1], driver_ids=[101], distances_rd=distances,
            riders=riders, speed_dist=speed_dist, match_time=0.0,
            num_scenarios=50, rng=rng2,
        )

        assert phi1[(1, 101)] == pytest.approx(phi2[(1, 101)])

    def test_phi_saa_converges_to_cdf_phi(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """With S=5000, phi_saa should approximate CDF-based phi closely."""
        riders = {
            1: Rider(
                id=1, arrival_time=0.0, patience=6.0,
                origin=(0.0, 0.0), destination=(5.0, 5.0),
                trip_distance=7.07, reward=40.0, reward_discounted=34.0,
            ),
        }
        distances = {(1, 101): 1.5, (1, 102): 0.8}
        rng = np.random.default_rng(42)

        phi_saa = compute_phi_saa(
            rider_ids=[1], driver_ids=[101, 102], distances_rd=distances,
            riders=riders, speed_dist=speed_dist, match_time=0.0,
            num_scenarios=5000, rng=rng,
        )

        phi_cdf = compute_phi_dict(
            rider_ids=[1], driver_ids=[101, 102], distances_rd=distances,
            riders=riders, speed_dist=speed_dist, match_time=0.0,
        )

        # With 5000 scenarios, should be within 0.05 of true CDF phi
        for key in phi_cdf:
            assert phi_saa[key] == pytest.approx(phi_cdf[key], abs=0.05), (
                f"phi_saa{key}={phi_saa[key]:.4f} not close to "
                f"phi_cdf{key}={phi_cdf[key]:.4f}"
            )

    def test_phi_saa_with_remaining_patience(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Verify that match_time reduces effective patience correctly."""
        riders = {
            1: Rider(
                id=1, arrival_time=1.0, patience=6.0,
                origin=(0.0, 0.0), destination=(5.0, 5.0),
                trip_distance=7.07, reward=40.0, reward_discounted=34.0,
            ),
        }
        # remaining_patience = 6.0 - (3.0 - 1.0) = 4.0
        # distance=2.0, v in {5, 3, 1}
        # travel_time: v=5 -> 10 > 4 (no), v=3 -> 6 > 4 (no), v=1 -> 2 <= 4 (yes)
        # P(v=1) = 0.2 -> phi_cdf = 0.2
        distances = {(1, 101): 2.0}
        rng = np.random.default_rng(42)

        phi_saa = compute_phi_saa(
            rider_ids=[1], driver_ids=[101], distances_rd=distances,
            riders=riders, speed_dist=speed_dist, match_time=3.0,
            num_scenarios=5000, rng=rng,
        )

        # Should be close to 0.2
        assert phi_saa[(1, 101)] == pytest.approx(0.2, abs=0.05)


# ===========================================================================
# Tests for SAADispatchModel construction
# ===========================================================================

class TestSAADispatchModelInit:
    """Tests for SAADispatchModel initialization."""

    def test_init_stores_num_scenarios(self) -> None:
        """Constructor should store the num_scenarios parameter."""
        model = SAADispatchModel(num_scenarios=100)
        assert model.num_scenarios == 100

    def test_init_default_scenarios(self) -> None:
        """Default num_scenarios should be 50."""
        model = SAADispatchModel()
        assert model.num_scenarios == 50

    def test_init_rejects_zero_scenarios(self) -> None:
        """num_scenarios=0 should raise ValueError."""
        with pytest.raises(ValueError, match="num_scenarios"):
            SAADispatchModel(num_scenarios=0)

    def test_init_rejects_negative_scenarios(self) -> None:
        """Negative num_scenarios should raise ValueError."""
        with pytest.raises(ValueError, match="num_scenarios"):
            SAADispatchModel(num_scenarios=-5)


# ===========================================================================
# Tests for SAADispatchModel build
# ===========================================================================

class TestSAADispatchModelBuild:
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
        rng = np.random.default_rng(42)

        model = SAADispatchModel(num_scenarios=10)
        model.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster,
            distances_rd=distances,
            riders=five_riders,
            speed_dist=speed_dist,
            match_time=0.0,
            rng=rng,
        )

        assert model._is_built is True
        assert model._model is not None

    def test_build_rejects_empty_riders(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """build() should raise ValueError on empty rider list."""
        model = SAADispatchModel(num_scenarios=10)
        rng = np.random.default_rng(42)
        with pytest.raises(ValueError, match="non-empty"):
            model.build(
                rider_ids=[],
                driver_ids=[101],
                cluster_result=_make_single_cluster([], 1),
                distances_rd={},
                riders={},
                speed_dist=speed_dist,
                match_time=0.0,
                rng=rng,
            )

    def test_build_rejects_empty_drivers(
        self,
        speed_dist: SpeedDistribution,
        five_riders: dict[int, Rider],
    ) -> None:
        """build() should raise ValueError on empty driver list."""
        model = SAADispatchModel(num_scenarios=10)
        rng = np.random.default_rng(42)
        with pytest.raises(ValueError, match="non-empty"):
            model.build(
                rider_ids=[1],
                driver_ids=[],
                cluster_result=_make_single_cluster([1], 0),
                distances_rd={},
                riders=five_riders,
                speed_dist=speed_dist,
                match_time=0.0,
                rng=rng,
            )


# ===========================================================================
# Tests for SAADispatchModel solve and extract
# ===========================================================================

class TestSAADispatchModelSolve:
    """Tests for solve() and extract_solution()."""

    def test_solve_before_build_raises(self) -> None:
        """solve() should raise RuntimeError if build() was not called."""
        model = SAADispatchModel(num_scenarios=10)
        with pytest.raises(RuntimeError, match="build"):
            model.solve()

    def test_single_rider_driver_s1(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """S=1 scenario: single rider + driver with ample patience -> matched."""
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
        rng = np.random.default_rng(42)

        model = SAADispatchModel(num_scenarios=1)
        model.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
            rng=rng,
        )

        assert model.solve() is True

        assignments = model.extract_solution()
        assert len(assignments) == 1
        assert assignments[0].rider_id == 1
        assert assignments[0].driver_id == 101
        assert assignments[0].service_type == ServiceType.HAILING

    def test_single_scenario_valid_solution(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """S=1: verify the solution is valid even with a single scenario."""
        riders = {
            i: Rider(
                id=i, arrival_time=0.0, patience=20.0,
                origin=(float(i), 0.0), destination=(10.0, 10.0),
                trip_distance=14.14, reward=30.0 + i, reward_discounted=25.0,
            )
            for i in range(1, 4)
        }
        rider_ids = [1, 2, 3]
        driver_ids = [101, 102]
        distances = {
            (i, j): 0.5  # Short distance
            for i in rider_ids
            for j in driver_ids
        }
        cluster = _make_single_cluster(rider_ids, num_drivers=2)
        rng = np.random.default_rng(42)

        model = SAADispatchModel(num_scenarios=1)
        model.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
            rng=rng,
        )

        assert model.solve() is True
        assignments = model.extract_solution()
        assert len(assignments) == 2  # Beta = [2]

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
        rng = np.random.default_rng(42)

        model = SAADispatchModel(num_scenarios=50)
        model.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster,
            distances_rd=distances,
            riders=five_riders,
            speed_dist=speed_dist,
            match_time=0.0,
            rng=rng,
        )

        assert model.solve() is True

        assignments = model.extract_solution()
        assert len(assignments) == 3  # Beta = [2, 1]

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
        rng = np.random.default_rng(42)

        model = SAADispatchModel(num_scenarios=50)
        model.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster,
            distances_rd=distances,
            riders=five_riders,
            speed_dist=speed_dist,
            match_time=0.0,
            rng=rng,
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
        rng = np.random.default_rng(42)

        model = SAADispatchModel(num_scenarios=50)
        model.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster,
            distances_rd=distances,
            riders=five_riders,
            speed_dist=speed_dist,
            match_time=0.0,
            rng=rng,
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
        rng = np.random.default_rng(42)

        model = SAADispatchModel(num_scenarios=50)
        model.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster,
            distances_rd=distances,
            riders=five_riders,
            speed_dist=speed_dist,
            match_time=0.0,
            rng=rng,
        )
        model.solve()
        assignments = model.extract_solution()

        cluster_counts = {0: 0, 1: 0}
        for assignment in assignments:
            cluster_counts[assignment.cluster_id] += 1

        assert cluster_counts[0] == 2, (
            f"Cluster 0: expected 2, got {cluster_counts[0]}"
        )
        assert cluster_counts[1] == 1, (
            f"Cluster 1: expected 1, got {cluster_counts[1]}"
        )

    def test_all_infeasible_no_assignments(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """When all phi_saa=0, no rider should be assigned (Beta=0)."""
        rider = Rider(
            id=1, arrival_time=0.0, patience=0.1,
            origin=(0.0, 0.0), destination=(5.0, 5.0),
            trip_distance=7.07, reward=50.0, reward_discounted=42.5,
        )
        riders = {1: rider}
        distances = {(1, 101): 5.0}  # Far away, tiny patience
        cluster = ClusterResult(
            num_clusters=1,
            cluster_labels=np.zeros(1, dtype=np.intp),
            cluster_members=[[1]],
            vehicles_per_cluster=[0],  # Beta=0
            indicator_matrix={(1, 0): 1},
        )
        rng = np.random.default_rng(42)

        model = SAADispatchModel(num_scenarios=50)
        model.build(
            rider_ids=[1],
            driver_ids=[101],
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
            rng=rng,
        )

        assert model.solve() is True
        assignments = model.extract_solution()
        assert len(assignments) == 0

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
        rng = np.random.default_rng(42)

        model = SAADispatchModel(num_scenarios=50)
        model.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster,
            distances_rd=distances,
            riders=five_riders,
            speed_dist=speed_dist,
            match_time=0.0,
            rng=rng,
        )
        model.solve()

        assert model.objective_value > 0.0


# ===========================================================================
# Tests for phi_saa convergence to CDF phi
# ===========================================================================

class TestPhiSaaConvergence:
    """Test that SAA phi converges to exact CDF phi as S -> infinity."""

    def test_large_s_close_to_cdf(self, speed_dist: SpeedDistribution) -> None:
        """With S=5000, SAA objective coefficients approximate CDF-based."""
        riders = {
            1: Rider(
                id=1, arrival_time=0.0, patience=8.0,
                origin=(0.0, 0.0), destination=(5.0, 5.0),
                trip_distance=7.07, reward=40.0, reward_discounted=34.0,
            ),
            2: Rider(
                id=2, arrival_time=0.0, patience=4.0,
                origin=(1.0, 1.0), destination=(6.0, 6.0),
                trip_distance=7.07, reward=35.0, reward_discounted=29.75,
            ),
        }
        rider_ids = [1, 2]
        driver_ids = [101, 102]
        distances = {
            (1, 101): 1.0, (1, 102): 2.5,
            (2, 101): 0.8, (2, 102): 1.2,
        }
        rng = np.random.default_rng(42)

        phi_saa = compute_phi_saa(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
            num_scenarios=5000,
            rng=rng,
        )

        phi_cdf = compute_phi_dict(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )

        for key in phi_cdf:
            assert phi_saa[key] == pytest.approx(phi_cdf[key], abs=0.05), (
                f"phi_saa[{key}]={phi_saa[key]:.4f} diverges from "
                f"phi_cdf[{key}]={phi_cdf[key]:.4f}"
            )


# ===========================================================================
# Tests for get_solve_stats
# ===========================================================================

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
        rng = np.random.default_rng(42)

        model = SAADispatchModel(num_scenarios=10)
        model.build(
            rider_ids=[1],
            driver_ids=[101],
            cluster_result=cluster,
            distances_rd={(1, 101): 1.0},
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
            rng=rng,
        )
        model.solve()

        stats = model.get_solve_stats()
        expected_keys = {
            "solve_time", "mip_gap", "status", "obj_val",
            "num_vars", "num_constrs", "sol_count", "num_scenarios",
        }
        assert set(stats.keys()) == expected_keys

    def test_stats_num_scenarios_matches(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """num_scenarios in stats should match the constructor parameter."""
        rider = Rider(
            id=1, arrival_time=0.0, patience=20.0,
            origin=(0.0, 0.0), destination=(5.0, 5.0),
            trip_distance=7.07, reward=50.0, reward_discounted=42.5,
        )
        riders = {1: rider}
        cluster = _make_single_cluster([1], 1)
        rng = np.random.default_rng(42)

        model = SAADispatchModel(num_scenarios=77)
        model.build(
            rider_ids=[1],
            driver_ids=[101],
            cluster_result=cluster,
            distances_rd={(1, 101): 1.0},
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
            rng=rng,
        )
        model.solve()

        stats = model.get_solve_stats()
        assert stats["num_scenarios"] == 77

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
        rng = np.random.default_rng(42)

        model = SAADispatchModel(num_scenarios=10)
        model.build(
            rider_ids=[1],
            driver_ids=[101],
            cluster_result=cluster,
            distances_rd={(1, 101): 1.0},
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
            rng=rng,
        )
        model.solve()

        stats = model.get_solve_stats()
        assert stats["solve_time"] >= 0.0
        assert stats["sol_count"] >= 1

    def test_stats_before_build_raises(self) -> None:
        """get_solve_stats() should raise if model is not built."""
        model = SAADispatchModel(num_scenarios=10)
        with pytest.raises(RuntimeError):
            model.get_solve_stats()


# ===========================================================================
# Edge case tests
# ===========================================================================

class TestEdgeCases:
    """Edge case tests."""

    def test_co_located_rider_driver(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Distance=0 should give phi_saa=1.0 and assignment."""
        rider = Rider(
            id=1, arrival_time=0.0, patience=1.0,
            origin=(1.0, 1.0), destination=(5.0, 5.0),
            trip_distance=5.66, reward=40.0, reward_discounted=34.0,
        )
        riders = {1: rider}
        distances = {(1, 101): 0.0}
        cluster = _make_single_cluster([1], 1)
        rng = np.random.default_rng(42)

        model = SAADispatchModel(num_scenarios=10)
        model.build(
            rider_ids=[1],
            driver_ids=[101],
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
            rng=rng,
        )
        model.solve()

        assignments = model.extract_solution()
        assert len(assignments) == 1
        assert assignments[0].pickup_distance == pytest.approx(0.0)
        assert assignments[0].pickup_time == pytest.approx(0.0)
        assert assignments[0].on_time is True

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
        distances = {(1, 101): 1.0}
        cluster = ClusterResult(
            num_clusters=1,
            cluster_labels=np.zeros(1, dtype=np.intp),
            cluster_members=[[1]],
            vehicles_per_cluster=[0],  # Beta=0
            indicator_matrix={(1, 0): 1},
        )
        rng = np.random.default_rng(42)

        model = SAADispatchModel(num_scenarios=50)
        model.build(
            rider_ids=[1],
            driver_ids=[101],
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=2.0,
            rng=rng,
        )
        model.solve()

        assignments = model.extract_solution()
        assert len(assignments) == 0

    def test_phi_saa_values_returns_copy(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """phi_saa_values should return a copy, not the internal dict."""
        rider = Rider(
            id=1, arrival_time=0.0, patience=20.0,
            origin=(0.0, 0.0), destination=(5.0, 5.0),
            trip_distance=7.07, reward=50.0, reward_discounted=42.5,
        )
        riders = {1: rider}
        distances = {(1, 101): 1.0}
        cluster = _make_single_cluster([1], 1)
        rng = np.random.default_rng(42)

        model = SAADispatchModel(num_scenarios=10)
        model.build(
            rider_ids=[1],
            driver_ids=[101],
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
            rng=rng,
        )

        phi1 = model.phi_saa_values
        phi2 = model.phi_saa_values
        assert phi1 is not phi2
        assert phi1 == phi2

    def test_objective_matches_phi_saa_manual(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Verify objective = sum(r_i * phi_saa_ij * x_ij) for matched pairs."""
        riders = {
            1: Rider(
                id=1, arrival_time=0.0, patience=50.0,
                origin=(0.0, 0.0), destination=(5.0, 5.0),
                trip_distance=7.07, reward=50.0, reward_discounted=42.5,
            ),
            2: Rider(
                id=2, arrival_time=0.0, patience=50.0,
                origin=(1.0, 0.0), destination=(6.0, 5.0),
                trip_distance=7.07, reward=60.0, reward_discounted=51.0,
            ),
        }
        rider_ids = [1, 2]
        driver_ids = [101]
        distances = {(1, 101): 0.5, (2, 101): 0.5}
        cluster = _make_single_cluster(rider_ids, num_drivers=1)
        rng = np.random.default_rng(42)

        model = SAADispatchModel(num_scenarios=100)
        model.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
            rng=rng,
        )
        model.solve()

        assignments = model.extract_solution()
        assert len(assignments) == 1

        phi_vals = model.phi_saa_values
        matched_r = assignments[0].rider_id
        matched_d = assignments[0].driver_id
        expected_obj = riders[matched_r].reward * phi_vals[(matched_r, matched_d)]
        assert model.objective_value == pytest.approx(expected_obj, rel=1e-6)


# ===========================================================================
# Integration test
# ===========================================================================

class TestIntegration:
    """Integration test with realistic data flow."""

    def test_full_lifecycle_with_clustering(self) -> None:
        """End-to-end: build riders -> cluster -> build SAA model -> solve -> extract."""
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

        rng = np.random.default_rng(42)

        model = SAADispatchModel(num_scenarios=100)
        model.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster_result,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
            rng=rng,
        )

        assert model.solve() is True

        # Extract assignments
        assignments = model.extract_solution()
        assert len(assignments) == num_drivers

        # Verify no duplicates
        assigned_riders = [a.rider_id for a in assignments]
        assigned_drivers = [a.driver_id for a in assignments]
        assert len(set(assigned_riders)) == len(assigned_riders)
        assert len(set(assigned_drivers)) == len(assigned_drivers)

        # Stats
        stats = model.get_solve_stats()
        assert stats["solve_time"] >= 0.0
        assert stats["obj_val"] > 0.0
        assert stats["status"] == 2  # GRB.OPTIMAL
        assert stats["num_scenarios"] == 100

    def test_saa_vs_hailing_same_structure(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """SAA and hailing models should have the same variable count."""
        from src.models.hailing_model import RideHailingModel

        riders = {
            i: Rider(
                id=i, arrival_time=0.0, patience=20.0,
                origin=(float(i), 0.0), destination=(10.0, 10.0),
                trip_distance=14.14, reward=30.0 + i, reward_discounted=25.0,
            )
            for i in range(1, 6)
        }
        rider_ids = list(riders.keys())
        driver_ids = [101, 102, 103]
        distances = {
            (i, j): 0.5
            for i in rider_ids
            for j in driver_ids
        }
        cluster = _make_single_cluster(rider_ids, num_drivers=3)
        rng = np.random.default_rng(42)

        # Build SAA model
        saa = SAADispatchModel(num_scenarios=50)
        saa.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
            rng=rng,
        )

        # Build hailing model
        hailing = RideHailingModel()
        hailing.build(
            rider_ids=rider_ids,
            driver_ids=driver_ids,
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )

        # Same number of x variables (same simplified formulation)
        saa_stats = saa.get_solve_stats()
        hailing_stats = hailing.get_solve_stats()
        assert saa_stats["num_vars"] == hailing_stats["num_vars"]
        assert saa_stats["num_constrs"] == hailing_stats["num_constrs"]
