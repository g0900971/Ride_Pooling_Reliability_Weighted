"""Tests for the Chance-Constrained Benchmark dispatch model.

Covers:
    - Constructor validation (alpha range)
    - Alpha=0 (no filtering, all pairs eligible)
    - Alpha=1 (only guaranteed pairs, most filtered out)
    - Alpha=0.5 (moderate filtering)
    - Objective is unweighted (r_i, not r_i * phi_ij)
    - Comparison with RideHailingModel (different objective)
    - Assignment validity (no double-assignment)
    - Cluster quota respected
    - Edge cases (all filtered, co-located)
    - extract_hailing_info structure
    - get_solve_stats keys
    - Integration test with realistic data flow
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
from src.models.chance_constrained import ChanceConstrainedModel
from src.models.hailing_model import RideHailingModel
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
# Constructor tests
# ===========================================================================

class TestConstructor:
    """Tests for ChanceConstrainedModel constructor."""

    def test_default_alpha(self) -> None:
        """Default alpha should be 0.80."""
        model = ChanceConstrainedModel()
        assert model.alpha == 0.80

    def test_custom_alpha(self) -> None:
        """Should accept custom alpha values."""
        model = ChanceConstrainedModel(alpha=0.5)
        assert model.alpha == 0.5

    def test_alpha_zero(self) -> None:
        """Alpha=0 should be valid (no filtering)."""
        model = ChanceConstrainedModel(alpha=0.0)
        assert model.alpha == 0.0

    def test_alpha_one(self) -> None:
        """Alpha=1 should be valid (only guaranteed pairs)."""
        model = ChanceConstrainedModel(alpha=1.0)
        assert model.alpha == 1.0

    def test_alpha_negative_raises(self) -> None:
        """Alpha < 0 should raise ValueError."""
        with pytest.raises(ValueError, match="alpha"):
            ChanceConstrainedModel(alpha=-0.1)

    def test_alpha_above_one_raises(self) -> None:
        """Alpha > 1 should raise ValueError."""
        with pytest.raises(ValueError, match="alpha"):
            ChanceConstrainedModel(alpha=1.1)


# ===========================================================================
# Build tests
# ===========================================================================

class TestBuild:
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

        model = ChanceConstrainedModel(alpha=0.5)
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
        model = ChanceConstrainedModel(alpha=0.5)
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
        model = ChanceConstrainedModel(alpha=0.5)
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


# ===========================================================================
# Alpha=0 tests (no filtering)
# ===========================================================================

class TestAlphaZero:
    """Alpha=0 means no filtering -- all pairs with phi >= 0 are eligible."""

    def test_alpha_zero_no_filtering(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """With alpha=0, even zero-phi pairs are kept (phi >= 0 always)."""
        # Short patience -> some phi values are 0, but alpha=0 doesn't filter
        rider = Rider(
            id=1, arrival_time=0.0, patience=20.0,
            origin=(0.0, 0.0), destination=(5.0, 5.0),
            trip_distance=7.07, reward=50.0, reward_discounted=42.5,
        )
        riders = {1: rider}
        distances = {(1, 101): 1.0}
        cluster = _make_single_cluster([1], 1)

        model = ChanceConstrainedModel(alpha=0.0)
        model.build(
            rider_ids=[1],
            driver_ids=[101],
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

    def test_alpha_zero_allows_low_phi_pairs(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Alpha=0 should allow pairs that would be filtered at higher alpha."""
        # Rider with tight patience -> phi will be 0.2 (only fastest speed feasible)
        rider = Rider(
            id=1, arrival_time=0.0, patience=2.5,
            origin=(0.0, 0.0), destination=(5.0, 5.0),
            trip_distance=7.07, reward=50.0, reward_discounted=42.5,
        )
        riders = {1: rider}
        # d=2.0: d*5=10>2.5, d*3=6>2.5, d*1=2<=2.5 -> phi=0.2
        distances = {(1, 101): 2.0}
        cluster = _make_single_cluster([1], 1)

        model = ChanceConstrainedModel(alpha=0.0)
        model.build(
            rider_ids=[1],
            driver_ids=[101],
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        assert model.solve() is True

        assignments = model.extract_solution()
        assert len(assignments) == 1  # phi=0.2 >= 0 -> kept


# ===========================================================================
# Alpha=1 tests (only guaranteed pairs)
# ===========================================================================

class TestAlphaOne:
    """Alpha=1 means only pairs with phi=1.0 are eligible."""

    def test_alpha_one_filters_most_pairs(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """With alpha=1.0, only phi=1.0 pairs survive the filter.

        For phi=1.0, we need d*5 <= patience (slowest speed feasible).
        """
        # Rider with patience=5 at d=1.0: d*5=5 <= 5 -> phi=1.0 (survives)
        rider_ok = Rider(
            id=1, arrival_time=0.0, patience=5.0,
            origin=(0.0, 0.0), destination=(5.0, 5.0),
            trip_distance=7.07, reward=50.0, reward_discounted=42.5,
        )
        # Rider with patience=4 at d=1.0: d*5=5 > 4 -> phi=0.8 (filtered)
        rider_bad = Rider(
            id=2, arrival_time=0.0, patience=4.0,
            origin=(1.0, 0.0), destination=(6.0, 5.0),
            trip_distance=7.07, reward=60.0, reward_discounted=51.0,
        )
        riders = {1: rider_ok, 2: rider_bad}
        rider_ids = [1, 2]
        driver_ids = [101]
        distances = {(1, 101): 1.0, (2, 101): 1.0}
        cluster = _make_single_cluster(rider_ids, num_drivers=1)

        model = ChanceConstrainedModel(alpha=1.0)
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
        # Even though rider 2 has higher reward, only rider 1 has phi=1.0
        assert assignments[0].rider_id == 1

    def test_alpha_one_co_located_always_passes(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Distance=0 gives phi=1.0, which always passes alpha=1.0."""
        rider = Rider(
            id=1, arrival_time=0.0, patience=1.0,
            origin=(1.0, 1.0), destination=(5.0, 5.0),
            trip_distance=5.66, reward=40.0, reward_discounted=34.0,
        )
        riders = {1: rider}
        distances = {(1, 101): 0.0}
        cluster = _make_single_cluster([1], 1)

        model = ChanceConstrainedModel(alpha=1.0)
        model.build(
            rider_ids=[1],
            driver_ids=[101],
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        assert model.solve() is True

        assignments = model.extract_solution()
        assert len(assignments) == 1


# ===========================================================================
# Alpha=0.5 tests (moderate filtering)
# ===========================================================================

class TestAlphaHalf:
    """Alpha=0.5 filters out pairs with phi < 0.5."""

    def test_alpha_half_keeps_high_phi(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Pairs with phi=0.8 or 1.0 should survive alpha=0.5."""
        # patience=20, d=1.0 -> phi=1.0
        rider = Rider(
            id=1, arrival_time=0.0, patience=20.0,
            origin=(0.0, 0.0), destination=(5.0, 5.0),
            trip_distance=7.07, reward=50.0, reward_discounted=42.5,
        )
        riders = {1: rider}
        distances = {(1, 101): 1.0}
        cluster = _make_single_cluster([1], 1)

        model = ChanceConstrainedModel(alpha=0.5)
        model.build(
            rider_ids=[1],
            driver_ids=[101],
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        assert model.solve() is True

        assignments = model.extract_solution()
        assert len(assignments) == 1

    def test_alpha_half_filters_low_phi(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Pair with phi=0.2 should be filtered by alpha=0.5.

        If this is the only pair and Beta=0, the solution should have
        no assignments.
        """
        rider = Rider(
            id=1, arrival_time=0.0, patience=2.5,
            origin=(0.0, 0.0), destination=(5.0, 5.0),
            trip_distance=7.07, reward=50.0, reward_discounted=42.5,
        )
        riders = {1: rider}
        # d=2.0: d*5=10>2.5, d*3=6>2.5, d*1=2<=2.5 -> phi=0.2 < 0.5
        distances = {(1, 101): 2.0}
        cluster = ClusterResult(
            num_clusters=1,
            cluster_labels=np.zeros(1, dtype=np.intp),
            cluster_members=[[1]],
            vehicles_per_cluster=[0],  # Beta=0
            indicator_matrix={(1, 0): 1},
        )

        model = ChanceConstrainedModel(alpha=0.5)
        model.build(
            rider_ids=[1],
            driver_ids=[101],
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        assert model.solve() is True

        assignments = model.extract_solution()
        assert len(assignments) == 0

    def test_alpha_half_selects_higher_reward_among_feasible(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Among pairs passing the alpha threshold, prefer higher reward."""
        # Rider 1: phi=1.0, reward=50
        rider_1 = Rider(
            id=1, arrival_time=0.0, patience=20.0,
            origin=(0.0, 0.0), destination=(5.0, 5.0),
            trip_distance=7.07, reward=50.0, reward_discounted=42.5,
        )
        # Rider 2: phi=1.0, reward=60
        rider_2 = Rider(
            id=2, arrival_time=0.0, patience=20.0,
            origin=(1.0, 0.0), destination=(6.0, 5.0),
            trip_distance=7.07, reward=60.0, reward_discounted=51.0,
        )
        riders = {1: rider_1, 2: rider_2}
        rider_ids = [1, 2]
        driver_ids = [101]
        distances = {(1, 101): 0.5, (2, 101): 0.5}
        cluster = _make_single_cluster(rider_ids, num_drivers=1)

        model = ChanceConstrainedModel(alpha=0.5)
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
        # Unweighted objective: pick higher reward -> rider 2
        assert assignments[0].rider_id == 2


# ===========================================================================
# Objective comparison: CC vs Hailing
# ===========================================================================

class TestObjectiveDifference:
    """Verify that the CC model uses unweighted revenue (r_i, not r_i*phi_ij)."""

    def test_objective_is_unweighted(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """CC objective should equal sum of r_i for matched riders."""
        riders = {
            1: Rider(
                id=1, arrival_time=0.0, patience=20.0,
                origin=(0.0, 0.0), destination=(5.0, 5.0),
                trip_distance=7.07, reward=50.0, reward_discounted=42.5,
            ),
        }
        distances = {(1, 101): 0.5}
        cluster = _make_single_cluster([1], 1)

        model = ChanceConstrainedModel(alpha=0.0)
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

        # phi = 1.0 (d=0.5, patience=20, d*5=2.5 <= 20)
        # CC objective = r_1 = 50.0 (NOT 50 * 1.0 = 50 -- same here but conceptually different)
        assert model.objective_value == pytest.approx(50.0)

    def test_cc_differs_from_hailing_when_phi_varies(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """When phi < 1, CC and Hailing objectives differ.

        CC: max sum r_i * x_ij
        Hailing: max sum r_i * phi_ij * x_ij

        With one rider, one driver, phi=0.8:
        - CC objective = r = 50
        - Hailing objective = r * phi = 50 * 0.8 = 40
        """
        rider = Rider(
            id=1, arrival_time=0.0, patience=4.0,
            origin=(0.0, 0.0), destination=(5.0, 5.0),
            trip_distance=7.07, reward=50.0, reward_discounted=42.5,
        )
        riders = {1: rider}
        # d=1.0: d*5=5>4, d*3=3<=4 -> phi=0.8
        distances = {(1, 101): 1.0}
        cluster = _make_single_cluster([1], 1)

        # CC model (alpha low enough to keep this pair)
        cc_model = ChanceConstrainedModel(alpha=0.5)
        cc_model.build(
            rider_ids=[1],
            driver_ids=[101],
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        cc_model.solve()

        # Hailing model
        hailing_model = RideHailingModel()
        hailing_model.build(
            rider_ids=[1],
            driver_ids=[101],
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        hailing_model.solve()

        # CC objective = 50.0 (unweighted)
        assert cc_model.objective_value == pytest.approx(50.0)
        # Hailing objective = 50 * 0.8 = 40.0
        assert hailing_model.objective_value == pytest.approx(40.0)
        # They should differ
        assert cc_model.objective_value != pytest.approx(hailing_model.objective_value)


# ===========================================================================
# Assignment validity tests
# ===========================================================================

class TestAssignmentValidity:
    """Tests for assignment structural validity."""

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

        model = ChanceConstrainedModel(alpha=0.0)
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

        model = ChanceConstrainedModel(alpha=0.0)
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

        model = ChanceConstrainedModel(alpha=0.0)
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

        cluster_counts = {0: 0, 1: 0}
        for assignment in assignments:
            cluster_counts[assignment.cluster_id] += 1

        assert cluster_counts[0] == 2
        assert cluster_counts[1] == 1

    def test_all_assignments_are_hailing_type(
        self,
        speed_dist: SpeedDistribution,
        five_riders: dict[int, Rider],
        three_drivers_locs: list[tuple[float, float]],
    ) -> None:
        """All assignments from CC model should have service_type=HAILING."""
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

        model = ChanceConstrainedModel(alpha=0.0)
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

        for assignment in assignments:
            assert assignment.service_type == ServiceType.HAILING


# ===========================================================================
# Solve lifecycle tests
# ===========================================================================

class TestSolveLifecycle:
    """Tests for solve() and extract_solution() lifecycle."""

    def test_solve_before_build_raises(self) -> None:
        """solve() should raise RuntimeError if build() was not called."""
        model = ChanceConstrainedModel(alpha=0.5)
        with pytest.raises(RuntimeError, match="build"):
            model.solve()

    def test_extract_before_solve_raises(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """extract_solution() should raise if model is not solved."""
        rider = Rider(
            id=1, arrival_time=0.0, patience=20.0,
            origin=(0.0, 0.0), destination=(5.0, 5.0),
            trip_distance=7.07, reward=50.0, reward_discounted=42.5,
        )
        riders = {1: rider}
        cluster = _make_single_cluster([1], 1)

        model = ChanceConstrainedModel(alpha=0.5)
        model.build(
            rider_ids=[1],
            driver_ids=[101],
            cluster_result=cluster,
            distances_rd={(1, 101): 1.0},
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        # Don't solve -- extraction should fail
        with pytest.raises(RuntimeError, match="No solution"):
            model.extract_solution()

    def test_trivial_single_pair(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Single rider + driver with positive phi -> must be matched."""
        rider = Rider(
            id=1, arrival_time=0.0, patience=20.0,
            origin=(0.0, 0.0), destination=(5.0, 5.0),
            trip_distance=7.07, reward=50.0, reward_discounted=42.5,
        )
        riders = {1: rider}
        distances = {(1, 101): 1.0}
        cluster = _make_single_cluster([1], 1)

        model = ChanceConstrainedModel(alpha=0.5)
        model.build(
            rider_ids=[1],
            driver_ids=[101],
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
        assert assignments[0].pickup_distance == pytest.approx(1.0)


# ===========================================================================
# num_filtered_pairs property
# ===========================================================================

class TestFilteredPairs:
    """Tests for num_filtered_pairs property."""

    def test_alpha_zero_filters_nothing(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Alpha=0 should filter zero pairs (phi >= 0 always)."""
        riders = {
            1: Rider(
                id=1, arrival_time=0.0, patience=0.1,
                origin=(0.0, 0.0), destination=(5.0, 5.0),
                trip_distance=7.07, reward=50.0, reward_discounted=42.5,
            ),
        }
        distances = {(1, 101): 10.0}  # phi=0 but alpha=0
        cluster = ClusterResult(
            num_clusters=1,
            cluster_labels=np.zeros(1, dtype=np.intp),
            cluster_members=[[1]],
            vehicles_per_cluster=[0],
            indicator_matrix={(1, 0): 1},
        )

        model = ChanceConstrainedModel(alpha=0.0)
        model.build(
            rider_ids=[1],
            driver_ids=[101],
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        # phi=0 but alpha=0, so 0 >= 0 is true -> not filtered
        # Actually phi=0 < alpha=0 is False (0 < 0 is False), so not filtered
        assert model.num_filtered_pairs == 0

    def test_alpha_one_filters_non_guaranteed(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Alpha=1.0 should filter pairs with phi < 1.0."""
        riders = {
            1: Rider(
                id=1, arrival_time=0.0, patience=4.0,
                origin=(0.0, 0.0), destination=(5.0, 5.0),
                trip_distance=7.07, reward=50.0, reward_discounted=42.5,
            ),
        }
        # d=1.0: d*5=5>4 -> phi=0.8 < 1.0 -> filtered
        distances = {(1, 101): 1.0}
        cluster = ClusterResult(
            num_clusters=1,
            cluster_labels=np.zeros(1, dtype=np.intp),
            cluster_members=[[1]],
            vehicles_per_cluster=[0],
            indicator_matrix={(1, 0): 1},
        )

        model = ChanceConstrainedModel(alpha=1.0)
        model.build(
            rider_ids=[1],
            driver_ids=[101],
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        assert model.num_filtered_pairs == 1

    def test_not_built_returns_zero(self) -> None:
        """num_filtered_pairs returns 0 before build()."""
        model = ChanceConstrainedModel(alpha=0.5)
        assert model.num_filtered_pairs == 0


# ===========================================================================
# extract_hailing_info tests
# ===========================================================================

class TestExtractHailingInfo:
    """Tests for extract_hailing_info()."""

    def test_hailing_info_structure(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Verify HailingInfo structure from the CC model."""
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

        model = ChanceConstrainedModel(alpha=0.5)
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

        assert isinstance(info, HailingInfo)
        assert len(info.sol_hailing) == 2
        assert len(info.r_bar) == 2
        assert len(info.driver_to_rider) == 2
        assert len(info.matched_riders[0]) == 2
        assert len(info.unmatched_riders[0]) == 1

        # All matched + unmatched = all riders
        all_in_info = set(info.matched_riders[0]) | set(info.unmatched_riders[0])
        assert all_in_info == {1, 2, 3}

        # driver_to_rider is inverse of sol_hailing
        for rider_id, driver_id in info.sol_hailing.items():
            assert info.driver_to_rider[driver_id] == rider_id


# ===========================================================================
# get_solve_stats tests
# ===========================================================================

class TestGetSolveStats:
    """Tests for get_solve_stats()."""

    def test_stats_keys_present(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """solve_stats should contain the expected keys (including alpha)."""
        rider = Rider(
            id=1, arrival_time=0.0, patience=20.0,
            origin=(0.0, 0.0), destination=(5.0, 5.0),
            trip_distance=7.07, reward=50.0, reward_discounted=42.5,
        )
        riders = {1: rider}
        cluster = _make_single_cluster([1], 1)

        model = ChanceConstrainedModel(alpha=0.5)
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
            "num_vars", "num_constrs", "sol_count", "alpha",
        }
        assert set(stats.keys()) == expected_keys
        assert stats["alpha"] == 0.5

    def test_stats_before_build_raises(self) -> None:
        """get_solve_stats() should raise if model is not built."""
        model = ChanceConstrainedModel(alpha=0.5)
        with pytest.raises(RuntimeError):
            model.get_solve_stats()


# ===========================================================================
# Edge cases
# ===========================================================================

class TestEdgeCases:
    """Edge case tests."""

    def test_all_infeasible_beta_zero(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """When all phi=0 and Beta=0, model should solve with 0 assignments."""
        rider = Rider(
            id=1, arrival_time=0.0, patience=0.1,
            origin=(0.0, 0.0), destination=(5.0, 5.0),
            trip_distance=7.07, reward=50.0, reward_discounted=42.5,
        )
        riders = {1: rider}
        distances = {(1, 101): 5.0}  # phi=0
        cluster = ClusterResult(
            num_clusters=1,
            cluster_labels=np.zeros(1, dtype=np.intp),
            cluster_members=[[1]],
            vehicles_per_cluster=[0],
            indicator_matrix={(1, 0): 1},
        )

        model = ChanceConstrainedModel(alpha=0.5)
        model.build(
            rider_ids=[1],
            driver_ids=[101],
            cluster_result=cluster,
            distances_rd=distances,
            riders=riders,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        assert model.solve() is True

        assignments = model.extract_solution()
        assert len(assignments) == 0

    def test_co_located_rider_driver(
        self, speed_dist: SpeedDistribution,
    ) -> None:
        """Distance=0 should give phi=1.0 and pass any alpha."""
        rider = Rider(
            id=1, arrival_time=0.0, patience=1.0,
            origin=(1.0, 1.0), destination=(5.0, 5.0),
            trip_distance=5.66, reward=40.0, reward_discounted=34.0,
        )
        riders = {1: rider}
        distances = {(1, 101): 0.0}
        cluster = _make_single_cluster([1], 1)

        model = ChanceConstrainedModel(alpha=0.99)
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

    def test_phi_values_property_returns_copy(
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

        model = ChanceConstrainedModel(alpha=0.5)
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

        cluster_result = cluster_riders(
            riders=riders,
            num_clusters=2,
            num_drivers=num_drivers,
        )
        assert cluster_result.num_clusters == 2
        assert sum(cluster_result.vehicles_per_cluster) == num_drivers

        driver_locs = [
            (0.1, 0.1),
            (0.4, 0.6),
            (-2.0, -2.0),
            (-3.0, -3.5),
            (0.0, 0.0),
        ]

        distances = _make_distances(rider_ids, driver_ids, riders, driver_locs)

        speed_dist = SpeedDistribution(
            speed_levels=[5.0, 3.0, 1.0],
            cdf_values=[1.0, 0.8, 0.2],
        )

        model = ChanceConstrainedModel(alpha=0.5)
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
        assert len(assignments) == num_drivers

        # Verify no duplicates
        assigned_riders = [a.rider_id for a in assignments]
        assigned_drivers = [a.driver_id for a in assignments]
        assert len(set(assigned_riders)) == len(assigned_riders)
        assert len(set(assigned_drivers)) == len(assigned_drivers)

        # Extract hailing info for Stage 2
        info = model.extract_hailing_info()
        assert len(info.sol_hailing) == num_drivers
        assert len(info.r_bar) == num_drivers

        # Matched + unmatched should cover all riders
        all_matched = []
        all_unmatched = []
        for k in range(cluster_result.num_clusters):
            all_matched.extend(info.matched_riders[k])
            all_unmatched.extend(info.unmatched_riders[k])
        assert set(all_matched) | set(all_unmatched) == set(rider_ids)
        assert set(all_matched) & set(all_unmatched) == set()

        # Stats
        stats = model.get_solve_stats()
        assert stats["solve_time"] >= 0.0
        assert stats["obj_val"] > 0.0
        assert stats["status"] == 2  # GRB.OPTIMAL
        assert stats["alpha"] == 0.5
