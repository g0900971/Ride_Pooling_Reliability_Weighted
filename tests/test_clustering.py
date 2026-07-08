"""Tests for the rider clustering module.

Covers:
    - compute_dissimilarity_from_riders
    - cluster_riders
    - _allocate_vehicles (internal helper)
    - Edge cases: empty input, single rider, num_clusters clamping
    - Integration: full pipeline with realistic rider data
"""

from __future__ import annotations

import numpy as np
import pytest

from src.clustering import (
    _allocate_vehicles,
    _euclidean,
    cluster_riders,
    compute_dissimilarity_from_riders,
)
from src.data_types import ClusterResult, Rider


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------

def _make_rider(
    rider_id: int,
    origin: tuple[float, float],
    destination: tuple[float, float],
) -> Rider:
    """Create a minimal Rider for testing."""
    from math import sqrt

    dx = origin[0] - destination[0]
    dy = origin[1] - destination[1]
    trip_dist = sqrt(dx * dx + dy * dy)
    return Rider(
        id=rider_id,
        arrival_time=0.0,
        patience=10.0,
        origin=origin,
        destination=destination,
        trip_distance=trip_dist,
        reward=10.0,
        reward_discounted=8.0,
    )


@pytest.fixture
def two_riders() -> dict[int, Rider]:
    """Two riders with known positions."""
    return {
        1: _make_rider(1, (0.0, 0.0), (1.0, 0.0)),
        2: _make_rider(2, (3.0, 0.0), (4.0, 0.0)),
    }


@pytest.fixture
def four_riders_two_clusters() -> dict[int, Rider]:
    """Four riders forming two clear spatial clusters.

    Cluster A: riders 10, 11 near origin (0,0), destination (1,1)
    Cluster B: riders 20, 21 near origin (100,100), destination (101,101)
    """
    return {
        10: _make_rider(10, (0.0, 0.0), (1.0, 1.0)),
        11: _make_rider(11, (0.5, 0.5), (1.5, 1.5)),
        20: _make_rider(20, (100.0, 100.0), (101.0, 101.0)),
        21: _make_rider(21, (100.5, 100.5), (101.5, 101.5)),
    }


@pytest.fixture
def six_riders_three_clusters() -> dict[int, Rider]:
    """Six riders forming three well-separated clusters."""
    return {
        1: _make_rider(1, (0.0, 0.0), (0.0, 1.0)),
        2: _make_rider(2, (0.5, 0.0), (0.5, 1.0)),
        3: _make_rider(3, (50.0, 0.0), (50.0, 1.0)),
        4: _make_rider(4, (50.5, 0.0), (50.5, 1.0)),
        5: _make_rider(5, (100.0, 0.0), (100.0, 1.0)),
        6: _make_rider(6, (100.5, 0.0), (100.5, 1.0)),
    }


# ---------------------------------------------------------------------------
# Tests: _euclidean
# ---------------------------------------------------------------------------

class TestEuclidean:
    def test_same_point(self) -> None:
        assert _euclidean((0.0, 0.0), (0.0, 0.0)) == 0.0

    def test_unit_distance(self) -> None:
        assert _euclidean((0.0, 0.0), (1.0, 0.0)) == pytest.approx(1.0)
        assert _euclidean((0.0, 0.0), (0.0, 1.0)) == pytest.approx(1.0)

    def test_diagonal(self) -> None:
        assert _euclidean((0.0, 0.0), (3.0, 4.0)) == pytest.approx(5.0)

    def test_symmetry(self) -> None:
        point_a = (1.5, 2.7)
        point_b = (4.3, -1.1)
        assert _euclidean(point_a, point_b) == pytest.approx(
            _euclidean(point_b, point_a)
        )


# ---------------------------------------------------------------------------
# Tests: compute_dissimilarity_from_riders
# ---------------------------------------------------------------------------

class TestComputeDissimilarity:
    def test_empty_riders(self) -> None:
        result = compute_dissimilarity_from_riders({})
        assert result.shape == (0, 0)

    def test_single_rider(self) -> None:
        riders = {1: _make_rider(1, (0.0, 0.0), (1.0, 1.0))}
        result = compute_dissimilarity_from_riders(riders)
        assert result.shape == (1, 1)
        assert result[0, 0] == 0.0

    def test_symmetry(self, two_riders: dict[int, Rider]) -> None:
        result = compute_dissimilarity_from_riders(two_riders)
        np.testing.assert_array_almost_equal(result, result.T)

    def test_diagonal_is_zero(self, four_riders_two_clusters: dict[int, Rider]) -> None:
        result = compute_dissimilarity_from_riders(four_riders_two_clusters)
        np.testing.assert_array_equal(np.diag(result), 0.0)

    def test_normalised_to_unit(self, four_riders_two_clusters: dict[int, Rider]) -> None:
        result = compute_dissimilarity_from_riders(four_riders_two_clusters)
        assert result.max() == pytest.approx(1.0)
        assert result.min() >= 0.0

    def test_two_riders_known_values(self, two_riders: dict[int, Rider]) -> None:
        result = compute_dissimilarity_from_riders(two_riders)
        # Rider 1: origin (0,0), dest (1,0)
        # Rider 2: origin (3,0), dest (4,0)
        # d(origins) = 3.0, d(dests) = 3.0, raw = 6.0
        # max = 6.0, normalised = 1.0
        assert result[0, 1] == pytest.approx(1.0)
        assert result[1, 0] == pytest.approx(1.0)

    def test_colocated_riders(self) -> None:
        """All riders at the same origin and destination."""
        riders = {
            1: _make_rider(1, (5.0, 5.0), (10.0, 10.0)),
            2: _make_rider(2, (5.0, 5.0), (10.0, 10.0)),
            3: _make_rider(3, (5.0, 5.0), (10.0, 10.0)),
        }
        result = compute_dissimilarity_from_riders(riders)
        np.testing.assert_array_equal(result, np.zeros((3, 3)))

    def test_sorted_id_ordering(self) -> None:
        """Matrix indices should follow sorted rider IDs."""
        riders = {
            99: _make_rider(99, (10.0, 0.0), (10.0, 0.0)),
            1: _make_rider(1, (0.0, 0.0), (0.0, 0.0)),
        }
        result = compute_dissimilarity_from_riders(riders)
        # sorted IDs: [1, 99]
        # Index 0 = rider 1, index 1 = rider 99
        # d(origins) = 10.0, d(dests) = 10.0, raw = 20.0
        # normalised = 1.0
        assert result[0, 1] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Tests: _allocate_vehicles
# ---------------------------------------------------------------------------

class TestAllocateVehicles:
    def test_single_cluster(self) -> None:
        assert _allocate_vehicles([10], 5) == [5]

    def test_equal_clusters(self) -> None:
        result = _allocate_vehicles([5, 5], 10)
        assert sum(result) == 10
        assert result == [5, 5]

    def test_sum_equals_num_drivers(self) -> None:
        result = _allocate_vehicles([3, 7, 2], 8)
        assert sum(result) == 8

    def test_uneven_split(self) -> None:
        # 3 clusters of sizes [1, 1, 1], 10 drivers
        result = _allocate_vehicles([1, 1, 1], 10)
        assert sum(result) == 10
        # Each should get ~3.33, so after rounding and adjustment, total = 10
        for val in result:
            assert val >= 1

    def test_more_drivers_than_riders(self) -> None:
        result = _allocate_vehicles([2, 3], 100)
        assert sum(result) == 100

    def test_fewer_drivers_than_clusters(self) -> None:
        # 5 clusters, only 3 drivers -- not all clusters can get 1
        result = _allocate_vehicles([1, 1, 1, 1, 1], 3)
        assert sum(result) == 3

    def test_zero_drivers(self) -> None:
        result = _allocate_vehicles([3, 4], 0)
        assert result == [0, 0]

    def test_zero_riders(self) -> None:
        result = _allocate_vehicles([0, 0], 5)
        assert sum(result) == 0  # No riders, no allocation

    def test_empty_cluster(self) -> None:
        """Empty clusters should get 0 vehicles."""
        result = _allocate_vehicles([0, 10], 5)
        assert sum(result) == 5
        # Empty cluster should ideally get 0
        assert result[0] == 0 or result[1] > 0

    def test_non_empty_clusters_get_at_least_one(self) -> None:
        """Every non-empty cluster should get >= 1 vehicle when M >= num_non_empty."""
        result = _allocate_vehicles([1, 100, 1], 10)
        assert sum(result) == 10
        for k, size in enumerate([1, 100, 1]):
            if size > 0:
                assert result[k] >= 1, f"Cluster {k} with {size} riders got 0 vehicles"


# ---------------------------------------------------------------------------
# Tests: cluster_riders
# ---------------------------------------------------------------------------

class TestClusterRiders:
    def test_empty_riders(self) -> None:
        result = cluster_riders({}, num_clusters=3, num_drivers=5)
        assert result.num_clusters == 1
        assert len(result.cluster_labels) == 0
        assert result.cluster_members == [[]]
        assert result.vehicles_per_cluster == [5]

    def test_single_rider(self) -> None:
        riders = {42: _make_rider(42, (1.0, 2.0), (3.0, 4.0))}
        result = cluster_riders(riders, num_clusters=3, num_drivers=5)
        assert result.num_clusters == 1
        assert result.cluster_labels[0] == 0
        assert result.cluster_members == [[42]]
        assert result.vehicles_per_cluster == [5]
        assert result.indicator_matrix[(42, 0)] == 1

    def test_num_clusters_equals_one(self, four_riders_two_clusters: dict[int, Rider]) -> None:
        result = cluster_riders(
            four_riders_two_clusters, num_clusters=1, num_drivers=10
        )
        assert result.num_clusters == 1
        assert len(result.cluster_members) == 1
        assert sorted(result.cluster_members[0]) == sorted(
            four_riders_two_clusters.keys()
        )
        assert result.vehicles_per_cluster == [10]

    def test_num_clusters_clamped(self, two_riders: dict[int, Rider]) -> None:
        """Requesting more clusters than riders should clamp."""
        result = cluster_riders(two_riders, num_clusters=100, num_drivers=4)
        assert result.num_clusters == 2  # Clamped to len(riders)
        assert len(result.cluster_members) == 2
        # Each cluster should have exactly 1 rider
        sizes = sorted(len(m) for m in result.cluster_members)
        assert sizes == [1, 1]

    def test_two_clear_clusters(self, four_riders_two_clusters: dict[int, Rider]) -> None:
        """Well-separated riders should be partitioned into correct groups."""
        result = cluster_riders(
            four_riders_two_clusters, num_clusters=2, num_drivers=6
        )
        assert result.num_clusters == 2
        assert len(result.cluster_members) == 2

        # Each cluster should have exactly 2 riders
        sizes = sorted(len(m) for m in result.cluster_members)
        assert sizes == [2, 2]

        # Riders 10, 11 should be together and riders 20, 21 should be together
        cluster_sets = [set(m) for m in result.cluster_members]
        assert {10, 11} in cluster_sets
        assert {20, 21} in cluster_sets

    def test_vehicle_sum_matches(self, six_riders_three_clusters: dict[int, Rider]) -> None:
        result = cluster_riders(
            six_riders_three_clusters, num_clusters=3, num_drivers=15
        )
        assert sum(result.vehicles_per_cluster) == 15

    def test_cluster_labels_shape(self, four_riders_two_clusters: dict[int, Rider]) -> None:
        result = cluster_riders(
            four_riders_two_clusters, num_clusters=2, num_drivers=4
        )
        assert result.cluster_labels.shape == (4,)
        # All labels should be 0 or 1
        assert set(result.cluster_labels).issubset({0, 1})

    def test_indicator_matrix_consistency(
        self, four_riders_two_clusters: dict[int, Rider]
    ) -> None:
        result = cluster_riders(
            four_riders_two_clusters, num_clusters=2, num_drivers=4
        )
        sorted_ids = sorted(four_riders_two_clusters.keys())

        # Each rider should be in exactly one cluster
        for rid in sorted_ids:
            indicators = [result.indicator_matrix[(rid, k)] for k in range(2)]
            assert sum(indicators) == 1, f"Rider {rid} in {sum(indicators)} clusters"

        # Indicator should match cluster_members
        for k, members in enumerate(result.cluster_members):
            for rid in sorted_ids:
                expected = 1 if rid in members else 0
                assert result.indicator_matrix[(rid, k)] == expected

    def test_all_rider_ids_accounted_for(
        self, six_riders_three_clusters: dict[int, Rider]
    ) -> None:
        result = cluster_riders(
            six_riders_three_clusters, num_clusters=3, num_drivers=9
        )
        all_members = []
        for members in result.cluster_members:
            all_members.extend(members)
        assert sorted(all_members) == sorted(six_riders_three_clusters.keys())

    def test_custom_dissimilarity_matrix(self, two_riders: dict[int, Rider]) -> None:
        """Providing a custom dissimilarity matrix should work."""
        custom_matrix = np.array([[0.0, 0.5], [0.5, 0.0]])
        result = cluster_riders(
            two_riders,
            num_clusters=2,
            num_drivers=4,
            dissimilarity_matrix=custom_matrix,
        )
        assert result.num_clusters == 2
        assert sum(result.vehicles_per_cluster) == 4

    def test_invalid_dissimilarity_shape_raises(self, two_riders: dict[int, Rider]) -> None:
        wrong_shape = np.zeros((3, 3))
        with pytest.raises(ValueError, match="does not match"):
            cluster_riders(
                two_riders,
                num_clusters=2,
                num_drivers=4,
                dissimilarity_matrix=wrong_shape,
            )

    def test_return_type(self, two_riders: dict[int, Rider]) -> None:
        result = cluster_riders(two_riders, num_clusters=2, num_drivers=4)
        assert isinstance(result, ClusterResult)

    def test_three_clusters(self, six_riders_three_clusters: dict[int, Rider]) -> None:
        """Six riders in three well-separated clusters."""
        result = cluster_riders(
            six_riders_three_clusters, num_clusters=3, num_drivers=12
        )
        assert result.num_clusters == 3
        sizes = sorted(len(m) for m in result.cluster_members)
        assert sizes == [2, 2, 2]

        # Verify spatial grouping: riders 1&2, 3&4, 5&6 should pair up
        cluster_sets = [set(m) for m in result.cluster_members]
        assert {1, 2} in cluster_sets
        assert {3, 4} in cluster_sets
        assert {5, 6} in cluster_sets


# ---------------------------------------------------------------------------
# Integration test
# ---------------------------------------------------------------------------

class TestClusteringIntegration:
    def test_full_pipeline(self) -> None:
        """End-to-end: generate riders, compute dissimilarity, cluster, validate."""
        rng = np.random.default_rng(42)
        num_riders = 20
        num_drivers = 8

        # Generate riders in two spatial blobs
        riders: dict[int, Rider] = {}
        for i in range(num_riders):
            if i < 10:
                # Blob A: around (5, 5) -> (10, 10)
                origin = (5.0 + rng.normal(0, 0.5), 5.0 + rng.normal(0, 0.5))
                dest = (10.0 + rng.normal(0, 0.5), 10.0 + rng.normal(0, 0.5))
            else:
                # Blob B: around (50, 50) -> (55, 55)
                origin = (50.0 + rng.normal(0, 0.5), 50.0 + rng.normal(0, 0.5))
                dest = (55.0 + rng.normal(0, 0.5), 55.0 + rng.normal(0, 0.5))
            riders[i + 1] = _make_rider(i + 1, origin, dest)

        # Step 1: Compute dissimilarity
        dissim = compute_dissimilarity_from_riders(riders)
        assert dissim.shape == (num_riders, num_riders)
        np.testing.assert_array_almost_equal(dissim, dissim.T)
        np.testing.assert_array_equal(np.diag(dissim), 0.0)
        assert dissim.max() == pytest.approx(1.0)

        # Step 2: Cluster
        result = cluster_riders(
            riders,
            num_clusters=2,
            num_drivers=num_drivers,
            dissimilarity_matrix=dissim,
        )

        # Validate structure
        assert result.num_clusters == 2
        assert sum(result.vehicles_per_cluster) == num_drivers
        all_ids = []
        for members in result.cluster_members:
            all_ids.extend(members)
        assert sorted(all_ids) == list(range(1, num_riders + 1))

        # Validate spatial separation: riders 1-10 in one cluster, 11-20 in another
        cluster_a = set(result.cluster_members[0])
        cluster_b = set(result.cluster_members[1])
        blob_a_ids = set(range(1, 11))
        blob_b_ids = set(range(11, 21))
        # One cluster should be blob A, the other blob B
        assert (cluster_a == blob_a_ids and cluster_b == blob_b_ids) or (
            cluster_a == blob_b_ids and cluster_b == blob_a_ids
        )

    def test_single_cluster_matches_no_clustering(self) -> None:
        """num_clusters=1 should produce the same result regardless of rider layout."""
        riders = {
            1: _make_rider(1, (0.0, 0.0), (1.0, 1.0)),
            2: _make_rider(2, (100.0, 100.0), (200.0, 200.0)),
        }
        result = cluster_riders(riders, num_clusters=1, num_drivers=3)
        assert result.num_clusters == 1
        assert sorted(result.cluster_members[0]) == [1, 2]
        assert result.vehicles_per_cluster == [3]

    def test_dissimilarity_matches_distances_module(self) -> None:
        """Cross-check against the vectorized compute_spatial_dissimilarity."""
        from src.distances import compute_spatial_dissimilarity

        riders = {
            1: _make_rider(1, (0.0, 0.0), (5.0, 5.0)),
            2: _make_rider(2, (1.0, 1.0), (6.0, 6.0)),
            3: _make_rider(3, (10.0, 10.0), (15.0, 15.0)),
        }

        our_result = compute_dissimilarity_from_riders(riders)
        ref_result = compute_spatial_dissimilarity(riders)

        np.testing.assert_array_almost_equal(our_result, ref_result)
