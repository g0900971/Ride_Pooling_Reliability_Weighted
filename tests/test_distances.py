"""Tests for src.distances -- vectorized distance computation module.

Covers:
  - Empty inputs (edge case)
  - Single rider / single driver
  - Known geometry (3-4-5 triangle, unit square)
  - Symmetry and diagonal properties
  - Consistency with naive loop computation
  - Spatial dissimilarity normalization
  - Pooling distances for Stage 2
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.data_types import Driver, Rider
from src.distances import (
    _extract_coordinates,
    _pairwise_euclidean,
    _self_distances,
    compute_all_distances,
    compute_pooling_distances,
    compute_spatial_dissimilarity,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_rider(
    rid: int,
    origin: tuple[float, float] = (0.0, 0.0),
    destination: tuple[float, float] = (1.0, 1.0),
) -> Rider:
    """Create a Rider with sensible defaults for testing."""
    trip_dist = math.sqrt(
        (origin[0] - destination[0]) ** 2 + (origin[1] - destination[1]) ** 2
    )
    return Rider(
        id=rid,
        arrival_time=0.0,
        patience=5.0,
        origin=origin,
        destination=destination,
        trip_distance=trip_dist,
        reward=10.0,
        reward_discounted=8.0,
    )


def _make_driver(
    did: int,
    origin: tuple[float, float] = (0.0, 0.0),
) -> Driver:
    """Create a Driver with sensible defaults for testing."""
    return Driver(
        id=did,
        arrival_time=0.0,
        speed=2.0,
        origin=origin,
        wait_time=10.0,
    )


@pytest.fixture
def empty_riders() -> dict[int, Rider]:
    return {}


@pytest.fixture
def empty_drivers() -> dict[int, Driver]:
    return {}


@pytest.fixture
def single_rider() -> dict[int, Rider]:
    return {1: _make_rider(1, origin=(0.0, 0.0), destination=(3.0, 4.0))}


@pytest.fixture
def single_driver() -> dict[int, Driver]:
    return {100: _make_driver(100, origin=(6.0, 0.0))}


@pytest.fixture
def triangle_riders() -> dict[int, Rider]:
    """Three riders forming a known geometry."""
    return {
        1: _make_rider(1, origin=(0.0, 0.0), destination=(3.0, 4.0)),
        2: _make_rider(2, origin=(3.0, 0.0), destination=(0.0, 4.0)),
        3: _make_rider(3, origin=(0.0, 3.0), destination=(4.0, 0.0)),
    }


@pytest.fixture
def two_drivers() -> dict[int, Driver]:
    return {
        10: _make_driver(10, origin=(1.0, 1.0)),
        20: _make_driver(20, origin=(5.0, 5.0)),
    }


# ---------------------------------------------------------------------------
# Tests for _extract_coordinates
# ---------------------------------------------------------------------------

class TestExtractCoordinates:
    def test_empty_dict(self) -> None:
        ids, coords = _extract_coordinates({}, "origin")
        assert ids == []
        assert coords.shape == (0, 2)

    def test_sorted_order(self) -> None:
        riders = {
            3: _make_rider(3, origin=(3.0, 30.0)),
            1: _make_rider(1, origin=(1.0, 10.0)),
            2: _make_rider(2, origin=(2.0, 20.0)),
        }
        ids, coords = _extract_coordinates(riders, "origin")
        assert ids == [1, 2, 3]
        np.testing.assert_array_equal(coords, [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])

    def test_destination_field(self) -> None:
        riders = {1: _make_rider(1, origin=(0.0, 0.0), destination=(7.0, 8.0))}
        ids, coords = _extract_coordinates(riders, "destination")
        assert ids == [1]
        np.testing.assert_array_equal(coords, [[7.0, 8.0]])


# ---------------------------------------------------------------------------
# Tests for _pairwise_euclidean
# ---------------------------------------------------------------------------

class TestPairwiseEuclidean:
    def test_empty_a(self) -> None:
        a = np.empty((0, 2))
        b = np.array([[1.0, 2.0]])
        result = _pairwise_euclidean(a, b)
        assert result.shape == (0, 1)

    def test_empty_b(self) -> None:
        a = np.array([[1.0, 2.0]])
        b = np.empty((0, 2))
        result = _pairwise_euclidean(a, b)
        assert result.shape == (1, 0)

    def test_identical_points(self) -> None:
        pts = np.array([[1.0, 2.0], [3.0, 4.0]])
        result = _pairwise_euclidean(pts, pts)
        np.testing.assert_allclose(np.diag(result), 0.0, atol=1e-12)

    def test_known_distance_345(self) -> None:
        a = np.array([[0.0, 0.0]])
        b = np.array([[3.0, 4.0]])
        result = _pairwise_euclidean(a, b)
        np.testing.assert_allclose(result[0, 0], 5.0)

    def test_symmetry(self) -> None:
        rng = np.random.default_rng(42)
        a = rng.uniform(0, 10, size=(5, 2))
        b = rng.uniform(0, 10, size=(7, 2))
        d_ab = _pairwise_euclidean(a, b)
        d_ba = _pairwise_euclidean(b, a)
        np.testing.assert_allclose(d_ab, d_ba.T, atol=1e-12)

    def test_triangle_inequality(self) -> None:
        pts = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]])
        dist = _pairwise_euclidean(pts, pts)
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    assert dist[i, j] <= dist[i, k] + dist[k, j] + 1e-12


# ---------------------------------------------------------------------------
# Tests for _self_distances
# ---------------------------------------------------------------------------

class TestSelfDistances:
    def test_empty(self) -> None:
        result = _self_distances(np.empty((0, 2)))
        assert result.shape == (0,)

    def test_known_345(self) -> None:
        diff = np.array([[3.0, 4.0]])
        result = _self_distances(diff)
        np.testing.assert_allclose(result, [5.0])

    def test_zero_distance(self) -> None:
        diff = np.array([[0.0, 0.0], [0.0, 0.0]])
        result = _self_distances(diff)
        np.testing.assert_allclose(result, [0.0, 0.0])


# ---------------------------------------------------------------------------
# Tests for compute_all_distances
# ---------------------------------------------------------------------------

class TestComputeAllDistances:
    def test_empty_riders_and_drivers(
        self, empty_riders: dict, empty_drivers: dict
    ) -> None:
        dm = compute_all_distances(empty_riders, empty_drivers)
        assert dm.rider_driver.shape == (0, 0)
        assert dm.rider_rider_origin.shape == (0, 0)
        assert dm.rider_rider_dest.shape == (0, 0)
        assert dm.driver_rider_dest.shape == (0, 0)
        assert dm.rider_origin_to_dest.shape == (0, 0)
        assert dm.trip_distances.shape == (0,)
        assert dm.rider_ids == []
        assert dm.driver_ids == []

    def test_empty_drivers_nonempty_riders(
        self, single_rider: dict, empty_drivers: dict
    ) -> None:
        dm = compute_all_distances(single_rider, empty_drivers)
        assert dm.rider_driver.shape == (1, 0)
        assert dm.rider_rider_origin.shape == (1, 1)
        assert dm.driver_rider_dest.shape == (0, 1)

    def test_empty_riders_nonempty_drivers(
        self, empty_riders: dict, single_driver: dict
    ) -> None:
        dm = compute_all_distances(empty_riders, single_driver)
        assert dm.rider_driver.shape == (0, 1)
        assert dm.driver_rider_dest.shape == (1, 0)
        assert dm.trip_distances.shape == (0,)

    def test_single_rider_single_driver(
        self, single_rider: dict, single_driver: dict
    ) -> None:
        dm = compute_all_distances(single_rider, single_driver)

        assert dm.rider_ids == [1]
        assert dm.driver_ids == [100]

        # rider origin (0,0) -> driver origin (6,0) = 6.0
        np.testing.assert_allclose(dm.rider_driver[0, 0], 6.0)

        # rider_rider_origin diagonal = 0
        np.testing.assert_allclose(dm.rider_rider_origin[0, 0], 0.0)

        # trip distance: (0,0)->(3,4) = 5.0
        np.testing.assert_allclose(dm.trip_distances[0], 5.0)

        # driver (6,0) -> rider dest (3,4) = sqrt(9+16) = 5.0
        np.testing.assert_allclose(dm.driver_rider_dest[0, 0], 5.0)

    def test_shapes(
        self, triangle_riders: dict, two_drivers: dict
    ) -> None:
        dm = compute_all_distances(triangle_riders, two_drivers)
        num_riders = 3
        num_drivers = 2

        assert dm.rider_driver.shape == (num_riders, num_drivers)
        assert dm.rider_rider_origin.shape == (num_riders, num_riders)
        assert dm.rider_rider_dest.shape == (num_riders, num_riders)
        assert dm.driver_rider_dest.shape == (num_drivers, num_riders)
        assert dm.rider_origin_to_dest.shape == (num_riders, num_riders)
        assert dm.trip_distances.shape == (num_riders,)

    def test_rider_ids_sorted(self, triangle_riders: dict, two_drivers: dict) -> None:
        dm = compute_all_distances(triangle_riders, two_drivers)
        assert dm.rider_ids == [1, 2, 3]
        assert dm.driver_ids == [10, 20]

    def test_symmetry_of_origin_and_dest_matrices(
        self, triangle_riders: dict, two_drivers: dict
    ) -> None:
        dm = compute_all_distances(triangle_riders, two_drivers)
        np.testing.assert_allclose(
            dm.rider_rider_origin, dm.rider_rider_origin.T, atol=1e-12
        )
        np.testing.assert_allclose(
            dm.rider_rider_dest, dm.rider_rider_dest.T, atol=1e-12
        )

    def test_diagonal_zeros(
        self, triangle_riders: dict, two_drivers: dict
    ) -> None:
        dm = compute_all_distances(triangle_riders, two_drivers)
        np.testing.assert_allclose(
            np.diag(dm.rider_rider_origin), 0.0, atol=1e-12
        )
        np.testing.assert_allclose(
            np.diag(dm.rider_rider_dest), 0.0, atol=1e-12
        )

    def test_rider_origin_to_dest_semantics(self) -> None:
        """Verify rider_origin_to_dest[i, j] = d(rider_i.dest, rider_j.origin)."""
        riders = {
            1: _make_rider(1, origin=(0.0, 0.0), destination=(10.0, 0.0)),
            2: _make_rider(2, origin=(3.0, 4.0), destination=(7.0, 0.0)),
        }
        drivers = {10: _make_driver(10, origin=(0.0, 0.0))}
        dm = compute_all_distances(riders, drivers)

        # [0, 1] = d(rider_1.dest=(10,0), rider_2.origin=(3,4)) = sqrt(49+16) = sqrt(65)
        expected_01 = math.sqrt((10 - 3) ** 2 + (0 - 4) ** 2)
        np.testing.assert_allclose(dm.rider_origin_to_dest[0, 1], expected_01)

        # [1, 0] = d(rider_2.dest=(7,0), rider_1.origin=(0,0)) = sqrt(49) = 7.0
        expected_10 = math.sqrt((7 - 0) ** 2 + (0 - 0) ** 2)
        np.testing.assert_allclose(dm.rider_origin_to_dest[1, 0], expected_10)

    def test_consistency_with_naive_loop(self) -> None:
        """Cross-check vectorized output against brute-force loop computation."""
        rng = np.random.default_rng(123)
        num_riders, num_drivers = 8, 5

        riders = {}
        for i in range(num_riders):
            ox, oy = rng.uniform(0, 20, size=2)
            dx, dy = rng.uniform(0, 20, size=2)
            riders[i + 1] = _make_rider(i + 1, origin=(ox, oy), destination=(dx, dy))

        drivers = {}
        for j in range(num_drivers):
            x, y = rng.uniform(0, 20, size=2)
            drivers[j + 100] = _make_driver(j + 100, origin=(x, y))

        dm = compute_all_distances(riders, drivers)

        # Verify rider_driver
        for idx_i, rid in enumerate(dm.rider_ids):
            for idx_j, did in enumerate(dm.driver_ids):
                r = riders[rid]
                d = drivers[did]
                expected = math.sqrt(
                    (r.origin[0] - d.origin[0]) ** 2
                    + (r.origin[1] - d.origin[1]) ** 2
                )
                np.testing.assert_allclose(
                    dm.rider_driver[idx_i, idx_j], expected, atol=1e-10
                )

        # Verify trip_distances
        for idx_i, rid in enumerate(dm.rider_ids):
            r = riders[rid]
            expected = math.sqrt(
                (r.origin[0] - r.destination[0]) ** 2
                + (r.origin[1] - r.destination[1]) ** 2
            )
            np.testing.assert_allclose(
                dm.trip_distances[idx_i], expected, atol=1e-10
            )

        # Verify rider_origin_to_dest
        for idx_i, rid_i in enumerate(dm.rider_ids):
            for idx_j, rid_j in enumerate(dm.rider_ids):
                ri = riders[rid_i]
                rj = riders[rid_j]
                expected = math.sqrt(
                    (ri.destination[0] - rj.origin[0]) ** 2
                    + (ri.destination[1] - rj.origin[1]) ** 2
                )
                np.testing.assert_allclose(
                    dm.rider_origin_to_dest[idx_i, idx_j], expected, atol=1e-10
                )


# ---------------------------------------------------------------------------
# Tests for compute_spatial_dissimilarity
# ---------------------------------------------------------------------------

class TestComputeSpatialDissimilarity:
    def test_empty(self, empty_riders: dict) -> None:
        result = compute_spatial_dissimilarity(empty_riders)
        assert result.shape == (0, 0)

    def test_single_rider(self, single_rider: dict) -> None:
        result = compute_spatial_dissimilarity(single_rider)
        assert result.shape == (1, 1)
        np.testing.assert_allclose(result[0, 0], 0.0)

    def test_normalized_range(self, triangle_riders: dict) -> None:
        result = compute_spatial_dissimilarity(triangle_riders)
        assert result.min() >= 0.0 - 1e-12
        assert result.max() <= 1.0 + 1e-12

    def test_max_value_is_one(self, triangle_riders: dict) -> None:
        result = compute_spatial_dissimilarity(triangle_riders)
        np.testing.assert_allclose(result.max(), 1.0)

    def test_symmetry(self, triangle_riders: dict) -> None:
        result = compute_spatial_dissimilarity(triangle_riders)
        np.testing.assert_allclose(result, result.T, atol=1e-12)

    def test_diagonal_zero(self, triangle_riders: dict) -> None:
        result = compute_spatial_dissimilarity(triangle_riders)
        np.testing.assert_allclose(np.diag(result), 0.0, atol=1e-12)

    def test_colocated_riders(self) -> None:
        """All riders at same origin and destination -> all zeros."""
        riders = {
            1: _make_rider(1, origin=(5.0, 5.0), destination=(10.0, 10.0)),
            2: _make_rider(2, origin=(5.0, 5.0), destination=(10.0, 10.0)),
        }
        result = compute_spatial_dissimilarity(riders)
        np.testing.assert_allclose(result, 0.0)

    def test_known_values(self) -> None:
        """Verify against hand-computed dissimilarities."""
        riders = {
            1: _make_rider(1, origin=(0.0, 0.0), destination=(0.0, 0.0)),
            2: _make_rider(2, origin=(3.0, 0.0), destination=(0.0, 4.0)),
        }
        result = compute_spatial_dissimilarity(riders)
        # d_origin(1,2) = 3.0, d_dest(1,2) = 4.0, raw = 7.0
        # max_val = 7.0, so normalized = 1.0
        np.testing.assert_allclose(result[0, 1], 1.0)
        np.testing.assert_allclose(result[1, 0], 1.0)


# ---------------------------------------------------------------------------
# Tests for compute_pooling_distances
# ---------------------------------------------------------------------------

class TestComputePoolingDistances:
    def test_empty_assignments(self) -> None:
        riders = {1: _make_rider(1)}
        drivers = {10: _make_driver(10)}
        result = compute_pooling_distances(riders, drivers, {})
        assert all(len(v) == 0 for v in result.values())

    def test_empty_riders(self) -> None:
        result = compute_pooling_distances({}, {10: _make_driver(10)}, {10: 1})
        assert all(len(v) == 0 for v in result.values())

    def test_empty_drivers(self) -> None:
        result = compute_pooling_distances({1: _make_rider(1)}, {}, {10: 1})
        assert all(len(v) == 0 for v in result.values())

    def test_single_assignment_no_candidates(self) -> None:
        """One driver matched to one rider, no other riders -> no entries."""
        riders = {1: _make_rider(1, origin=(0.0, 0.0))}
        drivers = {10: _make_driver(10, origin=(1.0, 0.0))}
        result = compute_pooling_distances(riders, drivers, {10: 1})
        assert all(len(v) == 0 for v in result.values())

    def test_known_geometry(self) -> None:
        """Hand-verified pooling distances for a simple 2-rider, 1-driver case."""
        riders = {
            1: _make_rider(1, origin=(0.0, 0.0), destination=(10.0, 0.0)),
            2: _make_rider(2, origin=(3.0, 4.0), destination=(7.0, 0.0)),
        }
        drivers = {10: _make_driver(10, origin=(6.0, 0.0))}
        assignments = {10: 1}  # driver 10 matched to rider 1

        result = compute_pooling_distances(riders, drivers, assignments)

        key = (10, 1, 2)  # (driver, primary=1, secondary=2)

        # Route A: driver(6,0) -> primary(0,0) -> secondary(3,4)
        d_driver_primary = 6.0  # d((6,0), (0,0))
        d_primary_secondary = 5.0  # d((0,0), (3,4))
        np.testing.assert_allclose(result["pickup_primary_A"][key], d_driver_primary)
        np.testing.assert_allclose(
            result["pickup_secondary_A"][key], d_primary_secondary
        )

        # Route B: driver(6,0) -> secondary(3,4) -> primary(0,0)
        d_driver_secondary = math.sqrt(9 + 16)  # d((6,0), (3,4)) = 5.0
        d_secondary_primary = 5.0  # d((3,4), (0,0))
        np.testing.assert_allclose(
            result["pickup_secondary_B"][key], d_driver_secondary
        )
        np.testing.assert_allclose(result["pickup_primary_B"][key], d_secondary_primary)

    def test_has_all_four_keys(self) -> None:
        riders = {
            1: _make_rider(1, origin=(0.0, 0.0)),
            2: _make_rider(2, origin=(1.0, 1.0)),
        }
        drivers = {10: _make_driver(10, origin=(2.0, 2.0))}
        result = compute_pooling_distances(riders, drivers, {10: 1})
        assert set(result.keys()) == {
            "pickup_primary_A",
            "pickup_secondary_A",
            "pickup_secondary_B",
            "pickup_primary_B",
        }

    def test_multiple_assignments(self) -> None:
        """Two driver-rider pairs, each with one candidate secondary."""
        riders = {
            1: _make_rider(1, origin=(0.0, 0.0), destination=(5.0, 0.0)),
            2: _make_rider(2, origin=(10.0, 0.0), destination=(15.0, 0.0)),
            3: _make_rider(3, origin=(1.0, 0.0), destination=(6.0, 0.0)),
        }
        drivers = {
            10: _make_driver(10, origin=(0.0, 1.0)),
            20: _make_driver(20, origin=(10.0, 1.0)),
        }
        assignments = {10: 1, 20: 2}

        result = compute_pooling_distances(riders, drivers, assignments)

        # Driver 10 matched to rider 1, candidates are rider 2 and rider 3
        assert (10, 1, 2) in result["pickup_primary_A"]
        assert (10, 1, 3) in result["pickup_primary_A"]

        # Driver 20 matched to rider 2, candidates are rider 1 and rider 3
        assert (20, 2, 1) in result["pickup_primary_A"]
        assert (20, 2, 3) in result["pickup_primary_A"]

    def test_invalid_driver_in_assignments(self) -> None:
        """Assignment references a non-existent driver -- should skip gracefully."""
        riders = {1: _make_rider(1), 2: _make_rider(2, origin=(1.0, 1.0))}
        drivers = {10: _make_driver(10)}
        # Driver 999 does not exist
        result = compute_pooling_distances(riders, drivers, {999: 1})
        assert all(len(v) == 0 for v in result.values())

    def test_invalid_rider_in_assignments(self) -> None:
        """Assignment references a non-existent rider -- should skip gracefully."""
        riders = {1: _make_rider(1), 2: _make_rider(2, origin=(1.0, 1.0))}
        drivers = {10: _make_driver(10)}
        # Rider 999 does not exist
        result = compute_pooling_distances(riders, drivers, {10: 999})
        assert all(len(v) == 0 for v in result.values())


# ---------------------------------------------------------------------------
# Integration test
# ---------------------------------------------------------------------------

class TestIntegration:
    """End-to-end test: generate random riders/drivers, compute all distances,
    then verify pooling distances are consistent with the all-distances output."""

    def test_pooling_reuses_all_distances(self) -> None:
        rng = np.random.default_rng(77)
        num_riders, num_drivers = 6, 3

        riders = {}
        for i in range(num_riders):
            ox, oy = rng.uniform(0, 20, size=2)
            dx, dy = rng.uniform(0, 20, size=2)
            riders[i + 1] = _make_rider(
                i + 1, origin=(float(ox), float(oy)), destination=(float(dx), float(dy))
            )

        drivers = {}
        for j in range(num_drivers):
            x, y = rng.uniform(0, 20, size=2)
            drivers[j + 100] = _make_driver(j + 100, origin=(float(x), float(y)))

        # Assign first 3 riders to drivers
        assignments = {100: 1, 101: 2, 102: 3}

        dm = compute_all_distances(riders, drivers)
        pooling = compute_pooling_distances(riders, drivers, assignments)

        rider_idx = {rid: idx for idx, rid in enumerate(dm.rider_ids)}
        driver_idx = {did: idx for idx, did in enumerate(dm.driver_ids)}

        # Check every pooling entry against the all-distances matrices
        for (did, pid, cid), dist_val in pooling["pickup_primary_A"].items():
            pidx = rider_idx[pid]
            didx = driver_idx[did]
            expected = dm.rider_driver[pidx, didx]
            np.testing.assert_allclose(dist_val, expected, atol=1e-10)

        for (did, pid, cid), dist_val in pooling["pickup_secondary_A"].items():
            pidx = rider_idx[pid]
            cidx = rider_idx[cid]
            expected = dm.rider_rider_origin[pidx, cidx]
            np.testing.assert_allclose(dist_val, expected, atol=1e-10)

        for (did, pid, cid), dist_val in pooling["pickup_secondary_B"].items():
            cidx = rider_idx[cid]
            didx = driver_idx[did]
            expected = dm.rider_driver[cidx, didx]
            np.testing.assert_allclose(dist_val, expected, atol=1e-10)

        for (did, pid, cid), dist_val in pooling["pickup_primary_B"].items():
            cidx = rider_idx[cid]
            pidx = rider_idx[pid]
            expected = dm.rider_rider_origin[cidx, pidx]
            np.testing.assert_allclose(dist_val, expected, atol=1e-10)
