"""Tests for the Stage 2 Ride-Pooling MIP model.

Covers:
- Pure function unit tests (distance computation, feasibility, pruning)
- Integration tests with Gurobi (single pair, no candidates, multiple clusters)
- Edge cases (no unmatched riders, infeasible distances, no double-assignment)
"""

from __future__ import annotations

import os
import pytest
import numpy as np

from src.data_types import (
    Assignment,
    ClusterResult,
    DistanceMatrices,
    Driver,
    HailingInfo,
    Rider,
    ServiceType,
)
from src.speed_distribution import SpeedDistribution
from src.models.pooling_model import (
    RidePoolingModel,
    check_route_feasibility,
    compute_pooling_pair_distances,
    prune_infeasible_pairs,
    select_route_and_distances,
    build_cluster_model,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_rider(
    rider_id: int,
    origin: tuple[float, float] = (0.0, 0.0),
    destination: tuple[float, float] = (5.0, 5.0),
    patience: float = 10.0,
    reward: float = 40.0,
    reward_discounted: float = 34.0,
    arrival_time: float = 0.0,
) -> Rider:
    """Create a Rider with sensible defaults."""
    dx = destination[0] - origin[0]
    dy = destination[1] - origin[1]
    trip_dist = (dx * dx + dy * dy) ** 0.5
    return Rider(
        id=rider_id,
        arrival_time=arrival_time,
        patience=patience,
        origin=origin,
        destination=destination,
        trip_distance=trip_dist,
        reward=reward,
        reward_discounted=reward_discounted,
    )


def _make_driver(
    driver_id: int,
    origin: tuple[float, float] = (0.0, 0.0),
    speed: float = 4.0,
    arrival_time: float = 0.0,
) -> Driver:
    """Create a Driver with sensible defaults."""
    return Driver(
        id=driver_id,
        arrival_time=arrival_time,
        speed=speed,
        origin=origin,
        wait_time=5.0,
    )


def _make_speed_dist() -> SpeedDistribution:
    """Create a small 3-level speed distribution for testing."""
    # Levels: [5, 3, 1] min/km (descending = slowest first)
    # CDF: [1.0, 0.8, 0.3]
    return SpeedDistribution(
        speed_levels=[5.0, 3.0, 1.0],
        cdf_values=[1.0, 0.8, 0.3],
    )


def _make_distance_matrices(
    riders: dict[int, Rider],
    drivers: dict[int, Driver],
) -> DistanceMatrices:
    """Build DistanceMatrices from riders and drivers using Euclidean distance."""
    rider_ids = sorted(riders.keys())
    driver_ids = sorted(drivers.keys())
    num_riders = len(rider_ids)
    num_drivers = len(driver_ids)

    rider_origins = np.array([riders[rid].origin for rid in rider_ids])
    rider_dests = np.array([riders[rid].destination for rid in rider_ids])
    driver_origins = np.array([drivers[did].origin for did in driver_ids])

    def _pdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        if a.shape[0] == 0 or b.shape[0] == 0:
            return np.empty((a.shape[0], b.shape[0]))
        diff = a[:, np.newaxis, :] - b[np.newaxis, :, :]
        return np.sqrt(np.sum(diff ** 2, axis=2))

    rider_driver = _pdist(rider_origins, driver_origins)
    rider_rider_origin = _pdist(rider_origins, rider_origins)
    rider_rider_dest = _pdist(rider_dests, rider_dests)
    driver_rider_dest = _pdist(driver_origins, rider_dests)
    rider_origin_to_dest = _pdist(rider_dests, rider_origins)
    trip_distances = np.sqrt(np.sum((rider_origins - rider_dests) ** 2, axis=1))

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


def _make_hailing_info_single_cluster(
    matched_pairs: dict[int, int],
    all_rider_ids: list[int],
    all_driver_ids: list[int],
    riders: dict[int, Rider],
    r_bar_values: dict[int, float] | None = None,
) -> HailingInfo:
    """Build HailingInfo for a single-cluster scenario.

    Args:
        matched_pairs: rider_id -> driver_id from Stage 1 hailing.
        all_rider_ids: All rider IDs.
        all_driver_ids: All driver IDs (not all may be matched).
        riders: Rider dict.
        r_bar_values: Optional override for expected revenue baseline.
    """
    sol_hailing = dict(matched_pairs)
    driver_to_rider = {did: rid for rid, did in matched_pairs.items()}

    matched_set = set(matched_pairs.keys())
    matched_riders = [list(matched_set)]
    unmatched_riders = [[rid for rid in all_rider_ids if rid not in matched_set]]
    cluster_drivers = [list(driver_to_rider.keys())]

    if r_bar_values is None:
        r_bar_values = {
            rid: riders[rid].reward * 0.8 for rid in matched_set
        }

    return HailingInfo(
        sol_hailing=sol_hailing,
        r_bar=r_bar_values,
        cluster_drivers=cluster_drivers,
        matched_riders=matched_riders,
        unmatched_riders=unmatched_riders,
        driver_to_rider=driver_to_rider,
    )


def _make_cluster_result_single(rider_ids: list[int]) -> ClusterResult:
    """Single-cluster ClusterResult."""
    num_riders = len(rider_ids)
    labels = np.zeros(num_riders, dtype=np.intp)
    indicator = {(rid, 0): 1 for rid in rider_ids}
    return ClusterResult(
        num_clusters=1,
        cluster_labels=labels,
        cluster_members=[list(rider_ids)],
        vehicles_per_cluster=[len(rider_ids)],
        indicator_matrix=indicator,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def gurobi_available():
    """Skip test if Gurobi is not available."""
    try:
        os.environ.setdefault(
            "GRB_LICENSE_FILE",
            os.path.expanduser("~/software/gurobi1200/linux64/gurobi.lic"),
        )
        import gurobipy as gp
        env = gp.Env()
        env.dispose()
        return True
    except Exception:
        pytest.skip("Gurobi not available or not licensed")


# ===========================================================================
# Unit tests for pure functions
# ===========================================================================


class TestComputePoolingPairDistances:
    """Tests for compute_pooling_pair_distances."""

    def test_symmetric_riders(self):
        """When primary and secondary are equidistant from driver."""
        primary = _make_rider(1, origin=(1.0, 0.0))
        secondary = _make_rider(2, origin=(-1.0, 0.0))
        driver = _make_driver(1, origin=(0.0, 0.0))

        dp_a, ds_a, dp_b, ds_b = compute_pooling_pair_distances(
            secondary, driver, primary,
            rider_driver_dist=1.0,
            primary_driver_dist=1.0,
            inter_rider_dist=2.0,
        )
        # Route A: driver(0,0)->primary(1,0)->secondary(-1,0)
        assert dp_a == pytest.approx(1.0)
        assert ds_a == pytest.approx(3.0)  # 1.0 + 2.0

        # Route B: driver(0,0)->secondary(-1,0)->primary(1,0)
        assert dp_b == pytest.approx(3.0)  # 1.0 + 2.0
        assert ds_b == pytest.approx(1.0)

    def test_close_secondary(self):
        """Secondary rider is very close to the driver."""
        primary = _make_rider(1, origin=(2.0, 0.0))
        secondary = _make_rider(2, origin=(0.1, 0.0))
        driver = _make_driver(1, origin=(0.0, 0.0))

        dp_a, ds_a, dp_b, ds_b = compute_pooling_pair_distances(
            secondary, driver, primary,
            rider_driver_dist=0.1,
            primary_driver_dist=2.0,
            inter_rider_dist=1.9,
        )
        assert dp_a == pytest.approx(2.0)
        assert ds_a == pytest.approx(3.9)
        assert dp_b == pytest.approx(2.0)  # 0.1 + 1.9
        assert ds_b == pytest.approx(0.1)


class TestCheckRouteFeasibility:
    """Tests for check_route_feasibility."""

    def test_feasible_route(self):
        """Both riders can be picked up in time."""
        assert check_route_feasibility(
            dist_primary=1.0,
            dist_secondary=2.0,
            patience_primary=5.0,
            patience_secondary=10.0,
            best_speed=1.0,
        ) is True

    def test_primary_infeasible(self):
        """Primary rider cannot be picked up in time."""
        assert check_route_feasibility(
            dist_primary=6.0,
            dist_secondary=2.0,
            patience_primary=5.0,
            patience_secondary=10.0,
            best_speed=1.0,
        ) is False

    def test_secondary_infeasible(self):
        """Secondary rider cannot be picked up in time."""
        assert check_route_feasibility(
            dist_primary=1.0,
            dist_secondary=11.0,
            patience_primary=5.0,
            patience_secondary=10.0,
            best_speed=1.0,
        ) is False

    def test_exact_boundary(self):
        """Exactly at the patience boundary (should be feasible)."""
        assert check_route_feasibility(
            dist_primary=5.0,
            dist_secondary=10.0,
            patience_primary=5.0,
            patience_secondary=10.0,
            best_speed=1.0,
        ) is True

    def test_zero_distance(self):
        """Zero distance is always feasible."""
        assert check_route_feasibility(
            dist_primary=0.0,
            dist_secondary=0.0,
            patience_primary=1.0,
            patience_secondary=1.0,
            best_speed=5.0,
        ) is True


class TestSelectRouteAndDistances:
    """Tests for select_route_and_distances (feasibility-then-cost selection).

    New signature takes the four route distances plus per-route feasibility
    flags and returns the selected (dist_matched, dist_unmatched), or None if
    neither ordering is feasible. The previous tests encoded the buggy
    proximity-only rule (ignoring feasibility); they are replaced here to
    match the fixed contract described in the manuscript.
    """

    def test_both_feasible_primary_closer(self):
        """Both feasible, Route A shorter total => Route A."""
        # pd=1, rd=3, it=2 => A:(1,3) total=3 ; B:(5,3) total=5
        dm, du = select_route_and_distances(
            dist_primary_a=1.0, dist_secondary_a=3.0,
            dist_primary_b=5.0, dist_secondary_b=3.0,
            feasible_a=True, feasible_b=True,
        )
        assert dm == pytest.approx(1.0)
        assert du == pytest.approx(3.0)

    def test_both_feasible_secondary_closer(self):
        """Both feasible, Route B shorter total => Route B."""
        # pd=3, rd=1, it=2 => A:(3,5) total=5 ; B:(3,1) total=3
        dm, du = select_route_and_distances(
            dist_primary_a=3.0, dist_secondary_a=5.0,
            dist_primary_b=3.0, dist_secondary_b=1.0,
            feasible_a=True, feasible_b=True,
        )
        assert dm == pytest.approx(3.0)
        assert du == pytest.approx(1.0)

    def test_tie_prefers_primary_first(self):
        """Equal total distance => Route A (primary first)."""
        # pd=2, rd=2, it=1 => A:(2,3) total=3 ; B:(3,2) total=3 -> tie
        dm, du = select_route_and_distances(
            dist_primary_a=2.0, dist_secondary_a=3.0,
            dist_primary_b=3.0, dist_secondary_b=2.0,
            feasible_a=True, feasible_b=True,
        )
        assert dm == pytest.approx(2.0)
        assert du == pytest.approx(3.0)

    def test_only_route_a_feasible_overrides_proximity(self):
        """Route B has smaller total (proximity) but is infeasible => Route A.

        This is the regression guard for the audit bug: the cheaper-total
        ordering must NOT be selected when it cannot meet patience.
        """
        # A:(2.8, 8.1) total=8.1 ; B:(7.8, 2.5) total=7.8 (smaller, but infeasible)
        dm, du = select_route_and_distances(
            dist_primary_a=2.8, dist_secondary_a=8.1,
            dist_primary_b=7.8, dist_secondary_b=2.5,
            feasible_a=True, feasible_b=False,
        )
        assert dm == pytest.approx(2.8)
        assert du == pytest.approx(8.1)

    def test_only_route_b_feasible(self):
        """Only Route B feasible => Route B regardless of total distance."""
        dm, du = select_route_and_distances(
            dist_primary_a=1.0, dist_secondary_a=3.0,
            dist_primary_b=5.0, dist_secondary_b=3.0,
            feasible_a=False, feasible_b=True,
        )
        assert dm == pytest.approx(5.0)
        assert du == pytest.approx(3.0)

    def test_neither_feasible_returns_none(self):
        """Neither ordering feasible => None (pair pruned)."""
        result = select_route_and_distances(
            dist_primary_a=1.0, dist_secondary_a=3.0,
            dist_primary_b=5.0, dist_secondary_b=3.0,
            feasible_a=False, feasible_b=False,
        )
        assert result is None


class TestPruneInfeasiblePairs:
    """Tests for prune_infeasible_pairs."""

    def test_all_feasible(self):
        """Close riders and generous patience => all pairs feasible."""
        # Primary rider 1 matched to driver 1; secondary rider 2 unmatched
        riders = {
            1: _make_rider(1, origin=(0.5, 0.0), patience=20.0),
            2: _make_rider(2, origin=(0.5, 0.5), patience=20.0),
        }
        drivers = {1: _make_driver(1, origin=(0.0, 0.0))}
        distances = _make_distance_matrices(riders, drivers)

        feasible, dm, du = prune_infeasible_pairs(
            unmatched_riders=[2],
            matched_drivers=[1],
            riders=riders,
            drivers=drivers,
            driver_to_rider={1: 1},
            distances=distances,
            best_speed=1.0,
            match_time=0.0,
        )
        assert len(feasible) == 1
        assert feasible[0] == (2, 1)
        assert (2, 1) in dm
        assert (2, 1) in du

    def test_all_infeasible(self):
        """Riders too far apart with tight patience => no feasible pairs."""
        riders = {
            1: _make_rider(1, origin=(0.0, 0.0), patience=0.5),
            2: _make_rider(2, origin=(10.0, 10.0), patience=0.5),
        }
        drivers = {1: _make_driver(1, origin=(0.0, 0.0))}
        distances = _make_distance_matrices(riders, drivers)

        feasible, dm, du = prune_infeasible_pairs(
            unmatched_riders=[2],
            matched_drivers=[1],
            riders=riders,
            drivers=drivers,
            driver_to_rider={1: 1},
            distances=distances,
            best_speed=1.0,
            match_time=0.0,
        )
        assert len(feasible) == 0

    def test_empty_unmatched(self):
        """No unmatched riders => no pairs."""
        riders = {1: _make_rider(1)}
        drivers = {1: _make_driver(1)}
        distances = _make_distance_matrices(riders, drivers)

        feasible, _, _ = prune_infeasible_pairs(
            unmatched_riders=[],
            matched_drivers=[1],
            riders=riders,
            drivers=drivers,
            driver_to_rider={1: 1},
            distances=distances,
            best_speed=1.0,
            match_time=0.0,
        )
        assert len(feasible) == 0

    def test_patience_with_match_time(self):
        """Remaining patience accounts for elapsed time since arrival."""
        # Rider 1 arrived at t=0 with patience=3. At match_time=2, remaining=1.
        # Rider 2 arrived at t=0 with patience=3. At match_time=2, remaining=1.
        # With distance ~1.0 km and best_speed=1 min/km:
        #   pickup time = 1*1 = 1 min <= 1 min patience => feasible
        riders = {
            1: _make_rider(1, origin=(0.5, 0.0), patience=3.0, arrival_time=0.0),
            2: _make_rider(2, origin=(0.5, 0.5), patience=3.0, arrival_time=0.0),
        }
        drivers = {1: _make_driver(1, origin=(0.0, 0.0))}
        distances = _make_distance_matrices(riders, drivers)

        # At match_time=2.5: remaining patience for each = 0.5 min
        # Distance from driver to rider 1 ~ 0.5 km => 0.5*1 = 0.5 min <= 0.5 OK
        # But distance from rider 1 to rider 2 ~ 0.5 km => total secondary = 0.5 + 0.5 = 1.0 => 1.0*1 = 1.0 > 0.5 FAIL
        # And route B: dist to rider 2 ~ 0.71 => 0.71 > 0.5 FAIL
        feasible_late, _, _ = prune_infeasible_pairs(
            unmatched_riders=[2],
            matched_drivers=[1],
            riders=riders,
            drivers=drivers,
            driver_to_rider={1: 1},
            distances=distances,
            best_speed=1.0,
            match_time=2.5,
        )
        assert len(feasible_late) == 0


# ===========================================================================
# Integration tests with Gurobi
# ===========================================================================


class TestBuildClusterModel:
    """Tests for building individual cluster models."""

    def test_no_feasible_pairs_returns_none(self, gurobi_available):
        """Empty feasible pairs => None model."""
        model = build_cluster_model(
            cluster_idx=0,
            unmatched_riders=[],
            matched_drivers=[],
            riders={},
            driver_to_rider={},
            feasible_pairs=[],
            dist_matched={},
            dist_unmatched={},
            speed_levels=[5.0, 3.0, 1.0],
            cdf_values=[1.0, 0.8, 0.3],
            r_bar={},
            match_time=0.0,
        )
        assert model is None

    def test_single_pair_model_has_variables(self, gurobi_available):
        """Single feasible pair creates a solvable model."""
        riders = {
            1: _make_rider(1, origin=(0.5, 0.0), patience=20.0),
            2: _make_rider(2, origin=(0.5, 0.5), patience=20.0),
        }
        speed_levels = [5.0, 3.0, 1.0]
        cdf_values = [1.0, 0.8, 0.3]

        model = build_cluster_model(
            cluster_idx=0,
            unmatched_riders=[2],
            matched_drivers=[1],
            riders=riders,
            driver_to_rider={1: 1},
            feasible_pairs=[(2, 1)],
            dist_matched={(2, 1): 0.5},
            dist_unmatched={(2, 1): 1.0},
            speed_levels=speed_levels,
            cdf_values=cdf_values,
            r_bar={1: 32.0},
            match_time=0.0,
        )
        assert model is not None
        assert model.NumVars > 0
        assert model.NumConstrs > 0


class TestRidePoolingModelNoUnmatched:
    """Test that the model handles no unmatched riders gracefully."""

    def test_empty_solution(self, gurobi_available):
        """All riders matched in Stage 1 => empty pooling solution."""
        riders = {
            1: _make_rider(1, origin=(0.5, 0.0), patience=10.0),
            2: _make_rider(2, origin=(-0.5, 0.0), patience=10.0),
        }
        drivers = {
            1: _make_driver(1, origin=(0.0, 0.0)),
            2: _make_driver(2, origin=(0.0, 0.5)),
        }
        distances = _make_distance_matrices(riders, drivers)
        cluster_result = _make_cluster_result_single([1, 2])

        # Both riders matched
        hailing_info = HailingInfo(
            sol_hailing={1: 1, 2: 2},
            r_bar={1: 32.0, 2: 30.0},
            cluster_drivers=[[1, 2]],
            matched_riders=[[1, 2]],
            unmatched_riders=[[]],
            driver_to_rider={1: 1, 2: 2},
        )

        speed_dist = _make_speed_dist()
        model = RidePoolingModel()
        model.build(
            hailing_info=hailing_info,
            cluster_result=cluster_result,
            distances=distances,
            riders=riders,
            drivers=drivers,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        ok = model.solve()
        assert ok is True
        assignments = model.extract_solution()
        assert len(assignments) == 0


class TestRidePoolingModelSinglePair:
    """Test the model with a single feasible (unmatched, driver) pair."""

    def test_single_feasible_pair_gets_assigned(self, gurobi_available):
        """One unmatched rider close to one matched driver => pooling match."""
        # Rider 1: primary, matched to driver 1
        # Rider 2: unmatched, close to driver 1
        riders = {
            1: _make_rider(1, origin=(0.2, 0.0), patience=20.0,
                           reward=40.0, reward_discounted=34.0),
            2: _make_rider(2, origin=(0.3, 0.0), patience=20.0,
                           reward=38.0, reward_discounted=32.3),
        }
        drivers = {1: _make_driver(1, origin=(0.0, 0.0))}
        distances = _make_distance_matrices(riders, drivers)
        cluster_result = _make_cluster_result_single([1, 2])

        hailing_info = HailingInfo(
            sol_hailing={1: 1},
            r_bar={1: 20.0},
            cluster_drivers=[[1]],
            matched_riders=[[1]],
            unmatched_riders=[[2]],
            driver_to_rider={1: 1},
        )

        speed_dist = _make_speed_dist()
        model = RidePoolingModel()
        model.build(
            hailing_info=hailing_info,
            cluster_result=cluster_result,
            distances=distances,
            riders=riders,
            drivers=drivers,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        ok = model.solve()
        assert ok is True

        assignments = model.extract_solution()
        assert len(assignments) == 1
        a = assignments[0]
        assert a.rider_id == 2
        assert a.driver_id == 1
        assert a.service_type == ServiceType.POOLING
        assert a.pooling_partner_id == 1  # primary rider


class TestRidePoolingModelInfeasiblePair:
    """Test that infeasible pairs produce no pooling assignment."""

    def test_too_far_produces_no_assignment(self, gurobi_available):
        """Unmatched rider too far from driver => no pooling."""
        riders = {
            1: _make_rider(1, origin=(0.0, 0.0), patience=2.0),
            2: _make_rider(2, origin=(50.0, 50.0), patience=2.0),
        }
        drivers = {1: _make_driver(1, origin=(0.0, 0.0))}
        distances = _make_distance_matrices(riders, drivers)
        cluster_result = _make_cluster_result_single([1, 2])

        hailing_info = HailingInfo(
            sol_hailing={1: 1},
            r_bar={1: 20.0},
            cluster_drivers=[[1]],
            matched_riders=[[1]],
            unmatched_riders=[[2]],
            driver_to_rider={1: 1},
        )

        speed_dist = _make_speed_dist()
        model = RidePoolingModel()
        model.build(
            hailing_info=hailing_info,
            cluster_result=cluster_result,
            distances=distances,
            riders=riders,
            drivers=drivers,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        ok = model.solve()
        assert ok is True

        assignments = model.extract_solution()
        assert len(assignments) == 0


class TestRidePoolingModelMultipleClusters:
    """Test independent per-cluster solving."""

    def test_two_clusters_independent(self, gurobi_available):
        """Two clusters solved independently; assignments don't cross clusters."""
        # Cluster 0: rider 1 (matched to driver 1), rider 2 (unmatched, close)
        # Cluster 1: rider 3 (matched to driver 2), rider 4 (unmatched, far => infeasible)
        riders = {
            1: _make_rider(1, origin=(0.2, 0.0), patience=20.0,
                           reward=40.0, reward_discounted=34.0),
            2: _make_rider(2, origin=(0.3, 0.0), patience=20.0,
                           reward=38.0, reward_discounted=32.3),
            3: _make_rider(3, origin=(10.0, 10.0), patience=20.0,
                           reward=42.0, reward_discounted=35.7),
            4: _make_rider(4, origin=(90.0, 90.0), patience=1.0,
                           reward=35.0, reward_discounted=29.75),
        }
        drivers = {
            1: _make_driver(1, origin=(0.0, 0.0)),
            2: _make_driver(2, origin=(10.0, 10.0)),
        }

        distances = _make_distance_matrices(riders, drivers)

        # Two clusters
        cluster_result = ClusterResult(
            num_clusters=2,
            cluster_labels=np.array([0, 0, 1, 1]),
            cluster_members=[[1, 2], [3, 4]],
            vehicles_per_cluster=[1, 1],
            indicator_matrix={
                (1, 0): 1, (1, 1): 0,
                (2, 0): 1, (2, 1): 0,
                (3, 0): 0, (3, 1): 1,
                (4, 0): 0, (4, 1): 1,
            },
        )

        hailing_info = HailingInfo(
            sol_hailing={1: 1, 3: 2},
            r_bar={1: 20.0, 3: 22.0},
            cluster_drivers=[[1], [2]],
            matched_riders=[[1], [3]],
            unmatched_riders=[[2], [4]],
            driver_to_rider={1: 1, 2: 3},
        )

        speed_dist = _make_speed_dist()
        model = RidePoolingModel()
        model.build(
            hailing_info=hailing_info,
            cluster_result=cluster_result,
            distances=distances,
            riders=riders,
            drivers=drivers,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        ok = model.solve()
        assert ok is True

        assignments = model.extract_solution()

        # Cluster 0: rider 2 should be pooled with driver 1
        cluster_0_assigns = [a for a in assignments if a.cluster_id == 0]
        assert len(cluster_0_assigns) == 1
        assert cluster_0_assigns[0].rider_id == 2
        assert cluster_0_assigns[0].driver_id == 1

        # Cluster 1: rider 4 is too far, no assignment
        cluster_1_assigns = [a for a in assignments if a.cluster_id == 1]
        assert len(cluster_1_assigns) == 0


class TestNoDoubleAssignment:
    """Verify that no rider or driver is double-assigned."""

    def test_two_unmatched_one_driver(self, gurobi_available):
        """Two unmatched riders, one matched driver => at most 1 pooled."""
        riders = {
            1: _make_rider(1, origin=(0.2, 0.0), patience=20.0,
                           reward=40.0, reward_discounted=34.0),
            2: _make_rider(2, origin=(0.3, 0.0), patience=20.0,
                           reward=38.0, reward_discounted=32.3),
            3: _make_rider(3, origin=(0.4, 0.0), patience=20.0,
                           reward=36.0, reward_discounted=30.6),
        }
        drivers = {1: _make_driver(1, origin=(0.0, 0.0))}
        distances = _make_distance_matrices(riders, drivers)
        cluster_result = _make_cluster_result_single([1, 2, 3])

        hailing_info = HailingInfo(
            sol_hailing={1: 1},
            r_bar={1: 20.0},
            cluster_drivers=[[1]],
            matched_riders=[[1]],
            unmatched_riders=[[2, 3]],
            driver_to_rider={1: 1},
        )

        speed_dist = _make_speed_dist()
        model = RidePoolingModel()
        model.build(
            hailing_info=hailing_info,
            cluster_result=cluster_result,
            distances=distances,
            riders=riders,
            drivers=drivers,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        ok = model.solve()
        assert ok is True

        assignments = model.extract_solution()
        # At most 1 assignment (driver can accept at most 1 pooled rider)
        assert len(assignments) <= 1

        if assignments:
            # Verify no double-assignment of riders
            assigned_riders = [a.rider_id for a in assignments]
            assert len(assigned_riders) == len(set(assigned_riders))

            # Verify no double-assignment of drivers
            assigned_drivers = [a.driver_id for a in assignments]
            assert len(assigned_drivers) == len(set(assigned_drivers))

    def test_two_unmatched_two_drivers(self, gurobi_available):
        """Two unmatched riders, two matched drivers => each unmatched to at most 1 driver."""
        riders = {
            1: _make_rider(1, origin=(0.2, 0.0), patience=20.0,
                           reward=40.0, reward_discounted=34.0),
            2: _make_rider(2, origin=(0.3, 0.0), patience=20.0,
                           reward=40.0, reward_discounted=34.0),
            3: _make_rider(3, origin=(0.3, 0.1), patience=20.0,
                           reward=38.0, reward_discounted=32.3),
            4: _make_rider(4, origin=(0.4, 0.1), patience=20.0,
                           reward=36.0, reward_discounted=30.6),
        }
        drivers = {
            1: _make_driver(1, origin=(0.0, 0.0)),
            2: _make_driver(2, origin=(0.1, 0.0)),
        }
        distances = _make_distance_matrices(riders, drivers)
        cluster_result = _make_cluster_result_single([1, 2, 3, 4])

        hailing_info = HailingInfo(
            sol_hailing={1: 1, 2: 2},
            r_bar={1: 20.0, 2: 20.0},
            cluster_drivers=[[1, 2]],
            matched_riders=[[1, 2]],
            unmatched_riders=[[3, 4]],
            driver_to_rider={1: 1, 2: 2},
        )

        speed_dist = _make_speed_dist()
        model = RidePoolingModel()
        model.build(
            hailing_info=hailing_info,
            cluster_result=cluster_result,
            distances=distances,
            riders=riders,
            drivers=drivers,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        ok = model.solve()
        assert ok is True

        assignments = model.extract_solution()

        # Each rider assigned at most once
        rider_ids = [a.rider_id for a in assignments]
        assert len(rider_ids) == len(set(rider_ids))

        # Each driver assigned at most once
        driver_ids = [a.driver_id for a in assignments]
        assert len(driver_ids) == len(set(driver_ids))


class TestSolveStats:
    """Test get_solve_stats returns meaningful values."""

    def test_stats_after_solve(self, gurobi_available):
        """Solve stats reflect actual solving."""
        riders = {
            1: _make_rider(1, origin=(0.2, 0.0), patience=20.0,
                           reward=40.0, reward_discounted=34.0),
            2: _make_rider(2, origin=(0.3, 0.0), patience=20.0,
                           reward=38.0, reward_discounted=32.3),
        }
        drivers = {1: _make_driver(1, origin=(0.0, 0.0))}
        distances = _make_distance_matrices(riders, drivers)
        cluster_result = _make_cluster_result_single([1, 2])

        hailing_info = HailingInfo(
            sol_hailing={1: 1},
            r_bar={1: 20.0},
            cluster_drivers=[[1]],
            matched_riders=[[1]],
            unmatched_riders=[[2]],
            driver_to_rider={1: 1},
        )

        speed_dist = _make_speed_dist()
        model = RidePoolingModel()
        model.build(
            hailing_info=hailing_info,
            cluster_result=cluster_result,
            distances=distances,
            riders=riders,
            drivers=drivers,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        model.solve()
        stats = model.get_solve_stats()

        assert stats["status"] == "solved"
        assert stats["solve_time"] >= 0.0
        assert stats["num_clusters"] == 1
        assert len(stats["per_cluster_times"]) == 1
        assert len(stats["per_cluster_gaps"]) == 1

    def test_extract_before_solve_raises(self, gurobi_available):
        """Calling extract_solution() before solve() raises RuntimeError."""
        model = RidePoolingModel()
        with pytest.raises(RuntimeError, match="Must call solve"):
            model.extract_solution()


class TestPoolingAssignmentServiceType:
    """Verify that all pooling assignments have correct ServiceType."""

    def test_service_type_is_pooling(self, gurobi_available):
        """All returned assignments must be ServiceType.POOLING."""
        riders = {
            1: _make_rider(1, origin=(0.2, 0.0), patience=20.0,
                           reward=40.0, reward_discounted=34.0),
            2: _make_rider(2, origin=(0.3, 0.0), patience=20.0,
                           reward=38.0, reward_discounted=32.3),
        }
        drivers = {1: _make_driver(1, origin=(0.0, 0.0))}
        distances = _make_distance_matrices(riders, drivers)
        cluster_result = _make_cluster_result_single([1, 2])

        hailing_info = HailingInfo(
            sol_hailing={1: 1},
            r_bar={1: 20.0},
            cluster_drivers=[[1]],
            matched_riders=[[1]],
            unmatched_riders=[[2]],
            driver_to_rider={1: 1},
        )

        speed_dist = _make_speed_dist()
        model = RidePoolingModel()
        model.build(
            hailing_info=hailing_info,
            cluster_result=cluster_result,
            distances=distances,
            riders=riders,
            drivers=drivers,
            speed_dist=speed_dist,
            match_time=0.0,
        )
        model.solve()
        for a in model.extract_solution():
            assert a.service_type == ServiceType.POOLING
