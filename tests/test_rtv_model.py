"""Unit and integration tests for Model_RTV (src/models/rtv_model.py).

The tests validate:
  * deterministic pick-up feasibility at E[V],
  * pair-ordering selection (both orderings, delay-minimising tie-break),
  * benefit accounting (full fare solo, theta-discounted pooled),
  * the set-packing ILP against hand-computed optima,
  * assignment extraction conventions (primary HAILING / secondary POOLING),
  * graph-size / timeout bookkeeping,
  * the end-to-end runner on a generated instance.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.config import default_instance_config
from src.data_types import DistanceMatrices, Driver, Rider, ServiceType
from src.distances import compute_all_distances
from src.instance_generator import generate_static_instance
from src.speed_distribution import SpeedDistribution
from src.models.rtv_model import (
    RTVDispatchModel,
    RTVTrip,
    build_rtv_trips,
    build_rv_graph,
    evaluate_pair_ordering,
    is_pairwise_shareable,
    is_reachable,
    pooled_benefit,
    remaining_patience,
    run_rtv_dispatch,
    solo_benefit,
    solve_assignment_ilp,
    trips_to_assignments,
)


# ---------------------------------------------------------------------------
# Fixtures / builders
# ---------------------------------------------------------------------------

def _rider(rid: int, origin, dest, patience, reward=100.0, arrival=0.0) -> Rider:
    tx = float(np.hypot(origin[0] - dest[0], origin[1] - dest[1]))
    return Rider(
        id=rid,
        arrival_time=arrival,
        patience=patience,
        origin=origin,
        destination=dest,
        trip_distance=tx,
        reward=reward,
        reward_discounted=0.85 * reward,
    )


def _driver(did: int, origin, speed=4.0, arrival=0.0) -> Driver:
    return Driver(id=did, arrival_time=arrival, speed=speed, origin=origin, wait_time=5.0)


# ---------------------------------------------------------------------------
# Pure-helper tests
# ---------------------------------------------------------------------------

def test_remaining_patience_accounts_for_wait():
    rider = _rider(1, (0, 0), (5, 0), patience=10.0, arrival=2.0)
    assert remaining_patience(rider, match_time=5.0) == pytest.approx(7.0)


def test_is_reachable_boundary():
    # distance * E[V] exactly equals patience -> feasible (within tolerance).
    assert is_reachable(pickup_distance=2.0, patience_rem=8.0, expected_speed=4.0)
    assert not is_reachable(pickup_distance=2.01, patience_rem=8.0, expected_speed=4.0)


def test_solo_and_pooled_benefit():
    assert solo_benefit(100.0) == 100.0
    assert pooled_benefit(100.0, 80.0, discount=0.85) == pytest.approx(0.85 * 180.0)


def test_pair_ordering_infeasible_returns_none():
    # Both riders very far given tiny patience -> no ordering feasible.
    out = evaluate_pair_ordering(
        driver_to_a=10.0, driver_to_b=10.0, inter_ab=10.0,
        patience_a=1.0, patience_b=1.0, expected_speed=4.0,
    )
    assert out is None


def test_pair_ordering_picks_lower_total_distance():
    # A-first total = 1 + (1+2) = 4 ; B-first total = 3 + (3+2) = 8.
    # Both feasible with generous patience -> A-first must win.
    out = evaluate_pair_ordering(
        driver_to_a=1.0, driver_to_b=3.0, inter_ab=2.0,
        patience_a=100.0, patience_b=100.0, expected_speed=1.0,
    )
    assert out is not None
    (first_ph, first_dist), (second_ph, second_dist) = out
    assert first_ph == 0  # placeholder 0 = rider "a" picked first
    assert first_dist == pytest.approx(1.0)
    assert second_dist == pytest.approx(3.0)


def test_pair_ordering_selects_feasible_when_only_one_order_works():
    # A-first: b leg = driver_to_a + inter = 1 + 9 = 10 -> *1 = 10 > patience_b(5): infeasible.
    # B-first: a leg = driver_to_b + inter = 1 + 9 = 10 -> *1 = 10 > patience_a(5): infeasible.
    out = evaluate_pair_ordering(
        driver_to_a=1.0, driver_to_b=1.0, inter_ab=9.0,
        patience_a=5.0, patience_b=5.0, expected_speed=1.0,
    )
    assert out is None
    # Now make B reachable-second: shrink inter so only one order fits patience.
    out2 = evaluate_pair_ordering(
        driver_to_a=1.0, driver_to_b=6.0, inter_ab=3.0,
        patience_a=5.0, patience_b=100.0, expected_speed=1.0,
    )
    # A-first: a=1<=5 ok, b=1+3=4<=100 ok -> feasible. B-first: b=6<=100 ok,
    # a=6+3=9 > 5 -> infeasible. So only A-first works.
    assert out2 is not None
    (first_ph, _), _ = out2
    assert first_ph == 0


def test_is_pairwise_shareable():
    assert is_pairwise_shareable(inter_ab=1.0, patience_a=10.0, patience_b=1.0, expected_speed=4.0)
    assert not is_pairwise_shareable(inter_ab=5.0, patience_a=1.0, patience_b=1.0, expected_speed=4.0)


# ---------------------------------------------------------------------------
# Graph-construction tests
# ---------------------------------------------------------------------------

def _tiny_scene():
    """Two riders near the origin, one driver at the origin, E[V]=4 via 1 pt dist."""
    riders = {
        1: _rider(1, (0.1, 0.0), (5.0, 0.0), patience=10.0, reward=100.0),
        2: _rider(2, (0.0, 0.2), (0.0, 5.0), patience=10.0, reward=80.0),
    }
    drivers = {1: _driver(1, (0.0, 0.0))}
    distances = compute_all_distances(riders, drivers)
    speed = SpeedDistribution(speed_levels=[4.001, 4.0], cdf_values=[1.0, 1.0])  # E[V]=4
    return riders, drivers, distances, speed


def test_build_rv_graph_edges():
    riders, drivers, distances, speed = _tiny_scene()
    graph = build_rv_graph(
        [1, 2], [1], distances, riders, match_time=0.0,
        expected_speed=speed.expected_speed,
    )
    # Both riders are within ~0.1-0.2 km of the driver, patience 10, E[V]=4 ->
    # need dist <= 2.5 km. Both reachable.
    assert (1, 1) in graph.rider_vehicle
    assert (2, 1) in graph.rider_vehicle
    assert set(graph.reachable_riders[1]) == {1, 2}
    # Riders are ~0.22 km apart -> shareable.
    assert frozenset((1, 2)) in graph.rider_rider


def test_build_rtv_trips_sizes_and_benefit():
    riders, drivers, distances, speed = _tiny_scene()
    graph = build_rv_graph([1, 2], [1], distances, riders, 0.0, speed.expected_speed)
    trips, timed_out, processed = build_rtv_trips(
        [1], graph, distances, riders, 0.0, speed.expected_speed, discount=0.85,
    )
    assert not timed_out
    assert processed == 1
    solos = [t for t in trips if not t.is_pooled]
    pools = [t for t in trips if t.is_pooled]
    assert len(solos) == 2
    assert len(pools) == 1
    # Pooled benefit = 0.85 * (100 + 80).
    assert pools[0].benefit == pytest.approx(0.85 * 180.0)
    # Solo benefits are full fares.
    assert {round(t.benefit, 3) for t in solos} == {100.0, 80.0}


def test_build_rtv_trips_timeout_records_partial():
    riders, drivers, distances, speed = _tiny_scene()
    graph = build_rv_graph([1, 2], [1], distances, riders, 0.0, speed.expected_speed)
    # Zero budget -> abort immediately, no vehicles processed.
    trips, timed_out, processed = build_rtv_trips(
        [1], graph, distances, riders, 0.0, speed.expected_speed,
        discount=0.85, graph_time_limit=-1.0,
    )
    assert timed_out
    assert processed == 0
    assert trips == []


# ---------------------------------------------------------------------------
# ILP tests
# ---------------------------------------------------------------------------

def test_ilp_empty_trips():
    selected, stats = solve_assignment_ilp([], [1], [1])
    assert selected == []
    assert stats["status"] == "empty"


def test_ilp_prefers_two_solos_over_one_pool_when_more_revenue():
    # One driver only: it can take at most one trip. Choose the best single.
    # Two solo options (100, 80) and a pooled option worth 0.85*180=153.
    # With a single vehicle the pooled trip (153) beats either solo.
    trips = [
        RTVTrip(1, (1,), 100.0, ((1, 0.1),), False),
        RTVTrip(1, (2,), 80.0, ((2, 0.2),), False),
        RTVTrip(1, (1, 2), 0.85 * 180.0, ((1, 0.1), (2, 0.3)), True),
    ]
    selected, stats = solve_assignment_ilp(trips, [1], [1, 2])
    assert stats["status"] == "optimal"
    assert len(selected) == 1
    assert selected[0].is_pooled
    assert stats["objective"] == pytest.approx(153.0)


def test_ilp_two_vehicles_prefers_two_solos():
    # Two vehicles, two riders. Serving each rider solo on its own vehicle
    # yields 100 + 80 = 180 > pooling both on one vehicle (153) leaving the
    # other vehicle idle. Set-packing must pick the two solos.
    trips = [
        RTVTrip(1, (1,), 100.0, ((1, 0.1),), False),
        RTVTrip(2, (2,), 80.0, ((2, 0.2),), False),
        RTVTrip(1, (2,), 80.0, ((2, 0.2),), False),
        RTVTrip(2, (1,), 100.0, ((1, 0.1),), False),
        RTVTrip(1, (1, 2), 0.85 * 180.0, ((1, 0.1), (2, 0.3)), True),
    ]
    selected, stats = solve_assignment_ilp(trips, [1, 2], [1, 2])
    assert stats["objective"] == pytest.approx(180.0)
    assert all(not t.is_pooled for t in selected)
    served = {r for t in selected for r in t.rider_ids}
    assert served == {1, 2}


def test_ilp_respects_one_trip_per_vehicle_and_one_trip_per_rider():
    trips = [
        RTVTrip(1, (1,), 100.0, ((1, 0.1),), False),
        RTVTrip(1, (2,), 90.0, ((2, 0.2),), False),
    ]
    selected, _ = solve_assignment_ilp(trips, [1], [1, 2])
    # Single vehicle -> at most one trip selected.
    assert len(selected) == 1
    assert selected[0].rider_ids == (1,)  # higher benefit


# ---------------------------------------------------------------------------
# Assignment-extraction tests
# ---------------------------------------------------------------------------

def test_trips_to_assignments_solo():
    riders = {1: _rider(1, (0.1, 0), (5, 0), patience=10.0, reward=100.0)}
    trips = [RTVTrip(7, (1,), 100.0, ((1, 0.5),), False)]
    asg = trips_to_assignments(trips, riders, match_time=0.0, expected_speed=4.0)
    assert len(asg) == 1
    a = asg[0]
    assert a.service_type == ServiceType.HAILING
    assert a.driver_id == 7
    assert a.pooling_partner_id == -1
    assert a.pickup_distance == pytest.approx(0.5)
    assert a.on_time  # 0.5*4=2 <= 10


def test_trips_to_assignments_pooled_primary_and_secondary():
    riders = {
        1: _rider(1, (0.1, 0), (5, 0), patience=10.0, reward=100.0),
        2: _rider(2, (0.2, 0), (0, 5), patience=10.0, reward=80.0),
    }
    # first-picked = rider 1 (dist 0.3), second-picked = rider 2 (dist 0.6)
    trips = [RTVTrip(3, (1, 2), 0.85 * 180.0, ((1, 0.3), (2, 0.6)), True)]
    asg = trips_to_assignments(trips, riders, match_time=0.0, expected_speed=4.0)
    assert len(asg) == 2
    primary = next(a for a in asg if a.rider_id == 1)
    secondary = next(a for a in asg if a.rider_id == 2)
    assert primary.service_type == ServiceType.HAILING
    assert primary.pooling_partner_id == 2
    assert primary.pickup_distance == pytest.approx(0.3)
    assert secondary.service_type == ServiceType.POOLING
    assert secondary.pooling_partner_id == 1
    assert secondary.pickup_distance == pytest.approx(0.6)


# ---------------------------------------------------------------------------
# Model-class + end-to-end tests
# ---------------------------------------------------------------------------

def test_model_build_requires_nonempty():
    model = RTVDispatchModel()
    _, drivers, distances, speed = _tiny_scene()
    with pytest.raises(ValueError):
        model.build(
            rider_ids=[], driver_ids=[1], distances=distances,
            riders={}, drivers=drivers, speed_dist=speed, match_time=0.0,
        )


def test_model_solve_before_build_raises():
    model = RTVDispatchModel()
    with pytest.raises(RuntimeError):
        model.solve()


def test_model_end_to_end_tiny():
    riders, drivers, distances, speed = _tiny_scene()
    model = RTVDispatchModel(discount=0.85)
    model.build(
        rider_ids=[1, 2], driver_ids=[1], distances=distances,
        riders=riders, drivers=drivers, speed_dist=speed, match_time=0.0,
    )
    assert model.solve()
    asg = model.extract_solution()
    stats = model.get_solve_stats()
    # Single driver, two nearby riders -> pooling both is optimal (153 > 100).
    assert stats["num_matched"] == 2
    assert stats["num_pooled"] == 1
    assert stats["num_trips_size1"] == 2
    assert stats["num_trips_size2"] == 1
    assert stats["objective"] == pytest.approx(0.85 * 180.0)
    assert len(asg) == 2


def test_run_rtv_dispatch_on_generated_instance():
    cfg = default_instance_config()
    cfg = type(cfg)(**{**cfg.__dict__, "num_riders": 12, "num_drivers": 8})
    speed = SpeedDistribution.default_10pt()
    rng = np.random.default_rng(123)
    riders, drivers = generate_static_instance(cfg, _speed_config_from(speed), rng)
    distances = compute_all_distances(riders, drivers)

    assignments, stats = run_rtv_dispatch(
        riders, drivers, distances, speed, match_time=0.0, discount=0.85,
    )
    # Sanity: matched riders unique, capacity-2 respected per driver.
    matched = [a.rider_id for a in assignments]
    assert len(matched) == len(set(matched))  # each rider at most once
    per_driver: dict[int, int] = {}
    for a in assignments:
        per_driver[a.driver_id] = per_driver.get(a.driver_id, 0) + 1
    assert all(count <= 2 for count in per_driver.values())
    assert stats["status"] in {"optimal", "time_limit"}
    assert not stats["graph_timed_out"]


def _speed_config_from(speed_dist: SpeedDistribution):
    """Adapter: build a SpeedConfig mirroring a SpeedDistribution for the
    instance generator (which samples driver speeds from a SpeedConfig)."""
    from src.config import SpeedConfig

    return SpeedConfig(
        speed_levels=speed_dist.speed_levels.tolist(),
        cdf_values=speed_dist.cdf_values.tolist(),
        speed_pmf=speed_dist.pmf.tolist(),
    )


def test_determinism_same_seed_same_result():
    cfg = default_instance_config()
    cfg = type(cfg)(**{**cfg.__dict__, "num_riders": 15, "num_drivers": 10})
    speed = SpeedDistribution.default_10pt()

    def run_once():
        rng = np.random.default_rng(7)
        riders, drivers = generate_static_instance(cfg, _speed_config_from(speed), rng)
        distances = compute_all_distances(riders, drivers)
        asg, stats = run_rtv_dispatch(riders, drivers, distances, speed)
        return sorted((a.rider_id, a.driver_id, round(a.pickup_distance, 6)) for a in asg), stats["objective"]

    r1, obj1 = run_once()
    r2, obj2 = run_once()
    assert r1 == r2
    assert obj1 == pytest.approx(obj2)
