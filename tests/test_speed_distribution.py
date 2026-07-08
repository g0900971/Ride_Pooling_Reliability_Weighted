"""Tests for SpeedDistribution module.

Covers construction, validation, PMF/CDF consistency, phi computation
(scalar and matrix), sampling, interpolation, and edge cases.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.speed_distribution import SpeedDistribution


# ======================================================================
# Fixtures
# ======================================================================

@pytest.fixture
def default_dist() -> SpeedDistribution:
    """The paper's default 10-point distribution."""
    return SpeedDistribution.default_10pt()


@pytest.fixture
def simple_dist() -> SpeedDistribution:
    """A minimal 3-point distribution for hand-verifiable tests.

    Speeds (min/km):  [6, 3, 1]  (descending)
    CDF:              [1.0, 0.6, 0.1]
    PMF:              [0.4, 0.5, 0.1]
    """
    return SpeedDistribution([6.0, 3.0, 1.0], [1.0, 0.6, 0.1])


# ======================================================================
# Construction and validation
# ======================================================================

class TestConstruction:
    """Tests for __init__ and input validation."""

    def test_default_10pt_creates_valid_distribution(self, default_dist: SpeedDistribution) -> None:
        assert default_dist.num_levels == 10
        assert default_dist.speed_levels[0] == 10.0
        assert default_dist.speed_levels[-1] == 1.0
        assert default_dist.cdf_values[0] == 1.0

    def test_custom_construction(self) -> None:
        dist = SpeedDistribution([5.0, 3.0, 1.0], [1.0, 0.7, 0.2])
        assert dist.num_levels == 3
        np.testing.assert_array_equal(dist.speed_levels, [5.0, 3.0, 1.0])
        np.testing.assert_array_equal(dist.cdf_values, [1.0, 0.7, 0.2])

    def test_single_level(self) -> None:
        dist = SpeedDistribution([5.0], [1.0])
        assert dist.num_levels == 1
        np.testing.assert_array_almost_equal(dist.pmf, [1.0])

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            SpeedDistribution([], [])

    def test_mismatched_lengths_raises(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            SpeedDistribution([5.0, 3.0], [1.0])

    def test_non_descending_speeds_raises(self) -> None:
        with pytest.raises(ValueError, match="strictly descending"):
            SpeedDistribution([3.0, 5.0, 1.0], [1.0, 0.7, 0.2])

    def test_equal_adjacent_speeds_raises(self) -> None:
        with pytest.raises(ValueError, match="strictly descending"):
            SpeedDistribution([5.0, 5.0, 1.0], [1.0, 0.7, 0.2])

    def test_first_cdf_not_one_raises(self) -> None:
        with pytest.raises(ValueError, match="First CDF value must be 1.0"):
            SpeedDistribution([5.0, 3.0], [0.9, 0.3])

    def test_cdf_not_non_increasing_raises(self) -> None:
        with pytest.raises(ValueError, match="non-increasing"):
            SpeedDistribution([5.0, 3.0, 1.0], [1.0, 0.5, 0.8])

    def test_cdf_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="must be in"):
            SpeedDistribution([5.0, 3.0], [1.0, 1.5])

    def test_negative_cdf_raises(self) -> None:
        with pytest.raises(ValueError, match="must be in"):
            SpeedDistribution([5.0, 3.0], [1.0, -0.1])

    def test_properties_return_copies(self, default_dist: SpeedDistribution) -> None:
        """Ensure properties return copies that cannot mutate internal state."""
        speeds = default_dist.speed_levels
        speeds[0] = 999.0
        assert default_dist.speed_levels[0] == 10.0

        cdf = default_dist.cdf_values
        cdf[0] = 0.0
        assert default_dist.cdf_values[0] == 1.0

        pmf = default_dist.pmf
        pmf[0] = 999.0
        assert default_dist.pmf[0] != 999.0


# ======================================================================
# PMF derivation
# ======================================================================

class TestPMF:
    """Tests for PMF computation from CDF."""

    def test_pmf_sums_to_one(self, default_dist: SpeedDistribution) -> None:
        assert np.isclose(default_dist.pmf.sum(), 1.0, atol=1e-12)

    def test_pmf_non_negative(self, default_dist: SpeedDistribution) -> None:
        assert np.all(default_dist.pmf >= -1e-12)

    def test_pmf_values_simple(self, simple_dist: SpeedDistribution) -> None:
        """Hand-compute PMF for [1.0, 0.6, 0.1]."""
        expected_pmf = np.array([0.4, 0.5, 0.1])
        np.testing.assert_array_almost_equal(simple_dist.pmf, expected_pmf)

    def test_pmf_values_default(self, default_dist: SpeedDistribution) -> None:
        """Check a few PMF values for the default distribution."""
        cdf = default_dist.cdf_values
        pmf = default_dist.pmf
        # PMF[0] = CDF[0] - CDF[1] = 1.0 - 0.99 = 0.01
        assert np.isclose(pmf[0], 0.01, atol=1e-12)
        # PMF[-1] = CDF[-1] = 0.03
        assert np.isclose(pmf[-1], 0.03, atol=1e-12)

    def test_pmf_roundtrip_from_pmf(self, default_dist: SpeedDistribution) -> None:
        """Construct from PMF, verify CDF matches original."""
        reconstructed = SpeedDistribution.from_pmf(
            default_dist.speed_levels.tolist(),
            default_dist.pmf.tolist(),
        )
        np.testing.assert_array_almost_equal(
            reconstructed.cdf_values, default_dist.cdf_values, decimal=10
        )

    def test_from_pmf_negative_raises(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            SpeedDistribution.from_pmf([5.0, 3.0], [-0.1, 1.1])

    def test_from_pmf_not_sum_one_raises(self) -> None:
        with pytest.raises(ValueError, match="sum to 1.0"):
            SpeedDistribution.from_pmf([5.0, 3.0], [0.3, 0.3])


# ======================================================================
# phi: scalar on-time probability
# ======================================================================

class TestPhi:
    """Tests for the scalar phi function."""

    def test_all_feasible_returns_one(self, simple_dist: SpeedDistribution) -> None:
        """Distance = 0.5 km, patience = 10 min -> slowest (6 min/km): 0.5*6=3 <= 10."""
        assert simple_dist.phi(0.5, 10.0) == 1.0

    def test_none_feasible_returns_zero(self, simple_dist: SpeedDistribution) -> None:
        """Distance = 5 km, patience = 0.5 min -> fastest (1): 5*1=5 > 0.5."""
        assert simple_dist.phi(5.0, 0.5) == 0.0

    def test_partial_feasibility(self, simple_dist: SpeedDistribution) -> None:
        """Distance = 2 km, patience = 5 min.
        v=6: 2*6=12 > 5 -> infeasible
        v=3: 2*3=6 > 5 -> infeasible
        v=1: 2*1=2 <= 5 -> feasible, CDF=0.1
        """
        assert simple_dist.phi(2.0, 5.0) == pytest.approx(0.1)

    def test_boundary_feasibility(self, simple_dist: SpeedDistribution) -> None:
        """Distance = 1 km, patience = 3 min.
        v=6: 1*6=6 > 3 -> infeasible
        v=3: 1*3=3 <= 3 -> feasible, CDF=0.6
        """
        assert simple_dist.phi(1.0, 3.0) == pytest.approx(0.6)

    def test_exact_boundary_is_feasible(self, simple_dist: SpeedDistribution) -> None:
        """d * v == tau should be feasible (<=)."""
        # d=1, v=6, tau=6 -> exactly 6 <= 6 -> feasible, CDF=1.0
        assert simple_dist.phi(1.0, 6.0) == 1.0

    def test_zero_distance_returns_one(self, simple_dist: SpeedDistribution) -> None:
        """Zero distance means instant pickup."""
        assert simple_dist.phi(0.0, 3.0) == 1.0

    def test_negative_distance_returns_one(self, simple_dist: SpeedDistribution) -> None:
        assert simple_dist.phi(-1.0, 3.0) == 1.0

    def test_zero_patience_returns_zero(self, simple_dist: SpeedDistribution) -> None:
        """No patience means no feasible speed (if distance > 0)."""
        assert simple_dist.phi(2.0, 0.0) == 0.0

    def test_negative_patience_returns_zero(self, simple_dist: SpeedDistribution) -> None:
        assert simple_dist.phi(2.0, -1.0) == 0.0

    def test_zero_distance_zero_patience(self, simple_dist: SpeedDistribution) -> None:
        """Edge: both zero -> distance <= 0 takes priority, return 1.0."""
        assert simple_dist.phi(0.0, 0.0) == 1.0

    def test_matches_old_code_logic(self, default_dist: SpeedDistribution) -> None:
        """Replicate the old code's phi computation for a specific case.

        Old code iterates l=1..L, checks d*v <= tau, picks max CDF.
        Since speeds are descending and CDF is non-increasing, the first
        feasible level gives the max CDF.
        """
        distance = 2.0
        patience = 8.5
        speeds = default_dist.speed_levels
        cdfs = default_dist.cdf_values

        # Manual old-code-style computation
        best = 0.0
        for idx in range(len(speeds)):
            if distance * speeds[idx] <= patience:
                if cdfs[idx] > best:
                    best = cdfs[idx]

        assert default_dist.phi(distance, patience) == pytest.approx(best)

    def test_phi_consistency_across_many_cases(self, default_dist: SpeedDistribution) -> None:
        """Brute-force check phi against manual loop for random cases."""
        rng = np.random.default_rng(42)
        speeds = default_dist.speed_levels
        cdfs = default_dist.cdf_values

        for _ in range(200):
            distance = rng.uniform(0.1, 10.0)
            patience = rng.uniform(0.5, 15.0)

            # Manual
            best = 0.0
            for idx in range(len(speeds)):
                if distance * speeds[idx] <= patience:
                    if cdfs[idx] > best:
                        best = cdfs[idx]

            assert default_dist.phi(distance, patience) == pytest.approx(best), (
                f"Mismatch for d={distance:.4f}, tau={patience:.4f}"
            )


# ======================================================================
# phi_matrix: vectorized on-time probability
# ======================================================================

class TestPhiMatrix:
    """Tests for the vectorized phi_matrix function."""

    def test_matches_scalar_phi(self, default_dist: SpeedDistribution) -> None:
        """phi_matrix should match element-wise phi calls."""
        rng = np.random.default_rng(123)
        num_riders = 8
        num_drivers = 5
        distances = rng.uniform(0.5, 8.0, size=(num_riders, num_drivers))
        patience = rng.uniform(1.0, 10.0, size=num_riders)

        matrix = default_dist.phi_matrix(distances, patience)
        assert matrix.shape == (num_riders, num_drivers)

        for i in range(num_riders):
            for j in range(num_drivers):
                expected = default_dist.phi(distances[i, j], patience[i])
                assert matrix[i, j] == pytest.approx(expected, abs=1e-12), (
                    f"Mismatch at ({i},{j}): matrix={matrix[i,j]}, "
                    f"scalar={expected}"
                )

    def test_single_rider_single_driver(self, simple_dist: SpeedDistribution) -> None:
        distances = np.array([[2.0]])
        patience = np.array([5.0])
        result = simple_dist.phi_matrix(distances, patience)
        assert result.shape == (1, 1)
        assert result[0, 0] == pytest.approx(0.1)

    def test_zero_distances(self, simple_dist: SpeedDistribution) -> None:
        distances = np.array([[0.0, 0.0], [0.0, 0.0]])
        patience = np.array([5.0, 1.0])
        result = simple_dist.phi_matrix(distances, patience)
        np.testing.assert_array_almost_equal(result, np.ones((2, 2)))

    def test_dimension_mismatch_raises(self, simple_dist: SpeedDistribution) -> None:
        distances = np.array([[1.0, 2.0], [3.0, 4.0]])
        patience = np.array([5.0])
        with pytest.raises(ValueError, match="rows"):
            simple_dist.phi_matrix(distances, patience)

    def test_1d_distances_promoted(self, simple_dist: SpeedDistribution) -> None:
        """1D distance array should be promoted to (1, M)."""
        distances = np.array([1.0, 2.0, 3.0])
        patience = np.array([5.0])
        result = simple_dist.phi_matrix(distances, patience)
        assert result.shape == (1, 3)

    def test_large_matrix_performance(self, default_dist: SpeedDistribution) -> None:
        """Verify phi_matrix handles reasonably large inputs without error."""
        rng = np.random.default_rng(99)
        distances = rng.uniform(0.1, 10.0, size=(100, 50))
        patience = rng.uniform(1.0, 10.0, size=100)
        result = default_dist.phi_matrix(distances, patience)
        assert result.shape == (100, 50)
        assert np.all((result >= 0.0) & (result <= 1.0))


# ======================================================================
# Sampling
# ======================================================================

class TestSampling:
    """Tests for sample_speed and sample_speeds."""

    def test_sample_speed_in_support(self, default_dist: SpeedDistribution) -> None:
        rng = np.random.default_rng(42)
        for _ in range(50):
            speed = default_dist.sample_speed(rng)
            assert speed in default_dist.speed_levels

    def test_sample_speeds_shape(self, default_dist: SpeedDistribution) -> None:
        rng = np.random.default_rng(42)
        samples = default_dist.sample_speeds(100, rng)
        assert samples.shape == (100,)

    def test_sample_speeds_all_in_support(self, default_dist: SpeedDistribution) -> None:
        rng = np.random.default_rng(42)
        samples = default_dist.sample_speeds(500, rng)
        support_set = set(default_dist.speed_levels.tolist())
        for val in samples:
            assert float(val) in support_set

    def test_sample_frequencies_approximate_pmf(self, default_dist: SpeedDistribution) -> None:
        """Large sample should approximate the PMF."""
        rng = np.random.default_rng(42)
        n = 50_000
        samples = default_dist.sample_speeds(n, rng)
        pmf = default_dist.pmf
        speeds = default_dist.speed_levels

        for idx in range(default_dist.num_levels):
            empirical_freq = np.sum(samples == speeds[idx]) / n
            assert empirical_freq == pytest.approx(pmf[idx], abs=0.02), (
                f"Speed {speeds[idx]}: empirical={empirical_freq:.4f}, "
                f"pmf={pmf[idx]:.4f}"
            )

    def test_reproducibility(self, default_dist: SpeedDistribution) -> None:
        """Same seed should produce same samples."""
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        s1 = default_dist.sample_speeds(20, rng1)
        s2 = default_dist.sample_speeds(20, rng2)
        np.testing.assert_array_equal(s1, s2)

    def test_different_seeds_differ(self, default_dist: SpeedDistribution) -> None:
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(99)
        s1 = default_dist.sample_speeds(100, rng1)
        s2 = default_dist.sample_speeds(100, rng2)
        # Very unlikely to be identical with different seeds
        assert not np.array_equal(s1, s2)

    def test_single_level_sampling(self) -> None:
        """With only one speed level, all samples must be that level."""
        dist = SpeedDistribution([5.0], [1.0])
        rng = np.random.default_rng(42)
        samples = dist.sample_speeds(10, rng)
        np.testing.assert_array_equal(samples, np.full(10, 5.0))


# ======================================================================
# Interpolation
# ======================================================================

class TestInterpolation:
    """Tests for the interpolated class method."""

    def test_interpolated_num_points(self, default_dist: SpeedDistribution) -> None:
        interp = SpeedDistribution.interpolated(default_dist, 20)
        assert interp.num_levels == 20

    def test_interpolated_preserves_endpoints(self, default_dist: SpeedDistribution) -> None:
        interp = SpeedDistribution.interpolated(default_dist, 50)
        assert interp.speed_levels[0] == pytest.approx(default_dist.speed_levels[0])
        assert interp.speed_levels[-1] == pytest.approx(default_dist.speed_levels[-1])
        assert interp.cdf_values[0] == pytest.approx(1.0)

    def test_interpolated_cdf_non_increasing(self, default_dist: SpeedDistribution) -> None:
        interp = SpeedDistribution.interpolated(default_dist, 100)
        cdf = interp.cdf_values
        for idx in range(len(cdf) - 1):
            assert cdf[idx] >= cdf[idx + 1] - 1e-12

    def test_interpolated_pmf_sums_to_one(self, default_dist: SpeedDistribution) -> None:
        interp = SpeedDistribution.interpolated(default_dist, 25)
        assert np.isclose(interp.pmf.sum(), 1.0, atol=1e-10)

    def test_interpolated_same_num_points(self, default_dist: SpeedDistribution) -> None:
        """Interpolating with same number of points should recover original."""
        interp = SpeedDistribution.interpolated(default_dist, 10)
        np.testing.assert_array_almost_equal(
            interp.speed_levels, default_dist.speed_levels, decimal=10
        )
        np.testing.assert_array_almost_equal(
            interp.cdf_values, default_dist.cdf_values, decimal=10
        )

    def test_interpolated_fewer_points(self, default_dist: SpeedDistribution) -> None:
        """Interpolation with fewer points should still be valid."""
        interp = SpeedDistribution.interpolated(default_dist, 3)
        assert interp.num_levels == 3
        assert interp.cdf_values[0] == pytest.approx(1.0)
        assert np.isclose(interp.pmf.sum(), 1.0, atol=1e-10)

    def test_interpolated_num_points_too_small_raises(self, default_dist: SpeedDistribution) -> None:
        with pytest.raises(ValueError, match="num_points must be >= 2"):
            SpeedDistribution.interpolated(default_dist, 1)

    def test_interpolated_speeds_descending(self, default_dist: SpeedDistribution) -> None:
        interp = SpeedDistribution.interpolated(default_dist, 30)
        speeds = interp.speed_levels
        for idx in range(len(speeds) - 1):
            assert speeds[idx] > speeds[idx + 1]


# ======================================================================
# from_pmf constructor
# ======================================================================

class TestFromPMF:
    """Tests for the from_pmf alternative constructor."""

    def test_uniform_pmf(self) -> None:
        speeds = [5.0, 3.0, 1.0]
        pmf_vals = [1 / 3, 1 / 3, 1 / 3]
        dist = SpeedDistribution.from_pmf(speeds, pmf_vals)
        assert dist.num_levels == 3
        assert dist.cdf_values[0] == pytest.approx(1.0)
        assert dist.cdf_values[1] == pytest.approx(2 / 3)
        assert dist.cdf_values[2] == pytest.approx(1 / 3)

    def test_degenerate_pmf(self) -> None:
        """All mass on one speed level."""
        speeds = [5.0, 3.0, 1.0]
        pmf_vals = [0.0, 1.0, 0.0]
        dist = SpeedDistribution.from_pmf(speeds, pmf_vals)
        np.testing.assert_array_almost_equal(dist.cdf_values, [1.0, 1.0, 0.0])

    def test_default_roundtrip(self, default_dist: SpeedDistribution) -> None:
        """default -> PMF -> from_pmf -> should match original."""
        rebuilt = SpeedDistribution.from_pmf(
            default_dist.speed_levels.tolist(),
            default_dist.pmf.tolist(),
        )
        assert rebuilt == default_dist


# ======================================================================
# expected_speed property
# ======================================================================

class TestExpectedSpeed:
    """Tests for expected_speed."""

    def test_expected_speed_simple(self, simple_dist: SpeedDistribution) -> None:
        """E[V] = 6*0.4 + 3*0.5 + 1*0.1 = 2.4 + 1.5 + 0.1 = 4.0."""
        assert simple_dist.expected_speed == pytest.approx(4.0)

    def test_expected_speed_single_level(self) -> None:
        dist = SpeedDistribution([7.0], [1.0])
        assert dist.expected_speed == pytest.approx(7.0)

    def test_expected_speed_in_range(self, default_dist: SpeedDistribution) -> None:
        """Expected speed should be between fastest and slowest."""
        speeds = default_dist.speed_levels
        assert speeds[-1] <= default_dist.expected_speed <= speeds[0]


# ======================================================================
# repr and equality
# ======================================================================

class TestReprAndEquality:

    def test_repr(self, default_dist: SpeedDistribution) -> None:
        r = repr(default_dist)
        assert "num_levels=10" in r
        assert "1.00" in r
        assert "10.00" in r

    def test_equality_same(self, default_dist: SpeedDistribution) -> None:
        other = SpeedDistribution.default_10pt()
        assert default_dist == other

    def test_equality_different(self, default_dist: SpeedDistribution) -> None:
        other = SpeedDistribution([5.0, 3.0, 1.0], [1.0, 0.6, 0.1])
        assert default_dist != other

    def test_equality_non_speed_dist(self, default_dist: SpeedDistribution) -> None:
        assert default_dist != "not a distribution"


# ======================================================================
# Integration: phi_matrix with interpolated distribution
# ======================================================================

class TestIntegrationPhiMatrixInterpolated:
    """Integration test: interpolated distribution should give similar phi
    values to the base distribution for distances that align with original
    support points."""

    def test_phi_values_close_to_base(self, default_dist: SpeedDistribution) -> None:
        """At the original support points, interpolated CDF should match."""
        interp = SpeedDistribution.interpolated(default_dist, 100)

        rng = np.random.default_rng(77)
        distances = rng.uniform(0.5, 5.0, size=(10, 8))
        patience = rng.uniform(2.0, 10.0, size=10)

        phi_base = default_dist.phi_matrix(distances, patience)
        phi_interp = interp.phi_matrix(distances, patience)

        # Values may differ at finer granularity, but should be "close-ish".
        # The finer grid can only increase phi (more intermediate feasible
        # points), so phi_interp >= phi_base - epsilon.
        assert np.all(phi_interp >= phi_base - 0.01)
        # And both should be in [0, 1].
        assert np.all((phi_base >= 0) & (phi_base <= 1))
        assert np.all((phi_interp >= 0) & (phi_interp <= 1))
