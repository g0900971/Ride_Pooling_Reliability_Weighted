"""Discrete speed distribution (CDF/PMF/support) for driver travel speeds.

Encapsulates the empirical discrete speed distribution used throughout the
ride-pooling dispatch system.  Supports CDF granularity sensitivity analysis
via linear interpolation of the support/CDF pair.

Speed levels are stored in **descending** order (slowest first, in min/km).
CDF values are P(V <= v), so they are monotonically non-increasing as speeds
decrease (i.e., CDF[0] = 1.0 for the slowest level, CDF[-1] is small for the
fastest level).

Example (default 10-point distribution from the paper):
    speed_levels = [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]   # min/km, descending
    cdf_values   = [1.0, 0.990, 0.970, 0.940, 0.890,
                    0.810, 0.670, 0.420, 0.150, 0.030]
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Default 10-point distribution constants
# ---------------------------------------------------------------------------
_DEFAULT_SPEED_LEVELS: list[float] = [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]
_DEFAULT_CDF_VALUES: list[float] = [
    1.0, 0.990, 0.970, 0.940, 0.890,
    0.810, 0.670, 0.420, 0.150, 0.030,
]


class SpeedDistribution:
    """Discrete driver-speed distribution with CDF, PMF, and sampling.

    Parameters
    ----------
    speed_levels : list[float]
        Ordered **descending** speeds in min/km (slowest first).
    cdf_values : list[float]
        Cumulative distribution function values F(v) = P(V <= v), one per
        speed level.  Must be monotonically non-increasing and start at 1.0.

    Raises
    ------
    ValueError
        If inputs are empty, mismatched in length, not descending, or if
        CDF values are invalid (not in [0, 1], not non-increasing, first
        value != 1.0).
    """

    # ------------------------------------------------------------------ #
    #  Construction
    # ------------------------------------------------------------------ #

    def __init__(self, speed_levels: list[float], cdf_values: list[float]) -> None:
        self._validate_inputs(speed_levels, cdf_values)
        self._speed_levels = np.asarray(speed_levels, dtype=np.float64)
        self._cdf_values = np.asarray(cdf_values, dtype=np.float64)
        # Pre-compute PMF once (immutable after init).
        self._pmf = self._compute_pmf(self._cdf_values)

    # ------------------------------------------------------------------ #
    #  Alternative constructors
    # ------------------------------------------------------------------ #

    @classmethod
    def default_10pt(cls) -> SpeedDistribution:
        """The original 10-point distribution used in the paper.

        Returns
        -------
        SpeedDistribution
            Distribution with 10 speed levels from 10 to 1 min/km.
        """
        return cls(_DEFAULT_SPEED_LEVELS, _DEFAULT_CDF_VALUES)

    @classmethod
    def from_pmf(
        cls,
        speed_levels: list[float],
        pmf: list[float],
    ) -> SpeedDistribution:
        """Construct from a PMF by computing the CDF via reverse cumulative sum.

        Because speed levels are descending, CDF[l] = sum of PMF[l:].  That
        is, CDF[l] = PMF[l] + PMF[l+1] + ... + PMF[L-1].

        Parameters
        ----------
        speed_levels : list[float]
            Descending speed levels in min/km.
        pmf : list[float]
            Probability mass at each speed level.  Must sum to 1.0 (within
            floating-point tolerance) and contain non-negative values.

        Returns
        -------
        SpeedDistribution

        Raises
        ------
        ValueError
            If PMF values are negative or do not sum to 1.0.
        """
        pmf_arr = np.asarray(pmf, dtype=np.float64)
        if np.any(pmf_arr < -1e-12):
            raise ValueError("PMF values must be non-negative.")
        if not np.isclose(pmf_arr.sum(), 1.0, atol=1e-8):
            raise ValueError(
                f"PMF must sum to 1.0, got {pmf_arr.sum():.12f}."
            )
        # CDF[l] = sum_{k=l}^{L-1} PMF[k]  (reverse cumsum)
        cdf = np.cumsum(pmf_arr[::-1])[::-1]
        return cls(speed_levels, cdf.tolist())

    @classmethod
    def interpolated(
        cls,
        base: SpeedDistribution,
        num_points: int,
    ) -> SpeedDistribution:
        """Create a finer-grained CDF by linear interpolation.

        Generates ``num_points`` equally-spaced speed levels spanning
        [min(base.speed_levels), max(base.speed_levels)] and interpolates
        the CDF linearly between the existing support points.

        Useful for sensitivity analysis on CDF granularity.

        Parameters
        ----------
        base : SpeedDistribution
            The base distribution to interpolate from.
        num_points : int
            Number of points in the new distribution.  Must be >= 2.

        Returns
        -------
        SpeedDistribution
            A new distribution with ``num_points`` evenly spaced levels.

        Raises
        ------
        ValueError
            If ``num_points`` < 2.
        """
        if num_points < 2:
            raise ValueError("num_points must be >= 2.")

        v_min = float(base._speed_levels[-1])   # fastest (smallest min/km)
        v_max = float(base._speed_levels[0])     # slowest (largest min/km)

        # New speed levels: descending from v_max to v_min
        new_speeds = np.linspace(v_max, v_min, num_points)

        # np.interp requires the x-coordinates to be *increasing*, so we
        # reverse the base arrays (ascending speed) for interpolation, then
        # reverse back.
        base_speeds_asc = base._speed_levels[::-1]
        base_cdf_asc = base._cdf_values[::-1]
        new_speeds_asc = new_speeds[::-1]

        new_cdf_asc = np.interp(new_speeds_asc, base_speeds_asc, base_cdf_asc)
        new_cdf = new_cdf_asc[::-1]

        return cls(new_speeds.tolist(), new_cdf.tolist())

    # ------------------------------------------------------------------ #
    #  Core probability computation
    # ------------------------------------------------------------------ #

    def phi(self, distance: float, patience: float) -> float:
        """On-time pickup probability for a single (distance, patience) pair.

        Finds the **slowest** feasible speed level ``v_l`` such that
        ``distance * v_l <= patience`` and returns ``F(v_l)``.  Because
        speed levels are ordered slowest-first and CDF is non-increasing,
        the first feasible level gives the highest (best) CDF value.

        Parameters
        ----------
        distance : float
            Pickup distance in km (non-negative).
        patience : float
            Remaining rider patience in minutes (non-negative).

        Returns
        -------
        float
            Probability that the driver arrives on time, in [0, 1].
            Returns 0.0 if no speed level is feasible.
        """
        if distance <= 0.0:
            return 1.0
        if patience <= 0.0:
            return 0.0

        for idx in range(len(self._speed_levels)):
            if distance * self._speed_levels[idx] <= patience:
                return float(self._cdf_values[idx])
        return 0.0

    def phi_matrix(
        self,
        distances: np.ndarray,
        patience: np.ndarray,
    ) -> np.ndarray:
        """Vectorized on-time probability for all (rider, driver) pairs.

        For each rider *i* and driver *j*, computes
        ``phi(distances[i, j], patience[i])``.

        Parameters
        ----------
        distances : np.ndarray
            Shape ``(N, M)`` pickup distance matrix in km.
        patience : np.ndarray
            Shape ``(N,)`` remaining patience per rider in minutes.

        Returns
        -------
        np.ndarray
            Shape ``(N, M)`` on-time probability matrix.

        Raises
        ------
        ValueError
            If the leading dimension of ``distances`` does not match
            ``len(patience)``.
        """
        distances = np.asarray(distances, dtype=np.float64)
        patience = np.asarray(patience, dtype=np.float64)

        if distances.ndim == 1:
            distances = distances.reshape(1, -1)
        if distances.shape[0] != patience.shape[0]:
            raise ValueError(
                f"distances has {distances.shape[0]} rows but patience has "
                f"{patience.shape[0]} elements."
            )

        num_riders, num_drivers = distances.shape

        # travel_time[i, j, l] = distances[i, j] * speed_levels[l]
        # We want the first l (slowest) where travel_time <= patience[i].
        # Broadcast: (N, M, 1) * (L,) -> (N, M, L)
        travel_times = distances[:, :, np.newaxis] * self._speed_levels[np.newaxis, np.newaxis, :]

        # feasible[i, j, l] = True if driver j can reach rider i at speed l
        patience_broadcast = patience[:, np.newaxis, np.newaxis]  # (N, 1, 1)
        feasible = travel_times <= patience_broadcast  # (N, M, L)

        # For zero or negative distances, all levels are feasible -> phi = 1.0
        # For zero or negative patience, no level is feasible -> phi = 0.0
        # These are handled naturally: if distance <= 0, travel_time <= 0 <= patience
        # (assuming patience >= 0); if patience <= 0, nothing is feasible
        # unless distance <= 0.

        # We want the CDF of the first feasible level (lowest index l).
        # Strategy: for each (i,j), find max CDF among feasible levels.
        # Since CDF is non-increasing and levels are slowest-first, the first
        # feasible level has the highest CDF.  Using max is equivalent and
        # vectorizes cleanly.
        cdf_broadcast = self._cdf_values[np.newaxis, np.newaxis, :]  # (1, 1, L)

        # Set infeasible entries to 0 so they don't contribute to max.
        phi_candidates = np.where(feasible, cdf_broadcast, 0.0)  # (N, M, L)
        result = phi_candidates.max(axis=2)  # (N, M)

        # Handle edge case: distance <= 0 should give phi = 1.0 regardless.
        zero_distance = distances <= 0.0
        result = np.where(zero_distance, 1.0, result)

        return result

    # ------------------------------------------------------------------ #
    #  Sampling
    # ------------------------------------------------------------------ #

    def sample_speed(self, rng: np.random.Generator) -> float:
        """Sample a single driver speed from the PMF.

        Parameters
        ----------
        rng : np.random.Generator
            NumPy random generator for reproducibility.

        Returns
        -------
        float
            A sampled speed value in min/km.
        """
        return float(rng.choice(self._speed_levels, p=self._pmf))

    def sample_speeds(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Sample ``n`` driver speeds from the PMF.

        Parameters
        ----------
        n : int
            Number of samples to draw.
        rng : np.random.Generator
            NumPy random generator for reproducibility.

        Returns
        -------
        np.ndarray
            Array of shape ``(n,)`` with sampled speeds in min/km.
        """
        return rng.choice(self._speed_levels, size=n, p=self._pmf)

    # ------------------------------------------------------------------ #
    #  Properties
    # ------------------------------------------------------------------ #

    @property
    def pmf(self) -> np.ndarray:
        """Probability mass function derived from the CDF.

        PMF[l] = CDF[l] - CDF[l+1] for l < L-1, PMF[L-1] = CDF[L-1].

        Returns
        -------
        np.ndarray
            Array of shape ``(L,)`` with non-negative probabilities summing
            to 1.0.
        """
        return self._pmf.copy()

    @property
    def num_levels(self) -> int:
        """Number of discrete speed levels."""
        return len(self._speed_levels)

    @property
    def speed_levels(self) -> np.ndarray:
        """Speed levels in descending order (min/km).

        Returns a copy to prevent external mutation.
        """
        return self._speed_levels.copy()

    @property
    def cdf_values(self) -> np.ndarray:
        """CDF values F(v) = P(V <= v), one per speed level.

        Returns a copy to prevent external mutation.
        """
        return self._cdf_values.copy()

    @property
    def expected_speed(self) -> float:
        """Expected speed E[V] = sum_l v_l * pmf_l."""
        return float(np.dot(self._speed_levels, self._pmf))

    # ------------------------------------------------------------------ #
    #  Dunder methods
    # ------------------------------------------------------------------ #

    def __repr__(self) -> str:
        return (
            f"SpeedDistribution(num_levels={self.num_levels}, "
            f"speed_range=[{self._speed_levels[-1]:.2f}, "
            f"{self._speed_levels[0]:.2f}] min/km)"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SpeedDistribution):
            return NotImplemented
        if len(self._speed_levels) != len(other._speed_levels):
            return False
        return (
            np.allclose(self._speed_levels, other._speed_levels, atol=1e-12)
            and np.allclose(self._cdf_values, other._cdf_values, atol=1e-12)
        )

    # ------------------------------------------------------------------ #
    #  Private helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _validate_inputs(
        speed_levels: list[float],
        cdf_values: list[float],
    ) -> None:
        """Validate constructor inputs.

        Raises
        ------
        ValueError
            On any invalid input condition.
        """
        if not speed_levels or not cdf_values:
            raise ValueError("speed_levels and cdf_values must be non-empty.")
        if len(speed_levels) != len(cdf_values):
            raise ValueError(
                f"speed_levels ({len(speed_levels)}) and cdf_values "
                f"({len(cdf_values)}) must have the same length."
            )
        # Check descending speed levels.
        for idx in range(len(speed_levels) - 1):
            if speed_levels[idx] <= speed_levels[idx + 1]:
                raise ValueError(
                    f"speed_levels must be strictly descending, but "
                    f"speed_levels[{idx}]={speed_levels[idx]} <= "
                    f"speed_levels[{idx + 1}]={speed_levels[idx + 1]}."
                )
        # CDF values in [0, 1].
        for idx, val in enumerate(cdf_values):
            if val < -1e-12 or val > 1.0 + 1e-12:
                raise ValueError(
                    f"CDF value at index {idx} is {val}, must be in [0, 1]."
                )
        # First CDF value must be 1.0.
        if not np.isclose(cdf_values[0], 1.0, atol=1e-8):
            raise ValueError(
                f"First CDF value must be 1.0, got {cdf_values[0]}."
            )
        # CDF must be non-increasing.
        for idx in range(len(cdf_values) - 1):
            if cdf_values[idx] < cdf_values[idx + 1] - 1e-12:
                raise ValueError(
                    f"CDF must be non-increasing, but cdf[{idx}]="
                    f"{cdf_values[idx]} < cdf[{idx + 1}]={cdf_values[idx + 1]}."
                )

    @staticmethod
    def _compute_pmf(cdf_values: np.ndarray) -> np.ndarray:
        """Derive PMF from descending CDF.

        PMF[l] = CDF[l] - CDF[l+1] for l < L-1, PMF[L-1] = CDF[L-1].

        Parameters
        ----------
        cdf_values : np.ndarray
            CDF array (non-increasing).

        Returns
        -------
        np.ndarray
            PMF array summing to CDF[0] (i.e. 1.0).
        """
        pmf = np.empty_like(cdf_values)
        pmf[:-1] = cdf_values[:-1] - cdf_values[1:]
        pmf[-1] = cdf_values[-1]
        return pmf
