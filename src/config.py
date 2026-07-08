"""Experiment configuration for the ride-pooling dispatch system.

Provides frozen dataclasses for instance parameters, speed distributions,
and experiment settings.  All experiment parameters live here so that
experiment scripts are pure config-loading + execution.

Typical usage::

    from src.config import default_instance_config, ExperimentConfig, SpeedConfig

    cfg = ExperimentConfig(
        experiment_name="exp2_benchmark",
        instance=default_instance_config(),
        speed=SpeedConfig.default_10pt(),
        model_types=["Integrated", "OnlyHail", "Greedy"],
        num_replications=30,
        base_seed=42,
    )
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

try:
    import yaml  # type: ignore[import-untyped]

    _YAML_AVAILABLE = True
except ImportError:  # pragma: no cover
    _YAML_AVAILABLE = False


# ---------------------------------------------------------------------------
# Instance configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InstanceConfig:
    """Parameters that define a single problem instance.

    All spatial units are in **kilometres** and all temporal units are in
    **minutes** unless stated otherwise.

    Args:
        num_riders: Expected number of riders |I| (Poisson-arrival rate target
            for rolling-horizon; exact count for static instances).
        num_drivers: Expected number of drivers |J|.
        time_horizon: Total simulation horizon *T* (minutes).
        opt_interval: Length of each dispatch epoch (minutes).
        rider_arrival_rate: Poisson arrival rate for riders (arrivals per
            *time_horizon* minutes, i.e. mu_Rider in the old CSV).
        driver_arrival_rate: Poisson arrival rate for drivers.
        match_area: ``(X_match, Y_match)`` -- half-widths of the matching
            rectangle in km.  Rider origins are drawn uniformly from
            ``[-X/2, X/2] x [-Y/2, Y/2]``.
        order_area: ``(X_order, Y_order)`` -- half-widths of the destination
            sampling rectangle in km.  Destinations are drawn outside the
            matching rectangle but within ``[-X_order, X_order] x
            [-Y_order, Y_order]``.
        min_trip_distance: Minimum acceptable Euclidean trip distance (km).
        max_trip_distance: Maximum acceptable Euclidean trip distance (km).
        patience_range: ``(min_patience, max_patience)`` -- rider patience
            thresholds are sampled uniformly from this range (minutes,
            1-minute increments).
        discount_factor: Fare discount factor *theta* for pooled rides.
        cluster_count: Number of spatial clusters for order batching.
            ``0`` or ``1`` means no clustering.
        driver_distribution: ``"uniform"`` or ``"uneven"``.  Controls the
            spatial distribution of driver origins.
        avg_travel_speed: Average travel speed (min/km) used to compute
            rider fare rewards.  Fixed at 4.13 in the paper.
        base_fee: Starting fare component *alpha_0* (yuan).
        time_fee: Per-minute fare component *alpha_1* (yuan/min).
        distance_fee: Per-km fare component *alpha_2* (yuan/km).
        driver_wait_time: Maximum idle wait time for drivers (minutes).
    """

    num_riders: int
    num_drivers: int
    time_horizon: float
    opt_interval: float
    rider_arrival_rate: float
    driver_arrival_rate: float
    match_area: tuple[float, float]
    order_area: tuple[float, float]
    min_trip_distance: float
    max_trip_distance: float
    patience_range: tuple[float, float]
    discount_factor: float = 0.85
    cluster_count: int = 4
    driver_distribution: str = "uniform"
    avg_travel_speed: float = 4.13
    base_fee: float = 14.0
    time_fee: float = 0.7
    distance_fee: float = 2.3
    driver_wait_time: float = 5.0


# ---------------------------------------------------------------------------
# Speed distribution configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SpeedConfig:
    """Discrete travel-speed distribution.

    Speeds are measured in **min/km** (inverse speed) and stored *slowest
    first* (i.e. ``speed_levels[0]`` is the largest value).

    Args:
        speed_levels: Ordered support points, slowest first (min/km).
        cdf_values: Cumulative distribution (survival) function
            ``F(v_l) = P(V <= v_l)``.  Must be non-increasing and start at
            1.0 for the largest (slowest) speed.
        speed_pmf: Probability mass function aligned with *speed_levels*.
            Must sum to 1.0 (within floating-point tolerance).
    """

    speed_levels: list[float]
    cdf_values: list[float]
    speed_pmf: list[float]

    # -- validation (runs automatically via __post_init__) --

    def __post_init__(self) -> None:
        n_speeds = len(self.speed_levels)
        if len(self.cdf_values) != n_speeds:
            raise ValueError(
                f"cdf_values length ({len(self.cdf_values)}) must match "
                f"speed_levels length ({n_speeds})"
            )
        if len(self.speed_pmf) != n_speeds:
            raise ValueError(
                f"speed_pmf length ({len(self.speed_pmf)}) must match "
                f"speed_levels length ({n_speeds})"
            )
        if n_speeds == 0:
            raise ValueError("speed_levels must contain at least one entry")

        pmf_sum = sum(self.speed_pmf)
        if abs(pmf_sum - 1.0) > 1e-6:
            raise ValueError(
                f"speed_pmf must sum to 1.0, got {pmf_sum:.8f}"
            )

    # -- factory methods --

    @classmethod
    def default_10pt(cls) -> SpeedConfig:
        """Return the standard 10-point distribution used in the paper.

        Speed support: ``[10, 9, 8, 7, 6, 5, 4, 3, 2, 1]`` min/km.
        CDF (survival): ``[1.0, 0.990, 0.970, 0.940, 0.890, 0.810, 0.670,
        0.420, 0.150, 0.030]``.
        PMF: ``[0.010, 0.020, 0.030, 0.050, 0.080, 0.140, 0.250, 0.270,
        0.120, 0.030]``.
        """
        return cls(
            speed_levels=[10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
            cdf_values=[
                1.000, 0.990, 0.970, 0.940, 0.890,
                0.810, 0.670, 0.420, 0.150, 0.030,
            ],
            speed_pmf=[
                0.010, 0.020, 0.030, 0.050, 0.080,
                0.140, 0.250, 0.270, 0.120, 0.030,
            ],
        )

    @classmethod
    def from_pmf(
        cls,
        speed_levels: list[float],
        pmf: list[float],
    ) -> SpeedConfig:
        """Construct a ``SpeedConfig`` from speed levels and a PMF.

        The CDF (survival function) is computed as the cumulative sum from
        the slowest speed onward:
        ``F(v_l) = sum_{k=0}^{l} pmf[k]``.

        This works because ``speed_levels`` is ordered slowest-first, so
        ``F(v_0) = pmf[0]`` would be wrong -- instead, ``F(v_l)``
        represents ``P(V <= v_l)``.  Since ``v_0`` is the largest value,
        ``F(v_0) = 1.0``.

        Args:
            speed_levels: Support points ordered slowest first (min/km).
            pmf: Probability mass at each speed level.

        Returns:
            A validated ``SpeedConfig`` with computed CDF.
        """
        if len(speed_levels) != len(pmf):
            raise ValueError(
                f"speed_levels ({len(speed_levels)}) and pmf ({len(pmf)}) "
                f"must have equal length"
            )
        # CDF: F(v_l) = P(V <= v_l) = sum of PMF from the fastest speed
        # up to v_l.  Since speed_levels is slowest-first, F(v_l) =
        # 1 - sum(pmf[0:l]) = sum(pmf[l:]) ... wait.
        #
        # Actually: speed_levels is [10, 9, 8, ...] (descending).
        # P(V <= 10) = 1.0  (all mass is <= 10)
        # P(V <= 9) = 1.0 - P(V = 10) = 1.0 - pmf[0]
        # P(V <= 8) = 1.0 - pmf[0] - pmf[1]
        # General: F(v_l) = 1.0 - sum(pmf[0:l])
        cdf_values: list[float] = []
        cumulative = 0.0
        for prob in pmf:
            cdf_values.append(1.0 - cumulative)
            cumulative += prob
        return cls(
            speed_levels=list(speed_levels),
            cdf_values=cdf_values,
            speed_pmf=list(pmf),
        )


# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level experiment configuration.

    Bundles an ``InstanceConfig``, a ``SpeedConfig``, and solver / execution
    parameters needed to run a full experiment.

    Args:
        experiment_name: Human-readable experiment identifier (also used
            for the output sub-directory).
        instance: Instance generation parameters.
        speed: Speed distribution parameters.
        model_types: List of dispatch model identifiers to evaluate.
            Valid values: ``"Integrated"``, ``"OnlyHail"``, ``"Greedy"``,
            ``"SAA"``, ``"CC"``.
        num_replications: Number of independent replications.
        base_seed: Starting seed; replication *r* uses seed
            ``base_seed + r``.
        mip_gap: Relative MIP optimality gap tolerance.
        time_limit: Solver wall-clock time limit per MIP solve (seconds).
        output_dir: Directory for raw per-replication result files.
        saa_scenarios: Number of speed scenarios for the SAA benchmark.
        cc_alpha: Minimum on-time probability threshold for the
            chance-constrained benchmark.
    """

    experiment_name: str
    instance: InstanceConfig
    speed: SpeedConfig
    model_types: list[str]
    num_replications: int
    base_seed: int
    mip_gap: float = 1e-4
    time_limit: float = 300.0
    output_dir: str = "results/raw"
    saa_scenarios: int = 50
    cc_alpha: float = 0.80
    dro_epsilon: float = 0.10


# ---------------------------------------------------------------------------
# Default factory
# ---------------------------------------------------------------------------

def default_instance_config() -> InstanceConfig:
    """Return the standard instance parameters from the paper.

    These match the *rolling-horizon* variant (Tables 4-5) with:

    * N = 30 riders, M = 20 drivers
    * T = 30.1 min, dispatch interval = 1 min
    * Matching area 3 x 3 km, destination area 15 x 15 km
    * Patience [1, 10] min
    * Discount factor 0.85
    * 4 clusters
    * Uniform driver distribution
    * Average travel speed 4.13 min/km
    * Pricing: r = 14 + 0.7*t + 2.3*d
    * Driver idle wait time 5 min
    """
    return InstanceConfig(
        num_riders=30,
        num_drivers=20,
        time_horizon=30.1,
        opt_interval=1.0,
        rider_arrival_rate=30.0,
        driver_arrival_rate=20.0,
        match_area=(3.0, 3.0),
        order_area=(15.0, 15.0),
        min_trip_distance=3.0,
        max_trip_distance=15.0,
        patience_range=(1.0, 10.0),
        discount_factor=0.85,
        cluster_count=4,
        driver_distribution="uniform",
        avg_travel_speed=4.13,
        base_fee=14.0,
        time_fee=0.7,
        distance_fee=2.3,
        driver_wait_time=5.0,
    )


# ---------------------------------------------------------------------------
# YAML loader
# ---------------------------------------------------------------------------

def _build_instance_config(raw: dict[str, Any]) -> InstanceConfig:
    """Build an ``InstanceConfig`` from a flat dictionary.

    Handles YAML list-to-tuple conversion for ``match_area``,
    ``order_area``, and ``patience_range``.
    """
    raw = dict(raw)  # shallow copy to avoid mutating caller's dict
    for key in ("match_area", "order_area", "patience_range"):
        if key in raw and isinstance(raw[key], list):
            raw[key] = tuple(raw[key])
    return InstanceConfig(**raw)


def _build_speed_config(raw: dict[str, Any]) -> SpeedConfig:
    """Build a ``SpeedConfig`` from a dictionary."""
    return SpeedConfig(**raw)


def load_config(path: str) -> ExperimentConfig:
    """Load an ``ExperimentConfig`` from a YAML file.

    The YAML file should have the following top-level keys::

        experiment_name: str
        instance: { ... InstanceConfig fields ... }
        speed: { ... SpeedConfig fields ... }
        model_types: [str, ...]
        num_replications: int
        base_seed: int
        # optional
        mip_gap: float
        time_limit: float
        output_dir: str
        saa_scenarios: int
        cc_alpha: float

    If the ``speed`` key is missing or set to ``"default"``, the
    :meth:`SpeedConfig.default_10pt` configuration is used.

    Args:
        path: Filesystem path to the YAML configuration file.

    Returns:
        A validated ``ExperimentConfig``.

    Raises:
        ImportError: If PyYAML is not installed.
        FileNotFoundError: If *path* does not exist.
        KeyError: If required keys are missing.
    """
    if not _YAML_AVAILABLE:
        raise ImportError(
            "PyYAML is required to load YAML config files.  "
            "Install it with: pip install pyyaml"
        )

    with open(path, "r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)

    instance = _build_instance_config(raw["instance"])

    speed_raw = raw.get("speed", "default")
    if speed_raw == "default" or speed_raw is None:
        speed = SpeedConfig.default_10pt()
    else:
        speed = _build_speed_config(speed_raw)

    # Collect optional top-level keys with defaults matching dataclass.
    optional_keys = {
        "mip_gap": 1e-4,
        "time_limit": 300.0,
        "output_dir": "results/raw",
        "saa_scenarios": 50,
        "cc_alpha": 0.80,
        "dro_epsilon": 0.10,
    }
    extras = {k: raw.get(k, v) for k, v in optional_keys.items()}

    return ExperimentConfig(
        experiment_name=raw["experiment_name"],
        instance=instance,
        speed=speed,
        model_types=list(raw["model_types"]),
        num_replications=int(raw["num_replications"]),
        base_seed=int(raw["base_seed"]),
        **extras,
    )
