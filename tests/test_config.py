"""Unit tests for src.config -- experiment configuration module."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import (
    ExperimentConfig,
    InstanceConfig,
    SpeedConfig,
    default_instance_config,
    load_config,
)


# ===================================================================
# InstanceConfig
# ===================================================================


class TestInstanceConfig:
    """Tests for the InstanceConfig frozen dataclass."""

    def test_construction_with_all_fields(self) -> None:
        cfg = InstanceConfig(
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
        )
        assert cfg.num_riders == 30
        assert cfg.num_drivers == 20
        assert cfg.time_horizon == 30.1
        assert cfg.opt_interval == 1.0
        assert cfg.match_area == (3.0, 3.0)

    def test_default_values(self) -> None:
        cfg = InstanceConfig(
            num_riders=10,
            num_drivers=7,
            time_horizon=15.0,
            opt_interval=1.0,
            rider_arrival_rate=10.0,
            driver_arrival_rate=7.0,
            match_area=(3.0, 3.0),
            order_area=(15.0, 15.0),
            min_trip_distance=3.0,
            max_trip_distance=15.0,
            patience_range=(1.0, 10.0),
        )
        assert cfg.discount_factor == 0.85
        assert cfg.cluster_count == 4
        assert cfg.driver_distribution == "uniform"
        assert cfg.avg_travel_speed == 4.13
        assert cfg.base_fee == 14.0
        assert cfg.time_fee == 0.7
        assert cfg.distance_fee == 2.3
        assert cfg.driver_wait_time == 5.0

    def test_frozen(self) -> None:
        cfg = default_instance_config()
        with pytest.raises(AttributeError):
            cfg.num_riders = 50  # type: ignore[misc]

    def test_override_defaults(self) -> None:
        cfg = InstanceConfig(
            num_riders=50,
            num_drivers=35,
            time_horizon=30.1,
            opt_interval=1.0,
            rider_arrival_rate=50.0,
            driver_arrival_rate=35.0,
            match_area=(5.0, 5.0),
            order_area=(20.0, 20.0),
            min_trip_distance=2.0,
            max_trip_distance=20.0,
            patience_range=(1.0, 5.0),
            discount_factor=0.90,
            cluster_count=6,
            driver_distribution="uneven",
            avg_travel_speed=5.0,
            base_fee=10.0,
            time_fee=0.5,
            distance_fee=2.0,
            driver_wait_time=8.0,
        )
        assert cfg.discount_factor == 0.90
        assert cfg.cluster_count == 6
        assert cfg.driver_distribution == "uneven"
        assert cfg.driver_wait_time == 8.0


# ===================================================================
# SpeedConfig
# ===================================================================


class TestSpeedConfig:
    """Tests for the SpeedConfig frozen dataclass and its factory methods."""

    def test_default_10pt_speeds(self) -> None:
        sc = SpeedConfig.default_10pt()
        assert len(sc.speed_levels) == 10
        assert sc.speed_levels[0] == 10.0  # slowest first
        assert sc.speed_levels[-1] == 1.0  # fastest last

    def test_default_10pt_cdf(self) -> None:
        sc = SpeedConfig.default_10pt()
        assert sc.cdf_values[0] == 1.0
        assert sc.cdf_values[-1] == 0.030
        # CDF must be non-increasing
        for i in range(len(sc.cdf_values) - 1):
            assert sc.cdf_values[i] >= sc.cdf_values[i + 1]

    def test_default_10pt_pmf_sums_to_one(self) -> None:
        sc = SpeedConfig.default_10pt()
        assert abs(sum(sc.speed_pmf) - 1.0) < 1e-9

    def test_default_10pt_pmf_nonnegative(self) -> None:
        sc = SpeedConfig.default_10pt()
        for prob in sc.speed_pmf:
            assert prob >= 0.0

    def test_default_10pt_cdf_pmf_consistency(self) -> None:
        """Verify F(v_l) - F(v_{l+1}) == PMF[l] for the default config.

        Because F is a survival function (P(V <= v)), and speed_levels is
        ordered slowest-first (descending), the probability mass at level l
        equals the drop in CDF from level l to l+1:
            P(V = v_l) = F(v_l) - F(v_{l+1})
        For the last (fastest) level: P(V = v_last) = F(v_last).
        """
        sc = SpeedConfig.default_10pt()
        for idx in range(len(sc.speed_levels) - 1):
            diff = sc.cdf_values[idx] - sc.cdf_values[idx + 1]
            assert abs(diff - sc.speed_pmf[idx]) < 1e-9, (
                f"CDF diff at index {idx}: {diff} != PMF[{idx}]: "
                f"{sc.speed_pmf[idx]}"
            )
        # Last level: PMF[-1] == CDF[-1]
        assert abs(sc.speed_pmf[-1] - sc.cdf_values[-1]) < 1e-9, (
            f"Last PMF {sc.speed_pmf[-1]} != last CDF {sc.cdf_values[-1]}"
        )

    def test_from_pmf_matches_default(self) -> None:
        """Constructing from the default PMF should recover the default CDF."""
        default = SpeedConfig.default_10pt()
        reconstructed = SpeedConfig.from_pmf(
            speed_levels=default.speed_levels,
            pmf=default.speed_pmf,
        )
        for idx in range(len(default.cdf_values)):
            assert abs(reconstructed.cdf_values[idx] - default.cdf_values[idx]) < 1e-9, (
                f"CDF mismatch at index {idx}: "
                f"{reconstructed.cdf_values[idx]} vs {default.cdf_values[idx]}"
            )

    def test_from_pmf_two_point(self) -> None:
        """Simple 2-point distribution: speeds [5, 2], PMF [0.3, 0.7]."""
        sc = SpeedConfig.from_pmf(
            speed_levels=[5.0, 2.0],
            pmf=[0.3, 0.7],
        )
        # F(5) = P(V <= 5) = 1.0
        assert abs(sc.cdf_values[0] - 1.0) < 1e-9
        # F(2) = P(V <= 2) = 1.0 - 0.3 = 0.7
        assert abs(sc.cdf_values[1] - 0.7) < 1e-9

    def test_from_pmf_single_point(self) -> None:
        """Degenerate single-point distribution."""
        sc = SpeedConfig.from_pmf(
            speed_levels=[4.0],
            pmf=[1.0],
        )
        assert sc.cdf_values == [1.0]
        assert sc.speed_pmf == [1.0]

    def test_from_pmf_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="equal length"):
            SpeedConfig.from_pmf(
                speed_levels=[10.0, 9.0],
                pmf=[0.5, 0.3, 0.2],
            )

    def test_pmf_not_summing_to_one_raises(self) -> None:
        with pytest.raises(ValueError, match="sum to 1.0"):
            SpeedConfig(
                speed_levels=[5.0, 3.0],
                cdf_values=[1.0, 0.5],
                speed_pmf=[0.3, 0.3],  # sums to 0.6
            )

    def test_cdf_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="cdf_values length"):
            SpeedConfig(
                speed_levels=[5.0, 3.0],
                cdf_values=[1.0],  # only 1 element
                speed_pmf=[0.5, 0.5],
            )

    def test_pmf_length_mismatch_raises(self) -> None:
        with pytest.raises(ValueError, match="speed_pmf length"):
            SpeedConfig(
                speed_levels=[5.0, 3.0],
                cdf_values=[1.0, 0.5],
                speed_pmf=[1.0],  # only 1 element
            )

    def test_empty_speed_levels_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            SpeedConfig(
                speed_levels=[],
                cdf_values=[],
                speed_pmf=[],
            )

    def test_frozen(self) -> None:
        sc = SpeedConfig.default_10pt()
        with pytest.raises(AttributeError):
            sc.speed_levels = [1.0, 2.0]  # type: ignore[misc]


# ===================================================================
# ExperimentConfig
# ===================================================================


class TestExperimentConfig:
    """Tests for the ExperimentConfig frozen dataclass."""

    def test_construction_minimal(self) -> None:
        cfg = ExperimentConfig(
            experiment_name="test_exp",
            instance=default_instance_config(),
            speed=SpeedConfig.default_10pt(),
            model_types=["Integrated"],
            num_replications=10,
            base_seed=42,
        )
        assert cfg.experiment_name == "test_exp"
        assert cfg.num_replications == 10
        assert cfg.base_seed == 42

    def test_default_solver_params(self) -> None:
        cfg = ExperimentConfig(
            experiment_name="defaults",
            instance=default_instance_config(),
            speed=SpeedConfig.default_10pt(),
            model_types=["Integrated"],
            num_replications=30,
            base_seed=0,
        )
        assert cfg.mip_gap == pytest.approx(1e-4)
        assert cfg.time_limit == 300.0
        assert cfg.output_dir == "results/raw"
        assert cfg.saa_scenarios == 50
        assert cfg.cc_alpha == 0.80

    def test_all_model_types(self) -> None:
        all_models = ["Integrated", "OnlyHail", "Greedy", "SAA", "CC"]
        cfg = ExperimentConfig(
            experiment_name="all_models",
            instance=default_instance_config(),
            speed=SpeedConfig.default_10pt(),
            model_types=all_models,
            num_replications=30,
            base_seed=42,
        )
        assert cfg.model_types == all_models

    def test_frozen(self) -> None:
        cfg = ExperimentConfig(
            experiment_name="frozen_test",
            instance=default_instance_config(),
            speed=SpeedConfig.default_10pt(),
            model_types=["Integrated"],
            num_replications=1,
            base_seed=0,
        )
        with pytest.raises(AttributeError):
            cfg.experiment_name = "modified"  # type: ignore[misc]


# ===================================================================
# default_instance_config
# ===================================================================


class TestDefaultInstanceConfig:
    """Tests for the default_instance_config factory function."""

    def test_paper_parameters(self) -> None:
        cfg = default_instance_config()
        assert cfg.num_riders == 30
        assert cfg.num_drivers == 20
        assert cfg.time_horizon == pytest.approx(30.1)
        assert cfg.opt_interval == 1.0
        assert cfg.rider_arrival_rate == 30.0
        assert cfg.driver_arrival_rate == 20.0
        assert cfg.match_area == (3.0, 3.0)
        assert cfg.order_area == (15.0, 15.0)
        assert cfg.min_trip_distance == 3.0
        assert cfg.max_trip_distance == 15.0
        assert cfg.patience_range == (1.0, 10.0)
        assert cfg.discount_factor == 0.85
        assert cfg.cluster_count == 4
        assert cfg.driver_distribution == "uniform"
        assert cfg.avg_travel_speed == pytest.approx(4.13)
        assert cfg.base_fee == 14.0
        assert cfg.time_fee == 0.7
        assert cfg.distance_fee == 2.3
        assert cfg.driver_wait_time == 5.0


# ===================================================================
# Helper for conditional YAML skip
# ===================================================================

def _yaml_available() -> bool:
    """Check if PyYAML is installed."""
    try:
        import yaml  # noqa: F401
        return True
    except ImportError:
        return False


# ===================================================================
# load_config (YAML)
# ===================================================================


class TestLoadConfig:
    """Tests for the YAML configuration loader."""

    @pytest.fixture
    def minimal_yaml(self, tmp_path: Path) -> str:
        """Write a minimal valid YAML config and return its path."""
        content = """\
experiment_name: test_yaml
instance:
  num_riders: 10
  num_drivers: 7
  time_horizon: 15.0
  opt_interval: 1.0
  rider_arrival_rate: 10.0
  driver_arrival_rate: 7.0
  match_area: [3.0, 3.0]
  order_area: [15.0, 15.0]
  min_trip_distance: 3.0
  max_trip_distance: 15.0
  patience_range: [1.0, 10.0]
speed: default
model_types:
  - Integrated
  - OnlyHail
num_replications: 5
base_seed: 123
"""
        yaml_path = tmp_path / "test_config.yaml"
        yaml_path.write_text(content)
        return str(yaml_path)

    @pytest.fixture
    def full_yaml(self, tmp_path: Path) -> str:
        """Write a fully specified YAML config and return its path."""
        content = """\
experiment_name: full_test
instance:
  num_riders: 50
  num_drivers: 35
  time_horizon: 30.1
  opt_interval: 1.0
  rider_arrival_rate: 50.0
  driver_arrival_rate: 35.0
  match_area: [5.0, 5.0]
  order_area: [20.0, 20.0]
  min_trip_distance: 2.0
  max_trip_distance: 20.0
  patience_range: [1.0, 5.0]
  discount_factor: 0.90
  cluster_count: 6
  driver_distribution: uneven
  avg_travel_speed: 5.0
  base_fee: 10.0
  time_fee: 0.5
  distance_fee: 2.0
  driver_wait_time: 8.0
speed:
  speed_levels: [5.0, 3.0, 1.0]
  cdf_values: [1.0, 0.7, 0.2]
  speed_pmf: [0.3, 0.5, 0.2]
model_types:
  - Integrated
  - SAA
  - CC
num_replications: 30
base_seed: 99
mip_gap: 0.001
time_limit: 600.0
output_dir: results/custom
saa_scenarios: 100
cc_alpha: 0.90
"""
        yaml_path = tmp_path / "full_config.yaml"
        yaml_path.write_text(content)
        return str(yaml_path)

    @pytest.mark.skipif(
        not _yaml_available(),
        reason="PyYAML not installed",
    )
    def test_load_minimal(self, minimal_yaml: str) -> None:
        cfg = load_config(minimal_yaml)
        assert cfg.experiment_name == "test_yaml"
        assert cfg.instance.num_riders == 10
        assert cfg.instance.num_drivers == 7
        assert cfg.instance.match_area == (3.0, 3.0)
        assert cfg.instance.patience_range == (1.0, 10.0)
        # Default speed config
        assert len(cfg.speed.speed_levels) == 10
        assert cfg.speed.speed_levels[0] == 10.0
        assert cfg.model_types == ["Integrated", "OnlyHail"]
        assert cfg.num_replications == 5
        assert cfg.base_seed == 123
        # Defaults for optional keys
        assert cfg.mip_gap == pytest.approx(1e-4)
        assert cfg.time_limit == 300.0
        assert cfg.output_dir == "results/raw"
        assert cfg.saa_scenarios == 50
        assert cfg.cc_alpha == 0.80

    @pytest.mark.skipif(
        not _yaml_available(),
        reason="PyYAML not installed",
    )
    def test_load_full(self, full_yaml: str) -> None:
        cfg = load_config(full_yaml)
        assert cfg.experiment_name == "full_test"
        assert cfg.instance.num_riders == 50
        assert cfg.instance.discount_factor == 0.90
        assert cfg.instance.driver_distribution == "uneven"
        assert cfg.instance.driver_wait_time == 8.0
        # Custom speed config
        assert cfg.speed.speed_levels == [5.0, 3.0, 1.0]
        assert cfg.speed.cdf_values == [1.0, 0.7, 0.2]
        assert cfg.speed.speed_pmf == [0.3, 0.5, 0.2]
        # Custom solver params
        assert cfg.mip_gap == pytest.approx(0.001)
        assert cfg.time_limit == 600.0
        assert cfg.output_dir == "results/custom"
        assert cfg.saa_scenarios == 100
        assert cfg.cc_alpha == 0.90

    @pytest.mark.skipif(
        not _yaml_available(),
        reason="PyYAML not installed",
    )
    def test_load_nonexistent_file_raises(self) -> None:
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path/config.yaml")

    @pytest.mark.skipif(
        not _yaml_available(),
        reason="PyYAML not installed",
    )
    def test_load_missing_key_raises(self, tmp_path: Path) -> None:
        content = """\
experiment_name: incomplete
model_types:
  - Integrated
num_replications: 5
base_seed: 42
"""
        yaml_path = tmp_path / "incomplete.yaml"
        yaml_path.write_text(content)
        with pytest.raises(KeyError):
            load_config(str(yaml_path))


# ===================================================================
# Integration: round-trip construction
# ===================================================================


class TestRoundTrip:
    """Verify that configs compose correctly end-to-end."""

    def test_experiment_config_with_custom_speed(self) -> None:
        speed = SpeedConfig.from_pmf(
            speed_levels=[8.0, 6.0, 4.0, 2.0],
            pmf=[0.1, 0.2, 0.4, 0.3],
        )
        instance = InstanceConfig(
            num_riders=20,
            num_drivers=14,
            time_horizon=20.0,
            opt_interval=2.0,
            rider_arrival_rate=20.0,
            driver_arrival_rate=14.0,
            match_area=(4.0, 4.0),
            order_area=(12.0, 12.0),
            min_trip_distance=3.0,
            max_trip_distance=12.0,
            patience_range=(2.0, 8.0),
        )
        cfg = ExperimentConfig(
            experiment_name="custom_integration",
            instance=instance,
            speed=speed,
            model_types=["Integrated", "Greedy"],
            num_replications=5,
            base_seed=7,
            mip_gap=0.01,
            time_limit=120.0,
        )
        assert cfg.instance.num_riders == 20
        assert len(cfg.speed.speed_levels) == 4
        assert cfg.speed.cdf_values[0] == 1.0
        assert abs(sum(cfg.speed.speed_pmf) - 1.0) < 1e-9

    def test_from_pmf_and_default_produce_valid_configs(self) -> None:
        """Both factory methods should produce configs that pass validation."""
        default = SpeedConfig.default_10pt()
        from_pmf = SpeedConfig.from_pmf(
            speed_levels=default.speed_levels,
            pmf=default.speed_pmf,
        )
        # Both should have identical speed_levels
        assert default.speed_levels == from_pmf.speed_levels
        # Both should pass validation (no exception raised)
