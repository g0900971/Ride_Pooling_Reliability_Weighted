"""Probabilistic cancellation laws for out-of-sample evaluation.

Robustness check for reviewer concerns (EJOR major revision, R1 + R2):

    R2: "the paper's behavioral claims would be stronger if tau_i were
         estimated from observed cancellation behavior or if the authors
         tested a probabilistic cancellation function based on pickup time."
    R1: riders are "supposed to accept any ride within their patience."

The optimization models are **unchanged** -- they still plan against the hard
patience threshold tau_i.  Only the *out-of-sample evaluation of realized
outcomes* changes: instead of the deterministic rule ``cancel iff t > tau_i``,
a rider cancels stochastically as a function of the realized pickup time ``t``.

Realized pickup time itself is drawn from the empirical speed CDF (the same
Monte-Carlo protocol already used in :mod:`src.evaluation.oos_evaluation` to
resolve reviewer concern C3), so that all models face genuine pickup-time
uncertainty and the ``hard`` law reproduces the paper's existing OOS numbers
exactly.

All functions here are pure (no hidden state); randomness enters only through
an explicitly injected ``numpy.random.Generator``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.data_types import Assignment, EpochResult, Rider, ServiceType
from src.speed_distribution import SpeedDistribution


# ---------------------------------------------------------------------------
# Cancellation laws
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CancellationLaw:
    """A rider-level cancellation law ``P(cancel | pickup_time t, patience tau)``.

    Attributes:
        name: Human-readable label used in output tables/figures.
        kind: ``"hard"`` for the deterministic threshold ``1{t > tau}``,
            or ``"logistic"`` for the smooth law
            ``1 / (1 + exp(-(t - tau) / s))``.
        smoothing: Smoothing scale ``s`` (minutes) for the logistic law.
            Ignored for the hard law; must be strictly positive otherwise.
    """

    name: str
    kind: str
    smoothing: float = 0.0


def cancellation_probability(
    pickup_time: np.ndarray,
    patience: np.ndarray,
    law: CancellationLaw,
) -> np.ndarray:
    """Compute ``P(cancel | pickup_time, patience)`` for a cancellation law.

    The logistic law equals exactly 0.5 at ``t == tau`` and increases
    monotonically in ``t`` (and in pickup distance for a fixed speed), matching
    the qualitative pattern of Figure 1(c) in the paper (cancellation
    probability rising with pickup distance).  As ``s -> 0`` it converges to
    the hard threshold.

    Args:
        pickup_time: Realized pickup time(s) ``t`` in minutes; any shape.
        patience: Remaining patience ``tau`` broadcastable to ``pickup_time``.
        law: The cancellation law to apply.

    Returns:
        Array of cancellation probabilities in [0, 1], same broadcast shape.

    Raises:
        ValueError: If ``law.kind`` is unknown or logistic ``smoothing <= 0``.
    """
    t = np.asarray(pickup_time, dtype=np.float64)
    tau = np.asarray(patience, dtype=np.float64)

    if law.kind == "hard":
        return (t > tau).astype(np.float64)

    if law.kind == "logistic":
        if law.smoothing <= 0.0:
            raise ValueError(
                f"logistic smoothing must be > 0, got {law.smoothing}"
            )
        # Numerically stable logistic: 1 / (1 + exp(-z)) with z = (t - tau)/s.
        z = (t - tau) / law.smoothing
        return _sigmoid(z)

    raise ValueError(f"Unknown cancellation law kind: {law.kind!r}")


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable elementwise logistic sigmoid."""
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


def default_cancellation_laws(
    smoothing_levels: tuple[float, ...] = (0.5, 1.0, 2.0),
) -> list[CancellationLaw]:
    """Return the baseline hard law plus logistic laws at each smoothing level."""
    laws = [CancellationLaw(name="hard", kind="hard")]
    for s in smoothing_levels:
        laws.append(
            CancellationLaw(name=f"logistic_s{s:g}", kind="logistic", smoothing=s)
        )
    return laws


# ---------------------------------------------------------------------------
# Assignment array extraction (rolling-horizon aware)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InsampleMetrics:
    """In-sample metrics from the planner's own ``on_time`` flags.

    These reflect each model's nominal self-evaluation (e.g. median/expected
    speed for the robust models), before any speed resampling.  Contrast with
    the out-of-sample :class:`LawMetrics` under the hard law to obtain the
    IS -> OOS conservatism gap.
    """

    fulfillment_rate: float  # sum(on_time) / total_orders
    cancellation_rate: float  # (matched - on_time) / matched
    total_orders: int
    total_matched: int


def compute_insample_metrics(
    epoch_results: list[EpochResult],
    riders: dict[int, Rider],
) -> InsampleMetrics:
    """Compute in-sample fulfillment/cancellation from planner ``on_time`` flags.

    Uses ``len(riders)`` as the fulfillment denominator so riders that expired
    without ever being matched are counted (consistent with
    :func:`experiments.run_experiment.run_rolling_experiment`).

    Args:
        epoch_results: Per-epoch results from a rolling-horizon simulation.
        riders: All riders that arrived over the horizon.

    Returns:
        InsampleMetrics with the planner's self-reported rates.
    """
    assignments = [a for epoch in epoch_results for a in epoch.assignments]
    matched_ids = {a.rider_id for a in assignments}
    on_time_ids = {a.rider_id for a in assignments if a.on_time}

    total_orders = len(riders)
    total_matched = len(matched_ids)
    total_fulfilled = len(on_time_ids)

    fulfillment_rate = total_fulfilled / total_orders if total_orders > 0 else 0.0
    cancellation_rate = (
        (total_matched - total_fulfilled) / total_matched
        if total_matched > 0 else 0.0
    )
    return InsampleMetrics(
        fulfillment_rate=fulfillment_rate,
        cancellation_rate=cancellation_rate,
        total_orders=total_orders,
        total_matched=total_matched,
    )


@dataclass(frozen=True)
class AssignmentArrays:
    """Flat per-assignment arrays extracted from a rolling-horizon simulation.

    Each matched rider appears exactly once (rolling horizon assigns a rider at
    most once).  Remaining patience is computed per epoch using the epoch's
    match_time, which is why extraction must be epoch-aware.
    """

    pickup_distance: np.ndarray  # (A,) km
    remaining_patience: np.ndarray  # (A,) minutes at match time
    reward: np.ndarray  # (A,) base fare of the matched rider
    is_pooling: np.ndarray  # (A,) bool
    total_orders: int  # all arrivals (denominator for fulfillment)
    total_order_revenue: float  # sum of base fares over all arrivals


def build_assignment_arrays(
    epoch_results: list[EpochResult],
    riders: dict[int, Rider],
) -> AssignmentArrays:
    """Flatten rolling-horizon assignments into arrays for OOS evaluation.

    Args:
        epoch_results: Per-epoch results (each carries its ``match_time`` and
            the assignments made at that epoch).
        riders: All riders that arrived over the horizon (keyed by ID).

    Returns:
        AssignmentArrays with per-assignment pickup distances, remaining
        patience (evaluated at each assignment's epoch), rewards, pooling
        flags, and the global denominators.
    """
    pickup_dist: list[float] = []
    rem_patience: list[float] = []
    reward: list[float] = []
    is_pooling: list[bool] = []

    for epoch in epoch_results:
        match_time = epoch.match_time
        for a in epoch.assignments:
            rider = riders[a.rider_id]
            pickup_dist.append(a.pickup_distance)
            rem_patience.append(rider.patience - (match_time - rider.arrival_time))
            reward.append(rider.reward)
            is_pooling.append(a.service_type == ServiceType.POOLING)

    total_order_revenue = float(sum(r.reward for r in riders.values()))

    return AssignmentArrays(
        pickup_distance=np.asarray(pickup_dist, dtype=np.float64),
        remaining_patience=np.asarray(rem_patience, dtype=np.float64),
        reward=np.asarray(reward, dtype=np.float64),
        is_pooling=np.asarray(is_pooling, dtype=bool),
        total_orders=len(riders),
        total_order_revenue=total_order_revenue,
    )


# ---------------------------------------------------------------------------
# Evaluation under a cancellation law
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LawMetrics:
    """Realized-outcome metrics for one cancellation law on one run."""

    law_name: str
    fulfillment_rate: float  # E[fulfilled] / total_orders
    cancellation_rate: float  # E[cancelled among matched] / total_matched
    revenue_rate: float  # E[fulfilled revenue] / total_order_revenue
    total_matched: int
    num_pooled: int
    # Monte-Carlo std of the per-scenario fulfillment rate (diagnostic).
    fulfillment_rate_mc_std: float = 0.0


def evaluate_law_on_arrays(
    arrays: AssignmentArrays,
    speed_dist: SpeedDistribution,
    law: CancellationLaw,
    num_scenarios: int,
    rng: np.random.Generator,
) -> LawMetrics:
    """Evaluate one cancellation law on pre-extracted assignment arrays.

    Protocol (per Monte-Carlo scenario):
        1. Draw a speed for each assignment from the empirical CDF and form the
           realized pickup time ``t = pickup_distance * speed``.
        2. Compute ``p_cancel = P(cancel | t, tau)`` from the law.
        3. Draw a Bernoulli cancellation decision ``U < p_cancel``.  For the
           hard law ``p_cancel`` is 0/1 so this is deterministic given ``t``.
        4. The rider is fulfilled iff not cancelled.

    ``num_scenarios`` scenarios thus provide ``num_scenarios`` independent
    cancellation realizations per assignment; results are averaged over them.

    Args:
        arrays: Flattened assignment arrays for one run.
        speed_dist: The stochastic empirical speed distribution.
        law: Cancellation law to evaluate.
        num_scenarios: Number of joint (speed, cancellation) draws.
        rng: Random generator for reproducibility.

    Returns:
        LawMetrics with fulfillment/cancellation/revenue rates.
    """
    num_asgn = arrays.pickup_distance.shape[0]
    total_orders = arrays.total_orders
    num_pooled = int(arrays.is_pooling.sum())

    if num_asgn == 0:
        return LawMetrics(
            law_name=law.name,
            fulfillment_rate=0.0,
            cancellation_rate=0.0,
            revenue_rate=0.0,
            total_matched=0,
            num_pooled=0,
        )

    # Realized pickup times: (num_scenarios, num_asgn).
    speeds = speed_dist.sample_speeds(
        num_scenarios * num_asgn, rng
    ).reshape(num_scenarios, num_asgn)
    travel_times = speeds * arrays.pickup_distance[np.newaxis, :]

    patience = arrays.remaining_patience[np.newaxis, :]
    p_cancel = cancellation_probability(travel_times, patience, law)

    if law.kind == "hard":
        survive = 1.0 - p_cancel  # already 0/1
    else:
        uniforms = rng.random(size=(num_scenarios, num_asgn))
        survive = (uniforms >= p_cancel).astype(np.float64)

    fulfilled_per_scenario = survive.sum(axis=1)  # (num_scenarios,)
    revenue_per_scenario = (survive * arrays.reward[np.newaxis, :]).sum(axis=1)

    mean_fulfilled = float(fulfilled_per_scenario.mean())
    fulfillment_rate = (
        mean_fulfilled / total_orders if total_orders > 0 else 0.0
    )
    cancellation_rate = (
        (num_asgn - mean_fulfilled) / num_asgn if num_asgn > 0 else 0.0
    )
    revenue_rate = (
        float(revenue_per_scenario.mean()) / arrays.total_order_revenue
        if arrays.total_order_revenue > 0.0
        else 0.0
    )
    mc_std = (
        float((fulfilled_per_scenario / total_orders).std())
        if total_orders > 0
        else 0.0
    )

    return LawMetrics(
        law_name=law.name,
        fulfillment_rate=fulfillment_rate,
        cancellation_rate=cancellation_rate,
        revenue_rate=revenue_rate,
        total_matched=num_asgn,
        num_pooled=num_pooled,
        fulfillment_rate_mc_std=mc_std,
    )


def evaluate_all_laws(
    arrays: AssignmentArrays,
    speed_dist: SpeedDistribution,
    laws: list[CancellationLaw],
    num_scenarios: int,
    rng: np.random.Generator,
) -> dict[str, LawMetrics]:
    """Evaluate every cancellation law on the same assignment arrays.

    Each law receives an independent stream from ``rng`` so results are
    reproducible and mutually independent.

    Args:
        arrays: Flattened assignment arrays for one run.
        speed_dist: The stochastic empirical speed distribution.
        laws: Cancellation laws to evaluate.
        num_scenarios: Number of joint (speed, cancellation) draws per law.
        rng: Random generator for reproducibility.

    Returns:
        Mapping from law name to its LawMetrics.
    """
    return {
        law.name: evaluate_law_on_arrays(
            arrays, speed_dist, law, num_scenarios, rng
        )
        for law in laws
    }
