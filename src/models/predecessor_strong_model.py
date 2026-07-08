"""Model_PredecessorStrong: the strongest natural probability-weighted
extension of Rong et al. (2024), *without* the reliability-spillover pricing
that distinguishes our Stage-2 model.

Purpose (experimental contrast)
-------------------------------
Our Stage-2 model accepts a pooling match only if it *prices the reliability
spillover*: for secondary rider ``i`` on driver ``j`` carrying committed
primary ``p``,

    pi_ij = theta * r_p * phi_dagger_ij            (discounted primary leg)
          + theta * r_i * phi_ddagger_ij           (discounted secondary leg)
          - r_bar_p                                 (primary's committed solo revenue)
          >= 0,

so the discounted two-rider expected revenue must beat the primary's expected
*solo* revenue ``r_bar_p = r_p * phi_solo`` that pooling degrades (pooling both
discounts the primary's fare by ``theta`` and, when a secondary-first route is
chosen, lengthens the primary's own pick-up so ``phi_dagger_ij <= phi_solo``).

``Model_PredecessorStrong`` is the natural extension a careful practitioner
would build on top of Rong et al.'s probability-weighted matcher: it applies
the *same* on-time-probability weighting to the pooling leg, but **omits the
spillover netting entirely**.  Comparing it against ``Model_Integrated`` isolates
exactly one design choice -- pricing the spillover -- because everything else
(Step A, the phi machinery, the primary-first shared route) is held identical.

Step A -- identical to :class:`~src.models.predecessor_model.PredecessorDispatchModel`
--------------------------------------------------------------------------------------
A single global probability-weighted one-to-one rider-driver assignment
``max sum_ij r_i phi_ij x_ij`` (no clustering, no pooling awareness), solved by
reusing the Stage-1 hailing MIP on one all-encompassing cluster.

Step B -- the STRONG, probability-weighted pooling add-on (NO spillover netting)
--------------------------------------------------------------------------------
Unmatched riders are processed in ascending rider-id order.  For a secondary
rider ``i`` (remaining patience ``tau_i``), the candidate drivers are the
Step-A drivers with an empty second seat.  For each such driver ``j`` carrying
primary ``p``:

  1. The vehicle serves its committed **primary first**, then detours to the
     secondary (the same primary-first shared route the naive add-on uses; this
     leaves the primary's own pick-up distance unchanged)::

         d_ddagger = d(j.origin, p.origin) + d(p.origin, i.origin)

  2. The secondary's on-time pick-up probability is computed with the *same phi
     machinery as Stage 2* -- the driver's empirical speed CDF::

         phi_ddagger_ij = F_j(tau_i / d_ddagger) = speed_dist.phi(d_ddagger, tau_i)

  3. A candidate is admissible iff ``phi_ddagger_ij > 0``; its score is the
     expected discounted secondary revenue

         theta * r_i * phi_ddagger_ij = reward_discounted(i) * phi_ddagger_ij.

  4. The secondary is assigned to the admissible driver with the **largest**
     score (ties broken by driver id), and the match is accepted iff that best
     score is strictly positive (equivalently ``phi_ddagger_ij > 0``).  Each
     driver accepts at most one secondary.

Because ``reward_discounted(i)`` is constant across drivers for a fixed
secondary, "maximise ``theta * r_i * phi_ddagger``" reduces to "pick the driver
giving the highest secondary on-time probability" -- i.e. the greedy, most
*reliable* pooling driver, weighted by probability rather than a median-speed
point estimate.

Deliberate omission (this IS the experiment)
--------------------------------------------
Step B **never** evaluates the primary's reliability degradation: there is no
``phi_dagger`` term and no ``- r_bar_p`` netting.  A secondary is pooled onto a
committed primary purely on the strength of the secondary's own discounted
expected revenue, regardless of what pooling does to the primary's committed
solo revenue.  Contrast our Stage-2 ``pi_ij >= 0`` rule, which refuses exactly
those matches whose secondary gain fails to cover the primary's spillover cost.

Reporting convention
--------------------
As in :class:`PredecessorDispatchModel`, the extracted secondary
:class:`~src.data_types.Assignment` records ``pickup_time = d_ddagger * E[V]``
and the corresponding ``on_time`` flag, so downstream in-sample metrics and
out-of-sample Monte-Carlo re-evaluation treat this benchmark identically to the
other models.  The empirical-CDF ``phi_ddagger`` governs only the Step-B
*acceptance and ranking* decision.
"""

from __future__ import annotations

import logging
from typing import Optional

from src.data_types import Assignment, ServiceType
from src.models.predecessor_model import PredecessorDispatchModel

logger = logging.getLogger(__name__)


class PredecessorStrongDispatchModel(PredecessorDispatchModel):
    """Rong et al. (2024) matcher + a probability-weighted pooling add-on that
    does NOT price the reliability spillover.

    Identical to :class:`PredecessorDispatchModel` except for the Step-B rule,
    which is overridden in :meth:`_pool_unmatched`.  See the module docstring
    for the precise definition and the experimental rationale.
    """

    def _pool_unmatched(self) -> list[Assignment]:  # noqa: D401 - see module docs
        """Run the strong, probability-weighted Step-B pooling add-on.

        Overrides the base naive rule.  See the module docstring for the exact
        acceptance/ranking rule.

        Returns:
            List of POOLING Assignment objects for the successfully pooled
            secondary riders.
        """
        return self._run_strong_pooling()

    def _run_strong_pooling(self) -> list[Assignment]:
        """Probability-weighted secondary matching WITHOUT spillover netting.

        Returns:
            One POOLING Assignment per successfully pooled secondary rider.
        """
        assert self._distances is not None
        assert self._speed_dist is not None

        expected_speed = self._speed_dist.expected_speed
        rr_origin = self._distances.rider_rider_origin
        rider_driver = self._distances.rider_driver

        # driver_id -> primary_rider_id for every Step-A vehicle.
        driver_to_primary: dict[int, int] = {
            a.driver_id: a.rider_id for a in self._primary_assignments
        }
        matched_rider_ids = {a.rider_id for a in self._primary_assignments}
        driver_has_secondary: set[int] = set()

        unmatched = sorted(
            rid for rid in self._rider_ids if rid not in matched_rider_ids
        )

        secondary_assignments: list[Assignment] = []

        for sec_id in unmatched:
            sec_idx = self._rider_idx[sec_id]
            rem_sec = self._remaining_patience(sec_id)

            best_driver: Optional[int] = None
            best_score = 0.0  # strictly-positive threshold => phi_ddagger > 0
            best_secondary_dist = 0.0

            # theta * r_i (== reward_discounted); constant across drivers.
            discounted_secondary_reward = self._riders[sec_id].reward_discounted

            # Deterministic candidate order (ascending driver id) for tie-breaks.
            for driver_id in sorted(driver_to_primary.keys()):
                if driver_id in driver_has_secondary:
                    continue

                primary_id = driver_to_primary[driver_id]
                primary_idx = self._rider_idx[primary_id]
                didx = self._driver_idx[driver_id]

                # Primary-first shared route: primary pick-up unchanged, then
                # detour to the secondary. d_ddagger is the secondary's
                # cumulative pick-up distance on this route.
                primary_pickup_dist = float(rider_driver[primary_idx, didx])
                d_ddagger = primary_pickup_dist + float(rr_origin[primary_idx, sec_idx])

                # phi_ddagger_ij = F_j(tau_i / d_ddagger): SAME phi machinery
                # as Stage 2. NO primary phi_dagger term, NO r_bar_p netting.
                phi_ddagger = self._speed_dist.phi(d_ddagger, rem_sec)
                if phi_ddagger <= 0.0:
                    continue

                score = discounted_secondary_reward * phi_ddagger  # theta*r_i*phi_ddagger
                # Maximise expected discounted secondary revenue; strict '>'
                # with an ascending-id scan breaks ties toward the lowest id.
                if score > best_score:
                    best_score = score
                    best_driver = driver_id
                    best_secondary_dist = d_ddagger

            if best_driver is None:
                continue

            driver_has_secondary.add(best_driver)
            primary_id = driver_to_primary[best_driver]
            pickup_time = best_secondary_dist * expected_speed
            on_time = pickup_time <= rem_sec

            secondary_assignments.append(
                Assignment(
                    rider_id=sec_id,
                    driver_id=best_driver,
                    service_type=ServiceType.POOLING,
                    pickup_distance=best_secondary_dist,
                    pickup_time=pickup_time,
                    on_time=on_time,
                    cluster_id=-1,
                    pooling_partner_id=primary_id,
                )
            )

        return secondary_assignments
