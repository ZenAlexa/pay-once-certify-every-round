"""Independent i.i.d.-task specialization of the Safe Harness Two-Gate rule.

Source: https://arxiv.org/pdf/2609.08175v1, Section 4.2, Appendix F
Algorithms 1 and 2, equations (4.14)--(4.28), and Proposition 13.
Each input difference is a fresh child mean minus a fresh incumbent mean,
with m bounded-reward rollouts per agent on that task. The caller fixes the
candidate, detector, quotas, finite arrival horizons, and risks before evaluation.
Generation data is disjoint from both evaluation samples. Stored task labels
come from the frozen incumbent. The stored sample has the source's independent
reference law, and failure tasks follow the first-n-failures i.i.d. construction.

The implementation uses one frozen failure statistic and zero mixing defect.
Its acceptance event concerns expected reward under one agent-independent user
task distribution.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite, log, sqrt
from typing import Literal


@dataclass(frozen=True)
class TwoGateDecision:
    terminal: Literal["accept", "reject", "abstain"]
    reason: str
    failure_rate: float | None
    failure_contribution: float | None
    retained_absolute_change: float | None
    error_radii: tuple[float, float, float] | None
    gain_lower_bound: float
    step_failure_bound: float
    recollect_stored_sample: bool


def two_gate(
    failure_differences: Sequence[float] | None,
    retained_differences: Sequence[float] | None,
    *,
    stored_failures: int,
    stored_tasks: int,
    planned_failure_tasks: int,
    rollouts_per_agent: int,
    improvement_threshold: float,
    retention_tolerance: float,
    beta_failure: float,
    beta_stored_rate: float,
    beta_retained: float,
    beta_rollout: float,
) -> TwoGateDecision:
    """Apply Algorithm 2 to fresh per-task paired mean differences.

    ``None`` represents unavailable evaluation material. Partial batches abstain.
    Every difference uses the same predeclared rollout count. ``stored_tasks``
    is the full stored-record denominator, including failure-marked records.
    The retained input contains one difference per nonfailure-marked record.
    Error radii retain the source's full constants and remain unclipped.
    """
    counts = (stored_tasks, planned_failure_tasks, rollouts_per_agent)
    if any(type(n) is not int or n <= 0 for n in counts):
        raise ValueError("task and rollout counts must be positive integers")
    if type(stored_failures) is not int or not 0 <= stored_failures <= stored_tasks:
        raise ValueError("stored failures must fit the stored-record denominator")
    risks = (beta_failure, beta_stored_rate, beta_retained, beta_rollout)
    if any(not isfinite(b) or not 0 < b < 1 for b in risks):
        raise ValueError("each risk allocation must lie in (0, 1)")
    if any(not isfinite(t) or t <= 0
           for t in (improvement_threshold, retention_tolerance)):
        raise ValueError("source thresholds must be finite and positive")
    risk = (2 * beta_stored_rate + beta_failure + beta_retained
            + 2 * (planned_failure_tasks + stored_tasks) * beta_rollout)
    if risk >= 1:
        raise ValueError("the predeclared step failure bound must be below one")
    retained_tasks = stored_tasks - stored_failures
    for values, planned in ((failure_differences, planned_failure_tasks),
                            (retained_differences, retained_tasks)):
        if values is not None:
            if len(values) > planned:
                raise ValueError("observations exceed the predeclared sample")
            if any(not isfinite(x) or not -1 <= x <= 1 for x in values):
                raise ValueError("paired mean differences must lie in [-1, 1]")
    reason = None
    if retained_tasks == 0:
        reason = "empty_retained_subset"
    elif failure_differences is None or retained_differences is None:
        reason = "evaluation_unavailable"
    elif (len(failure_differences) != planned_failure_tasks
          or len(retained_differences) != retained_tasks):
        reason = "incomplete_evaluation"
    if reason is not None:
        return TwoGateDecision("abstain", reason, None, None, None, None, 0.0, risk, False)

    z = stored_failures / stored_tasks
    failure_contribution = z * sum(failure_differences) / planned_failure_tasks
    retained_change = sum(abs(x) for x in retained_differences) / retained_tasks
    epsilon_v = sqrt(log(2 / beta_rollout) / (2 * rollouts_per_agent))
    epsilon_z = sqrt(log(2 / beta_stored_rate) / (2 * stored_tasks))
    epsilon_f = sqrt(2 * log(2 / beta_failure) / planned_failure_tasks)
    epsilon_r = sqrt(log(2 / beta_retained) / (2 * stored_tasks))
    epsilon_l = epsilon_z + (z + epsilon_z) * (2 * epsilon_v + epsilon_f)
    epsilon_d = (2 * epsilon_v + epsilon_r + epsilon_z) / (1 - z)
    gain = (improvement_threshold - epsilon_l
            - (1 - z + epsilon_z) * (retention_tolerance + epsilon_d))
    if gain <= 0:
        terminal, reason = "reject", "nonpositive_gain_bound"
    elif failure_contribution < improvement_threshold:
        terminal, reason = "reject", "failure_improvement_gate"
    elif retained_change > retention_tolerance:
        terminal, reason = "reject", "retained_absolute_change_gate"
    else:
        terminal, reason = "accept", "two_gates_and_positive_gain"
    return TwoGateDecision(
        terminal, reason, z, failure_contribution, retained_change,
        (epsilon_l, epsilon_d, epsilon_z), gain, risk, terminal == "accept",
    )
