"""The exact certificate (Theorem 1) and BranchCert-E, which runs it with a planner (Algorithm 1, Appendix B.3).

The exact certificate bounds every unread score by its lowest and highest value, so its verdicts hold for every table
that agrees with the cells read. ExactPlanner reads one cell at a time under a frozen product prior on the unread
scores, and its "prefix_commitment" schedule is BranchCert-E: it reads the first cell of the read plan with the largest
completion probability (eq. 8, Theorem 3). Certificate terminals keep the names of the released records:
"certified_child" is ACCEPT, "supply_absent" is NONE BETTER and "unresolved" is UNDECIDED.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from math import ceil

from .sigma import requirements

Exact = int | Fraction
Population = Sequence[Exact | None]


def _exact(value: Exact) -> Fraction:
    if type(value) not in (int, Fraction):
        raise TypeError("outcomes, bounds, and thresholds require int or Fraction")
    return Fraction(value)


def completion_interval(
    population: Population, *, lower: Exact = -1, upper: Exact = 1
) -> tuple[Fraction, Fraction]:
    """Return attainable extremal means for every bounded completion.

    Positions identify a fixed population. Each None denotes an unrevealed cell.
    The endpoints use the observed sum and the remaining cell count.
    """
    lower, upper = _exact(lower), _exact(upper)
    if lower > upper or len(population) == 0:
        raise ValueError("bounds must be ordered and population must be nonempty")
    observed = [_exact(value) for value in population if value is not None]
    if any(value < lower or value > upper for value in observed):
        raise ValueError("observed outcome lies outside the population bounds")
    remaining = len(population) - len(observed)
    total = sum(observed, Fraction())
    return (
        (total + remaining * lower) / len(population),
        (total + remaining * upper) / len(population),
    )


@dataclass(frozen=True)
class Certificate:
    terminal: str
    certified_candidates: tuple[str, ...]
    excluded_candidates: dict[str, str]
    intervals: dict[str, dict[str, tuple[Fraction, Fraction]]]


def certificate_from_intervals(
    intervals: dict[str, dict[str, tuple[Fraction, Fraction]]],
    thresholds: Mapping[str, Exact],
) -> Certificate:
    """Classify precomputed enclosing mean intervals against declared targets."""
    certified = []
    excluded = {}
    for candidate, bounds in intervals.items():
        if all(bounds[target][0] >= value for target, value in thresholds.items()):
            certified.append(candidate)
        for target, value in thresholds.items():
            if bounds[target][1] < value:
                excluded[candidate] = target
                break
    terminal = "unresolved"
    if certified:
        terminal = "certified_child"
    elif len(excluded) == len(intervals):
        terminal = "supply_absent"
    return Certificate(terminal, tuple(certified), excluded, intervals)


class AcquisitionFailure(Exception):
    """A typed execution terminal preserving the unsuccessful query identity."""

    def __init__(self, failure_type: str, message: str):
        super().__init__(message)
        self.failure_type = failure_type


# A cell names its program (None for the parent, else a candidate), its target and its task index.
Cell = tuple[str | None, str, int]


def exact_certificate(
    candidates: Mapping[str, Mapping[str, Population]],
    parent: Mapping[str, Population],
    thresholds: Mapping[str, Exact],
) -> Certificate:
    """The exact certificate of Theorem 1 on binary scores.

    `candidates[k][q]` and `parent[q]` list the scores of a row in task order, with None for an unread cell, and
    `thresholds[q]` is the requirement on the mean paired difference. The interval of each candidate and target runs
    from the completion that sets every unread candidate score to zero and every unread parent score to one to the
    opposite completion, so one parent score tightens the intervals of all candidates at once.
    """
    if not thresholds or parent.keys() != thresholds.keys():
        raise ValueError("parent targets must match nonempty thresholds")
    exact_thresholds = {q: _exact(t) for q, t in thresholds.items()}
    base = {q: completion_interval(row, lower=0, upper=1) for q, row in parent.items()}
    intervals = {}
    for candidate, rows in candidates.items():
        if rows.keys() != thresholds.keys():
            raise ValueError("candidate targets must match thresholds")
        intervals[candidate] = {}
        for target, row in rows.items():
            if len(row) != len(parent[target]):
                raise ValueError("paired target populations must have equal sizes")
            low, high = completion_interval(row, lower=0, upper=1)
            intervals[candidate][target] = (low - base[target][1], high - base[target][0])
    return certificate_from_intervals(intervals, exact_thresholds)


@dataclass(frozen=True)
class Acquisition:
    certificate: Certificate
    stop_reason: str
    queries: tuple[Cell, ...]
    values: tuple[Exact, ...]
    failure_type: str | None = None
    failure_message: str | None = None


class ExactPlanner:
    """BranchCert-E: the exact certificate read cell by cell under a frozen product prior on the unread scores.

    `candidates[k][q]` and `parent[q]` give, for every row in its fixed reading order, the prior probability that a
    cell scores one, as an exact Fraction strictly between 0 and 1; `thresholds[q]` is the requirement on the mean
    paired difference. `acquire` reads cells through a `reveal(program, target, index)` callback, one budget unit per
    call, until the certificate decides or the budget is spent. The schedule "prefix_commitment" is BranchCert-E,
    "commitment_rollout" the one-step lookahead and "budget_optimal" the exact finite-horizon optimum of Theorem 3;
    "optimal" minimizes the expected number of reads, and the other schedules are the fixed orders of the paper.
    Repeated rollouts of a cell (Appendix B.4) belong to `reveal`.
    """

    def __init__(
        self,
        candidates: Mapping[str, Mapping[str, Sequence[Fraction]]],
        parent: Mapping[str, Sequence[Fraction]],
        thresholds: Mapping[str, Exact],
    ):
        if any(type(candidate) is not str for candidate in candidates):
            raise TypeError("candidate identities require strings")
        self.thresholds = {q: _exact(t) for q, t in thresholds.items()}
        self.rows = tuple((None, q) for q in parent) + tuple(
            (k, q) for k, rows in candidates.items() for q in rows
        )
        self.probabilities = tuple(tuple(parent[q] if k is None else candidates[k][q])
                                   for k, q in self.rows)
        if any(type(p) is not Fraction or not 0 < p < 1
               for row in self.probabilities for p in row):
            raise ValueError("probabilities require exact full-support Fraction values")
        self.initial = tuple(tuple(-1 for _ in row) for row in self.probabilities)
        self.candidates = tuple(candidates)
        self.certificate(self.initial)
        self.solve = cache(self._solve)
        self.solve_budget = cache(self._solve_budget)
        self.solve_commitment = cache(lambda state, budget: completion_probability(self, state, budget))
        self.solve_commitment_rollout = cache(self._solve_commitment_rollout)

    def clean(self) -> None:
        """Evict every cached Bellman state owned by this planner."""
        self.solve.cache_clear()
        self.solve_budget.cache_clear()
        self.solve_commitment.cache_clear()
        self.solve_commitment_rollout.cache_clear()

    def certificate(self, state) -> Certificate:
        candidates = {k: {} for k in self.candidates}
        parent = {}
        for (k, q), row in zip(self.rows, state, strict=True):
            values = [None if x == -1 else x for x in row]
            if k is None:
                parent[q] = values
            else:
                candidates[k][q] = values
        return exact_certificate(candidates, parent, self.thresholds)

    def actions(self, state, certificate: Certificate) -> tuple[tuple[int, int], ...]:
        """List useful next-prefix actions in deterministic physical-row order."""
        unresolved_targets = {
            q for k, bounds in certificate.intervals.items()
            if k not in certificate.excluded_candidates
            for q, (low, _) in bounds.items() if low < self.thresholds[q]
        }
        actions = []
        for r, ((k, q), row) in enumerate(zip(self.rows, state, strict=True)):
            if -1 not in row or q not in unresolved_targets:
                continue
            if k is not None and (k in certificate.excluded_candidates
                                 or certificate.intervals[k][q][0] >= self.thresholds[q]):
                continue
            actions.append((r, row.index(-1)))
        return tuple(actions)

    @staticmethod
    def legal_actions(state):
        """Enumerate every next physical-row prefix coordinate."""
        return tuple((row, values.index(-1)) for row, values in enumerate(state) if -1 in values)

    @staticmethod
    def observed(state, row, index, value):
        values = state[row][:index] + (value,) + state[row][index + 1:]
        return state[:row] + (values,) + state[row + 1:]

    def _solve(self, state) -> tuple[Fraction, tuple[int, int] | None]:
        cert = self.certificate(state)
        if cert.terminal != "unresolved":
            return Fraction(), None
        best = None
        for row, index in self.legal_actions(state):
            p = self.probabilities[row][index]
            expected = 1 + sum(
                weight * self.solve(self.observed(state, row, index, value))[0]
                for value, weight in ((0, 1 - p), (1, p))
            )
            if best is None or expected < best[0]:
                best = (expected, (row, index))
        if best is None:
            raise RuntimeError("unresolved certificate requires a physical action")
        return best

    def _solve_budget(self, state, budget: int, cost_optimal_only: bool = False) -> tuple[Fraction, tuple[int, int] | None]:
        """Maximize certified-child probability within the remaining physical calls.

        This exponential finite-horizon control enumerates every legal row-prefix
        action. Ties follow physical-row order. The objective charges neither
        supply-absence discovery nor unused calls. Product priors govern the
        transition law; completion certificates govern the absorbing terminals.
        cost_optimal_only restricts each decision to expected-cost minimizers
        and maximizes budget success across their complete deterministic tie set.
        """
        if type(budget) is not int or budget < 0:
            raise ValueError("budget requires a nonnegative integer")
        cert = self.certificate(state)
        if cert.terminal != "unresolved" or budget == 0:
            return Fraction(cert.terminal == "certified_child"), None
        cost_optimum = self.solve(state)[0] if cost_optimal_only else None
        best = None
        for row, index in self.legal_actions(state):
            p = self.probabilities[row][index]
            if cost_optimal_only:
                expected_cost = 1 + sum(
                    weight * self.solve(self.observed(state, row, index, value))[0]
                    for value, weight in ((0, 1 - p), (1, p))
                )
                if expected_cost != cost_optimum:
                    continue
            probability = sum(
                weight * self.solve_budget(
                    self.observed(state, row, index, value), budget - 1, cost_optimal_only)[0]
                for value, weight in ((0, 1 - p), (1, p))
            )
            if best is None or probability > best[0]:
                best = (probability, (row, index))
        if best is None:
            raise RuntimeError("unresolved certificate requires a physical action")
        return best

    def _solve_commitment_rollout(self, state, budget):
        """Choose a legal action by one-step expected named-prefix commitment.

        The successor planner may name a different child after each outcome.
        The search enumerates all legal prefix heads with deterministic row ties.
        Its continuation potential is the exact fixed-plan probability.
        """
        if type(budget) is not int or budget < 0:
            raise ValueError("budget requires a nonnegative integer")
        cert = self.certificate(state)
        if cert.terminal != "unresolved" or budget == 0:
            return Fraction(cert.terminal == "certified_child"), None
        best = None
        for row, index in self.legal_actions(state):
            p = self.probabilities[row][index]
            value = sum(weight * self.solve_commitment(
                self.observed(state, row, index, bit), budget - 1)[0]
                for bit, weight in ((0, 1-p), (1, p)))
            if best is None or value > best[0]:
                best = value, (row, index)
        return best

    def acquire(
        self, reveal: Callable[[str | None, str, int], Exact], *, budget: int,
        schedule: str = "optimal", order: Sequence[Cell] | None = None,
    ) -> Acquisition:
        """Acquire using expected-cost, finite-budget, or fixed-role priority.

        Fixed-role controls choose the first useful row in their role order.
        Every callback attempt consumes one budget unit, including typed failures.
        Static orders may access any unobserved coordinate and retain source
        list entries until a certificate terminal. Row-prefix constraints govern
        the other schedules.
        """
        if type(budget) is not int or budget < 0:
            raise ValueError("budget requires a nonnegative integer")
        if schedule not in ("optimal", "budget_optimal", "cost_optimal_budget_ties", "incumbent_first", "child_first", "static", "prefix_commitment", "commitment_rollout", "head_favorable"):
            raise ValueError("unknown physical schedule")
        static_actions = None
        if schedule == "static":
            physical_actions = {(k, q, i): (r, i) for r, (k, q) in enumerate(self.rows)
                                for i in range(len(self.initial[r]))}
            if order is None or len(order) != len(physical_actions) or set(order) != set(physical_actions):
                raise ValueError("static order must contain each physical coordinate exactly once")
            static_actions = tuple(physical_actions[cell] for cell in order)
        elif order is not None:
            raise ValueError("an explicit order requires the static schedule")
        state, queries, values = self.initial, [], []
        cert = self.certificate(state)
        for spent in range(budget):
            if cert.terminal != "unresolved":
                break
            if schedule == "static":
                row, index = static_actions[spent]
            elif schedule == "optimal":
                _, (row, index) = self.solve(state)
            elif schedule in ("budget_optimal", "cost_optimal_budget_ties"):
                _, (row, index) = self.solve_budget(
                    state, budget - spent, schedule == "cost_optimal_budget_ties")
            elif schedule == "prefix_commitment":
                _, plan = self.solve_commitment(state, budget - spent)
                row, index = plan[0] if plan else self.actions(state, cert)[0]
            elif schedule == "commitment_rollout":
                _, (row, index) = self.solve_commitment_rollout(state, budget - spent)
            elif schedule == "head_favorable":
                row, index = max(self.actions(state, cert), key=lambda action: (
                    self.probabilities[action[0]][action[1]] if self.rows[action[0]][0] is not None
                    else 1 - self.probabilities[action[0]][action[1]]))
            else:
                actions = self.actions(state, cert)
                row, index = min(actions, key=lambda a: (
                    self.rows[a[0]][0] is None if schedule == "child_first"
                    else self.rows[a[0]][0] is not None, a[0]
                ))
            k, q = self.rows[row]
            queries.append((k, q, index))
            try:
                value = _exact(reveal(k, q, index))
            except AcquisitionFailure as error:
                return Acquisition(cert, "acquisition_failed", tuple(queries), tuple(values),
                                         error.failure_type, str(error))
            if value not in (0, 1):
                raise ValueError("physical score must belong to the binary endpoint support")
            values.append(value)
            state = self.observed(state, row, index, int(value))
            cert = self.certificate(state)
        stop = "budget_exhausted" if cert.terminal == "unresolved" else "certificate"
        return Acquisition(cert, stop, tuple(queries), tuple(values))


def prefix_distributions(probabilities):
    """Return Poisson-binomial mass functions for every successive prefix."""
    distributions = [(Fraction(1),)]
    for probability in probabilities:
        previous = distributions[-1]
        current = [Fraction()] * (len(previous) + 1)
        for successes, mass in enumerate(previous):
            current[successes] += mass * (1 - probability)
            current[successes + 1] += mass * probability
        distributions.append(tuple(current))
    return distributions


def completion_probability(planner, state, budget):
    """The completion probability W of eq. 8 and its read plan, from transcript `state` with `budget` reads left.

    A read plan for one candidate reads a further prefix of its row and of the parent row on every target. Under the
    product prior the favorable units it collects on a target follow a Poisson-binomial law, the targets use disjoint
    cells, and a budget knapsack over the targets finds the plan most likely to clear every shortfall. A candidate
    whose shortfall exceeds the budget leaves planning (Proposition 2). Returns (probability, plan as (row, index)
    pairs) in O(KQ(N_max + B^3)) arithmetic operations (Proposition 3), with exact rational arithmetic on top.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("budget requires a nonnegative integer")
    certificate = planner.certificate(state)
    if certificate.terminal != "unresolved" or budget == 0:
        return Fraction(certificate.terminal == "certified_child"), ()
    budget = min(budget, sum(row.count(-1) for row in state))
    row_ids = dict(zip(planner.rows, range(len(planner.rows)), strict=True))
    remaining, distributions = {}, {}
    for row, (role, _) in enumerate(planner.rows):
        indices = tuple(i for i, value in enumerate(state[row]) if value == -1)
        if indices and any(value != -1 for value in state[row][indices[0]:]):
            raise ValueError("commitment planning requires prefix transcripts")
        remaining[row] = indices[:budget]
        probabilities = [planner.probabilities[row][i] if role is not None
                         else 1 - planner.probabilities[row][i] for i in indices[:budget]]
        distributions[row] = prefix_distributions(probabilities)
    best = (Fraction(), ())
    for child in planner.candidates:
        if child in certificate.excluded_candidates:
            continue
        deficits = {target: max(0, ceil((planner.thresholds[target]
                                         - certificate.intervals[child][target][0])
                                        * len(state[row_ids[None, target]])))
                    for target in planner.thresholds}
        if sum(deficits.values()) > budget:
            continue
        combined = {0: (Fraction(1), ())}
        for target in planner.thresholds:
            child_row, base_row = row_ids[child, target], row_ids[None, target]
            required = deficits[target]
            options = {}
            base_tails = []
            for masses in distributions[base_row]:
                tails = [Fraction()] * (len(masses) + 1)
                for index in reversed(range(len(masses))):
                    tails[index] = tails[index + 1] + masses[index]
                base_tails.append(tails)
            for child_count, masses in enumerate(distributions[child_row]):
                for base_count, tails in enumerate(base_tails[:budget - child_count + 1]):
                    cost = child_count + base_count
                    probability = sum((mass * tails[min(max(required - successes, 0), len(tails) - 1)]
                                       for successes, mass in enumerate(masses)), Fraction())
                    if cost not in options or probability > options[cost][0]:
                        actions = tuple(sorted(
                            [(child_row, i) for i in remaining[child_row][:child_count]]
                            + [(base_row, i) for i in remaining[base_row][:base_count]]))
                        options[cost] = probability, actions
            updated = {}
            for spent, (probability, actions) in combined.items():
                for cost, (target_probability, target_actions) in options.items():
                    if spent + cost > budget:
                        continue
                    value = probability * target_probability
                    if spent + cost not in updated or value > updated[spent + cost][0]:
                        updated[spent + cost] = value, actions + target_actions
            combined = updated
        for _, (probability, actions) in sorted(combined.items()):
            if probability > best[0]:
                best = probability, tuple(sorted(actions))
    return best


def parent_first_exact(round_table, scores, budget):
    """The exact certificate of Theorem 1 read parent first: the parent row, then each candidate row in turn.

    Takes the round table and scores of `sigma_certificate` and returns the same {"terminal", "accepted", "cells"}.
    A candidate row stops once it is certified or excluded on the current target. The rule uses no randomness.
    """
    candidates = list(round_table["candidate_ids"])
    targets = list(round_table["task_ids"])
    needed = requirements(round_table)
    cells = sum(len(tasks) for tasks in round_table["task_ids"].values())
    if cells > budget:
        return {"terminal": "unresolved", "accepted": None, "cells": budget}
    parent_sum = {target: sum(scores[None][target]) for target in targets}
    excluded = 0
    for candidate in candidates:
        rows = {target: scores[candidate][target] for target in targets}
        observed = {target: 0 for target in targets}
        lower = {target: -parent_sum[target] for target in targets}
        upper = {target: len(rows[target]) - parent_sum[target] for target in targets}
        for target in targets:
            for value in rows[target]:
                if cells >= budget:
                    return {"terminal": "unresolved", "accepted": None, "cells": cells}
                cells += 1
                observed[target] += 1
                lower[target] += value
                upper[target] -= 1 - value
                if upper[target] < needed[target]:
                    break
                if lower[target] >= needed[target]:
                    break
            if upper[target] < needed[target]:
                excluded += 1
                break
        else:
            if all(lower[target] >= needed[target] for target in targets):
                return {"terminal": "accept", "accepted": candidate, "cells": cells}
    if excluded == len(candidates):
        return {"terminal": "none_better", "accepted": None, "cells": cells}
    return {"terminal": "unresolved", "accepted": None, "cells": cells}
