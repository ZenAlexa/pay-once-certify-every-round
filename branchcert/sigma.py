"""BranchCert-Sigma (Section 4.1, Algorithm 2) and the quantities of a round (eq. 1)."""

import math
import random

import numpy as np

BETTING_FRACTIONS = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9])


class FinitePopulationTotal:
    """Confidence sequence for the total paired difference of one row read without replacement (eq. 4 with p = 0).

    It tracks every integer total m from low * tasks to high * tasks and the mixture wealth of the bets against m, so
    one `observe` is one read. With `upper_alpha`, the lower and the upper set run at their own levels.
    """

    def __init__(self, tasks, alpha, without_replacement=True, fractions=BETTING_FRACTIONS, exact_range=True,
                 low=-1, high=1, upper_alpha=None, wide=False):
        self.tasks = tasks
        self.low, self.high = low, high
        self.one_sided = upper_alpha is not None
        self.log_threshold = math.log(1 / alpha)
        self.upper_log_threshold = math.log(1 / upper_alpha) if self.one_sided else self.log_threshold
        self.without_replacement = without_replacement
        self.exact_range = exact_range
        self.wide = wide
        self.totals = np.arange(low * tasks, high * tasks + 1, dtype=float)
        self.fractions = np.asarray(fractions, dtype=float)[:, None]
        self.log_wealth = np.zeros((2 * len(fractions), len(self.totals)))
        self.surviving = np.ones(len(self.totals), dtype=bool)
        self.surviving_upper = np.ones(len(self.totals), dtype=bool)
        self.feasible = np.ones(len(self.totals), dtype=bool)
        self.count = 0
        self.observed_sum = 0

    def bets(self, conditional_mean):
        if self.wide:
            up = self.fractions / np.maximum(conditional_mean - self.low, 0.05)
            down = self.fractions / np.maximum(self.high - conditional_mean, 0.05)
        else:
            up = down = np.broadcast_to(self.fractions / (self.high - self.low), (len(self.fractions),
                                                                                  len(conditional_mean)))
        return np.concatenate([up, -down])

    @staticmethod
    def mixture(log_wealth):
        peak = log_wealth.max(axis=0)
        return peak + np.log(np.exp(log_wealth - peak).mean(axis=0))

    def observe(self, difference):
        if self.without_replacement:
            conditional_mean = (self.totals - self.observed_sum) / (self.tasks - self.count)
        else:
            conditional_mean = self.totals / self.tasks
        self.feasible &= (conditional_mean >= self.low) & (conditional_mean <= self.high)
        conditional_mean = np.clip(conditional_mean, self.low, self.high)
        self.log_wealth += np.log1p(self.bets(conditional_mean) * (difference - conditional_mean))
        half = len(self.fractions)
        if self.one_sided:
            self.surviving &= self.mixture(self.log_wealth[:half]) < self.log_threshold
            self.surviving_upper &= self.mixture(self.log_wealth[half:]) < self.upper_log_threshold
        else:
            self.surviving &= self.mixture(self.log_wealth) < self.log_threshold
            self.surviving_upper = self.surviving
        self.count += 1
        self.observed_sum += difference
        if self.exact_range:
            unread = self.tasks - self.count
            self.feasible &= ((self.totals >= self.observed_sum + self.low * unread)
                              & (self.totals <= self.observed_sum + self.high * unread))

    def observe_cell(self, index, difference):
        self.observe(difference)

    def restrict(self, lower, upper):
        self.feasible &= (self.totals >= lower) & (self.totals <= upper)

    def confidence_set(self, surviving):
        joint = surviving & self.feasible
        return joint if joint.any() else self.feasible

    @property
    def plausible(self):
        return self.confidence_set(self.surviving & self.surviving_upper)

    def certifies_at_least(self, requirement):
        return not self.confidence_set(self.surviving)[self.totals < requirement].any()

    def certifies_below(self, requirement):
        return not self.confidence_set(self.surviving_upper)[self.totals >= requirement].any()

    def optimistic_slack(self, requirement):
        return (self.optimistic_total() - requirement) / self.tasks

    def mean_slack(self, requirement):
        unread = self.tasks - self.count
        center = (self.low + self.high) / 2
        estimate = self.observed_sum + unread * (self.observed_sum / self.count if self.count else center)
        return (estimate - requirement) / self.tasks

    def optimistic_total(self):
        candidates = self.totals[self.plausible]
        return candidates.max() if len(candidates) else -math.inf


def requirements(round_table):
    """The total requirement of every target, rounded up: an integer total reaches N_q b_q exactly when it reaches this."""
    return {target: math.ceil(round_table["thresholds"][target] * len(tasks) - 1e-9)
            for target, tasks in round_table["task_ids"].items()}


def sigma_certificate(round_table, scores, alpha=0.05, seed=None, budget=None, adaptive=False, without_replacement=True,
                      exact_range=True, fractions=BETTING_FRACTIONS, shuffle=True, one_sided=True, wide=True,
                      lazy_parent=True, completion=0.5, accept_share=0.5, row_total=None, paid=None, programs=None,
                      orders=None, trace=False):
    """BranchCert-Sigma for one round. The defaults are the configuration of the paper.

    round_table: {"candidate_ids": [...], "task_ids": {target: [...]}, "thresholds": {target: b}}, with b > 0 a
        required gain and b <= 0 a tolerated loss of the mean paired score difference.
    scores: {None: {target: [0 or 1 per task]}, candidate: {target: [...]}}, the parent under the key None.
    alpha: level of the round; a wrong ACCEPT and a wrong NONE BETTER each have probability at most alpha / 2.
    seed: seed of the uniform reading order of every target. budget: cap on charged cells, the whole table by default.
    paid, programs: (program, target, task index) cells paid in earlier rounds, which cost nothing, and the program
        identity of each key of `scores`.

    Returns {"terminal": "accept" (ACCEPT), "none_better" (NONE BETTER) or "unresolved" (UNDECIDED), "accepted": the
    accepted candidate or None, "cells": the cells charged}; trace=True adds the cells read and paid. The remaining
    options switch off one part of the mechanism at a time, as in Table 3.
    """
    if budget is None:
        budget = full_table_budget(round_table)
    rng = random.Random(seed)
    candidates = list(round_table["candidate_ids"])
    targets = list(round_table["task_ids"])
    sizes = {target: len(round_table["task_ids"][target]) for target in targets}
    needed = requirements(round_table)
    if one_sided:
        lower_level = accept_share * alpha / len(candidates)
        upper_level = (1 - accept_share) * alpha / len(targets)
    else:
        lower_level, upper_level = alpha / (len(candidates) * len(targets)), None
    drawn = {target: rng.sample(range(sizes[target]), sizes[target]) if shuffle else list(range(sizes[target]))
             for target in targets}
    orders = drawn if orders is None else {target: list(orders[target]) for target in targets}
    if row_total is None:
        totals = {(candidate, target): FinitePopulationTotal(sizes[target], lower_level, without_replacement,
                                                             fractions, exact_range, upper_alpha=upper_level,
                                                             wide=wide)
                  for candidate in candidates for target in targets}
    else:
        totals = {(candidate, target): row_total(candidate, target, lower_level, upper_level)
                  for candidate in candidates for target in targets}
    progress = {(candidate, target): 0 for candidate in candidates for target in targets}
    known = {target: {} for target in targets}
    read_parent_sum = {(candidate, target): 0 for candidate in candidates for target in targets}
    program = {None: None, **{candidate: candidate for candidate in candidates}, **(programs or {})}
    purchased, events = set(), []
    cells = 0

    def bill(owner, target, index):
        key = (program[owner], target, index)
        if paid is not None and key in paid:
            return 0
        purchased.add(key)
        return 1

    def outcome(terminal, accepted, spent):
        result = {"terminal": terminal, "accepted": accepted, "cells": spent}
        if trace:
            read = {(None, target): sorted(known[target]) for target in targets}
            read.update({(candidate, target): sorted(orders[target][:progress[candidate, target]])
                         for candidate in candidates for target in targets})
            result.update(read=read, purchased=purchased, events=events)
        return result

    def read_parent(target, index):
        nonlocal cells
        if index not in known[target]:
            known[target][index] = scores[None][target][index]
            cost = bill(None, target, index)
            cells += cost
            if trace:
                events.append(("parent", None, target, index, cost))
        return known[target][index]

    def complete_parent(target):
        for index in range(sizes[target]):
            read_parent(target, index)

    def tighten(candidate, target):
        sequence = totals[candidate, target]
        unread = sizes[target] - progress[candidate, target]
        known_unread = len(known[target]) - progress[candidate, target]
        parent_unread = sum(known[target].values()) - read_parent_sum[candidate, target]
        unknown = unread - known_unread
        sequence.restrict(sequence.observed_sum - parent_unread - unknown,
                          sequence.observed_sum + known_unread - parent_unread + unknown)

    if paid is not None:
        for target in targets:
            for index in range(sizes[target]):
                if (program[None], target, index) in paid:
                    known[target][index] = scores[None][target][index]
                    if trace:
                        events.append(("parent", None, target, index, 0))
            if known[target] and exact_range:
                for candidate in candidates:
                    tighten(candidate, target)
    if not lazy_parent:
        for target in targets:
            complete_parent(target)
    if cells > budget:
        return outcome("unresolved", None, budget)
    excluded = set()
    while True:
        for candidate in candidates:
            if candidate in excluded:
                continue
            if all(totals[candidate, target].certifies_at_least(needed[target]) for target in targets):
                return outcome("accept", candidate, cells)
            if any(totals[candidate, target].certifies_below(needed[target]) for target in targets):
                excluded.add(candidate)
        active = [candidate for candidate in candidates if candidate not in excluded]
        if not active:
            return outcome("none_better", None, cells)
        steps = [(candidate, target) for candidate in active for target in targets
                 if progress[candidate, target] < sizes[target]
                 and not totals[candidate, target].certifies_at_least(needed[target])]
        if not steps or cells + 2 > budget:
            return outcome("unresolved", None, cells)
        if adaptive:
            leader = max(active, key=lambda candidate: min(
                totals[candidate, target].mean_slack(needed[target]) for target in targets))
        else:
            leader = next(candidate for candidate in candidates if any(step[0] == candidate for step in steps))
        candidate_steps = [step for step in steps if step[0] == leader] or steps
        candidate, target = min(candidate_steps, key=lambda step: totals[step].optimistic_slack(needed[step[1]]))
        if lazy_parent and len(known[target]) < sizes[target] and progress[candidate, target] >= completion * sizes[target]:
            if trace:
                events.append(("complete", tuple(active), target, None, 0))
            complete_parent(target)
            for other in candidates:
                if exact_range:
                    tighten(other, target)
            continue
        index = orders[target][progress[candidate, target]]
        parent = read_parent(target, index)
        progress[candidate, target] += 1
        cost = bill(candidate, target, index)
        cells += cost
        if trace:
            events.append(("candidate", candidate, target, index, cost))
        read_parent_sum[candidate, target] += parent
        totals[candidate, target].observe_cell(index, scores[candidate][target][index] - parent)
        if exact_range:
            tighten(candidate, target)


def qualifying(table, scores):
    """The qualifying set of eq. 1 on the complete table: every candidate that meets every target's requirement."""
    needed = requirements(table)
    return {candidate for candidate in table["candidate_ids"]
            if all(sum(scores[candidate][target]) - sum(scores[None][target]) >= needed[target]
                   for target in table["task_ids"])}


def full_table_budget(table):
    """The distinct cells of a round, (K + 1) N summed over targets: one parent row serves all K candidates."""
    return (len(table["candidate_ids"]) + 1) * sum(len(tasks) for tasks in table["task_ids"].values())
