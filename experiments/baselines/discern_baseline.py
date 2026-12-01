import math
import random

import numpy as np

from branchcert import requirements

STREAM_HORIZON = 60_000
BET_CAP = 0.5


def predictable_plugin_bounds(values, delta):
    count = np.arange(1, len(values) + 1, dtype=float)
    running_mean = (0.5 + np.cumsum(values)) / (count + 1)
    previous_mean = np.concatenate(([0.5], running_mean[:-1]))
    running_variance = (0.25 + np.cumsum((values - running_mean) ** 2)) / (count + 1)
    previous_variance = np.concatenate(([0.25], running_variance[:-1]))
    log_threshold = math.log(2 / delta)
    bets = np.minimum(np.sqrt(2 * log_threshold / (previous_variance * count * np.log1p(count))), BET_CAP)
    penalty = np.cumsum((values - previous_mean) ** 2 * (-np.log1p(-bets) - bets))
    bet_mass = np.cumsum(bets)
    center = np.cumsum(bets * values) / bet_mass
    radius = (log_threshold + penalty) / bet_mass
    return np.maximum.accumulate(center - radius), np.minimum.accumulate(center + radius)


def first_tick(fired):
    hits = np.flatnonzero(fired)
    return int(hits[0]) + 1 if len(hits) else math.inf


def verdict_ticks(losses_difference, requirement, tasks, delta, zero_label_tier):
    tolerance = (1 - requirement) / tasks
    use_zero_label_tier = zero_label_tier and tolerance > 0
    audit_delta = delta / 2 if use_zero_label_tier else delta
    lower, upper = predictable_plugin_bounds((losses_difference + 1) / 2, audit_delta)
    meet = first_tick(2 * upper - 1 < tolerance)
    if use_zero_label_tier:
        _, disagreement_upper = predictable_plugin_bounds(np.abs(losses_difference), delta / 2)
        meet = min(meet, first_tick(disagreement_upper < tolerance))
    fail = first_tick(2 * lower - 1 > -requirement / tasks)
    return (meet, math.inf) if meet <= fail else (math.inf, fail)


def discern(round_table, scores, alpha, seed, budget, horizon=STREAM_HORIZON, zero_label_tier=False,
            schedule="sequential"):
    rng = random.Random(seed)
    candidates = list(round_table["candidate_ids"])
    targets = list(round_table["task_ids"])
    sizes = {target: len(round_table["task_ids"][target]) for target in targets}
    needed = requirements(round_table)
    delta = alpha / (len(candidates) * len(targets))
    streams = {target: np.array(rng.choices(range(sizes[target]), k=horizon)) for target in targets}
    distinct = {}
    for target in targets:
        first_seen = np.zeros(horizon, dtype=int)
        first_seen[np.unique(streams[target], return_index=True)[1]] = 1
        distinct[target] = np.concatenate(([0], np.cumsum(first_seen)))
    meet, fail = {}, {}
    for candidate in candidates:
        for target in targets:
            parent = np.asarray(scores[None][target], dtype=float)[streams[target]]
            child = np.asarray(scores[candidate][target], dtype=float)[streams[target]]
            meet[candidate, target], fail[candidate, target] = verdict_ticks(
                parent - child, needed[target], sizes[target], delta, zero_label_tier)
    accept_tick = {candidate: max(meet[candidate, target] for target in targets) for candidate in candidates}
    exclude_tick = {candidate: min(fail[candidate, target] for target in targets) for candidate in candidates}

    def consumed(candidate, target, end):
        return min(meet[candidate, target], fail[candidate, target], exclude_tick[candidate], end, horizon)

    def cells(reads):
        return sum(distinct[target][max((reads.get((candidate, target), 0) for candidate in candidates),
                                        default=0)]
                   + sum(distinct[target][reads.get((candidate, target), 0)] for candidate in candidates)
                   for target in targets)

    def settle(reads, terminal, accepted):
        spent = int(cells(reads))
        if spent > budget:
            return {"terminal": "unresolved", "accepted": None, "cells": budget}
        return {"terminal": terminal, "accepted": accepted, "cells": spent}

    if schedule == "sequential":
        reads = {}
        for candidate in candidates:
            for target in targets:
                reads[candidate, target] = consumed(candidate, target, accept_tick[candidate])
            if accept_tick[candidate] < math.inf:
                return settle(reads, "accept", candidate)
        if all(tick < math.inf for tick in exclude_tick.values()):
            return settle(reads, "none_better", None)
        return settle(reads, "unresolved", None)
    first_accept = min(candidates, key=lambda candidate: (accept_tick[candidate], candidates.index(candidate)))
    if accept_tick[first_accept] < math.inf:
        end, terminal, accepted = accept_tick[first_accept], "accept", first_accept
    elif all(tick < math.inf for tick in exclude_tick.values()):
        end, terminal, accepted = max(exclude_tick.values()), "none_better", None
    else:
        end, terminal, accepted = horizon, "unresolved", None
    reads = {(candidate, target): consumed(candidate, target, end) for candidate in candidates for target in targets}
    return settle(reads, terminal, accepted)
