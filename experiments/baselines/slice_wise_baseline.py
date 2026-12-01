import math
import random

from branchcert import requirements

DIFFERENCE_LOW, DIFFERENCE_HIGH = -1, 1
DIFFERENCE_WIDTH = DIFFERENCE_HIGH - DIFFERENCE_LOW


def hoeffding_radius(sample_size, pool_size, level, finite_population):
    shrinkage = 1 - (sample_size - 1) / pool_size if finite_population else 1.0
    return DIFFERENCE_WIDTH * math.sqrt(shrinkage * math.log(1 / level) / (2 * sample_size))


def certification_sample_size(margin, pool_size, level, slice_count, power_miss):
    if margin <= 0:
        return None
    quantile = math.sqrt(math.log(1 / level)) + math.sqrt(math.log(slice_count / power_miss))
    return min(pool_size, math.ceil(DIFFERENCE_WIDTH ** 2 * quantile ** 2 / (2 * margin ** 2)))


def slice_wise(round_table, scores, alpha, seed, budget, plan="bonferroni", development_share=0.1,
               power_miss=0.2, finite_population=True):
    rng = random.Random(seed)
    candidates = list(round_table["candidate_ids"])
    targets = list(round_table["task_ids"])
    needed = requirements(round_table)
    read_cells = set()

    def read(program, target, index):
        read_cells.add((program, target, index))
        return scores[program][target][index]

    development, pool = {}, {}
    for target in targets:
        order = rng.sample(range(len(round_table["task_ids"][target])), len(round_table["task_ids"][target]))
        cut = min(len(order) - 1, max(1, round(development_share * len(order))))
        development[target], pool[target] = order[:cut], order[cut:]

    development_sum = {(candidate, target): sum(read(candidate, target, index) - read(None, target, index)
                                                for index in development[target])
                       for candidate in candidates for target in targets}
    if len(read_cells) > budget:
        return {"terminal": "unresolved", "accepted": None, "cells": budget}

    def planning_margin(candidate, target):
        pool_size = len(pool[target])
        observed_mean = development_sum[candidate, target] / len(development[target])
        return observed_mean - (needed[target] - development_sum[candidate, target]) / pool_size

    def sample_plan(candidate, level):
        sizes = {target: certification_sample_size(planning_margin(candidate, target), len(pool[target]), level,
                                                   len(targets), power_miss)
                 for target in targets}
        return None if None in sizes.values() else sizes

    screened = [(candidate, sample_plan(candidate, alpha)) for candidate in candidates]
    library = [candidate for candidate, sizes in screened if sizes is not None]
    level = alpha if plan == "fixed_sequence" else alpha / max(len(library), 1)
    plans = {candidate: sample_plan(candidate, level) for candidate in library}
    library.sort(key=lambda candidate: (sum(plans[candidate].values()),
                                        -min(planning_margin(candidate, target) for target in targets)))

    def lower_total_slack(candidate, target):
        sample_size, pool_size = plans[candidate][target], len(pool[target])
        observed = sum(read(candidate, target, index) - read(None, target, index)
                       for index in pool[target][:sample_size])
        certain = observed + DIFFERENCE_LOW * (pool_size - sample_size)
        bound = pool_size * (observed / sample_size - hoeffding_radius(sample_size, pool_size, level,
                                                                       finite_population))
        return development_sum[candidate, target] + max(certain, bound) - needed[target]

    certified = []
    for candidate in library:
        slack = min(lower_total_slack(candidate, target) for target in targets)
        if len(read_cells) > budget:
            return {"terminal": "unresolved", "accepted": None, "cells": budget}
        if slack >= 0:
            certified.append((slack, candidate))
            if plan == "fixed_sequence":
                break
        elif plan == "fixed_sequence":
            break
    if certified:
        return {"terminal": "accept", "accepted": max(certified, key=lambda item: item[0])[1],
                "cells": len(read_cells)}
    # Incumbent fallback supplies no upper-bound certificate excluding every candidate.
    return {"terminal": "unresolved", "accepted": None, "cells": len(read_cells)}
