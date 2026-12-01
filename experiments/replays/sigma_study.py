import argparse
import concurrent.futures
import json
import math
import random
import statistics
from pathlib import Path

import numpy as np

from branchcert import (
    BETTING_FRACTIONS,
    FinitePopulationTotal,
    parent_first_exact,
    qualifying,
    requirements,
    sigma_certificate,
)
from experiments.baselines.discern_baseline import discern
from experiments.baselines.offline_baselines import lucb_control, successive_halving
from experiments.baselines.slice_wise_baseline import slice_wise


def offline_matrix(table, scores):
    matrix = {"candidate_ids": table["candidate_ids"], "task_ids": table["task_ids"],
              "thresholds": {target: str(value) for target, value in table["thresholds"].items()}}
    cells = {(program, target, index): value for program, rows in scores.items()
             for target, values in rows.items() for index, value in enumerate(values)}
    return matrix, cells


def sampling_baseline(method):
    def run(table, scores, alpha, seed, budget):
        matrix, cells = offline_matrix(table, scores)
        outcome = method(matrix, cells, budget, seed=seed)
        terminal = {"leader_named": "accept"}.get(outcome["terminal"], outcome["terminal"])
        return {"terminal": terminal, "accepted": (outcome["accepted"] or [None])[0], "cells": outcome["rollouts"]}
    return run


def paired_sigma_certificate(round_table, scores, alpha, seed, budget, adaptive=True, without_replacement=True,
                      exact_range=True, fractions=BETTING_FRACTIONS):
    rng = random.Random(seed)
    candidates = list(round_table["candidate_ids"])
    targets = list(round_table["task_ids"])
    sizes = {target: len(round_table["task_ids"][target]) for target in targets}
    needed = requirements(round_table)
    level = alpha / (len(candidates) * len(targets))
    orders = {target: rng.sample(range(sizes[target]), sizes[target]) for target in targets}
    totals = {(candidate, target): FinitePopulationTotal(sizes[target], level, without_replacement, fractions,
                                                         exact_range)
              for candidate in candidates for target in targets}
    progress = {(candidate, target): 0 for candidate in candidates for target in targets}
    parent_read, cells = set(), 0
    excluded = set()

    def read(candidate, target):
        nonlocal cells
        index = orders[target][progress[candidate, target]]
        cost = 1 + ((target, index) not in parent_read)
        parent_read.add((target, index))
        progress[candidate, target] += 1
        cells += cost
        totals[candidate, target].observe(scores[candidate][target][index] - scores[None][target][index])

    while True:
        for candidate in candidates:
            if candidate in excluded:
                continue
            if all(totals[candidate, target].certifies_at_least(needed[target]) for target in targets):
                return {"terminal": "accept", "accepted": candidate, "cells": cells}
            if any(totals[candidate, target].certifies_below(needed[target]) for target in targets):
                excluded.add(candidate)
        active = [candidate for candidate in candidates if candidate not in excluded]
        if not active:
            return {"terminal": "none_better", "accepted": None, "cells": cells}
        steps = [(candidate, target) for candidate in active for target in targets
                 if progress[candidate, target] < sizes[target]
                 and not totals[candidate, target].certifies_at_least(needed[target])]
        if not steps or cells + 2 > budget:
            return {"terminal": "unresolved", "accepted": None, "cells": cells}
        if adaptive:
            leader = max(active, key=lambda candidate: min(
                (totals[candidate, target].optimistic_total() - needed[target]) / sizes[target]
                for target in targets))
            leader_steps = [step for step in steps if step[0] == leader] or steps
            read(*min(leader_steps, key=lambda step: progress[step] / sizes[step[1]]))
        else:
            target = min(targets, key=lambda name: min(progress[candidate, name] for candidate in active) / sizes[name]
                         if any(step[1] == name for step in steps) else math.inf)
            for candidate in active:
                if (candidate, target) in steps:
                    read(candidate, target)


def paired_iid_betting(round_table, scores, alpha, seed, budget):
    return paired_sigma_certificate(round_table, scores, alpha, seed, budget, adaptive=False, without_replacement=False,
                             exact_range=False)


def bayesian_stopping(round_table, scores, alpha, seed, budget):
    rng = random.Random(seed)
    candidates = list(round_table["candidate_ids"])
    targets = list(round_table["task_ids"])
    sizes = {target: len(round_table["task_ids"][target]) for target in targets}
    thresholds = round_table["thresholds"]
    orders = {target: rng.sample(range(sizes[target]), sizes[target]) for target in targets}
    counts = {(candidate, target): np.ones(3) for candidate in candidates for target in targets}
    parent_read, cells, position = set(), 0, 0
    sampler = np.random.default_rng(seed)
    active = list(candidates)
    while active:
        decided = []
        for candidate in active:
            draws = {target: sampler.dirichlet(counts[candidate, target], 400) @ np.array([-1.0, 0.0, 1.0])
                     for target in targets}
            qualify = np.mean(np.all([draws[target] >= thresholds[target] for target in targets], axis=0))
            if qualify >= 1 - alpha:
                return {"terminal": "accept", "accepted": candidate, "cells": cells}
            if qualify <= alpha:
                decided.append(candidate)
        active = [candidate for candidate in active if candidate not in decided]
        if not active:
            return {"terminal": "none_better", "accepted": None, "cells": cells}
        if position >= max(sizes.values()) or cells + len(active) * len(targets) * 2 > budget:
            return {"terminal": "unresolved", "accepted": None, "cells": cells}
        for target in targets:
            if position >= sizes[target]:
                continue
            index = orders[target][position]
            if (target, index) not in parent_read:
                parent_read.add((target, index))
                cells += 1
            for candidate in active:
                cells += 1
                difference = scores[candidate][target][index] - scores[None][target][index]
                counts[candidate, target][difference + 1] += 1
        position += 1
    return {"terminal": "none_better", "accepted": None, "cells": cells}


def sigma_variant(**changes):
    options = dict(changes)
    alpha_scale = options.pop("alpha_scale", 1.0)
    return lambda table, scores, alpha, seed, budget: sigma_certificate(table, scores, alpha * alpha_scale, seed,
                                                                         budget, **options)


METHODS = {
    "successive_halving": sampling_baseline(successive_halving),
    "hoeffding_race": sampling_baseline(lucb_control),
    "sigma": sigma_variant(),
    "sigma_without_lazy_parent": sigma_variant(lazy_parent=False),
    "sigma_without_one_sided_levels": sigma_variant(one_sided=False),
    "sigma_without_wide_bets": sigma_variant(wide=False),
    "sigma_without_confidence_sequence": sigma_variant(alpha_scale=1e-300),
    "sigma_without_finite_population": sigma_variant(without_replacement=False),
    "sigma_without_row_shuffle": sigma_variant(shuffle=False),
    "sigma_without_set_level_correction": sigma_variant(alpha_scale=10.0),
    "sigma_with_adaptive_allocation": sigma_variant(adaptive=True),
    "sigma_first_version": sigma_variant(one_sided=False, wide=False, lazy_parent=False),
    "sigma_paired_without_parent_row": lambda table, scores, alpha, seed, budget: paired_sigma_certificate(
        table, scores, alpha, seed, budget),
    "paired_iid_betting": paired_iid_betting,
    "bayesian_stopping": bayesian_stopping,
    "discern": discern,
    "slice_wise": slice_wise,
}


def study_round(arguments):
    table, alpha, seeds, methods = arguments
    scores = {None if program == table["parent_id"] else program: rows for program, rows in table["scores"].items()}
    truth = qualifying(table, scores)
    budget = (len(table["candidate_ids"]) + 1) * sum(len(tasks) for tasks in table["task_ids"].values())
    exact = parent_first_exact(table, scores, budget)
    row = {"round": table["round"], "cells": budget, "candidates": len(table["candidate_ids"]),
           "qualifying": len(truth), "parent_first_exact": exact}
    for name in methods:
        method = METHODS[name]
        runs = [method(table, scores, alpha, seed, budget) for seed in seeds]
        decided = [run for run in runs if run["terminal"] != "unresolved"]
        agreeing = [run for run in decided if (run["terminal"] == "accept" and run["accepted"] in truth)
                    or (run["terminal"] == "none_better" and not truth)]
        row[name] = {"median_cells": statistics.median(run["cells"] for run in runs),
                     "decision_rate": len(decided) / len(runs),
                     "agreement_rate": len(agreeing) / len(decided) if decided else None,
                     "terminals": sorted({run["terminal"] for run in runs})}
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rounds", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--methods", nargs="+", choices=sorted(METHODS), default=sorted(METHODS))
    args = parser.parse_args()
    tables = json.loads(args.rounds.read_text())["rounds"][:args.limit]
    seeds = [20260923 + step for step in range(args.seeds)]
    with concurrent.futures.ProcessPoolExecutor() as pool:
        rows = list(pool.map(study_round, [(table, args.alpha, seeds, args.methods) for table in tables]))
    args.output.write_text(json.dumps({"schema": "branchcert-sigma-study-v1", "alpha": args.alpha,
                                       "seeds": args.seeds, "rows": rows}, indent=1) + "\n", encoding="utf-8")
    for row in rows:
        print(row["round"], row["cells"], row["qualifying"], row["parent_first_exact"]["cells"],
              row["parent_first_exact"]["terminal"],
              *(f"{name}:{row[name]['median_cells']:.0f}/{row[name]['decision_rate']:.2f}/{row[name]['agreement_rate']}"
                for name in args.methods))


if __name__ == "__main__":
    main()
