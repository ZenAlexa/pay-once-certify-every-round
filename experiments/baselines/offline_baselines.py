#!/usr/bin/env python3
"""Run every evaluation method on a complete score matrix under one budget.

Each method buys one cell at a time from the matrix and stops when its own rule
says it has an answer. The certificate methods share the bound test of
``exact_certificate``; the sampling methods carry their own stopping rules and their
decisions are checked against the complete matrix afterwards.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from fractions import Fraction as F
from pathlib import Path

from branchcert import ExactPlanner
from experiments.baselines.halfspace_order import halfspace_order
from experiments.baselines.two_gate import two_gate

CERTIFICATE_SCHEDULES = ("prefix_commitment", "incumbent_first", "child_first", "halfspace")


def load_matrix(path: Path):
    matrix = json.loads(path.read_text(encoding="utf-8"))
    table = {(row["coordinate"][0], row["coordinate"][1], row["coordinate"][2]): row["value"]
             for row in matrix["rows"]}
    return matrix, table


def make_policy(children, task_ids, *, thresholds):
    """BranchCert-E on one matrix, with a uniform prior on every cell."""
    priors = {q: [F(1, 2)] * len(ids) for q, ids in task_ids.items()}
    return ExactPlanner({child: priors for child in children}, priors, {q: F(thresholds[q]) for q in task_ids})


def truth(matrix, table):
    """Return the candidates that clear every threshold on the complete matrix."""
    thresholds = {q: F(t) for q, t in matrix["thresholds"].items()}
    qualifying = []
    for candidate in matrix["candidate_ids"]:
        clears = True
        for target, tasks in matrix["task_ids"].items():
            n = len(tasks)
            difference = sum(table[candidate, target, i] - table[None, target, i] for i in range(n))
            if F(difference, n) < thresholds[target]:
                clears = False
        if clears:
            qualifying.append(candidate)
    return qualifying


def run_certificate_schedules(matrix, table, budget):
    policy = make_policy(matrix["candidate_ids"], matrix["task_ids"], thresholds=matrix["thresholds"])
    results = []
    for schedule in CERTIFICATE_SCHEDULES:
        policy.clean()
        order = halfspace_order(policy) if schedule == "halfspace" else None
        outcome = policy.acquire(lambda *cell: table[cell], budget=budget,
                                 schedule="static" if order is not None else schedule, order=order)
        results.append({"method": schedule,
                        "rollouts": len(outcome.queries),
                        "terminal": outcome.certificate.terminal,
                        "accepted": list(outcome.certificate.certified_candidates)})
    policy.clean()
    return results


def successive_halving(matrix, table, budget, seed=20260918):
    """Halve the surviving candidates each round, spending the budget evenly per round."""
    rng = random.Random(seed)
    survivors = list(matrix["candidate_ids"])
    required = "required"
    tasks = len(matrix["task_ids"][required])
    touched, observed = set(), {candidate: [] for candidate in survivors}
    samples = 0
    rounds = max(1, math.ceil(math.log2(max(2, len(survivors)))))
    for _ in range(rounds):
        if len(survivors) <= 1 or len(touched) >= budget:
            break
        per_candidate = max(1, (budget - len(touched)) // (len(survivors) * max(1, rounds)))
        for candidate in survivors:
            for _ in range(per_candidate):
                if len(touched) >= budget or samples >= budget:
                    break
                index = rng.randrange(tasks)
                cells = {(candidate, required, index), (None, required, index)}
                if len(touched) + len(cells - touched) > budget:
                    break
                samples += 1
                observed[candidate].append(table[candidate, required, index] - table[None, required, index])
                touched.update(cells)
        ranked = sorted(survivors, key=lambda c: -sum(observed[c]) / max(1, len(observed[c])))
        survivors = ranked[: max(1, len(ranked) // 2)]
    leader = survivors[0] if len(survivors) == 1 and observed[survivors[0]] else None
    return {"method": "successive_halving", "rollouts": len(touched), "sample_draws": samples,
            "terminal": "leader_named" if leader else "unresolved",
            "accepted": [leader] if leader else []}


def lucb_control(matrix, table, budget, seed=20260918, delta=0.1):
    """Race candidates against the parent, eliminating on a Hoeffding bound."""
    rng = random.Random(seed)
    alive = list(matrix["candidate_ids"])
    required = "required"
    tasks = len(matrix["task_ids"][required])
    threshold = float(F(matrix["thresholds"][required]))
    draws = {candidate: [] for candidate in alive}
    touched, samples, exhausted = set(), 0, False
    while len(touched) < budget and samples < budget and alive and not exhausted:
        for candidate in list(alive):
            if len(touched) >= budget or samples >= budget:
                break
            index = rng.randrange(tasks)
            cells = {(candidate, required, index), (None, required, index)}
            if len(touched) + len(cells - touched) > budget:
                exhausted = True
                break
            draws[candidate].append(table[candidate, required, index] - table[None, required, index])
            touched.update(cells)
            samples += 1
            n = len(draws[candidate])
            width = math.sqrt(2 * math.log(4 * len(matrix["candidate_ids"]) * n * n / delta) / n)
            mean = sum(draws[candidate]) / n
            if mean - width >= threshold:
                return {"method": "lucb_control", "rollouts": len(touched),
                        "sample_draws": samples, "terminal": "accept", "accepted": [candidate]}
            if mean + width < threshold:
                alive.remove(candidate)
    terminal = "none_better" if not alive else "unresolved"
    return {"method": "lucb_control", "rollouts": len(touched), "sample_draws": samples, "terminal": terminal,
            "accepted": []}


def anytime_valid_gate(matrix, table, budget, seed=20260918, alpha=0.1):
    """Test each candidate in turn with a betting wealth process against the parent."""
    rng = random.Random(seed)
    required = "required"
    tasks = len(matrix["task_ids"][required])
    touched, samples = set(), 0
    for candidate in matrix["candidate_ids"]:
        wealth, lam = 1.0, 0.5
        while len(touched) < budget and samples < budget:
            index = rng.randrange(tasks)
            cells = {(candidate, required, index), (None, required, index)}
            if len(touched) + len(cells - touched) > budget:
                return {"method": "anytime_valid_gate", "rollouts": len(touched),
                        "sample_draws": samples, "terminal": "unresolved", "accepted": []}
            difference = table[candidate, required, index] - table[None, required, index]
            touched.update(cells)
            samples += 1
            wealth *= max(1e-9, 1.0 + lam * difference)
            if wealth >= 1.0 / alpha:
                return {"method": "anytime_valid_gate", "rollouts": len(touched), "sample_draws": samples,
                        "terminal": "accept", "accepted": [candidate]}
            if wealth <= alpha:
                break
    return {"method": "anytime_valid_gate", "rollouts": len(touched), "sample_draws": samples,
            "terminal": "unresolved", "accepted": []}


def keep_better(matrix, table, budget):
    """Score every candidate and the parent on the required tasks, then keep the best improver.

    This is the acceptance rule of published self-improvement systems: run the benchmark and
    retain the highest scorer when it beats the parent. Its cost is fixed by the task set.
    """
    required = "required"
    tasks = matrix["task_ids"][required]
    rows = len(matrix["candidate_ids"]) + 1
    spent = rows * len(tasks)
    parent = sum(table[None, required, i] for i in range(len(tasks)))
    scores = {candidate: sum(table[candidate, required, i] for i in range(len(tasks)))
              for candidate in matrix["candidate_ids"]}
    leader = max(scores, key=lambda c: (scores[c], c))
    decided = spent <= budget
    return {"method": "keep_better", "rollouts": spent,
            "terminal": ("accept" if scores[leader] > parent else "none_better") if decided
            else "over_budget",
            "accepted": [leader] if decided and scores[leader] > parent else []}


def two_gate_rule(matrix, table, budget):
    """Apply the published Two-Gate retention rule to each candidate in turn.

    Failure tasks are the required tasks the parent fails, which is the rule's own
    detector. Each candidate is tested on the full required block with one rollout per
    agent per task, and the rule's declared risk allocation is split evenly.
    """
    required = "required"
    tasks = matrix["task_ids"][required]
    n = len(tasks)
    parent = [table[None, required, i] for i in range(n)]
    failures = [i for i in range(n) if parent[i] == 0]
    retained = [i for i in range(n) if parent[i] == 1]
    if not failures or not retained:
        return {"method": "two_gate", "rollouts": 0, "terminal": "abstain", "accepted": []}
    beta = 0.1 / (4 + 2 * (len(failures) + n))
    spent, outcome = n, "reject"  # the shared parent row is bought once
    for candidate in matrix["candidate_ids"]:
        spent += n
        decision = two_gate(
            [table[candidate, required, i] - parent[i] for i in failures],
            [table[candidate, required, i] - parent[i] for i in retained],
            stored_failures=len(failures), stored_tasks=n,
            planned_failure_tasks=len(failures), rollouts_per_agent=1,
            improvement_threshold=float(F(matrix["thresholds"][required])),
            retention_tolerance=abs(float(F(matrix["thresholds"]["control"]))),
            beta_failure=beta, beta_stored_rate=beta, beta_retained=beta, beta_rollout=beta)
        if decision.terminal == "accept":
            return {"method": "two_gate", "rollouts": spent, "terminal": "accept",
                    "accepted": [candidate], "reason": decision.reason}
        outcome = decision.terminal
    return {"method": "two_gate", "rollouts": spent, "terminal": outcome, "accepted": [],
            "reason": decision.reason}


ACCEPT_TERMINALS = ("accept", "certified_child", "leader_named")
NONE_BETTER_TERMINALS = ("none_better", "supply_absent")


def classify(row, qualifying):
    """Score a terminal against the complete matrix.

    An accept is correct when the named candidate qualifies. A none-better answer is
    correct when nothing qualifies. A terminal that reaches no decision is unscored.
    """
    terminal = row["terminal"]
    if terminal in ACCEPT_TERMINALS:
        return "correct" if row["accepted"] and all(c in qualifying for c in row["accepted"]) else "wrong_accept"
    if terminal in NONE_BETTER_TERMINALS:
        return "correct" if not qualifying else "wrong_none_better"
    return "no_decision"


def median(values):
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def aggregate_sampling(method, matrix, table, budget, qualifying, seeds):
    """Repeat a sampling method over seeds and report its median cost and decision rate."""
    runs = [method(matrix, table, budget, seed=seed) for seed in seeds]
    decided = [run for run in runs
               if run["terminal"] in ("accept", "leader_named", "none_better")]
    correct = [run for run in runs if classify(run, qualifying) == "correct"]
    return {"method": runs[0]["method"],
            "rollouts": median([run["rollouts"] for run in runs]),
            "terminal": runs[0]["terminal"],
            "accepted": runs[0]["accepted"],
            "representative_seed": seeds[0],
            "seeds": len(seeds),
            "decision_rate": round(len(decided) / len(runs), 4),
            "agreement_rate": round(len(correct) / len(decided), 4) if decided else None,
            "sample_draws": median([run["sample_draws"] for run in runs])}


def compare_methods(matrix, table, budget, seeds):
    """Every rule on one complete matrix under one budget, scored against that matrix."""
    qualifying = truth(matrix, table)
    results = run_certificate_schedules(matrix, table, budget)
    results.append(keep_better(matrix, table, budget))
    results.append(two_gate_rule(matrix, table, budget))
    for row in results:
        row["seeds"] = 1
        if row["rollouts"] > budget:
            row["batch_terminal"] = row["terminal"]
            row["batch_verdict"] = classify(row, qualifying)
            row["terminal"] = "over_budget"
        row["decision_rate"] = float(row["terminal"] in ACCEPT_TERMINALS + NONE_BETTER_TERMINALS)
        row["agreement_rate"] = float(classify(row, qualifying) == "correct") if row["decision_rate"] else None
    for method in (successive_halving, lucb_control, anytime_valid_gate):
        results.append(aggregate_sampling(method, matrix, table, budget, qualifying, seeds))
    for row in results:
        row["verdict"] = classify(row, qualifying)
        row["agrees_with_complete_table"] = row["verdict"] == "correct"
        row["budget_share"] = round(row["rollouts"] / budget, 4) if budget else None
    return qualifying, results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--seeds", type=int, default=32)
    arguments = parser.parse_args()
    if arguments.budget < 0 or arguments.seeds < 1:
        parser.error("budget must be nonnegative and seeds must be positive")
    matrix, table = load_matrix(arguments.matrix)
    seeds = [20260918 + step for step in range(arguments.seeds)]
    qualifying, results = compare_methods(matrix, table, arguments.budget, seeds)
    payload = {"schema": "branchcert-offline-baseline-comparison-v1",
               "round": matrix["round"], "task_model": matrix["task_model"],
               "budget": arguments.budget, "matrix_cells": matrix["cells"],
               "accounting": "One charge per distinct agent-task cell, with shared parent caching.",
               "sampling_draw_limit": arguments.budget,
               "sampling_scope": "Required-target screening; control feasibility is scored after execution.",
               "candidates": len(matrix["candidate_ids"]),
               "qualifying_on_complete_table": qualifying,
               "results": results}
    arguments.output.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"qualifying on the complete matrix: {len(qualifying)} of {len(matrix['candidate_ids'])}")
    for row in results:
        print(f"  {row['method']:<20} {str(row['rollouts']):>5} rollouts  {row['terminal']:<14} "
              f"{row['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
