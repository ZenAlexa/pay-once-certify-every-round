"""Enumerate every schedule of BranchCert-E on the fifteen exact finite models of Table 14 (Appendix E.6).

Every setting sweeps every budget from zero through its number of distinct cells, 115 setting-and-budget pairs over
1,920 distinct weighted tables. ExactPlanner supplies every schedule and the exact Bellman optimum V*_b, and
halfspace_order.py the halfspace static order.
"""

import argparse
import json
from fractions import Fraction as F
from itertools import product
from math import prod
from pathlib import Path

from branchcert import ExactPlanner
from experiments.baselines.halfspace_order import halfspace_order

ROOT = Path(__file__).resolve().parents[2]

CASES = (
    {"candidates": 2, "targets": 2, "row_size": 1, "threshold": "0",
     "child_probability": "1/5", "incumbent_probability": "4/5", "phase": "initial"},
    {"candidates": 2, "targets": 2, "row_size": 1, "threshold": "0",
     "child_probability": "1/2", "incumbent_probability": "1/2", "phase": "initial"},
    {"candidates": 2, "targets": 2, "row_size": 1, "threshold": "0",
     "child_probability": "4/5", "incumbent_probability": "1/5", "phase": "initial"},
    {"candidates": 3, "targets": 2, "row_size": 1, "threshold": "0",
     "child_probability": "1/5", "incumbent_probability": "4/5", "phase": "initial"},
    {"candidates": 3, "targets": 2, "row_size": 1, "threshold": "0",
     "child_probability": "1/2", "incumbent_probability": "1/2", "phase": "initial"},
    {"candidates": 3, "targets": 2, "row_size": 1, "threshold": "0",
     "child_probability": "4/5", "incumbent_probability": "1/5", "phase": "initial"},
    {"candidates": 2, "targets": 1, "row_size": 2, "threshold": "1/2",
     "child_probability": "1/5", "incumbent_probability": "4/5", "phase": "initial"},
    {"candidates": 2, "targets": 1, "row_size": 2, "threshold": "1/2",
     "child_probability": "1/2", "incumbent_probability": "1/2", "phase": "initial"},
    {"candidates": 2, "targets": 1, "row_size": 2, "threshold": "1/2",
     "child_probability": "4/5", "incumbent_probability": "1/5", "phase": "initial"},
    {"candidates": 2, "targets": 2, "row_size": 1, "threshold": "0",
     "child_probability": "1/5", "incumbent_probability": "1/5", "phase": "asymmetric_extension"},
    {"candidates": 2, "targets": 2, "row_size": 1, "threshold": "0",
     "child_probability": "4/5", "incumbent_probability": "4/5", "phase": "asymmetric_extension"},
    {"candidates": 3, "targets": 2, "row_size": 1, "threshold": "0",
     "child_probability": "1/5", "incumbent_probability": "1/5", "phase": "asymmetric_extension"},
    {"candidates": 3, "targets": 2, "row_size": 1, "threshold": "0",
     "child_probability": "4/5", "incumbent_probability": "4/5", "phase": "asymmetric_extension"},
    {"candidates": 2, "targets": 1, "row_size": 2, "threshold": "1/2",
     "child_probability": "1/5", "incumbent_probability": "1/5", "phase": "asymmetric_extension"},
    {"candidates": 2, "targets": 1, "row_size": 2, "threshold": "1/2",
     "child_probability": "4/5", "incumbent_probability": "4/5", "phase": "asymmetric_extension"},
)

PREREQUISITE_CASE = {
    "candidates": 1, "targets": 1, "row_size": 2, "threshold": "-1/2",
    "child_probabilities": ["1/100", "99/100"], "incumbent_probabilities": ["1/2", "1/2"],
}

REPLANNED_SCHEDULES = ("prefix_commitment", "commitment_rollout", "head_favorable",
                       "incumbent_first", "child_first")
STATIC_SCHEDULES = ("static_commitment", "source_halfspace")
SCHEDULES = (*REPLANNED_SCHEDULES, "inverted_prior_commitment", *STATIC_SCHEDULES)


def model(k, q, n, child_p, incumbent_p, threshold):
    return ExactPlanner(
        {f"c{a}": {f"q{b}": [child_p] * n for b in range(q)} for a in range(k)},
        {f"q{b}": [incumbent_p] * n for b in range(q)},
        {f"q{b}": threshold for b in range(q)},
    )


def prerequisite_model(mechanism, invert=False):
    probabilities = [F(p) for p in mechanism["child_probabilities"]]
    if invert:
        probabilities = [1 - p for p in probabilities]
    return ExactPlanner(
        {"a": {"q": probabilities}},
        {"q": [F(p) for p in mechanism["incumbent_probabilities"]]},
        {"q": F(mechanism["threshold"])},
    )


def static_commitment_order(policy, cells, budget):
    _, plan = policy.solve_commitment(policy.initial, budget)
    prefix = tuple((policy.rows[r][0], policy.rows[r][1], i) for r, i in plan)
    return prefix + tuple(cell for cell in cells if cell not in prefix)


def evaluate(design, policy, inverted):
    cells = tuple((role, target, i) for r, (role, target) in enumerate(policy.rows)
                  for i in range(len(policy.initial[r])))
    probabilities = tuple(p for row in policy.probabilities for p in row)
    total = len(cells)
    budgets = range(total + 1)
    static_orders = {budget: static_commitment_order(policy, cells, budget) for budget in budgets}
    halfspace_static = halfspace_order(policy)
    optimum = {budget: policy.solve_budget(policy.initial, budget)[0] for budget in budgets}
    known_prior_expected_calls = policy.solve(policy.initial)[0]
    incumbent_first_expected_calls = F()
    reports = {budget: {name: {"certified_child": F(), "supply_absent": F(), "unresolved": F(),
                              "expected_spent_calls": F(), "table_evaluations": 0}
                        for name in SCHEDULES}
              for budget in budgets}
    eligible_mass, eligible_count, weight_sum = F(), 0, F()
    for bits in product((0, 1), repeat=total):
        table = dict(zip(cells, bits, strict=True))
        weight = prod(p if bit else 1 - p for p, bit in zip(probabilities, bits, strict=True))
        weight_sum += weight
        state = tuple(tuple(table[role, target, i] for i in range(len(policy.initial[r])))
                      for r, (role, target) in enumerate(policy.rows))
        full = policy.certificate(state)
        if full.terminal == "certified_child":
            eligible_mass += weight
            eligible_count += 1
        oracle = lambda *cell, table=table: table[cell]  # noqa: E731
        incumbent_first_expected_calls += weight * len(
            policy.acquire(oracle, budget=total, schedule="incumbent_first").queries)
        for budget in budgets:
            for name in REPLANNED_SCHEDULES:
                result = policy.acquire(oracle, budget=budget, schedule=name)
                row = reports[budget][name]
                row[result.certificate.terminal] += weight
                row["expected_spent_calls"] += weight * len(result.queries)
                row["table_evaluations"] += 1
            inverted_result = inverted.acquire(oracle, budget=budget, schedule="prefix_commitment")
            row = reports[budget]["inverted_prior_commitment"]
            row[inverted_result.certificate.terminal] += weight
            row["expected_spent_calls"] += weight * len(inverted_result.queries)
            row["table_evaluations"] += 1
            for name, order in (("static_commitment", static_orders[budget]),
                               ("source_halfspace", halfspace_static)):
                result = policy.acquire(oracle, budget=budget, schedule="static", order=order)
                row = reports[budget][name]
                row[result.certificate.terminal] += weight
                row["expected_spent_calls"] += weight * len(result.queries)
                row["table_evaluations"] += 1
    assert weight_sum == 1
    for budget in budgets:
        report = reports[budget]
        for row in report.values():
            assert sum(row[t] for t in ("certified_child", "supply_absent", "unresolved")) == 1
            assert row["certified_child"] <= optimum[budget]
            row["prefix_envelope_gap"] = optimum[budget] - row["certified_child"]
            row["at_envelope"] = row["certified_child"] == optimum[budget]
            row["conditional_certified_conversion"] = (
                row["certified_child"] / eligible_mass if eligible_mass else None)
    return {"design": design, "full_table_count": 2 ** total, "physical_cells": total,
            "eligible_menu_probability": eligible_mass, "eligible_table_count": eligible_count,
            "total_probability": weight_sum,
            "known_prior_expected_calls": known_prior_expected_calls,
            "incumbent_first_expected_calls": incumbent_first_expected_calls,
            "budget_results": [{"budget": budget, "envelope": optimum[budget], "policies": reports[budget]}
                               for budget in budgets]}


def evaluate_prerequisite(mechanism):
    return evaluate(mechanism, prerequisite_model(mechanism), prerequisite_model(mechanism, invert=True))


def envelope_summary(cases):
    summary = {name: {"at_envelope": 0, "pairs": 0, "largest_gap": F()} for name in SCHEDULES}
    for case in cases:
        for entry in case["budget_results"]:
            for name, row in entry["policies"].items():
                counters = summary[name]
                counters["pairs"] += 1
                counters["at_envelope"] += int(row["at_envelope"])
                counters["largest_gap"] = max(counters["largest_gap"], row["prefix_envelope_gap"])
    for counters in summary.values():
        counters["share_percent"] = round(float(F(counters["at_envelope"], counters["pairs"]) * 100), 1)
    return summary


def worked_examples(cases, prerequisite):
    lookahead_three_candidate = next(
        case for case in cases
        if case["design"]["candidates"] == 3 and case["design"]["targets"] == 2
        and case["design"]["child_probability"] == "1/5"
        and case["design"]["incumbent_probability"] == "4/5")
    budget_three_two_candidate = next(
        case for case in cases
        if case["design"]["candidates"] == 2 and case["design"]["targets"] == 2
        and case["design"]["child_probability"] == "4/5"
        and case["design"]["incumbent_probability"] == "1/5")
    return {
        "bellman_versus_parent_first": {
            "instance": lookahead_three_candidate["design"],
            "known_prior_bellman_expected_rollouts": lookahead_three_candidate["known_prior_expected_calls"],
            "known_prior_parent_first_expected_rollouts":
                lookahead_three_candidate["incumbent_first_expected_calls"],
            "inverted_prior_bellman_expected_rollouts": None,
            "candidate_first_parent_first_expected_rollouts": None,
        },
        "hard_budget_versus_expected_cost": {
            "instance": budget_three_two_candidate["design"],
            "budget": 3,
            "eligible_menu_probability": budget_three_two_candidate["eligible_menu_probability"],
            "known_prior_budget_optimal_accept_probability":
                budget_three_two_candidate["budget_results"][3]["envelope"],
        },
        "prerequisite_mechanism": {
            "instance": PREREQUISITE_CASE,
            "budget": 2,
            "plan_based_accept_probability": prerequisite["budget_results"][2]["envelope"],
            "head_favorable_accept_probability":
                prerequisite["budget_results"][2]["policies"]["head_favorable"]["certified_child"],
        },
    }


def run():
    cases = []
    for design in CASES:
        k, q, n = design["candidates"], design["targets"], design["row_size"]
        pc, pi, threshold = (F(design[key]) for key in
                            ("child_probability", "incumbent_probability", "threshold"))
        cases.append(evaluate(design, model(k, q, n, pc, pi, threshold),
                              model(k, q, n, 1 - pc, 1 - pi, threshold)))
        print(f"evaluated {len(cases)} of {len(CASES)} settings", flush=True)
    prerequisite = evaluate_prerequisite(PREREQUISITE_CASE)
    return {"protocol": "adaptive-completion.finite_model_schedule_enumeration",
            "role": "exact finite-model schedule comparison for tab:finite-summary and tab:finite-examples",
            "scientific_outcome": None, "gpu_jobs": 0, "sampled_births": 0,
            "scope": "independent primitive Bernoulli law; fixed row prefixes; unit physical calls",
            "setting_and_budget_pairs": sum(len(case["budget_results"]) for case in cases),
            "distinct_weighted_tables": sum(case["full_table_count"] for case in cases),
            "table_evaluations_per_schedule": sum(
                case["full_table_count"] * len(case["budget_results"]) for case in cases),
            "cases": cases, "prerequisite_case": prerequisite,
            "envelope_summary": envelope_summary(cases),
            "worked_examples": worked_examples(cases, prerequisite)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=len(CASES))
    args = parser.parse_args()
    if args.cases != len(CASES):
        CASES = CASES[: args.cases]
    result = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
    print(f"wrote {len(result['cases'])} settings and the prerequisite mechanism to {args.output}")
