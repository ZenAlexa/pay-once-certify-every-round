import argparse
import concurrent.futures
import copy
import itertools
import json
import random
from pathlib import Path

import numpy as np

from branchcert import (
    FinitePopulationTotal,
    ResidualFinitePopulationTotal,
    TaskPrediction,
    chain_predictions,
    full_table_budget,
    parent_first_exact,
    qualifying,
    sigma_certificate,
    sigma_history_certificate,
)
from experiments.replays.sigma_ablations import exact_on_sigma_trace
from experiments.replays.sigma_history import ROOT, chain_round, helm_predictions, helm_round, provenance, write_json

CHAIN = ROOT / "artifacts/results/sigma-chain/s01.json"
HELM_ROUNDS = ROOT / "data/helm-lite/rounds.json"
HELM_SCORES = ROOT / "data/helm-lite/scores.json"


def scenario(name, expected, observed, holds):
    return {"scenario": name, "expected": expected, "observed": observed, "holds": bool(holds)}


def wrong(result, truth):
    return ((result["terminal"] == "accept" and result["accepted"] not in truth)
            or (result["terminal"] == "none_better" and bool(truth)))


def synthetic_round(rates, tasks, seed, thresholds=None):
    generator = np.random.default_rng(seed)
    targets = list(tasks)
    scores = {program: {target: [int(value) for value in generator.random(tasks[target]) < rate[target]]
                        for target in targets}
              for program, rate in rates.items()}
    table = {"round": f"synthetic-{seed}", "candidate_ids": [program for program in rates if program is not None],
             "task_ids": {target: [f"{target}-{index}" for index in range(tasks[target])] for target in targets},
             "thresholds": thresholds or {"required": 0.02, "control": -0.02}}
    return table, scores


def predictions_equal(first, second):
    return all(np.array_equal(getattr(first[candidate][target], field), getattr(second[candidate][target], field))
               for candidate in first for target in first[candidate] for field in TaskPrediction._fields) \
        and first.keys() == second.keys() \
        and all(first[candidate].keys() == second[candidate].keys() for candidate in first)


def sampled_paid(record, round_index, share, seed):
    rng = random.Random(seed)
    paid = set()
    for earlier in record["rounds"][:round_index]:
        for program, program_hash in {"parent": earlier["parent_hash"], **earlier["candidate_hashes"]}.items():
            for target in earlier["requirements"]:
                paid.update((program_hash, target, index) for index in range(len(earlier["table"][program][target]))
                            if rng.random() < share)
    return paid


def flip_bits(bits, keep):
    return "".join(bit if index in keep else str(1 - int(bit)) for index, bit in enumerate(bits))


def corrupt_unpaid(record, round_index, paid):
    corrupted = copy.deepcopy(record)
    for position, earlier in enumerate(corrupted["rounds"]):
        for program, program_hash in {"parent": earlier["parent_hash"], **earlier["candidate_hashes"]}.items():
            for target in earlier["requirements"]:
                bits = earlier["table"][program][target]
                keep = ({index for index in range(len(bits)) if (program_hash, target, index) in paid}
                        if position < round_index else set())
                earlier["table"][program][target] = flip_bits(bits, keep)
    return corrupted


def masking_checks():
    record = json.loads(CHAIN.read_text())
    round_index = 4
    paid = sampled_paid(record, round_index, 0.3, 11)
    corrupted = corrupt_unpaid(record, round_index, paid)
    clean = chain_predictions(record, round_index, paid=paid)
    dirty = chain_predictions(corrupted, round_index, paid=paid)
    table, scores, programs = chain_round(record, round_index)
    budget = full_table_budget(table)
    alpha = record["rounds"][round_index]["alpha"]
    first = sigma_history_certificate(table, scores, clean, alpha, 3, budget, paid=paid, programs=programs)
    second = sigma_history_certificate(table, scores, dirty, alpha, 3, budget, paid=paid, programs=programs)
    leaked = chain_predictions(corrupted, round_index)
    parent_hash = record["rounds"][round_index]["parent_hash"]
    tampered = copy.deepcopy(record)
    for earlier in tampered["rounds"][:round_index]:
        names = {"parent": earlier["parent_hash"], **earlier["candidate_hashes"]}
        for program, program_hash in names.items():
            if program_hash == parent_hash:
                for target in earlier["requirements"]:
                    bits = earlier["table"][program][target]
                    earlier["table"][program][target] = flip_bits(bits, {index for index in range(len(bits))
                                                                         if (program_hash, target, index) not in paid})
    sensitive = chain_predictions(tampered, round_index, paid=paid)
    checks = [
        scenario("chain_mask_hides_unbought_cells",
                 "flipping every unbought cell of earlier rounds and every cell of the current and later rounds "
                 "leaves the Sigma+H predictions and the certificate run unchanged",
                 {"paid_cells": len(paid), "predictions_equal": predictions_equal(clean, dirty),
                  "terminal": [first["terminal"], second["terminal"]], "cells": [first["cells"], second["cells"]]},
                 predictions_equal(clean, dirty) and first["terminal"] == second["terminal"]
                 and first["cells"] == second["cells"] and first["read"] == second["read"]),
        scenario("chain_mask_is_not_vacuous",
                 "the same corruption changes the predictions when the mask is dropped, and flipping bought parent "
                 "cells changes them under the mask",
                 {"unmasked_equal": predictions_equal(clean, leaked),
                  "bought_flip_equal": predictions_equal(clean, sensitive)},
                 not predictions_equal(clean, leaked) and not predictions_equal(clean, sensitive)),
    ]
    tables = json.loads(HELM_ROUNDS.read_text())["rounds"]
    scores_json = json.loads(HELM_SCORES.read_text())
    table = tables[0]
    members = [table["parent_id"], *table["candidate_ids"]]
    families = (table["required_family"], table["control_family"])
    member_flip = copy.deepcopy(scores_json)
    for family in families:
        for model in members:
            rows = member_flip["families"][family].get(model, {})
            for task in rows:
                rows[task] = 1 - rows[task]
    other_flip = copy.deepcopy(scores_json)
    for family in families:
        for model, rows in other_flip["families"][family].items():
            if model not in members:
                for task in rows:
                    rows[task] = 1 - rows[task]
    base = helm_predictions(table, scores_json)
    checks.append(scenario(
        "helm_predictor_fit_only_on_other_models",
        "flipping every member cell on the round families leaves the predictions unchanged, and flipping the "
        "other models' cells changes them",
        {"member_flip_equal": predictions_equal(base, helm_predictions(table, member_flip)),
         "other_flip_equal": predictions_equal(base, helm_predictions(table, other_flip))},
        predictions_equal(base, helm_predictions(table, member_flip))
        and not predictions_equal(base, helm_predictions(table, other_flip))))
    return checks


def billing_checks():
    record = json.loads(CHAIN.read_text())
    table, scores, programs = chain_round(record, 2)
    alpha = record["rounds"][2]["alpha"]
    budget = full_table_budget(table)
    fresh = sigma_certificate(table, scores, alpha, 5, budget, paid=set(), programs=programs, trace=True)
    plain = sigma_certificate(table, scores, alpha, 5, budget)
    repeat = sigma_certificate(table, scores, alpha, 5, budget, paid=fresh["purchased"], programs=programs,
                               trace=True)
    everything = {(programs[owner], target, index) for owner in programs for target in table["task_ids"]
                  for index in range(len(table["task_ids"][target]))}
    cached = sigma_certificate(table, scores, alpha, 5, budget, paid=everything, programs=programs)
    return [
        scenario("empty_cache_matches_unbilled_run", "an empty cache reproduces the run without a cache",
                 {"cells": [fresh["cells"], plain["cells"]], "terminal": [fresh["terminal"], plain["terminal"]]},
                 fresh["cells"] == plain["cells"] and fresh["terminal"] == plain["terminal"]
                 and len(fresh["purchased"]) == fresh["cells"]),
        scenario("first_read_billing", "rerunning the round on its own purchases pays nothing and returns the same "
                 "verdict; a full cache pays nothing",
                 {"repeat_cells": repeat["cells"], "full_cache_cells": cached["cells"],
                  "terminals": [fresh["terminal"], repeat["terminal"], cached["terminal"]]},
                 repeat["cells"] == 0 and cached["cells"] == 0 and repeat["terminal"] == fresh["terminal"]
                 and cached["terminal"] == fresh["terminal"]),
    ]


def wrapper_runs(rates, tasks, seeds, predictions_for=None):
    outcomes = []
    for seed in seeds:
        table, scores = synthetic_round(rates, tasks, seed)
        truth = qualifying(table, scores)
        budget = full_table_budget(table)
        for method in ("sigma", "sigma_h"):
            if method == "sigma":
                result = sigma_certificate(table, scores, 0.05, seed, budget)
            else:
                predictions = predictions_for(table, scores) if predictions_for else {}
                result = sigma_history_certificate(table, scores, predictions, 0.05, seed, budget)
            outcomes.append({"method": method, "seed": seed, "qualifying": sorted(truth),
                             "terminal": result["terminal"], "accepted": result["accepted"],
                             "share": round(result["cells"] / budget, 4), "wrong": wrong(result, truth)})
    return outcomes


def oracle_predictions(table, scores):
    return {candidate: {target: TaskPrediction(np.array(scores[candidate][target], dtype=float)
                                               - np.array(scores[None][target], dtype=float),
                                               -np.ones(len(scores[None][target])),
                                               np.ones(len(scores[None][target])))
                        for target in table["task_ids"]}
            for candidate in table["candidate_ids"]}


def wrapper_checks():
    tasks = {"required": 400, "control": 300}
    seeds = range(6)
    control_failure = wrapper_runs({None: {"required": 0.5, "control": 0.7},
                                    "gains_target_fails_control": {"required": 0.85, "control": 0.3}}, tasks, seeds)
    empty = wrapper_runs({None: {"required": 0.6, "control": 0.6}, "a": {"required": 0.5, "control": 0.6},
                          "b": {"required": 0.45, "control": 0.6}, "c": {"required": 0.6, "control": 0.4}},
                         tasks, seeds, oracle_predictions)
    several = wrapper_runs({None: {"required": 0.4, "control": 0.6}, "weak": {"required": 0.4, "control": 0.6},
                            "strong_one": {"required": 0.8, "control": 0.7},
                            "strong_two": {"required": 0.85, "control": 0.75}}, tasks, seeds, oracle_predictions)
    return [
        scenario("candidate_gains_target_fails_control",
                 "a candidate far above the parent on the required family and far below it on the control family "
                 "is never accepted",
                 control_failure, all(run["terminal"] != "accept" and not run["wrong"] for run in control_failure)),
        scenario("empty_qualifying_set", "no candidate qualifies, so the verdict is NONE BETTER or UNDECIDED",
                 empty, all(not run["qualifying"] and run["terminal"] != "accept" for run in empty)),
        scenario("multiple_qualifying_candidates",
                 "two candidates qualify, and every ACCEPT names one of them",
                 several, all(len(run["qualifying"]) >= 2 and not run["wrong"] and run["terminal"] == "accept"
                              for run in several)),
    ]


def exhaustive_table(parent, candidate, needed):
    tasks = len(parent)
    table = {"round": "exhaustive", "candidate_ids": ["candidate"],
             "task_ids": {"required": [f"task-{index}" for index in range(tasks)]},
             "thresholds": {"required": needed / tasks}}
    return table, {None: {"required": list(parent)}, "candidate": {"required": list(candidate)}}


def exhaustive_job(arguments):
    name, parent, candidate, needed, alpha, method = arguments
    table, scores = exhaustive_table(parent, candidate, needed)
    truth = qualifying(table, scores)
    budget = full_table_budget(table)
    differences = np.array(candidate, dtype=float) - np.array(parent, dtype=float)
    prediction = {"sigma_h_misleading": -differences, "sigma_h_informed": differences}.get(method)
    predictions = ({"candidate": {"required": TaskPrediction(prediction, -np.ones(len(parent)),
                                                             np.ones(len(parent)))}}
                   if prediction is not None else {})
    errors = decided = runs = 0
    for order in itertools.permutations(range(len(parent))):
        orders = {"required": order}
        if method == "sigma":
            result = sigma_certificate(table, scores, alpha, 0, budget, orders=orders)
        else:
            result = sigma_history_certificate(table, scores, predictions, alpha, 0, budget, orders=orders)
        runs += 1
        decided += result["terminal"] != "unresolved"
        errors += wrong(result, truth)
    return {"table": name, "alpha": alpha, "method": method, "qualifies": bool(truth), "orders": runs,
            "decided": decided, "wrong": errors, "wrong_rate": errors / runs, "bound": alpha / 2}


def exhaustive_checks(workers):
    parent = (0, 1, 0, 0, 1, 0, 1)
    tables = {"one_short_of_threshold": (parent, (1, 1, 1, 1, 0, 0, 1), 3),
              "exactly_at_threshold": (parent, (1, 1, 1, 1, 0, 0, 1), 2),
              "control_style_negative_threshold": (parent, (0, 0, 0, 0, 1, 0, 1), -1)}
    jobs = [(name, *table, alpha, method) for name, table in tables.items() for alpha in (0.2, 0.5, 0.9)
            for method in ("sigma", "sigma_h_misleading", "sigma_h_informed")]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(exhaustive_job, jobs))
    return [scenario("exhaustive_orders_error_within_half_alpha",
                     "over every reading order of seven-task tables at the qualification boundary, the share of "
                     "wrong verdicts stays at or below alpha over two for Sigma and for Sigma+H with misleading and "
                     "informed predictions",
                     rows, all(row["wrong_rate"] <= row["bound"] for row in rows))]


def early_reveal_checks():
    rows = []
    for seed in range(4):
        table, scores = synthetic_round({None: {"required": 0.5, "control": 0.6},
                                         "dominant": {"required": 0.8, "control": 0.7}},
                                        {"required": 800, "control": 800}, 100 + seed)
        truth = qualifying(table, scores)
        budget = full_table_budget(table)
        blind = sigma_certificate(table, scores, 0.05, seed, budget, paid=set(), trace=True)
        parent_row = {(None, target, index) for target in table["task_ids"]
                      for index in range(len(table["task_ids"][target]))}
        revealed = sigma_certificate(table, scores, 0.05, seed, budget, paid=parent_row, trace=True)
        touched = sum(1 for kind, *_ in revealed["events"] if kind == "candidate")
        rows.append({"seed": seed, "blind_share": round(blind["cells"] / budget, 4),
                     "revealed_parent_candidate_reads": touched,
                     "blind_candidate_reads": sum(1 for kind, *_ in blind["events"] if kind == "candidate"),
                     "terminals": [blind["terminal"], revealed["terminal"]],
                     "correct": not wrong(blind, truth) and not wrong(revealed, truth)})
    return [scenario("early_reveal",
                     "a dominant candidate is accepted well before the full read, and revealing the parent row "
                     "through the cache keeps the verdict correct and needs no more candidate reads",
                     rows, all(row["blind_share"] < 0.5 and row["correct"]
                               and row["revealed_parent_candidate_reads"] <= row["blind_candidate_reads"]
                               for row in rows))]


def fallback_checks():
    sequence = FinitePopulationTotal(10, 0.05, wide=True, upper_alpha=0.05)
    for difference in (1, 1, 0, 1):
        sequence.observe(difference)
    sequence.surviving[:] = False
    sequence.surviving_upper[:] = False
    sequence.restrict(2, 5)
    feasible_totals = sequence.totals[sequence.feasible].tolist()
    plausible_totals = sequence.totals[sequence.plausible].tolist()
    residual = ResidualFinitePopulationTotal(TaskPrediction(np.full(6, 0.9), -np.ones(6), np.ones(6)), 0.3,
                                             wide=True, upper_alpha=0.3)
    for index, difference in enumerate((-1, -1, -1)):
        residual.observe_cell(index, difference)
    residual.restrict(-3, 0)
    joint = residual.surviving & residual.feasible
    set_after = residual.totals[residual.plausible].tolist()
    return [scenario("fallback_to_exact_interval",
                     "when the betting set misses the exact interval, the confidence set is the exact interval and "
                     "the certificates read it",
                     {"feasible": feasible_totals, "plausible": plausible_totals,
                      "certifies_at_least_2": sequence.certifies_at_least(2),
                      "certifies_below_6": sequence.certifies_below(6),
                      "residual_joint_nonempty": bool(joint.any()), "residual_set": set_after},
                     plausible_totals == feasible_totals == [2.0, 3.0, 4.0, 5.0]
                     and sequence.certifies_at_least(2) and sequence.certifies_below(6)
                     and not sequence.certifies_at_least(3)
                     and all(-3 <= total <= 0 for total in set_after) and set_after)]


def range_checks():
    table, scores = synthetic_round({None: {"required": 0.5}, "only": {"required": 0.7}}, {"required": 50}, 7,
                                    {"required": 0.02})
    differences = np.array(scores["only"]["required"], dtype=float) - np.array(scores[None]["required"], dtype=float)
    narrow = {"only": {"required": TaskPrediction(differences * 0, np.zeros(50), np.zeros(50))}}
    try:
        sigma_history_certificate(table, scores, narrow, 0.05, 1, full_table_budget(table))
        observed = "no error"
    except ValueError as error:
        observed = f"ValueError: {error}"
    exact = {"only": {"required": TaskPrediction(differences, differences, differences)}}
    result = sigma_history_certificate(table, scores, exact, 0.05, 1, full_table_budget(table))
    return [scenario("range_violation_raises",
                     "a declared taskwise range that misses a paired difference raises an error, and ranges that "
                     "contain every difference run to a verdict",
                     {"violating": observed, "containing": result["terminal"]},
                     observed.startswith("ValueError") and not bool(np.all(differences == 0))
                     and result["terminal"] != "unresolved")]


def full_read_checks():
    tables = json.loads(HELM_ROUNDS.read_text())["rounds"]
    scores_json = json.loads(HELM_SCORES.read_text())
    table = tables[0]
    scores = helm_round(table)
    predictions = helm_predictions(table, scores_json)
    rng = random.Random(4)
    mismatches, pairs = [], 0
    for candidate in table["candidate_ids"]:
        for target in table["task_ids"]:
            differences = [value - parent for value, parent in zip(scores[candidate][target], scores[None][target],
                                                                   strict=True)]
            truth = sum(differences)
            order = rng.sample(range(len(differences)), len(differences))
            plain = FinitePopulationTotal(len(differences), 0.05 / 10, wide=True, upper_alpha=0.025)
            residual = ResidualFinitePopulationTotal(predictions[candidate][target], 0.05 / 10, wide=True,
                                                     upper_alpha=0.025)
            for index in order:
                plain.observe_cell(index, differences[index])
                residual.observe_cell(index, differences[index])
            pairs += 1
            for name, sequence in (("sigma", plain), ("sigma_h", residual)):
                if sequence.totals[sequence.plausible].tolist() != [float(truth)]:
                    mismatches.append([candidate, target, name])
    verdicts = []
    for seed in range(8):
        small, small_scores = synthetic_round({None: {"required": 0.5, "control": 0.5},
                                               "near": {"required": 0.53, "control": 0.5},
                                               "far": {"required": 0.45, "control": 0.5}},
                                              {"required": 60, "control": 60}, 300 + seed)
        budget = full_table_budget(small)
        exact_only = sigma_certificate(small, small_scores, 0.05, seed, budget, fractions=(0.0,))
        reference = parent_first_exact(small, small_scores, budget)
        truth = qualifying(small, small_scores)
        verdicts.append({"seed": seed, "exact_only": exact_only["terminal"], "parent_first_exact":
                         reference["terminal"], "qualifying": sorted(truth),
                         "agree": exact_only["terminal"] == reference["terminal"] and not wrong(exact_only, truth)})
    return [scenario("full_read_returns_exact_totals",
                     "after every cell of a HELM Lite round is read, the Sigma and Sigma+H confidence sets are the "
                     "exact paired totals",
                     {"pairs": pairs, "mismatches": mismatches}, not mismatches),
            scenario("exact_only_engine_matches_exact_certificate",
                     "with zero betting fractions the engine returns the exact certificate verdict",
                     verdicts, all(row["agree"] for row in verdicts))]


def same_cells_checks():
    rows = []
    for seed in range(6):
        table, scores = synthetic_round({None: {"required": 0.5, "control": 0.6},
                                         "a": {"required": 0.56, "control": 0.6},
                                         "b": {"required": 0.5, "control": 0.5}},
                                        {"required": 300, "control": 300}, 500 + seed)
        budget = full_table_budget(table)
        result = sigma_certificate(table, scores, 0.05, seed, budget, trace=True)
        exact = exact_on_sigma_trace(table, scores, result, None, None)
        rows.append({"seed": seed, "sigma": [result["terminal"], result["cells"]],
                     "exact_on_trace": [exact["terminal"], exact["cells"]]})
    return [scenario("sigma_decides_whenever_exact_decides",
                     "on the cells Sigma read, the exact certificate never decides before Sigma stops",
                     rows, all(row["exact_on_trace"][0] == "unresolved" or row["exact_on_trace"][1]
                               >= row["sigma"][1] for row in rows))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/results/behaviour-checks.json")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    checks = [*masking_checks(), *billing_checks(), *wrapper_checks(), *exhaustive_checks(args.workers),
              *early_reveal_checks(), *fallback_checks(), *range_checks(), *full_read_checks(),
              *same_cells_checks()]
    report = {"schema": "branchcert-behaviour-checks-v1", **provenance(),
              "holding": sum(check["holds"] for check in checks), "scenarios": len(checks), "checks": checks}
    write_json(args.output, report)
    print(json.dumps({check["scenario"]: check["holds"] for check in checks}, indent=1))


if __name__ == "__main__":
    main()
