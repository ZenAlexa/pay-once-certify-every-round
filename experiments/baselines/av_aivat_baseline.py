import argparse
import concurrent.futures
import json
import math
import random
import statistics
from functools import lru_cache
from pathlib import Path

import numpy as np

from branchcert import requirements
from experiments.baselines.discern_baseline import first_tick, predictable_plugin_bounds
from experiments.baselines.eval_baselines_2026 import HELM_DIRECTORY, helm_families, parent_keyed_scores, qualifying
from experiments.replays.sigma_history import helm_predictions

STREAM_HORIZON = 60_000
PAYOFF_BOUND = 1.0
VALUE_BOUND = 1.0
CORRECTION_NODES = 1
CORRECTED_BOUND = PAYOFF_BOUND + 2 * CORRECTION_NODES * VALUE_BOUND
FIRST_VALUE_REFIT = 32
ASYMPTOTIC_OPTIMAL_TIME = 1000
ASYMPTOTIC_BURN_IN = 30
DEVIATIONS = [
    "Hands become paired task draws: each step draws one task uniformly with replacement from the target's finite "
    "table (the native i.i.d. hand stream), reads the candidate cell and the parent cell, and scores the paired "
    "difference D in [-1, 1]; the draw stream is seeded per target with random.Random(seed).choices, the same "
    "reading-order seed and with-replacement protocol as the DISCERN baseline, and cost bills distinct cells at "
    "first read.",
    "The AIVAT correction has one chance node per hand, the task draw, whose kernel is the known uniform law; the "
    "correction is mean_i v_t(i) - v_t(I_t), so Y_t = D_t + C_t keeps conditional mean equal to the table's mean "
    "paired difference.",
    "The value function v_t(i) = clip(b_t h_i, -1, 1) uses the BranchCert-Sigma+H history prediction h (other HELM "
    "Lite models' per-instance rows through sigma_history.helm_predictions), warm-started at b = 1 and refit by "
    "least squares on past draws only at doubling epochs 32, 64, 128, ...; the native value model is a poker "
    "continuation-value model refit on an opponent-frequency model at doubling epochs.",
    "The declared corrected bound is the native B_Y = B_X + 2KV with B_X = 1, K = 1 correction node and V = 1, so "
    "B_Y = 3; the exact EB-CS rescales Y to [0, 1] with this bound.",
    "The native stopping rule stops when the half-width reaches a target precision; the certificate replaces it by "
    "the first time the confidence sequence clears the requirement: the lower bound reaches needed/N (meets) or "
    "the upper bound falls below needed/N (fails).",
    "One-sided levels follow sigma_certificate.py: the lower bound runs at alpha/(2K) per candidate and target and "
    "the upper bound at alpha/(2Q); the EB-CS side at level a is the native two-sided predictable plug-in EB-CS at "
    "2a, and the AsympCS side at level a uses the native two-sided AsympCS formula at a, which is conservative.",
    "AsympCS keeps the native defaults t_opt = 1000, rho^2 = 2 log(1/a)/t_opt and a 30-draw burn-in; it is only "
    "asymptotically valid, as in the paper, and the EB-CS is the exact finite-sample certificate.",
    "Candidates run one after another in the listed order, each pair evaluated on all targets in lockstep, as the "
    "native method compares one pair at a time; the first candidate meeting every target is accepted, a candidate "
    "failing any target is excluded, and NONE BETTER needs every candidate excluded.",
    "ToolFailBench rounds carry no history of other models, so v_t is constant, the AIVAT correction is zero and "
    "the method runs on the raw paired stream.",
]


@lru_cache(maxsize=1)
def helm_scores_json():
    return {"families": helm_families()}


def history_predictions(round_table):
    sizes = {target: len(tasks) for target, tasks in round_table["task_ids"].items()}
    if "required_family" not in round_table:
        return {candidate: {target: np.zeros(size) for target, size in sizes.items()}
                for candidate in round_table["candidate_ids"]}
    predictions = helm_predictions(round_table, helm_scores_json())
    return {candidate: {target: np.asarray(prediction.mean, dtype=float) for target, prediction in rows.items()}
            for candidate, rows in predictions.items()}


def refit_epochs(horizon):
    starts = [0]
    epoch = FIRST_VALUE_REFIT
    while epoch < horizon:
        starts.append(epoch)
        epoch *= 2
    return starts + [horizon]


def corrected_stream(differences, history, draws):
    observed = differences[draws]
    predicted = history[draws]
    corrected = np.empty(len(draws))
    sums = [np.concatenate(([0.0], np.cumsum(values))) for values in
            (predicted, observed, predicted * predicted, predicted * observed)]
    slope = 1.0
    starts = refit_epochs(len(draws))
    for start, end in zip(starts[:-1], starts[1:], strict=True):
        if start:
            mean_prediction, mean_observed = sums[0][start] / start, sums[1][start] / start
            spread = sums[2][start] / start - mean_prediction ** 2
            if spread > 1e-12:
                slope = (sums[3][start] / start - mean_prediction * mean_observed) / spread
        values = np.clip(slope * history, -VALUE_BOUND, VALUE_BOUND)
        corrected[start:end] = (observed[start:end] - np.clip(slope * predicted[start:end], -VALUE_BOUND, VALUE_BOUND)
                                + values.mean())
    return corrected


def empirical_bernstein_bounds(corrected, lower_level, upper_level):
    scale = 2 * CORRECTED_BOUND
    unit = (corrected + CORRECTED_BOUND) / scale
    lower = predictable_plugin_bounds(unit, 2 * lower_level)[0] * scale - CORRECTED_BOUND
    upper = predictable_plugin_bounds(unit, 2 * upper_level)[1] * scale - CORRECTED_BOUND
    return lower, upper


def asymptotic_bounds(corrected, lower_level, upper_level):
    count = np.arange(1, len(corrected) + 1, dtype=float)
    mean = np.cumsum(corrected) / count
    with np.errstate(divide="ignore", invalid="ignore"):
        variance = np.maximum(np.cumsum(corrected * corrected) - count * mean * mean, 0.0) / (count - 1)

    def half_width(level):
        rho_squared = 2 * math.log(1 / level) / ASYMPTOTIC_OPTIMAL_TIME
        spread = count * rho_squared + 1
        return np.sqrt(variance * 2 * spread / (count * count * rho_squared) * np.log(np.sqrt(spread) / level))

    warm = count >= ASYMPTOTIC_BURN_IN
    return (np.where(warm, mean - half_width(lower_level), -np.inf),
            np.where(warm, mean + half_width(upper_level), np.inf))


CONFIDENCE_SEQUENCES = {"av_aivat": empirical_bernstein_bounds, "av_aivat_asympcs": asymptotic_bounds}


def verdict_ticks(lower, upper, threshold):
    meet = first_tick(lower >= threshold - 1e-12)
    fail = first_tick(upper < threshold - 1e-12)
    return (meet, math.inf) if meet <= fail else (math.inf, fail)


def av_aivat(round_table, scores, alpha, seed, budget, method="av_aivat", history=None, horizon=STREAM_HORIZON):
    rng = random.Random(seed)
    candidates = list(round_table["candidate_ids"])
    targets = list(round_table["task_ids"])
    sizes = {target: len(round_table["task_ids"][target]) for target in targets}
    needed = requirements(round_table)
    history = history if history is not None else history_predictions(round_table)
    lower_level = alpha / (2 * len(candidates))
    upper_level = alpha / (2 * len(targets))
    streams = {target: np.array(rng.choices(range(sizes[target]), k=horizon)) for target in targets}
    distinct = {}
    for target in targets:
        first_seen = np.zeros(horizon, dtype=int)
        first_seen[np.unique(streams[target], return_index=True)[1]] = 1
        distinct[target] = np.concatenate(([0], np.cumsum(first_seen)))
    bounds = CONFIDENCE_SEQUENCES[method]
    meet, fail = {}, {}
    for candidate in candidates:
        for target in targets:
            differences = (np.asarray(scores[candidate][target], dtype=float)
                           - np.asarray(scores[None][target], dtype=float))
            corrected = corrected_stream(differences, history[candidate][target], streams[target])
            lower, upper = bounds(corrected, lower_level, upper_level)
            meet[candidate, target], fail[candidate, target] = verdict_ticks(lower, upper,
                                                                             needed[target] / sizes[target])
    accept_tick = {candidate: max(meet[candidate, target] for target in targets) for candidate in candidates}
    exclude_tick = {candidate: min(fail[candidate, target] for target in targets) for candidate in candidates}

    def cells(reads):
        return sum(distinct[target][max(reads.get((candidate, target), 0) for candidate in candidates)]
                   + sum(distinct[target][reads.get((candidate, target), 0)] for candidate in candidates)
                   for target in targets)

    reads = {}
    for candidate in candidates:
        for target in targets:
            reads[candidate, target] = min(meet[candidate, target], fail[candidate, target], exclude_tick[candidate],
                                           accept_tick[candidate], horizon)
        if accept_tick[candidate] < math.inf:
            return settle(int(cells(reads)), budget, "accept", candidate)
    if all(tick < math.inf for tick in exclude_tick.values()):
        return settle(int(cells(reads)), budget, "none_better", None)
    return settle(int(cells(reads)), budget, "unresolved", None)


def settle(spent, budget, terminal, accepted):
    if spent > budget:
        return {"terminal": "unresolved", "accepted": None, "cells": budget}
    return {"terminal": terminal, "accepted": accepted, "cells": spent}


def table_budget(round_table):
    return (len(round_table["candidate_ids"]) + 1) * sum(len(tasks) for tasks in round_table["task_ids"].values())


def replay_record(round_table, scores, truth, method, seed, outcome):
    budget = table_budget(round_table)
    decided = outcome["terminal"] != "unresolved"
    correct = (outcome["terminal"] == "accept" and outcome["accepted"] in truth) or (
        outcome["terminal"] == "none_better" and not truth)
    return {"round": round_table["round"], "method": method, "seed": seed, **outcome,
            "share_read": outcome["cells"] / budget, "decided": decided, "wrong": decided and not correct,
            "qualifying": len(truth)}


def replay_round(arguments):
    round_table, alpha, seeds, methods = arguments
    scores = parent_keyed_scores(round_table)
    truth = qualifying(round_table, scores)
    history = history_predictions(round_table)
    return [replay_record(round_table, scores, truth, method, seed,
                          av_aivat(round_table, scores, alpha, seed, table_budget(round_table), method, history))
            for method in methods for seed in seeds]


def study_rows(tables, records):
    rows = []
    for table in tables:
        runs_of = [record for record in records if record["round"] == table["round"]]
        row = {"round": table["round"], "cells": table_budget(table), "candidates": len(table["candidate_ids"]),
               "qualifying": runs_of[0]["qualifying"] if runs_of else None}
        for method in dict.fromkeys(record["method"] for record in runs_of):
            runs = [record for record in runs_of if record["method"] == method]
            decided = [run for run in runs if run["decided"]]
            row[method] = {"median_cells": statistics.median(run["cells"] for run in runs),
                           "decision_rate": len(decided) / len(runs),
                           "agreement_rate": (sum(not run["wrong"] for run in decided) / len(decided)
                                              if decided else None),
                           "terminals": sorted({run["terminal"] for run in runs}), "seeds": len(runs)}
        rows.append(row)
    return rows


def summarize(rows, records):
    summary = {}
    for method in dict.fromkeys(record["method"] for record in records):
        runs = [record for record in records if record["method"] == method]
        decided = [run for run in runs if run["decided"]]
        entries = [(row[method], row["cells"]) for row in rows if method in row]
        summary[method] = {
            "runs": len(runs),
            "mean_share_read": statistics.fmean(run["share_read"] for run in runs),
            "mean_round_median_share": statistics.fmean(entry["median_cells"] / cells for entry, cells in entries),
            "decision_rate": len(decided) / len(runs),
            "wrong_decision_rate_among_decided": (sum(run["wrong"] for run in decided) / len(decided)
                                                  if decided else None),
            "wrong_decision_rate_all_runs": sum(run["wrong"] for run in runs) / len(runs),
            "wrong_runs": sum(run["wrong"] for run in runs),
            "terminals": {terminal: sum(run["terminal"] == terminal for run in runs)
                          for terminal in ("accept", "none_better", "unresolved")},
        }
    return summary


def write_study(output, schema, tables, records, alpha, seeds, deviations, extra=None):
    rows = study_rows(tables, records)
    summary = summarize(rows, records)
    output.write_text(json.dumps({"schema": schema, "alpha": alpha, "seeds": len(seeds), "seed_values": seeds,
                                  **(extra or {}), "deviations": deviations, "summary": summary, "rows": rows,
                                  "records": records}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


def study_arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=Path, default=HELM_DIRECTORY / "rounds.json")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--first-seed", type=int, default=20260923)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=6)
    return parser


def main():
    parser = study_arguments("AV-AIVAT (arXiv 2608.06362) replayed per candidate against the parent with the "
                             "BranchCert set-level wrapper.")
    parser.add_argument("--methods", nargs="+", choices=sorted(CONFIDENCE_SEQUENCES),
                        default=sorted(CONFIDENCE_SEQUENCES))
    args = parser.parse_args()
    tables = json.loads(args.rounds.read_text())["rounds"][:args.limit]
    seeds = [args.first_seed + step for step in range(args.seeds)]
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        records = [record for batch in pool.map(replay_round, [(table, args.alpha, seeds, args.methods)
                                                               for table in tables]) for record in batch]
    write_study(args.output, "branchcert-av-aivat-v1", tables, records, args.alpha, seeds, DEVIATIONS,
                {"history": "required_family" in tables[0], "rounds_file": str(args.rounds)})


if __name__ == "__main__":
    main()
