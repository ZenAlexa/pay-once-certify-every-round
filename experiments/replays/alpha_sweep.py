import argparse
import concurrent.futures
import importlib
import json
import os
import statistics
import time
from itertools import pairwise
from pathlib import Path

from branchcert import parent_first_exact, qualifying, sigma_history_certificate
from experiments.baselines import eval_baselines_2026
from experiments.baselines.offline_baselines import lucb_control
from experiments.replays.sigma_study import METHODS, offline_matrix

ALPHAS = (0.01, 0.02, 0.05, 0.1, 0.2)
FIRST_SEED = 20260923
ERROR_TARGETS = (0.005, 0.01, 0.025)
COMMON_ERROR_TARGET = 0.01
HELM_SCORES = eval_baselines_2026.HELM_DIRECTORY / "scores.json"
ALPHA_INDEPENDENT_METHODS = {"successive_halving", "parent_first_exact"}
SEED_INDEPENDENT_METHODS = {"parent_first_exact"}
FACTOR_METHODS = ("celeus", "hsu_shekhar", "faq")
HISTORY_METHOD = "sigma_history"


def hoeffding_race(table, scores, alpha, seed, budget):
    matrix, cells = offline_matrix(table, scores)
    outcome = lucb_control(matrix, cells, budget, seed=seed, delta=alpha)
    return {"terminal": outcome["terminal"], "accepted": (outcome["accepted"] or [None])[0],
            "cells": outcome["rollouts"]}


def exact_parent_first(table, scores, alpha, seed, budget):
    return parent_first_exact(table, scores, budget)


RULES = {
    "sigma": METHODS["sigma"],
    "paired_iid_betting": METHODS["paired_iid_betting"],
    "bayesian_stopping": METHODS["bayesian_stopping"],
    "discern": METHODS["discern"],
    "slice_wise": METHODS["slice_wise"],
    "successive_halving": METHODS["successive_halving"],
    "hoeffding_race": hoeffding_race,
    "parent_first_exact": exact_parent_first,
}
ALL_METHODS = (*RULES, *FACTOR_METHODS, HISTORY_METHOD)

TABLES = []
HISTORY_PREDICTIONS = {}


def load_tables(rounds_path):
    TABLES[:] = json.loads(Path(rounds_path).read_text())["rounds"]
    HISTORY_PREDICTIONS.clear()


def parent_keyed(table):
    return {None if program == table["parent_id"] else program: rows for program, rows in table["scores"].items()}


def table_budget(table):
    return (len(table["candidate_ids"]) + 1) * sum(len(tasks) for tasks in table["task_ids"].values())


def history_predictions(table_index):
    if table_index not in HISTORY_PREDICTIONS:
        table = TABLES[table_index]
        sigma_history = importlib.import_module("experiments.replays.sigma_history")
        HISTORY_PREDICTIONS[table_index] = (sigma_history.helm_predictions(table, json.loads(HELM_SCORES.read_text()))
                                            if "required_family" in table else {})
    return HISTORY_PREDICTIONS[table_index]


def rule(method_name, table_index, factor_cache, faq_planned_share=None):
    if method_name == HISTORY_METHOD:
        predictions = history_predictions(table_index)
        return lambda table, scores, alpha, seed, budget: sigma_history_certificate(
            table, scores, predictions, alpha, seed, budget)
    if method_name == "faq" and faq_planned_share is not None:
        return lambda table, scores, alpha, seed, budget: eval_baselines_2026.run_faq(
            table, scores, alpha, seed, budget, None, factor_cache,
            lambda size: [max(1, round(faq_planned_share * size))])
    if method_name in FACTOR_METHODS:
        method = eval_baselines_2026.METHODS[method_name]
        return lambda table, scores, alpha, seed, budget: method(table, scores, alpha, seed, budget,
                                                                 factor_cache=factor_cache)
    return RULES[method_name]


def replay(arguments):
    table_index, method_name, alpha, seed, factor_cache, budget_share, faq_planned_share = arguments
    table = TABLES[table_index]
    scores = parent_keyed(table)
    total = table_budget(table)
    budget = total if budget_share is None else round(budget_share * total)
    started = time.time()
    run = rule(method_name, table_index, factor_cache, faq_planned_share)(table, scores, alpha, seed, budget)
    truth = qualifying(table, scores)
    terminal = {"leader_named": "accept"}.get(run["terminal"], run["terminal"])
    return {"round": table["round"], "method": method_name, "alpha": alpha, "seed": seed,
            "budget_share": budget_share, "faq_planned_share": faq_planned_share,
            "terminal": terminal, "accepted": run["accepted"], "cells": run["cells"], "total_cells": total,
            "share_read": run["cells"] / total, "qualifying": len(truth),
            "decided": terminal != "unresolved",
            "wrong_accept": terminal == "accept" and run["accepted"] not in truth,
            "wrong_none_better": terminal == "none_better" and bool(truth),
            "seconds": time.time() - started}


def run_jobs(jobs, rounds_path, workers, label):
    records, started = [], time.time()
    with concurrent.futures.ProcessPoolExecutor(workers, initializer=load_tables, initargs=(rounds_path,)) as pool:
        futures = [pool.submit(replay, job) for job in jobs]
        for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
            records.append(future.result())
            if done % 100 == 0 or done == len(futures):
                print(f"{label} {done}/{len(futures)} {time.time() - started:.0f}s", flush=True)
    return records


def expand_seed_independent(records, seeds_by_method):
    expanded = []
    for record in records:
        if record["method"] in SEED_INDEPENDENT_METHODS:
            expanded.extend({**record, "seed": seed} for seed in seeds_by_method[record["method"]])
        else:
            expanded.append(record)
    return expanded


def rates(rows):
    decided = [row for row in rows if row["decided"]]
    wrong_accept = sum(row["wrong_accept"] for row in rows)
    wrong_none_better = sum(row["wrong_none_better"] for row in rows)
    return {
        "runs": len(rows),
        "rounds": len({row["round"] for row in rows}),
        "seeds": len({row["seed"] for row in rows}),
        "mean_share_read": statistics.fmean(row["share_read"] for row in rows),
        "median_cells": statistics.median(row["cells"] for row in rows),
        "share_decided": len(decided) / len(rows),
        "share_correct": (len(decided) - wrong_accept - wrong_none_better) / len(rows),
        "wrong_accept_count": wrong_accept,
        "wrong_none_better_count": wrong_none_better,
        "wrong_accept_rate": wrong_accept / len(rows),
        "wrong_none_better_rate": wrong_none_better / len(rows),
        "total_error_rate": (wrong_accept + wrong_none_better) / len(rows),
        "terminals": {terminal: sum(row["terminal"] == terminal for row in rows)
                      for terminal in ("accept", "none_better", "unresolved")},
    }


def summarize(records):
    summary = {}
    for method in sorted({record["method"] for record in records}):
        summary[method] = {}
        for alpha in sorted({record["alpha"] for record in records if record["method"] == method}):
            row = rates([record for record in records if record["method"] == method and record["alpha"] == alpha])
            row.update({"half_alpha": alpha / 2,
                        "wrong_accept_within_half_alpha": row["wrong_accept_rate"] <= alpha / 2,
                        "wrong_none_better_within_half_alpha": row["wrong_none_better_rate"] <= alpha / 2,
                        "alpha_independent": method in ALPHA_INDEPENDENT_METHODS})
            summary[method][str(alpha)] = row
    return summary


def interpolated_share(points, target):
    ordered = sorted(points)
    if all(error < target for _, error, _ in ordered):
        return {"share": None, "status": "error_below_target_at_every_alpha",
                "share_at_largest_alpha": ordered[-1][2]}
    if all(error > target for _, error, _ in ordered):
        return {"share": None, "status": "error_above_target_at_every_alpha",
                "share_at_smallest_alpha": ordered[0][2]}
    for (_, low_error, low_share), (_, high_error, high_share) in pairwise(ordered):
        if min(low_error, high_error) <= target <= max(low_error, high_error):
            if high_error == low_error:
                return {"share": low_share, "status": "exact"}
            weight = (target - low_error) / (high_error - low_error)
            return {"share": low_share + weight * (high_share - low_share), "status": "interpolated"}
    exact = min(ordered, key=lambda point: abs(point[1] - target))
    return {"share": exact[2], "status": "nearest"}


def matched_error(summary):
    frontier = {}
    for method, levels in summary.items():
        points = [(float(alpha), row["total_error_rate"], row["mean_share_read"]) for alpha, row in levels.items()]
        closest = min(points, key=lambda point: (abs(point[1] - COMMON_ERROR_TARGET), point[2]))
        frontier[method] = {
            "closest_to_common_target": {"target": COMMON_ERROR_TARGET, "alpha": closest[0],
                                         "realized_total_error": closest[1], "mean_share_read": closest[2]},
            "interpolated": {str(target): interpolated_share(points, target) for target in ERROR_TARGETS},
        }
    return frontier


def sweep_jobs(methods, alphas, seeds, factor_seeds, rounds):
    jobs = []
    for method in methods:
        method_alphas = [None] if method in ALPHA_INDEPENDENT_METHODS else alphas
        method_seeds = [FIRST_SEED] if method in SEED_INDEPENDENT_METHODS else [
            FIRST_SEED + step for step in range(factor_seeds if method in FACTOR_METHODS else seeds)]
        jobs.extend((index, method, alpha if alpha is not None else alphas[0], seed, None, None, None)
                    for alpha in method_alphas for seed in method_seeds for index in rounds)
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rounds", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--alphas", nargs="+", type=float, default=list(ALPHAS))
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--factor-seeds", type=int, default=8)
    parser.add_argument("--methods", nargs="+", choices=ALL_METHODS, default=list(ALL_METHODS))
    parser.add_argument("--factor-cache", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--replace-methods", action="store_true")
    args = parser.parse_args()
    started = time.time()
    load_tables(args.rounds)
    rounds = range(len(TABLES[:args.limit]))
    factor_cache = str(args.factor_cache) if args.factor_cache else None
    seeds_by_method = {method: [FIRST_SEED + step for step in
                                range(args.factor_seeds if method in FACTOR_METHODS else args.seeds)]
                       for method in args.methods}
    jobs = [(*job[:4], factor_cache, *job[5:]) for job in sweep_jobs(args.methods, args.alphas, args.seeds,
                                                                      args.factor_seeds, rounds)]
    jobs.sort(key=lambda job: (job[1] not in FACTOR_METHODS, job[1] != HISTORY_METHOD))
    records = run_jobs(jobs, args.rounds, args.workers, "alpha-sweep")
    alpha_free = [record for record in records if record["method"] in ALPHA_INDEPENDENT_METHODS]
    records = [record for record in records if record["method"] not in ALPHA_INDEPENDENT_METHODS]
    records += [{**record, "alpha": alpha} for record in expand_seed_independent(alpha_free, seeds_by_method)
                for alpha in args.alphas]
    runtime = {"seconds": time.time() - started, "workers": args.workers}
    previous = json.loads(args.output.read_text()) if args.replace_methods and args.output.exists() else None
    if previous:
        records = [record for record in previous["records"] if record["method"] not in args.methods] + records
        seeds_by_method = {**previous["seeds"], **seeds_by_method}
        runtime = {"previous": previous["runtime"], "replacement": {**runtime, "methods": args.methods}}
    records.sort(key=lambda record: (record["method"], record["alpha"], record["round"], record["seed"]))
    summary = summarize(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "schema": "branchcert-alpha-sweep-v2", "rounds_source": str(args.rounds), "alphas": args.alphas,
        "seeds": seeds_by_method,
        "rounds": [TABLES[index]["round"] for index in rounds],
        "definitions": {
            "share_read": "distinct cells read divided by (candidates + 1) times total tasks, as in sigma_study",
            "decided": "terminal accept or none_better; a run that ends without a certificate is unresolved",
            "wrong_accept": "terminal accept naming a candidate outside the complete-table qualifying set",
            "wrong_none_better": "terminal none_better while the complete-table qualifying set is nonempty",
            "rates": "counts divided by all runs, unresolved runs included",
            "total_error_rate": "(wrong_accept + wrong_none_better) divided by all runs",
            "share_correct": "decided and neither wrong_accept nor wrong_none_better, divided by all runs",
            "hoeffding_race": "offline_baselines.lucb_control with delta set to alpha",
            "successive_halving": "no error level; one run per round and seed, repeated at every alpha",
            "parent_first_exact": "exact complete-range certificate; no error level and no seed; one run per round "
                                  "repeated at every alpha and seed",
            "sigma_history": "sigma_history.sigma_history_certificate (BranchCert-Sigma+H) with "
                             "sigma_history.helm_predictions when the round names HELM families, else empty predictions",
            "faq": "eval_baselines_2026.faq with its default planned budget share",
            "reading_order": "every rule receives seed FIRST_SEED + step for the same (round, step)",
            "matched_error": "closest: alpha whose realized total error rate is nearest the common target, ties to the lower share read; "
                             "interpolated: share read linearly interpolated in realized total error between "
                             "adjacent alphas bracketing the target",
        },
        "runtime": runtime,
        "summary": summary, "matched_error": matched_error(summary), "records": records}, indent=1) + "\n",
        encoding="utf-8")
    for method, levels in summary.items():
        for alpha, row in levels.items():
            print(f"{method:20s} {alpha:>5s} share={row['mean_share_read']:.3f} decided={row['share_decided']:.3f} "
                  f"wrongA={row['wrong_accept_count']}/{row['wrong_accept_rate']:.4f} "
                  f"wrongN={row['wrong_none_better_count']}/{row['wrong_none_better_rate']:.4f} runs={row['runs']}")
    print(f"runtime {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
