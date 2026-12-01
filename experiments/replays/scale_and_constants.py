"""Replays on recorded tables that vary one property of a round at a time.

batch-width  HELM Lite rounds with 5 to 40 nearest-ability candidates and two or three targets.
constants    The six recorded chains under other pseudo-counts and other parent-completion shares.
table-size   The six recorded chains with each target cut to a nested random subset of its tasks.

Each command states its decision rule in the record it writes, next to the outcome.
"""
import argparse
import datetime
import functools
import hashlib
import json
import random
import statistics
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from branchcert import full_table_budget, parent_first_exact, qualifying
from experiments.baselines import wor_betting_baselines as wor
from experiments.public_tables.build_helm_rounds import build_rounds
from experiments.replays.sigma_ablations import EXACT_ONLY
from experiments.replays.sigma_history import (
    ROOT,
    chain_paths,
    chain_round,
    helm_round,
    provenance,
    replay_chain,
    summary_by,
    write_json,
)

ALPHA = 0.05
WIDTHS = ((5, False), (10, False), (20, False), (40, False), (10, True), (20, True), (40, True))
WIDTH_METHODS = {"sigma": "branchcert+branchcert",
                 "hedged_eager_bonferroni": "wsr_hedged+bonferroni_eager_parent",
                 "alpha_adaptive_eager_bonferroni": "alpha_adaptive+bonferroni_eager_parent"}
PSEUDO_COUNTS = (0.5, 1.0, 4.0, 8.0)
COMPLETIONS = (0.25, 0.75)
CONSTANT_METHODS = {
    "sigma": {"kind": "sigma", "cache": "own"},
    "sigma_h": {"kind": "sigma_h", "cache": "own"},
    **{f"sigma_h_pseudo_count_{value:g}": {"kind": "sigma_h", "cache": "own", "prediction": {"prior_strength": value}}
       for value in PSEUDO_COUNTS},
    **{f"{kind}_completion_{value:g}": {"kind": kind, "cache": "own", "options": {"completion": value}}
       for kind in ("sigma", "sigma_h") for value in COMPLETIONS},
}
SIZES = (375, 750, 1500)
SIZE_METHODS = {"exact_on_sigma_policy": {"kind": "sigma", "cache": "own", "options": EXACT_ONLY},
                "sigma": {"kind": "sigma", "cache": "own"},
                "sigma_h": {"kind": "sigma_h", "cache": "own"}}
SUBSET_SEED = 20261111


def utc_now():
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def mean_and_error(values):
    return {"mean": statistics.fmean(values), "standard_error": statistics.stdev(values) / len(values) ** 0.5,
            "minimum": min(values), "maximum": max(values), "positive": sum(value > 0 for value in values),
            "units": len(values)}


def width_block(tables, rows):
    runs = defaultdict(list)
    for row in rows:
        runs[row["label"], row["method"]].append(row)
    candidates = len(tables[0]["candidate_ids"])
    budgets = [full_table_budget(table) for table in tables]
    exact = [parent_first_exact(table, helm_round(table), budget) for table, budget in zip(tables, budgets, strict=True)]
    truths = [qualifying(table, helm_round(table)) for table in tables]
    exact_wrong = sum((result["terminal"] == "accept" and result["accepted"] not in truth)
                      or (result["terminal"] == "none_better" and bool(truth))
                      for result, truth in zip(exact, truths, strict=True))
    block = {"candidates": candidates, "targets": len(tables[0]["task_ids"]), "rounds": len(tables),
             "mean_table_cells": statistics.fmean(budgets),
             "rounds_with_a_qualifying_candidate": sum(bool(truth) for truth in truths),
             "methods": {"parent_first_exact": {
                 "share_round_median": statistics.fmean(result["cells"] / budget
                                                        for result, budget in zip(exact, budgets, strict=True)),
                 "cells_per_candidate": statistics.fmean(result["cells"] for result in exact) / candidates,
                 "decision_rate": sum(result["terminal"] != "unresolved" for result in exact) / len(exact),
                 "wrong": exact_wrong, "runs": len(exact)}},
             "saving_of_sigma_over": {}}
    medians = {}
    for name, method in WIDTH_METHODS.items():
        chosen = [runs[table["round"], method] for table in tables]
        medians[name] = [statistics.median(run["cells"] for run in group) for group in chosen]
        flat = [run for group in chosen for run in group]
        block["methods"][name] = {
            "share_round_median": statistics.fmean(median / budget
                                                   for median, budget in zip(medians[name], budgets, strict=True)),
            "share_run_mean": statistics.fmean(run["share"] for run in flat),
            "cells_per_candidate": statistics.fmean(run["cells"] for run in flat) / candidates,
            "decision_rate": sum(run["decided"] for run in flat) / len(flat),
            "wrong": sum(run["wrong"] for run in flat), "wrong_rate": sum(run["wrong"] for run in flat) / len(flat),
            "runs": len(flat), "mean_seconds": statistics.fmean(run["seconds"] for run in flat)}
    references = {"parent_first_exact": [result["cells"] for result in exact],
                  **{name: medians[name] for name in WIDTH_METHODS if name != "sigma"}}
    for name, cells in references.items():
        block["saving_of_sigma_over"][name] = mean_and_error(
            [1 - sigma / reference for sigma, reference in zip(medians["sigma"], cells, strict=True)])
    shares = {name: value["share_round_median"] for name, value in block["methods"].items()}
    block["sigma_reads_least"] = shares["sigma"] < min(value for name, value in shares.items() if name != "sigma")
    block["sigma_wrong_within_half_alpha"] = block["methods"]["sigma"]["wrong_rate"] <= ALPHA / 2
    return block


def batch_width(args):
    started = utc_now()
    scores = args.scores.read_bytes()
    families = json.loads(scores)["families"]
    groups = {(candidates, second): build_rounds(families, candidates=candidates, second_control=second)
              for candidates, second in WIDTHS}
    tables = [table for group in groups.values() for table in group]
    with tempfile.TemporaryDirectory() as directory:
        rounds_path = Path(directory) / "rounds.json"
        rounds_path.write_text(json.dumps({"rounds": tables}))
        jobs = [(index, wor.FIRST_SEED + step, ALPHA, list(WIDTH_METHODS.values()), None)
                for index in range(len(tables)) for step in range(args.seeds)]
        rows = wor.pool_rows(wor.table_run, jobs, args.workers, wor.load_rounds, (rounds_path,))
    settings = {f"K={candidates} Q={3 if second else 2}": width_block(group, rows)
                for (candidates, second), group in groups.items()}
    persists = all(block["sigma_reads_least"] and block["sigma_wrong_within_half_alpha"]
                   for block in settings.values())
    return {"schema": "branchcert-sigma-helm-lite-batch-width-v1", "started_utc": started, **provenance(),
            "alpha": ALPHA, "orders_per_round": args.seeds, "first_order_seed": wor.FIRST_SEED,
            "scores_sha256": hashlib.sha256(scores).hexdigest(),
            "protocol": "the rounds of the HELM Lite comparison (six fixed required and control family pairs, parents "
                        "at four quantiles of required accuracy, nearest-ability candidates, requirement 0.02 on the "
                        "required target and -0.02 on every control target) built with 5, 10, 20 and 40 candidates, "
                        "and with a second control target on the first family after the control family in "
                        "alphabetical order, cyclically, outside the round's pair; models need complete rows on "
                        "every target of the round",
            "methods": {**WIDTH_METHODS, "parent_first_exact": "sigma_certificate.parent_first_exact"},
            "definitions": {
                "share_round_median": "median cells over the reading orders of a round, divided by the cells of its "
                                      "complete table, averaged over rounds",
                "share_run_mean": "mean over runs of cells divided by the cells of the complete table",
                "cells_per_candidate": "mean cells of a run divided by the number of candidates",
                "saving_of_sigma_over": "per round, one minus the median cells of BranchCert-Sigma over the median "
                                        "cells of the reference; rounds are the units",
                "wrong": "ACCEPT outside the qualifying set of the complete table, or NONE BETTER when it is "
                         "nonempty; rates are over all runs"},
            "decision_rule": "the saving persists when BranchCert-Sigma reads less (share_round_median) than the "
                             "parent-first exact certificate and than the better eager-parent Bonferroni sequence at "
                             "every K and Q, with its wrong verdicts at or below alpha/2 of runs",
            "decision": "persists" if persists else "does not persist at every setting",
            "settings": settings, "records": rows}


def constants_job(arguments):
    path, order_seed, method = arguments
    return replay_chain(json.loads(Path(path).read_text()), Path(path).stem, order_seed,
                        {method: CONSTANT_METHODS[method]})


def constants(args):
    started = utc_now()
    paths = chain_paths(args.directory, args.pattern)
    jobs = [(str(path), order_seed, method) for method in CONSTANT_METHODS for path in paths
            for order_seed in range(args.seeds)]
    rows = wor.pool_rows(constants_job, jobs, args.workers)
    pooled = summary_by(rows, "method")
    per_chain = summary_by(rows, "chain", "method")
    default = {method: "sigma_h" if method.startswith("sigma_h") else "sigma" for method in CONSTANT_METHODS}
    change = {method: 100 * (pooled[method]["mean_share"] - pooled[default[method]]["mean_share"])
              for method in CONSTANT_METHODS if method != default[method]}
    wrong = sum(value["wrong"] for value in pooled.values())
    if min(change.values()) < -3:
        decision = "a setting reads more than 3 points less than the default"
    elif max(map(abs, change.values())) <= 1:
        decision = "robust"
    elif max(map(abs, change.values())) <= 3:
        decision = "moderate sensitivity"
    else:
        decision = "a setting reads more than 3 points more than the default"
    return {"schema": "branchcert-sigma-chain-constants-v1", "started_utc": started, **provenance(),
            "chains": [path.stem for path in paths], "orders_per_round": args.seeds,
            "order_seeds": list(range(args.seeds)),
            "protocol": "main protocol of sigma_history.chain_report: every method starts each chain from an empty "
                        "cache and pays each cell on first read; defaults are pseudo-count 2 and parent completion "
                        "after half a target",
            "settings": {method: {key: value for key, value in spec.items() if key in ("prediction", "options")}
                         for method, spec in CONSTANT_METHODS.items()},
            "decision_rule": "the defaults are robust when every setting keeps the pooled mean share read within 1 "
                             "point of its default with no wrong verdict; a spread of 1 to 3 points is moderate "
                             "sensitivity; a setting more than 3 points below its default leaves cost unclaimed",
            "decision": decision, "wrong_verdicts": wrong,
            "pooled": pooled, "change_in_points_from_default": change,
            "per_chain_mean_share": {method: {path.stem: per_chain[f"{path.stem} {method}"]["mean_share"]
                                              for path in paths} for method in CONSTANT_METHODS},
            "records": rows}


@functools.lru_cache(maxsize=8)
def chain_record(path):
    return json.loads(Path(path).read_text())


def nested_subset(record, name, size):
    """Cut every target to the first `size` tasks of one fixed permutation, kept in the recorded task order."""
    targets = list(record["rounds"][0]["requirements"])
    kept = {}
    for target in targets:
        tasks = len(record["task_ids"][target])
        kept[target] = sorted(random.Random(f"{SUBSET_SEED}-{name}-{target}").sample(range(tasks), tasks)[:size])
    cut = {**record, "task_ids": {**record["task_ids"],
                                  **{target: [record["task_ids"][target][index] for index in kept[target]]
                                     for target in targets}}}
    cut["rounds"] = [{**current, "table": {
        program: {**rows, **{target: [rows[target][index] for index in kept[target]] for target in targets}}
        for program, rows in current["table"].items()}} for current in record["rounds"]]
    return cut


def size_job(arguments):
    path, order_seed, size, method = arguments
    name = Path(path).stem
    rows = replay_chain(nested_subset(chain_record(path), name, size), name, order_seed,
                        {method: SIZE_METHODS[method]})
    return [{**row, "tasks_per_target": size} for row in rows]


def table_size(args):
    started = utc_now()
    paths = chain_paths(args.directory, args.pattern)
    jobs = [(str(path), order_seed, size, method) for size in sorted(SIZES, reverse=True) for method in SIZE_METHODS
            for path in paths for order_seed in range(args.seeds)]
    rows = wor.pool_rows(size_job, jobs, args.workers)
    sizes = {}
    for size in SIZES:
        chosen = [row for row in rows if row["tasks_per_target"] == size]
        pooled = summary_by(chosen, "method")
        per_chain = summary_by(chosen, "chain", "method")
        verdicts, cells = Counter(), set()
        for path in paths:
            cut = nested_subset(chain_record(str(path)), path.stem, size)
            for index in range(len(cut["rounds"])):
                table, scores, _ = chain_round(cut, index)
                verdicts["accept" if qualifying(table, scores) else "none_better"] += 1
                cells.add(full_table_budget(table))
        sizes[str(size)] = {
            "table_cells": sorted(cells),
            "complete_table_verdicts": dict(verdicts),
            "methods": {method: {"mean_share": value["mean_share"], "mean_cells": value["cells"] / value["runs"],
                                 "decision_rate": value["decision_rate"], "wrong": value["wrong"],
                                 "wrong_rate": value["wrong_rate"], "runs": value["runs"],
                                 "terminals": value["terminals"]} for method, value in pooled.items()},
            "saving_of_sigma_h_over_sigma": mean_and_error(
                [1 - per_chain[f"{path.stem} sigma_h"]["mean_share"] / per_chain[f"{path.stem} sigma"]["mean_share"]
                 for path in paths]),
            "per_chain_mean_share": {method: {path.stem: per_chain[f"{path.stem} {method}"]["mean_share"]
                                              for path in paths} for method in SIZE_METHODS}}
    certificates = ("sigma", "sigma_h")
    shares_fall = all(sizes[str(small)]["methods"][method]["mean_share"]
                      > sizes[str(large)]["methods"][method]["mean_share"]
                      for method in certificates for small, large in zip(SIZES, SIZES[1:], strict=False))
    growth = {method: sizes[str(SIZES[-1])]["methods"][method]["mean_cells"]
              / sizes[str(SIZES[0])]["methods"][method]["mean_cells"] for method in certificates}
    errors_hold = all(sizes[str(size)]["methods"][method]["wrong_rate"] <= ALPHA / 2
                      for size in SIZES for method in certificates)
    conditions = shares_fall + all(value < 3 for value in growth.values())
    decision = "refuted" if not conditions else "holds" if conditions == 2 and errors_hold else "weakened"
    return {"schema": "branchcert-sigma-chain-table-size-v1", "started_utc": started, **provenance(),
            "chains": [path.stem for path in paths], "orders_per_round": args.seeds,
            "order_seeds": list(range(args.seeds)), "subset_seed": SUBSET_SEED,
            "protocol": "each target of each recorded chain is cut to the first N tasks of one fixed permutation "
                        "(nested across N, kept in recorded order, so N = 1500 is the recorded table); requirement "
                        "0.02 on the required and -0.02 on the control target, the recorded parent sequence, "
                        "candidates and round levels; the complete-table verdict is recomputed on each cut table; "
                        "every method starts each chain from an empty cache and pays each cell on first read",
            "decision_rule": "reads grow more slowly than the table when, for BranchCert-Sigma and -Sigma+H, the "
                             "pooled mean share read is strictly smaller at each larger N and the mean cells per "
                             "round grow by less than a factor of 3 from N = 375 to N = 1500, with wrong verdicts at "
                             "or below alpha/2 of runs at every N; weakened when one of the two conditions holds, "
                             "refuted when neither does",
            "decision": decision,
            "shares_fall_with_size": shares_fall, "cell_growth_375_to_1500": growth,
            "wrong_within_half_alpha": errors_hold, "sizes": sizes, "records": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    width = commands.add_parser("batch-width")
    width.add_argument("--scores", type=Path, default=ROOT / "data/helm-lite/scores.json")
    width.add_argument("--seeds", type=int, default=16)
    width.set_defaults(run=batch_width, output=ROOT / "artifacts/results/sigma-helm-lite-batch-width.json")
    for name, run, output in (("constants", constants, "sigma-chain-constants.json"),
                              ("table-size", table_size, "sigma-chain-table-size.json")):
        command = commands.add_parser(name)
        command.add_argument("--directory", type=Path, default=ROOT / "artifacts/results/sigma-chain")
        command.add_argument("--pattern", default="v3-math35-n1500*-s0[1-6].json")
        command.add_argument("--seeds", type=int, default=8)
        command.set_defaults(run=run, output=ROOT / "artifacts/results" / output)
    for command in commands.choices.values():
        command.add_argument("--output", type=Path)
        command.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    report = args.run(args)
    report = {**{key: report[key] for key in ("schema", "started_utc")}, "finished_utc": utc_now(),
              "command": " ".join(["scale_and_constants.py", *sys.argv[1:]]), "workers": args.workers,
              **{key: value for key, value in report.items() if key not in ("schema", "started_utc")}}
    write_json(args.output, report)
    print(json.dumps({key: value for key, value in report.items() if key not in ("records", "definitions")},
                     indent=1, default=list)[:6000])


if __name__ == "__main__":
    main()
