import argparse
import concurrent.futures
import datetime
import json
import os
import random
import statistics
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from branchcert import (
    TaskPrediction,
    chain_predictions,
    full_table_budget,
    qualifying,
    sigma_certificate,
    sigma_history_certificate,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def agreement_matrix(families, models, disjoint):
    matches = np.zeros((len(models), len(models)))
    overlaps = np.zeros((len(models), len(models)))
    for family in disjoint:
        tasks = sorted({task for model in models if model in families[family] for task in families[family][model]})
        position = {task: column for column, task in enumerate(tasks)}
        present = np.zeros((len(models), len(tasks)))
        correct = np.zeros((len(models), len(tasks)))
        for row, model in enumerate(models):
            for task, value in families[family].get(model, {}).items():
                present[row, position[task]] = 1.0
                correct[row, position[task]] = value
        wrong = present - correct
        matches += correct @ correct.T + wrong @ wrong.T
        overlaps += present @ present.T
    return matches / np.maximum(overlaps, 1.0)


def neighbour_average(similarity, rows, temperature):
    weights = np.exp(temperature * (similarity - similarity.max(axis=1, keepdims=True)))
    return weights @ rows / weights.sum(axis=1, keepdims=True)


def helm_predictions(round_table, scores_json, temperature=20.0):
    families = scores_json["families"]
    members = [round_table["parent_id"], *round_table["candidate_ids"]]
    round_families = {"required": round_table["required_family"], "control": round_table["control_family"]}
    disjoint = [family for family in families if family not in round_families.values()]
    predictions = {candidate: {} for candidate in round_table["candidate_ids"]}
    for target, family in round_families.items():
        tasks = round_table["task_ids"][target]
        others = [model for model in families[family]
                  if model not in members and all(task in families[family][model] for task in tasks)]
        rows = np.array([[families[family][model][task] for task in tasks] for model in others], dtype=float)
        similarity = agreement_matrix(families, others + members, disjoint)[:, :len(others)]
        other_similarity = similarity[:len(others)].copy()
        np.fill_diagonal(other_similarity, -np.inf)
        held_out = neighbour_average(other_similarity, rows, temperature)
        count = len(others)
        covariance = count * (rows * held_out).sum() - (rows.sum(axis=0) * held_out.sum(axis=0)).sum()
        spread = count * (held_out ** 2).sum() - (held_out.sum(axis=0) ** 2).sum()
        shrinkage = float(np.clip(covariance / spread, 0.0, 1.0)) if spread > 0 else 0.0
        member_rows = dict(zip(members, neighbour_average(similarity[len(others):], rows, temperature), strict=True))
        for candidate in round_table["candidate_ids"]:
            mean = shrinkage * (member_rows[candidate] - member_rows[round_table["parent_id"]])
            predictions[candidate][target] = TaskPrediction(mean, -np.ones(len(tasks)), np.ones(len(tasks)))
    return predictions


def chain_round(record, round_index):
    current = record["rounds"][round_index]
    targets = list(current["requirements"])
    scores = {None if program == "parent" else program: {target: [int(bit) for bit in bits[target]]
                                                         for target in targets}
              for program, bits in current["table"].items()}
    table = {"round": current["round"], "candidate_ids": list(current["candidate_hashes"]),
             "task_ids": {target: record["task_ids"][target] for target in targets},
             "thresholds": {"required": record["gain"], "control": -record["gain"]}}
    programs = {None: current["parent_hash"], **current["candidate_hashes"]}
    return table, scores, programs


def helm_round(table):
    return {None if program == table["parent_id"] else program: rows for program, rows in table["scores"].items()}


def run_method(spec, table, scores, alpha, seed, predictions, paid=None, programs=None):
    budget = full_table_budget(table)
    options = dict(spec.get("options", {}))
    if spec["kind"] == "sigma":
        return sigma_certificate(table, scores, alpha, seed, budget, paid=paid, programs=programs,
                                 trace=True, **options)
    return sigma_history_certificate(table, scores, predictions, alpha, seed, budget, paid=paid, programs=programs,
                                     **options)


def outcome_row(method, label, seed, table, truth, result, **extra):
    budget = full_table_budget(table)
    terminal = result["terminal"]
    wrong = ((terminal == "accept" and result["accepted"] not in truth)
             or (terminal == "none_better" and bool(truth)))
    return {"method": method, "label": label, "seed": seed, "cells": result["cells"],
            "share": result["cells"] / budget, "terminal": terminal, "accepted": result["accepted"],
            "decided": terminal != "unresolved", "wrong": wrong, **extra}


def derived_rows(spec, label, seed, table, scores, truth, result, paid, programs, **extra):
    return [outcome_row(name, label, seed, table, truth, derive(table, scores, result, paid, programs), **extra)
            for name, derive in spec.get("derived", {}).items()]


def summarize(rows):
    runs = len(rows)
    return {"runs": runs, "mean_share": statistics.fmean(row["share"] for row in rows),
            "median_share": statistics.median(row["share"] for row in rows),
            "cells": sum(row["cells"] for row in rows),
            "decision_rate": sum(row["decided"] for row in rows) / runs,
            "wrong": sum(row["wrong"] for row in rows), "wrong_rate": sum(row["wrong"] for row in rows) / runs,
            "agreement_rate_among_decided": (sum(row["decided"] and not row["wrong"] for row in rows)
                                             / max(sum(row["decided"] for row in rows), 1)),
            "terminals": dict(Counter(row["terminal"] for row in rows))}


def summary_by(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[" ".join(str(row[key]) for key in keys)].append(row)
    return {name: summarize(chosen) for name, chosen in groups.items()}


def relative_saving(summaries, method, reference="sigma"):
    return 1 - summaries[method]["mean_share"] / summaries[reference]["mean_share"]


HELM_METHODS = {
    "sigma": {"kind": "sigma"},
    "sigma_h_shrinkage_0": {"kind": "sigma_h", "options": {"shrinkages": (0.0,)}},
    "sigma_h_shrinkage_0.5": {"kind": "sigma_h", "options": {"shrinkages": (0.5,)}},
    "sigma_h_shrinkage_1": {"kind": "sigma_h", "options": {"shrinkages": (1.0,)}},
    "sigma_h_shrinkage_mixture": {"kind": "sigma_h", "options": {"shrinkages": (0.0, 0.5, 1.0)}},
}

CHAIN_METHODS = {
    "sigma": {"kind": "sigma", "cache": "own"},
    "sigma_h_read_history": {"kind": "sigma_h", "cache": "own"},
    "sigma_h_paired": {"kind": "sigma_h", "cache": "sigma"},
}


def helm_run(arguments):
    table, method, spec, alpha, seed, scores_path = arguments
    scores = helm_round(table)
    predictions = helm_predictions(table, json.loads(Path(scores_path).read_text())) if spec["kind"] == "sigma_h" \
        else {}
    result = run_method(spec, table, scores, alpha, seed, predictions)
    truth = qualifying(table, scores)
    return [outcome_row(method, table["round"], seed, table, truth, result, protocol="main"),
            *derived_rows(spec, table["round"], seed, table, scores, truth, result, None, None, protocol="main")]


def chain_trajectory(arguments):
    path, order_seed, methods, refresh = arguments
    return replay_chain(json.loads(Path(path).read_text()), Path(path).stem, order_seed, methods, refresh)


def replay_chain(record, name, order_seed, methods, refresh=0.0):
    caches = {method: set() for method, spec in methods.items() if spec["cache"] == "own"}
    rows = []
    for index, current in enumerate(record["rounds"]):
        if refresh and index:
            # A refreshed task is new to the loop: it loses its paid cells, so its prediction and paid parent go.
            rng = random.Random(f"{name}-{order_seed}-{index}")
            fresh = {(target, task) for target in current["requirements"]
                     for task in rng.sample(range(len(record["task_ids"][target])),
                                            round(refresh * len(record["task_ids"][target])))}
            for cache in caches.values():
                cache.difference_update([key for key in cache if key[1:] in fresh])
        table, scores, programs = chain_round(record, index)
        truth = qualifying(table, scores)
        seed = 1_000_003 * order_seed + 7919 * current["round"] + len(name)
        label = f"{name}-r{current['round']}"
        snapshot = frozenset(caches.get("sigma", ()))
        for method, spec in methods.items():
            paid = snapshot if spec["cache"] == "sigma" else frozenset(caches[method])
            predictions = (chain_predictions(record, index, paid=paid, **spec.get("prediction", {}))
                           if spec["kind"] == "sigma_h" else {})
            result = run_method(spec, table, scores, current["alpha"], seed, predictions, paid, programs)
            protocol = "paired" if spec["cache"] == "sigma" else "main"
            extra = {"protocol": protocol, "chain": name, "round": current["round"],
                     "common_history_cells": len(snapshot) if protocol == "paired" else len(paid)}
            rows.append(outcome_row(method, label, order_seed, table, truth, result, **extra))
            rows.extend(derived_rows(spec, label, order_seed, table, scores, truth, result, paid, programs, **extra))
            if spec["cache"] == "own":
                caches[method] |= result["purchased"]
    return rows


def chain_paths(directory, pattern):
    return sorted(path for path in Path(directory).glob(pattern) if not path.name.startswith("summary"))


def provenance():
    revision = os.environ.get("BRANCHCERT_REVISION") or subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    return {"generated_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_revision": revision}


def run_pool(function, jobs, workers):
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        return [row for chunk in pool.map(function, jobs, chunksize=1) for row in chunk]


def helm_study(rounds_path, scores_path, methods, alpha, seeds, workers):
    tables = json.loads(Path(rounds_path).read_text())["rounds"]
    order_seeds = [20260923 + step for step in range(seeds)]
    jobs = [(table, method, spec, alpha, seed, str(scores_path)) for table in tables for seed in order_seeds
            for method, spec in methods.items()]
    return run_pool(helm_run, jobs, workers)


def chain_study(paths, methods, seeds, workers, refresh=0.0):
    jobs = [(str(path), order_seed, methods, refresh) for path in paths for order_seed in range(seeds)]
    return run_pool(chain_trajectory, jobs, workers)


def chain_inventory(paths):
    return {path.stem: len(json.loads(path.read_text())["rounds"]) for path in paths}


def helm_report(rows, alpha, seeds):
    methods = summary_by(rows, "method")
    return {"schema": "branchcert-sigma-history-helm-v2", **provenance(), "alpha": alpha, "orders_per_round": seeds,
            "protocol": "first-read billing from an empty cache; predictions use other models' rows on the round "
                        "families and every model's rows on the four outside families; shrinkage toward the zero "
                        "predictor",
            "methods": methods,
            "saving_over_sigma": {method: relative_saving(methods, method) for method in methods},
            "per_round": summary_by(rows, "label", "method"), "records": rows}


def chain_report(rows, inventory, seeds, protocol):
    chosen = [row for row in rows if row["protocol"] == protocol or row["method"] == "sigma"]
    pooled = summary_by(chosen, "method")
    per_chain = summary_by(chosen, "chain", "method")
    report = {"schema": f"branchcert-sigma-history-chain-{protocol}-v2", **provenance(), "chains": inventory,
              "orders_per_round": seeds, "pooled": pooled,
              "saving_over_sigma": {method: relative_saving(pooled, method) for method in pooled},
              "per_chain": per_chain,
              "per_chain_saving_over_sigma": {
                  chain: {method: relative_saving({name: per_chain[f"{chain} {name}"] for name in pooled}, method)
                          for method in pooled}
                  for chain in inventory},
              "per_round_index": summary_by(chosen, "round", "method"),
              "per_label": summary_by(chosen, "label", "method"), "records": chosen}
    if protocol == "paired":
        report["protocol"] = ("each round gives every method the cells Sigma bought in earlier rounds of the same "
                              "order trajectory; common_history_cells counts that snapshot and cells counts the "
                              "incremental purchase in the round")
        report["common_history_cells"] = sum(row["common_history_cells"] for row in chosen
                                             if row["method"] == "sigma_h_paired")
    else:
        report["protocol"] = ("every method starts each chain from an empty cache and pays each cell on first read; "
                              "Sigma+H predicts round r from the cells it bought in rounds before r")
    return report


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=1, default=list) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    helm = commands.add_parser("helm")
    helm.add_argument("--rounds", type=Path, default=ROOT / "data/helm-lite/rounds.json")
    helm.add_argument("--scores", type=Path, default=ROOT / "data/helm-lite/scores.json")
    helm.add_argument("--output", type=Path, default=ROOT / "artifacts/results/sigma-helm-lite-history.json")
    helm.add_argument("--alpha", type=float, default=0.05)
    helm.add_argument("--seeds", type=int, default=16)
    chains = commands.add_parser("chains")
    chains.add_argument("--directory", type=Path, default=ROOT / "artifacts/results/sigma-chain")
    chains.add_argument("--pattern", default="v3-math35-n1500*-s[0-9]*.json")
    chains.add_argument("--output", type=Path, default=ROOT / "artifacts/results/sigma-chain-history.json")
    chains.add_argument("--paired-output", type=Path,
                        default=ROOT / "artifacts/results/sigma-chain-history-paired.json")
    chains.add_argument("--seeds", type=int, default=8)
    chains.add_argument("--refresh", type=float, nargs="+",
                        help="shares of each target's tasks replaced by new tasks before every round after the first; "
                             "writes one summary per share to --output instead of the two protocol reports")
    for command in (helm, chains):
        command.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.command == "helm":
        rows = helm_study(args.rounds, args.scores, HELM_METHODS, args.alpha, args.seeds, args.workers)
        report = helm_report(rows, args.alpha, args.seeds)
        write_json(args.output, report)
        print(json.dumps({method: {key: report["methods"][method][key] for key in ("mean_share", "decision_rate",
                                                                                   "wrong")}
                          | {"saving": report["saving_over_sigma"][method]} for method in report["methods"]}))
        return
    paths = chain_paths(args.directory, args.pattern)
    inventory = chain_inventory(paths)
    if args.refresh:
        methods = {method: CHAIN_METHODS[method] for method in ("sigma", "sigma_h_read_history")}
        shares = {}
        for share in args.refresh:
            report = chain_report(chain_study(paths, methods, args.seeds, args.workers, share), inventory, args.seeds,
                                  "main")
            shares[str(share)] = {key: report[key] for key in ("pooled", "saving_over_sigma",
                                                               "per_chain_saving_over_sigma", "per_round_index")}
        write_json(args.output, {"schema": "branchcert-sigma-chain-task-refresh-v1", **provenance(),
                                 "chains": inventory, "orders_per_round": args.seeds,
                                 "protocol": "main protocol of chain_report; before every round after the first, a "
                                             "uniform share of each target's tasks is replaced: every cached cell on "
                                             "those tasks is dropped, so they carry no prediction and their parent "
                                             "cells are billed again; scores stay those of the recorded table",
                                 "refresh": shares})
        print(json.dumps({share: value["saving_over_sigma"] for share, value in shares.items()}))
        return
    rows = chain_study(paths, CHAIN_METHODS, args.seeds, args.workers)
    for protocol, output in (("main", args.output), ("paired", args.paired_output)):
        report = chain_report(rows, inventory, args.seeds, protocol)
        write_json(output, report)
        print(protocol, json.dumps({method: {"mean_share": value["mean_share"], "decision_rate":
                                             value["decision_rate"], "wrong": value["wrong"],
                                             "saving": report["saving_over_sigma"][method]}
                                    for method, value in report["pooled"].items()}))


if __name__ == "__main__":
    main()
