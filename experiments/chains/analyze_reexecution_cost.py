"""Summarize the end-to-end cost runs of round 2 of chain 1: the complete table against BranchCert-Sigma and -Sigma+H.

Reads the run directories written by `eval_fixed_round_live.py` (one `result.json` each) and writes one compact record
with wall-clock time, tokens, cells read and executed per arm, and for every complete-table run the fresh qualifying
set, the cells that differ from the recorded table, and the verdicts of both certificates replayed on the fresh table.
For every certificate run it adds each candidate's paired gain on the cells that run executed plus the cached history.
"""
import argparse
import json
import statistics
from pathlib import Path

from branchcert import (
    chain_predictions,
    full_table_budget,
    qualifying,
    requirements,
    sigma_certificate,
    sigma_history_certificate,
)
from experiments.chains.on_demand_table import order_seed
from experiments.replays.sigma_history import chain_round, provenance

ORDERS = 8


def usage(report):
    return {key: sum(batch[key] for batch in report["generation_usage"]) for key in
            ("requests", "input_tokens", "output_tokens")}


def fresh_scores(report):
    return {None if owner == "parent" else owner: {target: [int(bit) for bit in bits] for target, bits in rows.items()}
            for owner, rows in report["fresh_table"].items()}


def realized_gains(frozen, cells_path, needed):
    """Paired gain of each candidate on the cells one arm executed plus the cached history: [gain, unknown cells]."""
    owner = {digest: name for name, digest in frozen["program_hashes"].items()}
    position = {task: (target, index) for target, tasks in frozen["table"]["task_ids"].items()
                for index, task in enumerate(tasks)}
    known = {(owner[row["program"]], row["target"], row["index"]): row["score"] for row in frozen["history"]
             if row["program"] in owner}
    for line in cells_path.read_text().splitlines():
        cell = json.loads(line)
        known[(owner[cell["prompt"]], *position[cell["task"]])] = cell["score"]
    gains = {}
    for candidate in frozen["table"]["candidate_ids"]:
        gains[candidate] = {}
        for target in needed:
            pairs = [index for index in range(len(frozen["table"]["task_ids"][target]))
                     if (candidate, target, index) in known and ("parent", target, index) in known]
            gains[candidate][target] = [sum(known[candidate, target, index] - known["parent", target, index]
                                            for index in pairs), len(frozen["table"]["task_ids"][target]) - len(pairs)]
    return gains


def replay(record, table, scores, paid, programs):
    predictions = chain_predictions(record, 1, paid=paid)
    alpha, budget = record["rounds"][1]["alpha"], full_table_budget(table)
    truth = qualifying(table, scores)
    runs = []
    for order in range(ORDERS):
        seed = order_seed(record["chain"], 2) + 1_000_003 * order
        for name, result in (("sigma", sigma_certificate(table, scores, alpha, seed, budget, paid=paid,
                                                         programs=programs)),
                             ("sigma_h", sigma_history_certificate(table, scores, predictions, alpha, seed, budget,
                                                                   paid=paid, programs=programs))):
            runs.append({"method": name, "order": order, "terminal": result["terminal"],
                         "accepted": result["accepted"], "cells": result["cells"],
                         "correct": (result["accepted"] in truth) if result["accepted"] else not truth})
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="directory holding one subdirectory per arm")
    parser.add_argument("--input", type=Path, required=True, help="frozen input.json of the re-execution study")
    parser.add_argument("--chain", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frozen = json.loads(args.input.read_text())
    record = json.loads(args.chain.read_text())
    table, recorded, programs = chain_round(record, 1)
    paid = frozenset((row["program"], row["target"], row["index"]) for row in frozen["history"])
    needed = requirements(table)
    arms = {}
    for path in sorted(args.runs.glob("*/result.json")):
        report = json.loads(path.read_text())
        if report.get("status") != "complete":
            continue
        arm = {"method": report["method"], "prefetch": report.get("prefetch"), "seconds": report["seconds"],
               "executed_cells": report["incremental_physical_cells"], **usage(report),
               "batches": len(report["batch_log"]) if report["batch_log"] else 1}
        if report["method"] == "complete":
            scores = fresh_scores(report)
            flips = sum(scores[owner][target][index] != recorded[owner][target][index]
                        for owner in scores for target in scores[owner] for index in range(len(scores[owner][target])))
            gains = {owner or "parent": {target: sum(scores[owner][target]) - sum(scores[None][target])
                                         for target in needed} for owner in scores if owner is not None}
            replays = replay(record, table, scores, paid, programs)
            arm.update(fresh_qualifying=sorted(qualifying(table, scores)), recorded_qualifying=sorted(
                qualifying(table, recorded)), cells_differing_from_recorded=flips, fresh_gains=gains,
                       replays=replays, replay_correct={method: sum(run["correct"] for run in replays
                                                                    if run["method"] == method) for method in
                                                        ("sigma", "sigma_h")},
                       replay_mean_cells={method: statistics.fmean(run["cells"] for run in replays
                                                                   if run["method"] == method)
                                          for method in ("sigma", "sigma_h")})
        else:
            arm.update(terminal=report["terminal"], accepted=report["accepted"],
                       cells_read=report["certificate_cells"],
                       unread_prefetched=report["incremental_physical_cells"] - report["certificate_cells"],
                       realized_gains=realized_gains(frozen, path.parent / "cells.jsonl", needed))
        arms[path.parent.name] = arm
    write = {"schema": "branchcert-reexecution-cost-v1", **provenance(), "chain": record["chain"], "round": 2,
             "table_cells": full_table_budget(table), "paid_history_cells": len(paid),
             "requirements": needed, "arms": arms}
    args.output.write_text(json.dumps(write, indent=1) + "\n")
    print(json.dumps({name: {key: value for key, value in arm.items() if key not in ("replays", "fresh_gains", "realized_gains")}
                      for name, arm in arms.items()}, indent=1))


if __name__ == "__main__":
    main()
