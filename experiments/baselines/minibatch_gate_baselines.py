"""Minibatch acceptance gates replayed on the recorded chain tables, against BranchCert-Sigma+H on the same rounds."""
import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from branchcert import full_table_budget, qualifying, requirements
from experiments.replays.sigma_history import ROOT, chain_paths, chain_round, provenance, write_json

GEPA_MINIBATCH = 3  # gepa.api default reflection_minibatch_size, strict-improvement acceptance


def minibatch_gate(table, scores, rng, size, budget=None):
    """GEPA-style gate: the first candidate whose fresh minibatch sum beats the parent's on the required target
    and does not fall below it on the control target is accepted."""
    read = set()
    for candidate in table["candidate_ids"]:
        gain = {}
        for target, ids in table["task_ids"].items():
            batch = rng.sample(range(len(ids)), size)
            read |= {(owner, target, index) for index in batch for owner in (None, candidate)}
            gain[target] = sum(scores[candidate][target][index] - scores[None][target][index] for index in batch)
        if gain["required"] > 0 and gain["control"] >= 0:
            return "accept", candidate, len(read)
    return "none_better", None, len(read)


def gepa_pipeline(table, scores, rng, size, budget=None):
    """GEPA's loop shape: a required-target minibatch admits strict improvers, which are then scored on every task;
    the admitted candidate with the largest required gain that meets every requirement is accepted."""
    needed = requirements(table)
    read, admitted = set(), []
    for candidate in table["candidate_ids"]:
        batch = rng.sample(range(len(table["task_ids"]["required"])), size)
        read |= {(owner, "required", index) for index in batch for owner in (None, candidate)}
        if sum(scores[candidate]["required"][index] - scores[None]["required"][index] for index in batch) > 0:
            admitted.append(candidate)
    if admitted:
        for owner in (None, *admitted):
            read |= {(owner, target, index) for target, ids in table["task_ids"].items() for index in range(len(ids))}
    totals = {candidate: {target: sum(scores[candidate][target]) - sum(scores[None][target])
                          for target in table["task_ids"]} for candidate in admitted}
    passing = [candidate for candidate in admitted if all(totals[candidate][t] >= needed[t] for t in needed)]
    if passing:
        return "accept", max(passing, key=lambda candidate: totals[candidate]["required"]), len(read)
    return "none_better", None, len(read)


def fixed_batch(table, scores, rng, size, budget):
    """Matched budget: one shared random subset per target read for every program, sized to spend `budget` cells;
    the candidate with the largest estimated required gain among those whose estimates meet every requirement."""
    needed = requirements(table)
    programs = len(table["candidate_ids"]) + 1
    per_target = max(1, budget // (programs * len(table["task_ids"])))
    estimates = {}
    for target, ids in table["task_ids"].items():
        batch = rng.sample(range(len(ids)), min(per_target, len(ids)))
        for candidate in table["candidate_ids"]:
            estimates.setdefault(candidate, {})[target] = len(ids) / len(batch) * sum(
                scores[candidate][target][index] - scores[None][target][index] for index in batch)
    passing = [candidate for candidate in estimates if all(estimates[candidate][t] >= needed[t] for t in needed)]
    cells = programs * len(table["task_ids"]) * min(per_target, min(len(ids) for ids in table["task_ids"].values()))
    if passing:
        return "accept", max(passing, key=lambda candidate: estimates[candidate]["required"]), cells
    return "none_better", None, cells


RULES = {
    "minibatch_gate_3": (minibatch_gate, GEPA_MINIBATCH),
    "minibatch_gate_10": (minibatch_gate, 10),
    "minibatch_gate_30": (minibatch_gate, 30),
    "gepa_pipeline_3": (gepa_pipeline, GEPA_MINIBATCH),
    "fixed_batch_matched_sigma_h": (fixed_batch, None),
}


def summarize(rows):
    runs = len(rows)
    return {"runs": runs,
            "mean_share": statistics.fmean(row["share"] for row in rows),
            "correct_rate": sum(row["correct"] for row in rows) / runs,
            "wrong_accept_rate": sum(row["wrong_accept"] for row in rows) / runs,
            "wrong_none_better_rate": sum(row["wrong_none_better"] for row in rows) / runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "artifacts/results/sigma-chain")
    parser.add_argument("--pattern", default="v3-math35-n1500*-s[0-9]*.json")
    parser.add_argument("--history", type=Path, default=ROOT / "artifacts/results/sigma-chain-history.json")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/results/sigma-chain-minibatch-gates.json")
    args = parser.parse_args()
    reference = [row for row in json.loads(args.history.read_text())["records"]
                 if row["method"] == "sigma_h_read_history" and row["protocol"] == "main"]
    budgets = {(row["label"], row["seed"]): row["cells"] for row in reference}
    rows = []
    for path in chain_paths(args.directory, args.pattern):
        record = json.loads(path.read_text())
        for index, current in enumerate(record["rounds"]):
            table, scores, _ = chain_round(record, index)
            truth = qualifying(table, scores)
            label = f"{path.stem}-r{current['round']}"
            for seed in sorted({seed for name, seed in budgets if name == label}):
                for method, (rule, size) in RULES.items():
                    rng = random.Random(f"{label}-{seed}-{method}")
                    terminal, accepted, cells = rule(table, scores, rng, size, budgets[label, seed])
                    rows.append({"method": method, "label": label, "seed": seed, "qualifying": len(truth),
                                 "terminal": terminal, "accepted": accepted, "cells": cells,
                                 "share": cells / full_table_budget(table),
                                 "correct": (accepted in truth) if accepted else not truth,
                                 "wrong_accept": bool(accepted and accepted not in truth),
                                 "wrong_none_better": terminal == "none_better" and bool(truth)})
    reference_rows = [{"share": row["share"], "correct": not row["wrong"] and row["decided"],
                       "wrong_accept": row.get("wrong_accept", row["wrong"] and row["terminal"] == "accept"),
                       "wrong_none_better": row.get("wrong_none_better",
                                                    row["wrong"] and row["terminal"] == "none_better")}
                      for row in reference]
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["method"]].append(row)
    report = {"schema": "branchcert-sigma-chain-minibatch-gates-v1", **provenance(),
              "rules": {method: (rule.__doc__ or "").split("\n")[0] + ("" if size is None else f" Size {size}.")
                        for method, (rule, size) in RULES.items()},
              "reference": "sigma_h_read_history rows of the main protocol in " + args.history.name,
              "summary": {"branchcert_sigma_h": summarize(reference_rows),
                          **{method: summarize(group) for method, group in grouped.items()}},
              "summary_rounds_with_qualifying_candidate": {
                  method: summarize([row for row in group if row["qualifying"]]) for method, group in grouped.items()},
              "records": rows}
    write_json(args.output, report)
    print(json.dumps(report["summary"], indent=1))


if __name__ == "__main__":
    main()
