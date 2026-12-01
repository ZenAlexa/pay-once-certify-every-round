"""Stress BranchCert-Sigma and -Sigma+H on the recorded self-improvement chains.

Two replays, both on recorded score tables, each reading order drawn uniformly at random:

* ``boundary``: every chain round is edited so that one candidate sits exactly on the requirement (``pass``), one task
  short of it on the required target (``fail_required``) or one task short on the control target (``fail_control``);
  every other qualifying candidate is moved one task short as well. Each table is read under many orders by
  BranchCert-Sigma and by BranchCert-Sigma+H with the recorded history, with that history permuted across tasks, with
  adversarial predictions (the negated true paired differences) and with oracle predictions (the true differences).
* ``quality``: the six recorded chains, unedited, with each predictor variant fed by the cells the run itself paid in
  earlier rounds, as in Table 1.
"""
import argparse
import gzip
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from branchcert import (
    TaskPrediction,
    chain_predictions,
    full_table_budget,
    qualifying,
    requirements,
    uninformed_prediction,
)
from experiments.replays.sigma_history import ROOT, chain_paths, chain_round, provenance, run_method, run_pool

KINDS = ("pass", "fail_required", "fail_control")
PREDICTORS = ("none", "recorded", "permuted", "adversarial", "oracle")


def clopper_pearson_upper(wrong, runs, level=0.05):
    if wrong >= runs:
        return 1.0
    low, high = wrong / runs, 1.0
    for _ in range(80):
        middle = (low + high) / 2
        tail = sum(math.exp(math.lgamma(runs + 1) - math.lgamma(k + 1) - math.lgamma(runs - k + 1)
                            + k * math.log(middle) + (runs - k) * math.log1p(-middle)) for k in range(wrong + 1))
        low, high = (middle, high) if tail > level else (low, middle)
    return high


def set_gain(row, parent, want, rng):
    """Flip cells of one candidate row until its paired gain over the parent equals ``want``."""
    row = list(row)
    have = sum(row) - sum(parent)
    if want != have:
        value = 0 if want > have else 1
        options = [index for index, bit in enumerate(row) if bit == value]
        for index in rng.sample(options, abs(want - have)):
            row[index] = 1 - value
    return row


def boundary_table(record, index, kind):
    table, scores, programs = chain_round(record, index)
    needed = requirements(table)
    parent = scores[None]
    gains = {candidate: {target: sum(scores[candidate][target]) - sum(parent[target]) for target in needed}
             for candidate in table["candidate_ids"]}
    star = max(table["candidate_ids"], key=lambda candidate: (gains[candidate]["required"], candidate))
    rng = random.Random(f"{record['chain']}-{index}-{kind}")
    edited = {owner: {target: list(values) for target, values in rows.items()} for owner, rows in scores.items()}
    for candidate in table["candidate_ids"]:
        if candidate != star and all(gains[candidate][target] >= needed[target] for target in needed):
            edited[candidate]["required"] = set_gain(edited[candidate]["required"], parent["required"],
                                                     needed["required"] - 1, rng)
    want = {"pass": (needed["required"], needed["control"]),
            "fail_required": (needed["required"] - 1, needed["control"]),
            "fail_control": (needed["required"], needed["control"] - 1)}[kind]
    for target, gain in zip(("required", "control"), want, strict=True):
        edited[star][target] = set_gain(edited[star][target], parent[target], gain, rng)
    return table, edited, programs, star


def transformed(table, predictions, scores, variant, rng):
    """Recorded predictions, or the same ranges with permuted, adversarial or oracle means."""
    if variant == "recorded":
        return predictions
    out = {}
    for candidate in table["candidate_ids"]:
        out[candidate] = {}
        for target, tasks in table["task_ids"].items():
            prediction = predictions.get(candidate, {}).get(target) or uninformed_prediction(len(tasks))
            low, high = prediction.low, prediction.high
            truth = np.array(scores[candidate][target], dtype=float) - np.array(scores[None][target], dtype=float)
            mean = (rng.permutation(prediction.mean) if variant == "permuted"
                    else -truth if variant == "adversarial" else truth)
            out[candidate][target] = TaskPrediction(np.clip(mean, low, high), low, high)
    return out


def order_seed(name, index, order, salt=0):
    return random.Random(f"{name}-{index}-{order}-{salt}").getrandbits(31)


def run_predictor(variant, table, scores, alpha, seed, recorded, rng, paid=None, programs=None):
    if variant == "none":
        return run_method({"kind": "sigma"}, table, scores, alpha, seed, {}, paid, programs)
    predictions = transformed(table, recorded, scores, variant, rng)
    return run_method({"kind": "sigma_h"}, table, scores, alpha, seed, predictions, paid, programs)


def outcome(table, truth, result):
    terminal = result["terminal"]
    wrong_accept = terminal == "accept" and result["accepted"] not in truth
    wrong_none = terminal == "none_better" and bool(truth)
    return {"terminal": terminal, "accepted": result["accepted"], "cells": result["cells"],
            "share": result["cells"] / full_table_budget(table), "wrong_accept": wrong_accept,
            "wrong_none_better": wrong_none}


def boundary_job(arguments):
    path, index, kind, alpha, orders = arguments
    record = json.loads(Path(path).read_text())
    table, scores, programs, star = boundary_table(record, index, kind)
    truth = qualifying(table, scores)
    recorded = chain_predictions(record, index)
    rows = []
    for order in orders:
        seed = order_seed(record["chain"], index, order)
        for variant in PREDICTORS:
            rng = np.random.default_rng(order_seed(record["chain"], index, order, salt=1))
            result = run_predictor(variant, table, scores, alpha, seed, recorded, rng)
            rows.append({"chain": record["chain"], "round": index + 1, "kind": kind, "alpha": alpha,
                         "predictor": variant, "order": order, "edited": star, "qualifying": sorted(truth),
                         **outcome(table, truth, result)})
    return rows


def quality_job(arguments):
    path, order = arguments
    record = json.loads(Path(path).read_text())
    caches = {variant: set() for variant in PREDICTORS}
    rows = []
    for index, current in enumerate(record["rounds"]):
        table, scores, programs = chain_round(record, index)
        truth = qualifying(table, scores)
        seed = 1_000_003 * order + 7919 * current["round"] + len(record["chain"])
        for variant in PREDICTORS:
            paid = frozenset(caches[variant])
            recorded = chain_predictions(record, index, paid=paid)
            rng = np.random.default_rng(order_seed(record["chain"], index, order, salt=2))
            result = run_predictor(variant, table, scores, current["alpha"], seed, recorded, rng, paid, programs)
            caches[variant] |= result["purchased"]
            rows.append({"chain": record["chain"], "round": current["round"], "predictor": variant,
                         "order": order, "free_history_cells": len(paid), **outcome(table, truth, result)})
    return rows


def summary(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    out = []
    for key, chosen in sorted(groups.items(), key=lambda item: str(item[0])):
        wrong_accept = sum(row["wrong_accept"] for row in chosen)
        wrong_none = sum(row["wrong_none_better"] for row in chosen)
        entry = dict(zip(keys, key, strict=True))
        entry.update(runs=len(chosen), mean_share=statistics.fmean(row["share"] for row in chosen),
                     median_share=statistics.median(row["share"] for row in chosen),
                     wrong_accept=wrong_accept, wrong_none_better=wrong_none,
                     wrong_accept_upper=clopper_pearson_upper(wrong_accept, len(chosen)),
                     wrong_none_better_upper=clopper_pearson_upper(wrong_none, len(chosen)),
                     terminals={terminal: sum(row["terminal"] == terminal for row in chosen)
                                for terminal in ("accept", "none_better", "unresolved")})
        out.append(entry)
    return out


def write_raw(raw_path, rows):
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(raw_path, "wt") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("boundary", "quality"):
        command = commands.add_parser(name)
        command.add_argument("--directory", type=Path, default=ROOT / "artifacts/results/sigma-chain")
        command.add_argument("--pattern", default="v3-math35-n1500*-s0[1-6].json")
        command.add_argument("--workers", type=int, default=8)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--raw", type=Path, required=True)
        command.add_argument("--orders", type=int, default=8)
    commands.choices["boundary"].add_argument("--alphas", type=float, nargs="+", default=[0.2, 0.05])
    commands.choices["boundary"].add_argument("--chunk", type=int, default=25)
    args = parser.parse_args()
    paths = chain_paths(args.directory, args.pattern)
    if args.command == "boundary":
        jobs = [(str(path), index, kind, alpha, list(range(start, min(start + args.chunk, args.orders))))
                for path in paths for index in range(len(json.loads(path.read_text())["rounds"]))
                for kind in KINDS for alpha in args.alphas for start in range(0, args.orders, args.chunk)]
        rows = run_pool(boundary_job, jobs, args.workers)
        write_raw(args.raw, rows)
        payload = {"schema": "branchcert-history-stress-boundary-v1", **provenance(), "chains": [p.name for p in paths],
                   "orders": args.orders, "alphas": args.alphas, "kinds": KINDS, "predictors": PREDICTORS,
                   "summary": summary(rows, "kind", "alpha", "predictor"),
                   "summary_all_kinds": summary(rows, "alpha", "predictor")}
    else:
        rows = run_pool(quality_job, [(str(path), order) for path in paths for order in range(args.orders)],
                        args.workers)
        write_raw(args.raw, rows)
        per_chain = summary(rows, "chain", "predictor")
        payload = {"schema": "branchcert-history-stress-quality-v1", **provenance(), "chains": [p.name for p in paths],
                   "orders": args.orders, "predictors": PREDICTORS, "summary": summary(rows, "predictor"),
                   "per_chain": per_chain}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps(payload.get("summary_all_kinds", payload["summary"]), indent=1)[:6000])


if __name__ == "__main__":
    main()
