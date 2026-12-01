"""Admission gates driving a loop over the public SWE-bench Verified leaderboard.

The 500 Verified issues form two targets: the issues annotated as taking at least 15 minutes to fix (required, gain at
least 0.02) and the issues annotated as under 15 minutes (control, loss at most 0.02). The submissions, ordered by date,
arrive eight at a time as the candidates of a round. Each gate drives its own loop: its accepted candidate becomes the
parent of its next round, so different gates face different tables. BranchCert-Sigma+H predicts from the cells its own
loop paid in earlier rounds, every cell is charged once per loop, and the error budget is spent over rounds as in the
chains. Every verdict is checked against the complete table of the round it decided, and each loop reports the
Verified resolve rate of its final parent.
"""
import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from branchcert import chain_predictions, full_table_budget, qualifying, requirements
from experiments.baselines.minibatch_gate_baselines import GEPA_MINIBATCH, gepa_pipeline, minibatch_gate
from experiments.replays.history_stress import clopper_pearson_upper
from experiments.replays.sigma_history import ROOT, provenance, run_method, run_pool

CANDIDATES = 8
GAIN = 0.02
FAMILY_ALPHA = 0.05
EASY = "<15 min fix"
GATES = ("sigma", "sigma_h", "exact_bounds", "complete", "gepa_pipeline", "gepa_minibatch")


def spending_alpha(round_number):
    return FAMILY_ALPHA * 6 / (3.141592653589793 ** 2 * round_number ** 2)


def load(path):
    data = json.loads(Path(path).read_text())
    split = {"required": [index for index, task in enumerate(data["instances"]) if task["difficulty"] != EASY],
             "control": [index for index, task in enumerate(data["instances"]) if task["difficulty"] == EASY]}
    rows = {system["name"]: {target: [int(system["bits"][index]) for index in indices]
                             for target, indices in split.items()} for system in data["systems"]}
    task_ids = {target: [data["instances"][index]["id"] for index in indices] for target, indices in split.items()}
    return data, [system["name"] for system in data["systems"]], rows, task_ids


def round_inputs(parent, candidates, rows, task_ids, number):
    identifiers = [f"c{slot}" for slot in range(len(candidates))]
    table = {"round": number, "candidate_ids": identifiers, "task_ids": task_ids,
             "thresholds": {"required": GAIN, "control": -GAIN}}
    names = {None: parent, **dict(zip(identifiers, candidates, strict=True))}
    scores = {owner: rows[name] for owner, name in names.items()}
    view = {"parent_hash": parent, "candidate_hashes": dict(zip(identifiers, candidates, strict=True)),
            "requirements": requirements(table),
            "table": {("parent" if owner is None else owner): {target: "".join(map(str, row[target]))
                                                               for target in row} for owner, row in scores.items()}}
    return table, scores, names, view


def decide(gate, table, scores, names, history, cache, alpha, seed):
    """One gate's verdict on one table: terminal, accepted slot, cells charged, cells newly paid."""
    if gate in ("sigma", "sigma_h", "exact_bounds"):
        spec = {"sigma": {"kind": "sigma"}, "sigma_h": {"kind": "sigma_h"},
                "exact_bounds": {"kind": "sigma", "options": {"fractions": (0.0,)}}}[gate]
        paid = frozenset(cache)
        predictions = chain_predictions({"rounds": history}, len(history) - 1, paid=paid) if gate == "sigma_h" else {}
        result = run_method(spec, table, scores, alpha, seed, predictions, paid, names)
        return result["terminal"], result["accepted"], result["cells"], result["purchased"]
    if gate == "complete":
        every = {(names[owner], target, index) for owner in names for target, ids in table["task_ids"].items()
                 for index in range(len(ids))}
        truth = qualifying(table, scores)
        best = max(truth, key=lambda candidate: (sum(scores[candidate]["required"]), candidate)) if truth else None
        return ("accept" if best else "none_better"), best, len(every - cache), every
    rule = gepa_pipeline if gate == "gepa_pipeline" else minibatch_gate
    terminal, accepted, cells = rule(table, scores, random.Random(seed), GEPA_MINIBATCH)
    return terminal, accepted, cells, set()


def trajectory(arguments):
    path, gate, order = arguments
    data, systems, rows, task_ids = load(path)
    parent, history, cache, records = systems[0], [], set(), []
    stream = systems[1:]
    for start in range(0, len(stream), CANDIDATES):
        number = start // CANDIDATES + 1
        table, scores, names, view = round_inputs(parent, stream[start:start + CANDIDATES], rows, task_ids, number)
        history.append(view)
        seed = random.Random(f"swe-{order}-{number}").getrandbits(31)
        terminal, accepted, cells, purchased = decide(gate, table, scores, names, history, cache,
                                                      spending_alpha(number), seed)
        cache |= set(purchased)
        truth = qualifying(table, scores)
        records.append({"gate": gate, "order": order, "round": number, "parent": parent,
                        "accepted": names[accepted] if accepted else None, "terminal": terminal,
                        "qualifying": len(truth), "cells": cells, "share": cells / full_table_budget(table),
                        "wrong_accept": terminal == "accept" and accepted not in truth,
                        "wrong_none_better": terminal == "none_better" and bool(truth)})
        if accepted:
            parent = names[accepted]
    final = sum(sum(rows[parent][target]) for target in rows[parent]) / sum(len(ids) for ids in task_ids.values())
    for record in records:
        record["final_parent"], record["final_resolve_rate"] = parent, final
    return records


def summarize(rows):
    runs = len(rows)
    wrong_accept = sum(row["wrong_accept"] for row in rows)
    wrong_none = sum(row["wrong_none_better"] for row in rows)
    finals = {(row["order"]): row["final_resolve_rate"] for row in rows}
    return {"runs": runs, "mean_share": statistics.fmean(row["share"] for row in rows),
            "cells_per_loop": sum(row["cells"] for row in rows) / len(finals),
            "accept": sum(row["terminal"] == "accept" for row in rows),
            "rounds_with_qualifying": sum(row["qualifying"] > 0 for row in rows),
            "wrong_accept": wrong_accept, "wrong_none_better": wrong_none,
            "wrong_accept_upper": clopper_pearson_upper(wrong_accept, runs),
            "wrong_none_better_upper": clopper_pearson_upper(wrong_none, runs),
            "final_resolve_rate_mean": statistics.fmean(finals.values()),
            "final_resolve_rate_min": min(finals.values()), "final_resolve_rate_max": max(finals.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=ROOT / "data/swe-bench-verified/scores.json")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/results/swe-bench-stream.json")
    parser.add_argument("--orders", type=int, default=64)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    rows = run_pool(trajectory, [(str(args.scores), gate, order) for gate in GATES for order in range(args.orders)],
                    args.workers)
    data, systems, scores, task_ids = load(args.scores)
    by_gate = defaultdict(list)
    for row in rows:
        by_gate[row["gate"]].append(row)
    best = max(systems, key=lambda name: sum(sum(values) for values in scores[name].values()))
    report = {"schema": "branchcert-swe-bench-stream-v1", **provenance(), "source": data["source"],
              "systems": len(systems), "targets": {target: len(ids) for target, ids in task_ids.items()},
              "candidates_per_round": CANDIDATES, "orders": args.orders,
              "best_system": best, "best_resolve_rate": sum(sum(v) for v in scores[best].values()) / 500,
              "summary": {gate: summarize(group) for gate, group in by_gate.items()}, "records": rows}
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "records"}, indent=1))


if __name__ == "__main__":
    main()
