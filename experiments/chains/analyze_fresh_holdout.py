import argparse
import itertools
import json
import statistics
from pathlib import Path

from experiments.chains.eval_fresh_holdout import fresh_tasks, paired_outcomes, read_cells
from experiments.chains.run_sigma_chain import load_tasks, score_response


def validate_raw_scores(path, cells, tasks):
    observed = set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["prompt"], row["task"]
        if row["kind"] != "task" or key in observed or key not in cells:
            raise ValueError(f"Invalid raw generation identity: {key}")
        observed.add(key)
        score = score_response(tasks[row["task"]], row["response"], row["finish_reason"])
        if score != cells[key]["score"]:
            raise ValueError(f"Raw response score mismatch: {key}")
        if (row["finish_reason"] == "length") != cells[key]["truncated"]:
            raise ValueError(f"Raw response truncation mismatch: {key}")
    if observed != set(cells):
        raise ValueError("Raw generation coverage differs from paid cells")


def analyze_fresh_holdout(report, states, tasks, root):
    protocol = report["protocol"]
    names = protocol["chains"]
    results = {row["chain"]: row for row in report["chains"]}
    if report["status"] != "complete" or len(results) != len(report["chains"]):
        raise ValueError("Fresh confirmation requires complete unique chain results")
    if set(results) != set(names) or set(states) != set(names):
        raise ValueError("Fresh confirmation chain set differs from its frozen protocol")
    task_by_id = {row["id"]: row for values in tasks.values() for row in values}
    summaries = []
    selections = {}
    for name in names:
        state, result = states[name], results[name]
        if len(state["rounds"]) != 8:
            raise ValueError(f"Incomplete source chain: {name}")
        parent = state["rounds"][0]["parent_hash"]
        candidate = state["rounds"][-1]["next_parent_hash"]
        if (parent, candidate) != (result["initial_prompt_hash"], result["final_prompt_hash"]):
            raise ValueError(f"Program binding changed: {name}")
        if state["config"]["task_max_tokens"] != result["task_max_tokens"]:
            raise ValueError(f"Generation budget changed: {name}")
        selected = {
            target: [row["id"] for row in fresh_tasks(values, state, protocol["fresh_tasks_per_target"])]
            for target, values in tasks.items()
        }
        if selected != result["selected_task_ids"] or selected != report["selected_task_ids"][name]:
            raise ValueError(f"Frozen fresh sampling changed: {name}")
        selections[name] = selected
        cells = read_cells(root / name / "cells.jsonl")
        expected = {(program, task) for program in (parent, candidate)
                    for ids in selected.values() for task in ids}
        if set(cells) != expected or len(cells) != result["physical_cells"]:
            raise ValueError(f"Paid-cell coverage changed: {name}")
        validate_raw_scores(root / name / "raw_outputs.jsonl", cells, task_by_id)
        paired = {target: paired_outcomes(cells, ids, parent, candidate)
                  for target, ids in selected.items()}
        if paired != result["final_against_noop"]:
            raise ValueError(f"Fresh paired aggregates changed: {name}")
        usage = result["generation_usage_this_execution"]
        cost = {key: sum(row[key] for row in usage)
                for key in ("requests", "input_tokens", "output_tokens", "seconds")}
        if cost["requests"] != result["new_cells_this_execution"]:
            raise ValueError(f"Physical generation count changed: {name}")
        summaries.append({
            "chain": name, "initial_prompt_hash": parent, "final_prompt_hash": candidate,
            "changed_program": parent != candidate, "task_max_tokens": result["task_max_tokens"],
            "final_against_noop": paired, "physical_cells": len(cells),
            "generation_cost_this_execution": cost, "seconds": result["seconds"],
        })
    overlap = [
        {"first": first, "second": second, "shared_tasks": {
            target: len(set(selections[first][target]) & set(selections[second][target]))
            for target in tasks}}
        for first, second in itertools.combinations(names, 2)
    ]
    if overlap != report["cross_chain_overlap"]:
        raise ValueError("Cross-chain overlap differs from the frozen task selection")
    return {
        "schema": "branchcert-fresh-heldout-verified-v1", "protocol": protocol,
        "source_revision": report["source_revision"], "started_utc": report["started_utc"],
        "finished_utc": report["finished_utc"], "status": "complete",
        "validation": "All raw responses rescored with the original evaluator; exact frozen task sampling and paid-cell coverage verified.",
        "chains": summaries, "cross_chain_overlap": overlap,
        "macro_success_delta_points": {
            target: statistics.fmean(row["final_against_noop"][target]["success_delta_points"]
                                     for row in summaries) for target in tasks},
        "physical_cells": sum(row["physical_cells"] for row in summaries),
        "generation_cost_this_execution": {
            key: sum(row["generation_cost_this_execution"][key] for row in summaries)
            for key in ("requests", "input_tokens", "output_tokens", "seconds")},
    }


def main():
    parser = argparse.ArgumentParser()
    for name in ("runs", "chains", "data-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.runs / "result.json").read_text())
    states = {name: json.loads((args.chains / f"{name}.json").read_text())
              for name in report["protocol"]["chains"]}
    required, control = load_tasks(args.data_root, "math", ["Level 3", "Level 4", "Level 5"])
    result = analyze_fresh_holdout(report, states, {"required": required, "control": control}, args.runs)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("macro_success_delta_points", "physical_cells")}))


if __name__ == "__main__":
    main()
