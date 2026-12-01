import argparse
import hashlib
import itertools
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from experiments.chains.run_sigma_chain import ChainStore, Engine, evaluate, load_tasks


def read_cells(path):
    cells = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = (row["prompt"], row["task"])
        if key in cells:
            raise ValueError(f"Repeated paid cell {key} in {path}")
        if row["score"] not in (0, 1) or not isinstance(row["truncated"], bool):
            raise ValueError(f"Invalid score or truncation value in {path}")
        cells[key] = row
    return cells


def paired_outcomes(cells, tasks, parent, candidate):
    before = [cells[parent, task] for task in tasks]
    after = [cells[candidate, task] for task in tasks]
    wins = sum(new["score"] > old["score"] for old, new in zip(before, after, strict=True))
    losses = sum(new["score"] < old["score"] for old, new in zip(before, after, strict=True))
    return {
        "paired_tasks": len(tasks),
        "parent_successes": sum(row["score"] for row in before),
        "candidate_successes": sum(row["score"] for row in after),
        "success_delta_points": 100 * (wins - losses) / len(tasks),
        "candidate_wins": wins,
        "candidate_losses": losses,
        "parent_truncated": sum(row["truncated"] for row in before),
        "candidate_truncated": sum(row["truncated"] for row in after),
    }


def fresh_tasks(tasks, state, count):
    excluded = set().union(*(set(values) for values in state["task_ids"].values()))
    available = [task for task in tasks if task["id"] not in excluded]
    if len(available) < count:
        raise ValueError(f"{state['chain']} has {len(available)} eligible tasks, needs {count}")
    return sorted(available, key=lambda task: hashlib.sha256(
        f"branchcert-fresh-holdout-20260925:{state['chain']}:{task['id']}".encode()
    ).hexdigest())[:count]


def evaluate_chain(engine, state, tasks, count, output):
    rounds = state["rounds"]
    if len(rounds) != 8:
        raise ValueError(f"{state['chain']} requires eight completed rounds")
    initial_hash = rounds[0]["parent_hash"]
    final_hash = rounds[-1]["next_parent_hash"]
    prompts = [state["prompts"][key] for key in (initial_hash, final_hash)]
    store = ChainStore(output / state["chain"])
    selected = {target: fresh_tasks(values, state, count) for target, values in tasks.items()}
    initial_requests = len(store.cells)
    usage_start = len(engine.usage)
    started = time.monotonic()
    for target_tasks in selected.values():
        evaluate(engine, store, prompts, target_tasks, state["config"])
    cells = read_cells(store.cells_path)
    result = {
        "chain": state["chain"], "initial_prompt_hash": initial_hash,
        "final_prompt_hash": final_hash, "task_max_tokens": state["config"]["task_max_tokens"],
        "selected_task_ids": {target: [task["id"] for task in values] for target, values in selected.items()},
        "final_against_noop": {
            target: paired_outcomes(cells, [task["id"] for task in values], initial_hash, final_hash)
            for target, values in selected.items()
        },
        "seconds": time.monotonic() - started,
        "physical_cells": len(cells), "new_cells_this_execution": len(cells) - initial_requests,
        "generation_usage_this_execution": engine.usage[usage_start:],
    }
    (store.directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def wait_for_storage(root, limit_gib):
    if root is None:
        return
    while True:
        measurement = subprocess.run(["du", "-sx", "-B1G", str(root)], text=True, capture_output=True)
        if measurement.returncode and any("Permission denied" not in line for line in measurement.stderr.splitlines()):
            raise RuntimeError(measurement.stderr)
        used_gib = int(measurement.stdout.split()[0])
        if measurement.returncode:
            print(json.dumps({"storage_measurement": "readable_paths", "used_gib": used_gib,
                              "diagnostic": measurement.stderr}), flush=True)
        if used_gib < limit_gib:
            return
        print(json.dumps({"status": "storage_paused", "used_gib": used_gib, "limit_gib": limit_gib}), flush=True)
        time.sleep(120)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--chains", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--storage-root", type=Path)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    states = [json.loads((args.chains / f"{name}.json").read_text()) for name in protocol["chains"]]
    required, control = load_tasks(args.data_root, "math", ["Level 3", "Level 4", "Level 5"])
    tasks = {"required": required, "control": control}
    count = protocol["fresh_tasks_per_target"]
    selections = {
        state["chain"]: {target: [task["id"] for task in fresh_tasks(values, state, count)]
                         for target, values in tasks.items()}
        for state in states
    }
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "branchcert-fresh-heldout-confirmation-v1", "protocol": protocol,
        "source_revision": args.source_revision, "started_utc": datetime.now(UTC).isoformat(),
        "status": "running", "chains": [], "selected_task_ids": selections,
        "cross_chain_overlap": [
            {"first": first, "second": second, "shared_tasks": {
                target: len(set(selections[first][target]) & set(selections[second][target]))
                for target in tasks}}
            for first, second in itertools.combinations(selections, 2)
        ],
    }
    result_path = args.output / "result.json"
    result_path.write_text(json.dumps(report, indent=2) + "\n")
    try:
        wait_for_storage(args.storage_root, protocol["disk_start_limit_gib"])
        engine = Engine(args.model, 10240)
        for state in states:
            wait_for_storage(args.storage_root, protocol["disk_pause_limit_gib"])
            result = evaluate_chain(engine, state, tasks, count, args.output)
            report["chains"].append(result)
            result_path.write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps({"chain": result["chain"], "result": result["final_against_noop"]}), flush=True)
        report["status"] = "complete"
    except BaseException as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        report["finished_utc"] = datetime.now(UTC).isoformat()
        result_path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
